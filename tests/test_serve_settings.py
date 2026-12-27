import json
import os
from pathlib import Path

import pytest

from paimon.config import config_path
from paimon.serve import main as main_module
from paimon.serve import settings
from paimon.serve.cron import CronStore
from paimon.serve.state import State, StateError
from paimon.session import Session, data_dir

GOOD = {"telegram": {"token": "123:abc", "allow": [7]}, "timezone": "Asia/Tokyo"}


def store(serve: object, **rest) -> None:
    config_path().parent.mkdir(parents=True, exist_ok=True)
    config_path().write_text(json.dumps({"serve": serve, **rest}))


def test_defaults_are_the_cautious_ones():
    store(GOOD)
    loaded = settings.load()
    assert (loaded.mode, loaded.cron_mode, loaded.timezone) == ("auto", "auto", "Asia/Tokyo")
    assert loaded.telegram_allow == {7}
    assert (loaded.compact_idle, loaded.compact_tokens) == (240, 50_000)


def test_compacting_an_idle_chat_is_set_and_turned_off():
    store({**GOOD, "compact_idle": 90.5, "compact_tokens": 1000})
    loaded = settings.load()
    assert (loaded.compact_idle, loaded.compact_tokens) == (90.5, 1000)
    store({**GOOD, "compact_idle": False})
    assert settings.load().compact_idle is None


def test_the_token_may_come_from_the_environment_and_does_not_stay_there(monkeypatch):
    monkeypatch.setenv(settings.TOKEN_ENV, "5:env")
    store({"telegram": {"allow": [7]}})
    assert settings.load().telegram_token == "5:env"
    assert settings.TOKEN_ENV not in os.environ


@pytest.mark.parametrize("change, message", [
    ({"telegram": {"allow": [7]}}, "no Telegram bot token"),
    ({"telegram": {"token": "bot", "allow": [7]}}, "look like"),
    ({"telegram": {"token": "1:t"}}, "allow"),
    ({"telegram": {"token": "1:t", "allow": []}}, "allow"),
    ({"telegram": {"token": "1:t", "allow": ["me"]}}, "allow"),
    ({"telegram": {"token": "1:t", "allow": [True]}}, "allow"),
    ({"mode": "always"}, "serve.mode"),
    ({"cron_mode": None}, "serve.cron_mode"),
    ({"cron_timeout": 0}, "serve.cron_timeout"),
    *[({"compact_idle": bad}, "serve.compact_idle must be .* false to turn it off")
      for bad in (0, -1, True, None, "480", float("nan"), float("inf"))],
    *[({"compact_tokens": bad}, "serve.compact_tokens") for bad in (0, -1, 1.5, True, False, None, "1")],
    ({"timezone": "Mars/Base"}, "serve.timezone"),
    ({"intro": 3}, "serve.intro"),
])
def test_what_it_refuses(change, message):
    store({**GOOD, **change})
    with pytest.raises(settings.SettingsError, match=message):
        settings.load()


def test_a_token_in_the_wrong_place_is_not_echoed():
    store({"telegram": "123:secret"})
    with pytest.raises(settings.SettingsError) as caught:
        settings.load()
    assert "secret" not in str(caught.value)


def test_serve_refuses_to_start_unconfigured(capsys):
    assert main_module.main([]) == 2
    assert "no Telegram bot token" in capsys.readouterr().err
    store(GOOD)
    assert main_module.main([]) == 2
    assert "no model configured" in capsys.readouterr().err


@pytest.fixture
def served(monkeypatch, tmp_path):
    """Run main in a directory, and what it was about to serve."""
    store(GOOD, model="test:stub")
    calls = []

    async def serve(settings, config, cwd, directory):
        calls.append(directory)

    monkeypatch.setattr(main_module, "_serve", serve)
    monkeypatch.setattr(main_module, "_set_up_logging", lambda token: None)

    def run(name: str) -> int:
        (tmp_path / name).mkdir(exist_ok=True)
        monkeypatch.chdir(tmp_path / name)
        return main_module.main([])

    return run, calls


def test_each_directory_has_its_own_files(served):
    run, calls = served
    assert [run("a"), run("b"), run("a")] == [0, 0, 0]
    assert calls[0] == calls[2] != calls[1]


def test_a_directory_holding_the_config_is_refused(served, capsys):
    run, calls = served
    assert run(".") == 2  # tmp_path, which has config/ and data/ in it
    assert "could change its permissions" in capsys.readouterr().err
    assert calls == []


def test_a_config_linked_into_the_directory_is_refused(served, monkeypatch, tmp_path):
    run, calls = served
    (tmp_path / "work").mkdir()
    real = tmp_path / "work" / "config.json"
    config_path().rename(real)
    try:
        config_path().symlink_to(real)
    except OSError:
        pytest.skip("symlinks need a privilege here")
    assert run("work") == 2 and calls == []


@pytest.mark.parametrize("name, message", [("", "in this directory"), ("bot-123.lock", "this Telegram bot")])
def test_a_directory_and_a_bot_are_served_once(served, monkeypatch, capsys, name, message):
    run, calls = served
    acquire = main_module.lockfile.acquire
    monkeypatch.setattr(main_module.lockfile, "acquire",
                        lambda path: path.name != (name or "lock") and acquire(path))
    assert run("a") == 2 and calls == []
    assert message in capsys.readouterr().err
    # Its own only: other tests of the same process may hold theirs.
    serving = (data_dir() / "serve").resolve()
    assert not [path for path in main_module.lockfile._held if Path(path).is_relative_to(serving)]


def test_a_job_that_cannot_be_read_is_reported(tmp_path):
    (tmp_path / "cron.json").write_text('{"version": 1, "jobs": [{"id": "a", "extra": 1}]}')
    with pytest.raises(StateError, match="cannot be read"):
        CronStore(tmp_path / "cron.json")


def test_state_survives_a_restart(tmp_path):
    session = Session.create(tmp_path)
    state = State(tmp_path / "state.json")
    state.telegram_offsets["1"] = 5
    state.bind("telegram:7", session)
    state.add_note("telegram:7", "one")
    again = State(tmp_path / "state.json")
    assert again.telegram_offsets == {"1": 5}
    assert again.session("telegram:7").id == session.id
    assert again.session("telegram:8") is None
    assert again.notes("telegram:7") == ["one"]


def test_a_damaged_state_file_is_reported_and_kept(tmp_path):
    (tmp_path / "state.json").write_text("{")
    with pytest.raises(StateError):
        State(tmp_path / "state.json")
    assert (tmp_path / "state.json").read_text() == "{"


def test_the_log_never_shows_the_token():
    import logging
    import sys
    formatter = main_module._Redacting("123:abc")
    try:
        raise RuntimeError("https://api.telegram.org/bot123:abc/x")
    except RuntimeError:
        record = logging.LogRecord("x", logging.ERROR, "f", 1, "url 123:abc", (), sys.exc_info())
    text = formatter.format(record)
    assert "123:abc" not in text and text.count("[token]") >= 2
