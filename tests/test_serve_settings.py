import json
import os

import pytest

from paimon.config import config_path
from paimon.serve import main as main_module
from paimon.serve import settings
from paimon.serve.state import State, StateError
from paimon.session import Session

GOOD = {"telegram": {"token": "123:abc", "allow": [7]}, "timezone": "Asia/Tokyo"}


def store(serve: object, **rest) -> None:
    config_path().parent.mkdir(parents=True, exist_ok=True)
    config_path().write_text(json.dumps({"serve": serve, **rest}))


def test_defaults_are_the_cautious_ones():
    store(GOOD)
    loaded = settings.load()
    assert (loaded.mode, loaded.cron_mode, loaded.timezone) == ("auto", "auto", "Asia/Tokyo")
    assert loaded.telegram_allow == {7}


def test_the_token_may_come_from_the_environment_and_does_not_stay_there(monkeypatch):
    monkeypatch.setenv(settings.TOKEN_ENV, "env:token")
    store({"telegram": {"allow": [7]}})
    assert settings.load().telegram_token == "env:token"
    assert settings.TOKEN_ENV not in os.environ


@pytest.mark.parametrize("change, message", [
    ({"telegram": {"allow": [7]}}, "no Telegram bot token"),
    ({"telegram": {"token": "t"}}, "allow"),
    ({"telegram": {"token": "t", "allow": []}}, "allow"),
    ({"telegram": {"token": "t", "allow": ["me"]}}, "allow"),
    ({"telegram": {"token": "t", "allow": [True]}}, "allow"),
    ({"mode": "always"}, "serve.mode"),
    ({"cron_mode": None}, "serve.cron_mode"),
    ({"cron_timeout": 0}, "serve.cron_timeout"),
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


def test_state_survives_a_restart(tmp_path):
    session = Session.create(tmp_path)
    state = State(tmp_path / "state.json")
    state.telegram_offset = 5
    state.bind("telegram:7", session)
    state.add_note("telegram:7", "one")
    again = State(tmp_path / "state.json")
    assert again.telegram_offset == 5
    assert again.session("telegram:7", tmp_path).id == session.id
    assert again.session("telegram:7", tmp_path / "other") is None
    assert again.notes("telegram:7") == ["one"]


@pytest.mark.skipif(os.name == "nt", reason="symlinks need a privilege there")
def test_a_session_is_found_again_through_a_symlinked_directory(tmp_path):
    (tmp_path / "real").mkdir()
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "real")
    session = Session.create(link)
    state = State(tmp_path / "state.json")
    state.bind("telegram:7", session)
    assert state.session("telegram:7", link).id == session.id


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
