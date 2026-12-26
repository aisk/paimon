"""``paimon serve``: set the resident mode up, run it, and end it cleanly."""

import argparse
import asyncio
import contextlib
import logging
import os
import signal
import sys
from pathlib import Path

from .. import lockfile
from ..config import Config, config_path
from ..errors import PaimonError
from ..prompt import MEMORY_FILE
from ..session import data_dir, project_key
from . import settings as settings_module
from .cron import CronSource, CronStore
from .hub import Hub
from .settings import Settings
from .source import FatalSourceError, Policy
from .state import State
from .telegram import TelegramApi, TelegramSource

log = logging.getLogger("paimon.serve")

# Where the files users send go: in the working directory, so the agent can
# read them, change them and send them back on the terms of any other file there.
INBOX = "inbox"


class _Redacting(logging.Formatter):
    """Takes the token out of everything logged, tracebacks included."""

    def __init__(self, token: str) -> None:
        super().__init__("%(asctime)s %(levelname)s %(name)s: %(message)s")
        self._token = token

    def format(self, record: logging.LogRecord) -> str:
        return super().format(record).replace(self._token, "[token]")


def _set_up_logging(token: str) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(_Redacting(token))
    logger = logging.getLogger("paimon.serve")
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    # The rest (asyncio's unhandled errors) goes the same way. httpx logs
    # every URL, token included, at INFO, so nothing below a warning does.
    logger.propagate = False
    root = logging.getLogger()
    root.setLevel(logging.WARNING)
    root.addHandler(handler)


async def _serve(settings: Settings, config: Config, cwd: Path, directory: Path) -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()

    def on_signal(number: int) -> None:
        log.info("stopping")
        stop.set()
        # A second one ends the process the way it would have without us.
        loop.remove_signal_handler(number)

    for number in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(NotImplementedError):  # Windows
            loop.add_signal_handler(number, on_signal, number)

    state = State(directory / "state.json")
    store = CronStore(directory / "cron.json")
    telegram = TelegramSource(TelegramApi(settings.telegram_token), settings.telegram_allow,
                              Policy(settings.mode, interactive=True), state, cwd / INBOX)
    hub = Hub(settings, config, cwd, state, store, [telegram, CronSource(store, settings.cron_mode)])
    log.info("serving %s with %s; chat turns run in %s mode, scheduled ones in %s; %d job(s), times in %s",
             cwd, config.model, settings.mode, settings.cron_mode, len(store.jobs), settings.timezone)
    await hub.run(stop)


def _check_directory(cwd: Path) -> None:
    """Refuse to work where the agent could rewrite its own terms.

    Auto mode lets it write anywhere below ``cwd`` unreviewed. With the config
    or the job list down there (the home directory, typically) that would
    cover its permission mode, who may talk to it and what runs unattended.
    """
    base = cwd.resolve()
    for path in (config_path(), data_dir()):
        if Path(os.path.realpath(path)).is_relative_to(base):
            raise settings_module.SettingsError(
                f"cannot serve {cwd}: Paimon's own files are inside it ({path}), where the agent could "
                "change its permissions. Start it in a directory of its own, such as ~/assistant")


def _lock(path: Path, taken: str) -> Path:
    if not lockfile.acquire(path):
        raise settings_module.SettingsError(taken)
    return path


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="paimon serve",
        description="Stay running and answer over Telegram, working in the current directory. "
                    "Configured by the \"serve\" object of config.json. Exits 2 when it cannot "
                    "start with what is configured.")
    parser.parse_args(argv)

    cwd = Path.cwd()
    # By working directory, as sessions are: a job names skills and files that
    # are there, and would do something else, or harm, anywhere else.
    root = data_dir() / "serve"
    directory = root / project_key(cwd)
    locks: list[Path] = []
    try:
        settings = settings_module.load()
        config = Config.load()
        if not config.model:
            raise settings_module.SettingsError("no model configured; run 'paimon' once to log in")
        _check_directory(cwd)
        directory.mkdir(parents=True, exist_ok=True)
        # Two in one directory would run each job twice, and two on one bot
        # would take each other's messages.
        locks.append(_lock(directory / "lock", "another paimon serve is already running in this directory"))
        locks.append(_lock(root / f"bot-{settings.bot_id}.lock",
                           "another paimon serve is already using this Telegram bot"))
    except (PaimonError, OSError) as exc:
        for path in locks:
            lockfile.release(path)
        print(f"paimon: {exc}", file=sys.stderr)
        return 2

    _set_up_logging(settings.telegram_token)
    try:
        memory = cwd / MEMORY_FILE
        if not memory.exists():
            # An empty one is what tells the agent it has a memory here.
            memory.write_text("# Memory\n", encoding="utf-8")
        asyncio.run(_serve(settings, config, cwd, directory))
    except KeyboardInterrupt:
        return 130
    except FatalSourceError as exc:
        log.error("%s", exc)
        return 2
    except (PaimonError, OSError) as exc:
        log.error("%s", exc)
        return 1
    finally:
        for path in locks:
            lockfile.release(path)
    return 0
