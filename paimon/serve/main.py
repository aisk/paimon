"""``paimon serve``: set the resident mode up, run it, and end it cleanly."""

import argparse
import asyncio
import contextlib
import logging
import signal
import sys
from pathlib import Path

from .. import lockfile
from ..config import Config
from ..errors import PaimonError
from ..prompt import MEMORY_FILE
from ..session import data_dir
from . import settings as settings_module
from .cron import CronSource, CronStore
from .hub import Hub
from .settings import Settings
from .source import FatalSourceError, Policy
from .state import State
from .telegram import TelegramApi, TelegramSource

log = logging.getLogger("paimon.serve")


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
                              Policy(settings.mode, interactive=True), state, directory / "inbox")
    hub = Hub(settings, config, cwd, state, store, [telegram, CronSource(store, settings.cron_mode)])
    log.info("serving %s with %s; chat turns run in %s mode, scheduled ones in %s; %d job(s), times in %s",
             cwd, config.model, settings.mode, settings.cron_mode, len(store.jobs), settings.timezone)
    await hub.run(stop)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="paimon serve",
        description="Stay running and answer over Telegram, working in the current directory. "
                    "Configured by the \"serve\" object of config.json. Exits 2 when it cannot "
                    "start with what is configured.")
    parser.parse_args(argv)

    directory = data_dir() / "serve"
    try:
        settings = settings_module.load()
        config = Config.load()
        if not config.model:
            raise settings_module.SettingsError("no model configured; run 'paimon' once to log in")
        directory.mkdir(parents=True, exist_ok=True)
        # Two of them would take each other's messages and run each job twice.
        if not lockfile.acquire(directory / "lock"):
            raise settings_module.SettingsError("another paimon serve is already running")
    except (PaimonError, OSError) as exc:
        print(f"paimon: {exc}", file=sys.stderr)
        return 2

    _set_up_logging(settings.telegram_token)
    cwd = Path.cwd()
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
        lockfile.release(directory / "lock")
    return 0
