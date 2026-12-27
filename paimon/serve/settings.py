"""The "serve" object of config.json.

Kept apart from ``Config``: only this mode reads it, and it holds a bot token
no other part of Paimon should be carrying around.
"""

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

from ..config import config_path, read_section
from ..errors import PaimonError
from ..tools.permissions import MODES

TOKEN_ENV = "PAIMON_TELEGRAM_TOKEN"

DEFAULT_INTRO = """You are Paimon, a concise personal assistant that runs all the time on the
user's own machine.

You help by answering, reading and editing files, running shell commands and
doing scheduled work."""


class SettingsError(PaimonError):
    """The resident mode cannot start with the settings it was given."""


@dataclass(frozen=True)
class Settings:
    telegram_token: str
    # Telegram user ids. Never empty: anyone can write to a bot.
    telegram_allow: frozenset[int]
    # The permission mode of a chat turn, and of a scheduled one.
    mode: str = "auto"
    cron_mode: str = "auto"
    cron_timeout: float = 1800.0
    # Seconds after its last turn at which a chat is compacted, None for never,
    # and the tokens its context must be over. By default just before a
    # provider drops its prompt cache (see Config.compaction_cache_lifetime), and only
    # where a summary costs less than sending the context again.
    compact_idle: float | None = 240.0
    compact_tokens: int = 50_000
    timezone: str = "UTC"
    intro: str = DEFAULT_INTRO

    @property
    def bot_id(self) -> str:
        """The public half of the token: which bot it is for."""
        return self.telegram_token.partition(":")[0]


def _bad(name: str, expected: str, value: object) -> SettingsError:
    return SettingsError(f"{config_path()}: serve.{name} must be {expected}, not {json.dumps(value)}")


def _mode(section: dict, name: str) -> str:
    # Not the "yolo" the terminal defaults to: here nobody is watching.
    value = section.get(name, "auto")
    if value not in MODES:
        raise _bad(name, f"one of {', '.join(MODES)}", value)
    return value


def _is_number(value: object, kinds: type | tuple[type, ...]) -> bool:
    return isinstance(value, kinds) and not isinstance(value, bool)


def system_timezone() -> str:
    """The machine's IANA zone name, "UTC" when it cannot be told."""
    parts = Path(os.path.realpath("/etc/localtime")).parts
    if "zoneinfo" in parts:
        name = "/".join(parts[len(parts) - parts[::-1].index("zoneinfo"):])
        if _is_zone(name):
            return name
    return "UTC"


def _is_zone(name: str) -> bool:
    try:
        ZoneInfo(name)
    except (KeyError, ValueError, OSError):  # ZoneInfoNotFoundError is a KeyError
        return False
    return True


def load() -> Settings:
    """The stored settings, checked. Takes the token out of the environment.

    Taken out so the commands the agents run do not inherit it. The same user
    can still read the config file; this only keeps it out of plain sight.
    """
    env_token = os.environ.pop(TOKEN_ENV, "")
    section = read_section("serve")
    telegram = section.get("telegram", {})
    if not isinstance(telegram, dict):
        # Not echoed back, unlike the others: it may well be the token.
        raise SettingsError(f"{config_path()}: serve.telegram must be an object")

    token = telegram.get("token") or env_token
    if not isinstance(token, str) or not token.strip():
        raise SettingsError(f"no Telegram bot token: set serve.telegram.token in {config_path()} "
                            f"or {TOKEN_ENV}")
    token = token.strip()
    if not re.fullmatch(r"\d+:[\w-]+", token):
        raise SettingsError("the Telegram bot token is not one: they look like 123456:ABC…")
    allow = telegram.get("allow")
    if not isinstance(allow, list) or not allow or not all(_is_number(i, int) for i in allow):
        raise SettingsError(f"{config_path()}: serve.telegram.allow must list the numeric Telegram user "
                            "ids that may use the bot; without it anyone could")

    timeout = section.get("cron_timeout", Settings.cron_timeout)
    if not _is_number(timeout, (int, float)) or timeout <= 0:
        raise _bad("cron_timeout", "a positive number of seconds", timeout)
    idle = section.get("compact_idle", Settings.compact_idle)
    if idle is False:
        idle = None
    # Bounded above as well, which also refuses the NaN and Infinity json reads.
    elif not _is_number(idle, (int, float)) or not 0 < idle < math.inf:
        raise _bad("compact_idle", "a positive number of seconds, or false to turn it off", idle)
    tokens = section.get("compact_tokens", Settings.compact_tokens)
    if not _is_number(tokens, int) or tokens <= 0:
        raise _bad("compact_tokens", "a positive whole number of tokens", tokens)
    zone = section.get("timezone") or system_timezone()
    if not isinstance(zone, str) or not _is_zone(zone):
        raise _bad("timezone", 'an IANA name such as "Asia/Tokyo"', zone)
    intro = section.get("intro") or DEFAULT_INTRO
    if not isinstance(intro, str):
        raise _bad("intro", "a string or null", intro)
    return Settings(telegram_token=token, telegram_allow=frozenset(allow),
                    mode=_mode(section, "mode"), cron_mode=_mode(section, "cron_mode"),
                    cron_timeout=float(timeout), compact_idle=idle, compact_tokens=tokens,
                    timezone=zone, intro=intro)
