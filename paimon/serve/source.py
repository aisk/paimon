"""The two seams of the resident mode: where work comes from, and where answers go.

A ``Source`` turns something that happened (a chat message, a due job) into an
``Event`` and hands it to the hub. An ``Outlet`` carries text back. Telegram is
both; the scheduler is only a source, and its jobs name an outlet.

Every event so far is the user's own words or a job they agreed to. A source
whose text strangers can write (issues, feeds) needs more than a new class
here: its text must not go through @path expansion, and its turns want "read"
mode and nobody's authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Awaitable, Callable, Protocol

from ..errors import PaimonError
from ..turns import Result

if TYPE_CHECKING:
    from .hub import Hub


class FatalSourceError(PaimonError):
    """A source that will not work however often it is restarted."""


class Outlet:
    """Somewhere text can be sent."""

    async def send(self, text: str, file: Path | None = None) -> None:
        raise NotImplementedError

    async def choose(self, text: str, options: list[str], timeout: float) -> int | None:
        """The index of the option the user picked, None when nobody did."""
        return None

    async def busy(self) -> None:
        """Show that an answer is being worked on, for a few seconds."""


@dataclass(frozen=True)
class Policy:
    """On what terms an event's turns run."""

    mode: str
    # Whether someone is there to answer: held calls and ask_user go to the outlet.
    interactive: bool
    # Which text of the run is sent: "all" of it, the "final" answer, or "none".
    relay: str = "all"
    # A session of its own, closed when the run is over, instead of the
    # conversation's lasting one.
    ephemeral: bool = False


@dataclass(frozen=True)
class RunReport:
    """What became of an ephemeral run."""

    result: Result
    sent: list[str] = field(default_factory=list)
    session_id: str = ""


@dataclass(frozen=True)
class Event:
    # "telegram:123": the part before the colon is the name of the source that
    # has the outlet.
    conversation: str
    text: str
    outlet: Outlet
    policy: Policy
    kind: str = "message"  # or "new", "stop"
    # Added to the system prompt of a session this event starts.
    context: str = ""
    done: Callable[[RunReport], Awaitable[None]] | None = None


class Source(Protocol):
    name: str

    async def run(self, hub: Hub) -> None:
        """Emit events until cancelled. Restarted when it raises."""

    def outlet(self, conversation: str) -> Outlet: ...

    async def close(self) -> None:
        """Let go of what sending needs. The last call it gets."""
