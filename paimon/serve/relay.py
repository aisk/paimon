"""An agent's events, turned into the messages its user is sent."""

import logging
from pathlib import Path

from ..events import JobNotice, TextDelta, TodosUpdate, ToolStart, TurnEnd, UserInput
from .source import Outlet

log = logging.getLogger(__name__)


class Relay:
    """Sends the text of a run to an outlet, a block at a time.

    A block is what the model wrote between two other events. ``mode`` is
    Policy.relay. A block that cannot be sent is logged and dropped: the turn
    it belongs to has done its work, and must not fail for it.
    """

    def __init__(self, outlet: Outlet, mode: str) -> None:
        self.outlet = outlet
        self.mode = mode
        self.failed = False
        self._text = ""
        self._last = ""

    async def handle(self, event: object) -> None:
        if isinstance(event, TextDelta):
            self._text += event.text
        elif isinstance(event, (ToolStart, TodosUpdate, JobNotice, UserInput, TurnEnd)):
            await self.flush()

    async def flush(self) -> None:
        text, self._text = self._text.strip(), ""
        if not text:
            return
        if self.mode == "all":
            await self._send(text)
        else:
            self._last = text

    async def finish(self) -> None:
        """The run is over: send what is left, or the one answer it was for."""
        await self.flush()
        last, self._last = self._last, ""
        if last and self.mode == "final":
            await self._send(last)

    async def _send(self, text: str) -> None:
        try:
            await self.outlet.send(text)
        except Exception as exc:  # noqa: BLE001 — see the class
            self.failed = True
            log.error("could not send %d characters: %s", len(text), exc)


class Recording(Outlet):
    """An outlet that keeps what went out through it."""

    def __init__(self, outlet: Outlet) -> None:
        self.outlet = outlet
        self.sent: list[str] = []

    async def send(self, text: str, file: Path | None = None) -> None:
        await self.outlet.send(text, file)
        self.sent.append(f"{text}\n[file: {file}]".strip() if file is not None else text)
