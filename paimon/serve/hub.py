"""The middle of the resident mode: events in, agents run, answers out."""

import asyncio
import contextlib
import dataclasses
import logging
from pathlib import Path

from .. import retry
from ..agent import Agent
from ..config import Config
from ..session import SessionBusyError
from ..tools.base import Tool
from ..tools.registry import BACKGROUND_TOOLS, INTERACTIVE_TOOLS, REGISTRY, without
from ..turns import Outcome, Result
from .conversation import Conversation
from .cron import CronStore
from .relay import Recording, Relay
from .settings import Settings
from .source import Event, FatalSourceError, Outlet, RunReport, Source
from .state import State
from .tools import cron_tools, message_tool

log = logging.getLogger(__name__)

# How many ephemeral runs go on at once; the others wait their turn.
_MAX_RUNS = 2


class Hub:
    def __init__(self, settings: Settings, config: Config, cwd: Path, state: State,
                 store: CronStore, sources: list[Source]) -> None:
        self._settings = settings
        self._config = dataclasses.replace(config, intro=settings.intro)
        self._cwd = cwd
        self._state = state
        self._store = store
        self._sources = {source.name: source for source in sources}
        self._conversations: dict[str, Conversation] = {}
        self._runs: set[asyncio.Task] = set()
        self._slots = asyncio.Semaphore(_MAX_RUNS)

    # ---- what sources call --------------------------------------------------

    def outlet(self, conversation: str) -> Outlet:
        """Where ``conversation`` is answered."""
        name = conversation.partition(":")[0]
        if name not in self._sources:
            raise ValueError(f"nothing here can send to {conversation}")
        return self._sources[name].outlet(conversation)

    async def emit(self, event: Event) -> None:
        """Take an event. Returns once it is under way, not once it is done;
        a failure is told to the event's own outlet and to nobody else."""
        log.info("%s: %s, %d characters", event.conversation, event.kind, len(event.text))
        if event.policy.ephemeral:
            task = asyncio.create_task(self._run(event))
            self._runs.add(task)
            task.add_done_callback(self._runs.discard)
            return
        try:
            await self._take(event)
        except Exception as exc:  # noqa: BLE001 — one conversation's trouble stays its own
            log.exception("%s: could not take a %s", event.conversation, event.kind)
            with contextlib.suppress(Exception):
                await event.outlet.send(f"Error: {exc}")

    def note(self, conversation: str, text: str) -> None:
        """Let a conversation's agent know something, now or when it is next open."""
        if (current := self._conversations.get(conversation)) is not None:
            current.note(text)
        else:
            self._state.add_note(conversation, text)

    # ---- lasting conversations ----------------------------------------------

    async def _take(self, event: Event) -> None:
        current = self._conversations.get(event.conversation)
        if event.kind == "stop":
            if current is None or not current.stop():
                await event.outlet.send("Nothing is running.")
        elif event.kind == "new":
            if current is not None:
                del self._conversations[event.conversation]
                await current.close()
            self._state.unbind(event.conversation)
            await event.outlet.send("Started a new session.")
        else:
            if current is None:
                current = await self._open(event)
                if current is None:
                    return
            current.receive(event.text)

    async def _open(self, event: Event) -> Conversation | None:
        """Back into the conversation's session, or into a new one."""
        key = event.conversation
        stored = self._state.session(key)
        toolset = {**without(REGISTRY, BACKGROUND_TOOLS),
                   "message": message_tool(event.outlet),
                   **cron_tools(self._store, key, self._settings.timezone)}
        if not event.policy.interactive:
            toolset = without(toolset, INTERACTIVE_TOOLS)
        agent = None
        if stored is not None:
            try:
                agent = self._agent(event, toolset, session=stored)
            except SessionBusyError:
                await event.outlet.send("This conversation is open in another Paimon. Close it there, or "
                                        "send /new to start another one here.")
                return None
            except Exception as exc:  # noqa: BLE001 — a damaged log must not end the chat for good
                log.exception("%s: could not resume %s", key, stored.id)
                await event.outlet.send(f"I could not resume our last session ({exc}), so this is a new one.")
        if agent is None:
            agent = self._agent(event, toolset, append_system_prompt=event.context or None)
        self._state.bind(key, agent.session)
        conversation = Conversation(key, agent, event.outlet, event.policy,
                                    compact_idle=self._settings.compact_idle,
                                    compact_tokens=self._settings.compact_tokens)
        self._conversations[key] = conversation
        for text in self._state.notes(key):
            conversation.note(text)
        self._state.drop_notes(key)
        return conversation

    def _agent(self, event: Event, toolset: dict[str, Tool], **kwargs) -> Agent:
        return Agent.open(cwd=self._cwd, mode=event.policy.mode, config=self._config,
                          toolset=toolset, unattended=not event.policy.interactive, **kwargs)

    # ---- ephemeral runs -----------------------------------------------------

    async def _run(self, event: Event) -> None:
        """One event in a session of its own, from its prompt to its report."""
        outlet = Recording(event.outlet)
        result, session_id = Result(Outcome.INTERRUPTED), ""
        try:
            async with self._slots:
                toolset = {**without(REGISTRY, (*BACKGROUND_TOOLS, *INTERACTIVE_TOOLS)),
                           "message": message_tool(outlet)}
                # Marked as a child session, which keeps it out of the lists
                # and of `paimon -c`, and tells the reviewer that a model may
                # have written its prompt.
                with self._agent(event, toolset, append_system_prompt=event.context or None,
                                 parent_session_id=event.conversation) as agent:
                    session_id = agent.session.id
                    result = await self._drive(agent, event, outlet)
        except asyncio.CancelledError:
            log.info("%s: interrupted", event.conversation)
        except Exception as exc:  # noqa: BLE001 — reported, whatever it was
            log.exception("%s: run failed", event.conversation)
            result = Result(Outcome.FAILED, str(exc) or type(exc).__name__)
        log.info("%s: %s", event.conversation, result.outcome.value)
        if event.done is not None:
            try:
                await event.done(RunReport(result, outlet.sent, session_id))
            except Exception:  # noqa: BLE001 — nothing waits for this task
                log.exception("%s: could not report", event.conversation)

    async def _drive(self, agent: Agent, event: Event, outlet: Outlet) -> Result:
        relay = Relay(outlet, event.policy.relay)
        limit = self._settings.cron_timeout
        try:
            async with asyncio.timeout(limit), contextlib.aclosing(
                    agent.run_until_idle(event.text)) as events:
                async for item in events:
                    await relay.handle(item)
        except TimeoutError:
            return Result(Outcome.FAILED, f"it was stopped after {limit:g} seconds")
        await relay.finish()
        if relay.failed:
            return Result(Outcome.FAILED, "its answer could not be sent")
        return Result(Outcome.SUCCESS)

    # ---- the process --------------------------------------------------------

    async def run(self, stop: asyncio.Event) -> None:
        """Serve until ``stop`` is set. Raises FatalSourceError when a source
        cannot work at all."""
        sources = [asyncio.create_task(self._supervise(source)) for source in self._sources.values()]
        stopping = asyncio.create_task(stop.wait())
        try:
            done, _ = await asyncio.wait([*sources, stopping], return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in (*sources, stopping):
                task.cancel()
            await asyncio.gather(*sources, stopping, return_exceptions=True)
            await self._shut_down()

    async def _supervise(self, source: Source) -> None:
        attempt = 0
        while True:
            try:
                await source.run(self)
                return
            except FatalSourceError:
                raise
            except Exception:  # noqa: BLE001 — the other sources go on
                attempt += 1
                log.exception("%s stopped working, starting it again", source.name)
            await asyncio.sleep(retry.backoff(min(attempt, 6)))

    async def _shut_down(self) -> None:
        """Let everything under way record where it was, and say so."""
        runs = list(self._runs)
        for task in runs:
            task.cancel()
        closing = [conversation.close("Stopped: Paimon is shutting down.")
                   for conversation in self._conversations.values()]
        # Bounded: a network that is gone must not hold the process up.
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.gather(*runs, *closing, return_exceptions=True), 20)
        self._conversations.clear()
        for source in self._sources.values():
            await source.close()
