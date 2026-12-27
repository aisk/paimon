"""One lasting conversation: an agent, its turns, and the user at the outlet."""

import asyncio
import contextlib
import json
import logging
import time

from ..agent import Agent
from ..session import job_message
from ..tools.permissions import confirm_origin
from ..turns import CompactionOver, CompactionStarted, Outcome, TurnDriver, TurnOver
from .relay import Relay
from .source import Outlet, Policy

log = logging.getLogger(__name__)

# How long a question waits for its answer.
ANSWER_TIMEOUT = 600.0

# The prompt is refreshed when a message comes after this long a silence, or
# after compaction.cache_lifetime if that is longer. By then the provider's
# prompt cache is cold, so a changed prompt costs nothing.
REFRESH_IDLE = 600.0

# A chat shows "typing" for about five seconds each time.
_BUSY_EVERY = 4.0


class Conversation:
    def __init__(self, key: str, agent: Agent, outlet: Outlet, policy: Policy, *,
                 compact_idle: float | None, compact_tokens: int) -> None:
        self.key = key
        self.agent = agent
        self.outlet = outlet
        self._relay = Relay(outlet, policy.relay)
        self._queue: list[str] = []
        self._last_turn = time.monotonic()
        # None for never. Someone who turned compaction off does not want one
        # behind their back either.
        self._compact_idle = compact_idle if agent.config.compaction_enabled else None
        self._compact_tokens = compact_tokens
        # Waits for the chat to have been idle long enough.
        self._idle: asyncio.Task | None = None
        # From when an idle compaction is asked for until it is over.
        self._compacting = False
        # What the user is told when a turn is cut short.
        self._stopped = "Stopped."
        # Set while no turn is under way, its last message included, and no
        # compaction.
        self._quiet = asyncio.Event()
        self._quiet.set()
        self._typing: asyncio.Task | None = None
        # One question at a time: subagents ask through the same hook.
        self._asking = asyncio.Lock()
        # Resolved by the next typed message, while a question waits for one.
        self._answer: asyncio.Future[str] | None = None
        if policy.interactive:
            agent.confirm = self._confirm
            agent.ask = self._ask
        self.driver = TurnDriver(agent)
        self.driver.sink = self._on_event
        self.driver.take_queued = self._take_queued
        self.driver.start()

    # ---- what the user does -------------------------------------------------

    def receive(self, text: str) -> None:
        """A message: the answer to a question, a word into the running turn,
        or the next turn."""
        if self._answer is not None and not self._answer.done():
            self._answer.set_result(text)
        elif self.driver.is_busy:
            self._queue.append(text)
            if self._compacting:
                # The message is sent once the compaction has unwound.
                self.driver.interrupt()
        else:
            self._submit(text)

    def stop(self) -> bool:
        """Stop the turn and the agents it started. False when nothing runs."""
        self._queue.clear()
        running = [job_id for job_id, job in self.agent.jobs.items() if job.running]
        for job_id in running:
            self.agent.jobs.stop(job_id)
            self.driver.record(job_message(f"agent {job_id} was stopped by the user"))
        # A compaction nobody was told of is ended too, but is nothing to report.
        busy = self.driver.is_busy and not self._compacting
        self.driver.interrupt()
        return busy or bool(running)

    def note(self, text: str) -> None:
        """Let the agent know something without starting a turn for it."""
        self.driver.record(job_message(text))

    async def close(self, reason: str = "Stopped.", grace: float = 10.0) -> None:
        """End the conversation, giving what runs ``grace`` seconds to unwind:
        a turn to record where it was and say so."""
        self._stopped = reason
        self.stop()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._quiet.wait(), grace)
        self.driver.cancel()
        self._stop_waiting()
        self._stop_typing()
        self.agent.close()

    def _submit(self, text: str) -> None:
        self._refresh()
        self.driver.submit(text)

    def _refresh(self) -> None:
        idle = max(REFRESH_IDLE, self.agent.config.compaction_cache_lifetime)
        if time.monotonic() - self._last_turn < idle:
            return
        try:
            self.agent.refresh_prompt()
        except Exception as exc:  # noqa: BLE001 — the old prompt still works
            log.warning("%s: could not refresh the prompt: %s", self.key, exc)

    # ---- compacting an idle chat --------------------------------------------

    async def _compact_when_idle(self, seconds: float) -> None:
        """Compact a long context once its last turn is ``seconds`` ago, while
        the provider still has it cached to summarize from.

        Started at the end of a turn and ended by the next. The time counts
        from the turn whatever is noted meanwhile, since a note sends nothing
        and so keeps no cache warm. A chat found at work is left alone, not
        waited for: its agents' reports start a turn, which starts this again.
        """
        await asyncio.sleep(seconds)
        jobs = self.agent.jobs
        # A notice still waiting would start a turn after the compaction.
        if jobs.notices or any(job.running for job in jobs.values()):
            return
        if await self.agent.count_context_tokens() > self._compact_tokens:
            self._compacting = self.driver.compact()

    def _stop_waiting(self) -> None:
        if self._idle is not None:
            self._idle.cancel()
            self._idle = None

    async def _on_compaction(self, event: CompactionStarted | CompactionOver) -> None:
        """Nothing here is shown to the user, a failure included."""
        if isinstance(event, CompactionStarted):
            self._quiet.clear()
            if self._queue:
                # Came before there was anything to interrupt. This runs inside
                # the compaction, which is cancelled where it next yields.
                self.driver.interrupt()
                await asyncio.sleep(0)
            return
        self._compacting = False
        self._quiet.set()
        if event.compacted is not None:
            log.info("%s: compacted while idle, %d tokens to about %d", self.key,
                     event.compacted.tokens_before, event.compacted.tokens_after)
        elif event.result.outcome is Outcome.FAILED:
            log.warning("%s: could not compact while idle: %s", self.key, event.result.error)
        if queued := self._take_queued():
            self._submit("\n\n".join(queued))

    # ---- the driver's hooks -------------------------------------------------

    def _take_queued(self) -> list[str]:
        queued, self._queue = self._queue, []
        return queued

    async def _on_event(self, event: object) -> None:
        if isinstance(event, (CompactionStarted, CompactionOver)):
            await self._on_compaction(event)
            return
        if not isinstance(event, TurnOver):
            if self._quiet.is_set():
                self._quiet.clear()
                self._stop_waiting()
                self._typing = asyncio.create_task(self._show_typing())
            await self._relay.handle(event)
            return
        self._last_turn = time.monotonic()
        self._stop_waiting()
        if self._compact_idle is not None:
            self._idle = asyncio.create_task(self._compact_when_idle(self._compact_idle))
        self._stop_typing()
        result = event.result
        queued = self._take_queued()
        # Submitted before anything is awaited, so a message that comes in
        # meanwhile lines up behind these.
        if queued and result.finished:
            self.driver.submit("\n\n".join(queued))
        try:
            await self._relay.finish()
            if result.outcome is Outcome.INTERRUPTED:
                await self._tell(self._stopped)
            elif result.outcome is Outcome.FAILED:
                log.error("%s: turn failed: %s", self.key, result.error)
                lost = f"\n{len(queued)} waiting message(s) were not run." if queued else ""
                await self._tell(f"Error: {result.error}{lost}")
        finally:
            self._quiet.set()

    async def _tell(self, text: str) -> None:
        try:
            await self.outlet.send(text)
        except Exception as exc:  # noqa: BLE001 — nowhere left to say it
            log.error("%s: could not send: %s", self.key, exc)

    async def _show_typing(self) -> None:
        while True:
            with contextlib.suppress(Exception):
                await self.outlet.busy()
            await asyncio.sleep(_BUSY_EVERY)

    def _stop_typing(self) -> None:
        if self._typing is not None:
            self._typing.cancel()
            self._typing = None

    # ---- the agent's hooks --------------------------------------------------

    async def _confirm(self, name: str, args: dict) -> bool:
        # In full, however long: what is not shown is not agreed to.
        shown = json.dumps(args, indent=2, ensure_ascii=False)
        origin = " > ".join(confirm_origin())
        asker = f"{origin} wants" if origin else "Paimon wants"
        async with self._asking:
            picked = await self._choose(f"{asker} to run {name}:\n{shown}", ["Allow", "Deny"])
        return picked == 0

    async def _choose(self, text: str, options: list[str]) -> int | None:
        """A question that cannot be put to the user is one they did not answer."""
        try:
            return await self.outlet.choose(text, options, ANSWER_TIMEOUT)
        except Exception as exc:  # noqa: BLE001
            log.error("%s: could not ask: %s", self.key, exc)
            return None

    async def _ask(self, question: str, options: list[str]) -> str | None:
        async with self._asking:
            self._answer = asyncio.get_running_loop().create_future()
            choice = None
            try:
                waiting: set[asyncio.Future] = {self._answer}
                if options:
                    choice = asyncio.create_task(self._choose(question, options))
                    waiting.add(choice)
                else:
                    await self._tell(question)
                await asyncio.wait(waiting, timeout=ANSWER_TIMEOUT,
                                   return_when=asyncio.FIRST_COMPLETED)
                if self._answer.done():
                    return self._answer.result()
                if choice is not None and choice.done():
                    picked = choice.result()
                    return None if picked is None else options[picked]
                return None
            finally:
                self._answer = None
                if choice is not None and not choice.done():
                    choice.cancel()
                    await asyncio.gather(choice, return_exceptions=True)
