"""Doubles for the resident mode: an outlet, a source and Telegram's HTTP API."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from pydantic_ai.messages import ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

from paimon.config import Config
from paimon.serve.cron import CronStore
from paimon.serve.hub import Hub
from paimon.serve.settings import Settings
from paimon.serve.source import Event, Outlet, Policy
from paimon.serve.state import State

CHAT = "test:1"


def settings(**overrides) -> Settings:
    return Settings(**{"telegram_token": "1:T0KEN", "telegram_allow": frozenset({7}), **overrides})


class FakeOutlet(Outlet):
    def __init__(self) -> None:
        self.sent: list = []
        self.asked: list[tuple[str, list[str]]] = []
        self.busied = 0
        # What choose answers; a future is waited for.
        self.pick: int | None | asyncio.Future = None
        self.fail = False

    async def send(self, text, file=None) -> None:
        if self.fail:
            raise RuntimeError("no network")
        self.sent.append(text if file is None else (text, file))

    async def busy(self) -> None:
        self.busied += 1

    async def choose(self, text, options, timeout) -> int | None:
        self.asked.append((text, options))
        return await self.pick if isinstance(self.pick, asyncio.Future) else self.pick


class FakeSource:
    """Named "test"; its one outlet serves every conversation."""

    name = "test"

    def __init__(self) -> None:
        self.out = FakeOutlet()
        self.closed = False

    def outlet(self, conversation: str) -> Outlet:
        return self.out

    async def run(self, hub) -> None:
        await asyncio.Event().wait()

    async def close(self) -> None:
        self.closed = True

    def event(self, text: str, kind: str = "message", mode: str = "yolo") -> Event:
        return Event(CHAT, text, self.out, Policy(mode, interactive=True), kind=kind, context="On a phone.")


class FakeTelegram:
    """Answers Bot API calls. ``replies`` holds scripted answers per method, a
    payload, an exception or a (status, payload) pair, before the default."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.replies: dict[str, list] = {}
        self.client = httpx.AsyncClient(transport=httpx.MockTransport(self._answer))

    def of(self, method: str) -> list[dict]:
        return [params for name, params in self.calls if name == method]

    async def _answer(self, request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[1]
        if request.url.path.startswith("/file/"):
            return httpx.Response(200, content=b"file body")
        body = await request.aread()
        is_json = request.headers["content-type"].startswith("application/json")
        self.calls.append((method, json.loads(body) if is_json else {"form": body}))
        script = self.replies.get(method)
        reply = script.pop(0) if script else {"message_id": len(self.calls)}
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, tuple):
            return httpx.Response(reply[0], json=reply[1])
        if method == "getUpdates" and not isinstance(reply, list):
            await asyncio.Event().wait()  # nothing new: the poll stays open
        return httpx.Response(200, json={"ok": True, "result": reply})


async def until(condition, seconds: float = 5.0) -> None:
    """Wait for ``condition()`` to hold."""
    async with asyncio.timeout(seconds):
        while not condition():
            await asyncio.sleep(0.005)


class Script:
    """A model that plays ``steps``, one per request, then says "done".

    A step is a text, an exception, or (tool, args). It waits for ``gate``
    first when there is one.
    """

    def __init__(self, *steps) -> None:
        self.steps = list(steps)
        self.gate: asyncio.Event | None = None
        self.requests: list = []
        self.tools: list[str] = []
        # The same for a compaction: what asked for a summary, what to fail
        # it with, and what it waits for.
        self.summaries: list = []
        self.summary_error: Exception | None = None
        self.summary_gate: asyncio.Event | None = None

    def user_texts(self) -> list[str]:
        """What the last request showed as the user's messages."""
        return [part.content for message in self.requests[-1] for part in message.parts
                if isinstance(part, UserPromptPart)]

    def build(self, *_) -> FunctionModel:
        async def stream(messages, info):
            self.requests.append(list(messages))
            self.tools = [tool.name for tool in info.function_tools]
            step = self.steps.pop(0) if self.steps else "done"
            if self.gate is not None:
                await self.gate.wait()
            if isinstance(step, Exception):
                raise step
            if isinstance(step, tuple):
                yield {0: DeltaToolCall(name=step[0], json_args=json.dumps(step[1]),
                                        tool_call_id=f"call-{len(self.requests)}")}
            else:
                yield step

        async def summarize(messages, info):
            self.summaries.append(list(messages))
            if self.summary_gate is not None:
                await self.summary_gate.wait()
            if self.summary_error is not None:
                raise self.summary_error
            return ModelResponse(parts=[TextPart("a checkpoint")])

        return FunctionModel(summarize, stream_function=stream)


class ServeCase(unittest.IsolatedAsyncioTestCase):
    """A hub in a directory of its own, serving a fake source."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.cwd = Path(directory.name) / "work"
        self.cwd.mkdir()
        self.files = Path(directory.name) / "serve"
        self.model = Script()
        patcher = patch("paimon.agent.build_model", self.model.build)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def asyncSetUp(self) -> None:
        self.start()

    def start(self, *more, config: dict | None = None, **overrides) -> None:
        """A hub as a newly started process has it."""
        self.source = FakeSource()
        self.store = CronStore(self.files / "cron.json")
        self.state = State(self.files / "state.json")
        self.hub = Hub(settings(**overrides), Config(**{"model": "test:stub", "recap_enabled": False, **(config or {})}),
                       self.cwd, self.state, self.store, [self.source, *more])

    @property
    def sent(self) -> list:
        return self.source.out.sent

    async def asyncTearDown(self) -> None:
        await self.hub._shut_down()

    async def say(self, text: str, **kwargs) -> None:
        await self.hub.emit(self.source.event(text, **kwargs))

    async def quiet(self) -> None:
        current = self.hub._conversations[CHAT]
        await until(lambda: not current.driver.is_busy and current._quiet.is_set())
