import asyncio
import json
import tempfile
import threading
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from openai import AsyncOpenAI
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models import override_allow_model_requests
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from paimon import compaction
from paimon.agent import Agent
from paimon.events import (
    ContextCompactionFailed,
    TextDelta,
)
from paimon.config import Config
from paimon.logtext import render_record
from paimon.session import (
    synthetic_kind,
)
from tests.support.agent import make_session, session_records, stub_model


class ManualCompactionTest(unittest.IsolatedAsyncioTestCase):
    async def test_compact_now_ignores_the_toggle_and_the_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cwd = Path(directory)
            session = make_session(cwd)
            with (
                patch("paimon.agent.Session.create", return_value=session),
                patch("paimon.agent.build_system_prompt", return_value="snapshot"),
            ):
                # A tiny history under a disabled auto-compaction config: the
                # automatic path would decline on both counts.
                agent = Agent.open(cwd=cwd, config=Config(model="test:stub", compaction_enabled=False))
            old = ModelRequest(parts=[UserPromptPart(content="old")])
            recent = ModelResponse(parts=[TextPart(content="recent")])
            agent._append_message(old)
            agent._append_message(recent)

            result = compaction.CompactionResult("checkpoint", [recent], 100, 0)
            with (
                patch("paimon.agent.Agent._model", return_value=stub_model()),
                patch("paimon.compaction.compact", new=AsyncMock(return_value=result)) as compact,
            ):
                self.assertIsNone(await agent._maybe_compact())
                returned = await agent.compact_now()

            self.assertIs(returned, result)
            compact.assert_awaited_once()
            self.assertEqual(synthetic_kind(agent.history[0]), "summary")
            self.assertEqual(agent.history[1:], [recent])
            # the checkpoint is persisted, so a resume replays the same context
            replayed = session.messages()
            self.assertEqual(len(replayed), 2)
            self.assertIn("checkpoint", replayed[0].parts[0].content)
            self.assertEqual(replayed, agent.history, "the very checkpoint, timestamp and all")
            self.assertIs(agent.history[0], result.messages[0], "built once")


    async def test_a_cancelled_compaction_leaves_history_and_log_alone(self) -> None:
        """Cancelled while compact() measures the compacted context, the last
        await before it would be committed."""
        with tempfile.TemporaryDirectory() as directory:
            cwd = Path(directory)
            session = make_session(cwd)
            session.append_system_prompt("snapshot")
            agent = Agent.open(cwd=cwd, session=session,
                               config=Config(model="test:stub", compaction_keep_recent_tokens=1))
            self.addCleanup(agent.close)
            recent = ModelResponse(parts=[TextPart(content="recent")])
            agent._append_message(ModelRequest(parts=[UserPromptPart(content="old")]))
            agent._append_message(recent)
            history, log = list(agent.history), session.path.read_bytes()

            measuring, release = threading.Event(), threading.Event()
            count_tokens = compaction.count_tokens

            def count(messages, *args, **kwargs) -> int:
                if messages and synthetic_kind(messages[0]) == "summary":
                    measuring.set()
                    release.wait(5)
                return count_tokens(messages, *args, **kwargs)

            def summarize(messages, info) -> ModelResponse:
                return ModelResponse(parts=[TextPart(content="checkpoint")])

            with patch("paimon.agent.build_model", return_value=FunctionModel(summarize)), \
                    patch("paimon.compaction.count_tokens", side_effect=count):
                task = asyncio.ensure_future(agent.compact_now())
                while not measuring.is_set():
                    await asyncio.sleep(0.01)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                release.set()

            self.assertEqual(agent.history, history)
            self.assertEqual(session.path.read_bytes(), log)
            self.assertEqual(agent.session.messages(), history)


class CachedPrefixTest(unittest.IsolatedAsyncioTestCase):
    """The summary is asked for on top of what the turns already sent, so a
    provider that caches prefixes has it cached. Compared as sent, since any
    difference in the bytes loses the cache."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.cwd = Path(directory.name)
        self.sent: list[dict] = []
        # What the requests outside the turns are answered, in order: a
        # message, or a status to fail with.
        self.replies: list[dict | int] = [{"content": "## Goal\ncheckpoint"}]
        self.hold: asyncio.Event | None = None
        self.cached = 90
        allowed = override_allow_model_requests(True)
        allowed.__enter__()
        self.addCleanup(allowed.__exit__, None, None, None)

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.sent.append(body)
        base = {"id": "r1", "created": 0, "model": body["model"]}
        if body.get("stream"):
            chunks = [{"delta": {"role": "assistant", "content": f"answer {len(self.sent)}"}},
                      {"delta": {}, "finish_reason": "stop"}]
            lines = [json.dumps({**base, "object": "chat.completion.chunk",
                                 "choices": [{"index": 0, "finish_reason": None, **chunk}]})
                     for chunk in chunks]
            lines.append(json.dumps({**base, "object": "chat.completion.chunk", "choices": [], "usage": {
                "prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105,
                "prompt_tokens_details": {"cached_tokens": self.cached}}}))
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content="".join(f"data: {line}\n\n" for line in [*lines, "[DONE]"]))
        if self.hold is not None:
            await self.hold.wait()
        reply = self.replies.pop(0)
        if isinstance(reply, int):
            return httpx.Response(reply, json={"error": {"message": "no"}})
        reply = dict(reply)
        finish = reply.pop("finish_reason", "stop")
        return httpx.Response(200, json={
            **base, "object": "chat.completion",
            "usage": {"prompt_tokens": 1000, "completion_tokens": 20, "total_tokens": 1020,
                      "prompt_tokens_details": {"cached_tokens": 900 if body.get("tools") else 0}},
            "choices": [{"index": 0, "finish_reason": finish,
                         "message": {"role": "assistant", "content": None, **reply}}]})

    def _model(self, name: str) -> OpenAIChatModel:
        client = AsyncOpenAI(api_key="k", max_retries=0, http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(self._handle)))
        return OpenAIChatModel(name, provider=OpenAIProvider(openai_client=client))

    async def _agent(self, name: str = "gpt-5.5", **settings) -> Agent:
        """An agent after two turns, with all but the last answer to compact."""
        model = self._model(name)
        building = patch("paimon.agent.build_model", return_value=model)
        building.start()
        self.addCleanup(building.stop)
        agent = Agent.open(cwd=self.cwd, session=self._session(), config=Config(
            model=f"openai:{name}", compaction_keep_recent_tokens=1, **settings))
        self.addCleanup(agent.close)
        for prompt in ("first", "second"):
            [event async for event in agent.run(prompt)]
        return agent

    def _session(self):
        session = make_session(self.cwd)
        session.append_system_prompt("snapshot")
        return session

    async def test_the_request_is_the_turns_own_with_a_question_after_it(self) -> None:
        agent = await self._agent(thinking="high")
        result = await agent.compact_now()

        _, turn, summary = self.sent
        self.assertEqual(json.dumps(summary["messages"][:-1]), json.dumps(turn["messages"]))
        self.assertEqual(summary["messages"][-1],
                         {"role": "user", "content": compaction.CHECKPOINT_PROMPT})
        streaming = {"messages", "stream", "stream_options"}
        self.assertEqual(json.dumps({k: v for k, v in summary.items() if k not in streaming}),
                         json.dumps({k: v for k, v in turn.items() if k not in streaming}))
        # What a request built apart from the turn's would most easily lose.
        self.assertEqual(summary["prompt_cache_key"], agent.session.id)
        self.assertEqual(summary["reasoning_effort"], "high")
        self.assertTrue(summary["tools"])

        self.assertEqual(result.summary, "## Goal\ncheckpoint")
        self.assertEqual(result.kept_messages, agent.history[1:])
        self.assertEqual(agent.session.messages(), agent.history)

    async def test_a_recap_is_the_turns_own_request_too(self) -> None:
        agent = await self._agent(thinking="high")
        self.replies = [{"content": "all done"}]
        self.assertEqual(await agent.recap(), "all done")

        _, turn, recap = self.sent
        self.assertEqual(recap["messages"][:len(turn["messages"])], turn["messages"])
        for key in ("tools", "reasoning_effort", "prompt_cache_key"):
            self.assertEqual(recap[key], turn[key])

    async def test_a_refreshed_prompt_has_nothing_cached_until_it_is_answered(self) -> None:
        agent = await self._agent()
        (self.cwd / "MEMORY.md").write_text("new fact", encoding="utf-8")
        self.assertTrue(agent.refresh_prompt())
        self.assertFalse(agent._prefix_cached(agent._model()))
        [event async for event in agent.run("third")]
        self.assertTrue(agent._prefix_cached(agent._model()))

    async def test_without_a_warm_cache_it_is_only_sent_serialized(self) -> None:
        self.cached = 0
        agent = await self._agent()
        await agent.compact_now()
        self.assertIn("<conversation>", self.sent[-1]["messages"][-1]["content"])

        agent.close()
        self.sent.clear()
        self.cached, self.replies = 90, [{"content": "checkpoint"}]
        agent = await self._agent()
        agent.history[-1].timestamp -= timedelta(seconds=agent.config.compaction_cache_lifetime + 1)
        await agent.compact_now()
        self.assertEqual(len(self.sent), 3)
        self.assertIn("<conversation>", self.sent[-1]["messages"][-1]["content"])

    async def test_a_changed_model_or_thinking_level_has_nothing_cached(self) -> None:
        agent = await self._agent(thinking="high")
        model = agent._model()
        self.assertTrue(agent._prefix_cached(model))
        self.assertFalse(agent._prefix_cached(self._model("gpt-5.4")))
        agent.config.thinking = "low"
        self.assertFalse(agent._prefix_cached(model))
        await agent.compact_now()
        self.assertIn("<conversation>", self.sent[-1]["messages"][-1]["content"])

    async def test_the_log_keeps_what_the_summary_cost(self) -> None:
        cut = {"content": "half a", "finish_reason": "length"}
        for replies, usage in (([{"content": "checkpoint"}], (1000, 900, 0, 20)),
                               ([cut, {"content": "checkpoint"}], (2000, 900, 0, 40))):
            with self.subTest(replies=len(replies)):
                self.replies = list(replies)
                agent = await self._agent()
                await agent.compact_now()
                record = session_records(agent.session)[-1]
                self.assertEqual(tuple(record["usage"].values()), usage)
                self.assertIn("900 of them cached", render_record(1, record, False, {})[0])
                agent.close()

    async def test_a_summary_cut_short_never_replaces_the_history(self) -> None:
        cut = {"content": "## Goal\nhalf a", "finish_reason": "length"}
        self.replies = [cut, {"content": "checkpoint"}]
        agent = await self._agent()
        self.assertEqual((await agent.compact_now()).summary, "checkpoint")
        self.assertFalse({"max_tokens", "max_completion_tokens"} & self.sent[-1].keys())
        agent.close()

        self.replies = [cut, cut]
        agent = await self._agent()
        history = list(agent.history)
        with self.assertRaises(compaction.CompactionError):
            await agent.compact_now()
        self.assertEqual(agent.history, history)

    async def test_a_tool_call_runs_nothing_and_the_summary_is_asked_for_apart(self) -> None:
        call = {"id": "c1", "type": "function",
                "function": {"name": "shell", "arguments": json.dumps({"command": "touch ran"})}}
        self.replies.insert(0, {"content": "Let me look first.", "tool_calls": [call]})
        agent = await self._agent()
        result = await agent.compact_now()

        self.assertEqual(result.summary, "## Goal\ncheckpoint")
        self.assertFalse((self.cwd / "ran").exists())
        self.assertEqual(len(self.sent), 4)
        self.assertNotIn("tools", self.sent[-1])
        self.assertIn("<conversation>", self.sent[-1]["messages"][-1]["content"])

    async def test_an_empty_or_refused_reply_is_asked_for_apart(self) -> None:
        for reply in ({"content": " "}, 400, 413, 422):
            with self.subTest(reply=reply):
                self.sent.clear()
                self.replies = [reply, {"content": "checkpoint"}]
                agent = await self._agent()
                self.assertEqual((await agent.compact_now()).summary, "checkpoint")
                self.assertEqual(len(self.sent), 4)
                agent.close()

    async def test_other_failures_are_not_asked_a_second_time(self) -> None:
        for status in (401, 403, 429, 500):
            with self.subTest(status=status):
                self.sent.clear()
                self.replies = [status, {"content": "checkpoint"}]
                agent = await self._agent()
                with self.assertRaises(ModelHTTPError):
                    await agent.compact_now()
                self.assertEqual(len(self.sent), 3)
                agent.close()

    async def test_no_summary_either_way_is_an_error(self) -> None:
        self.replies = [{"content": ""}, {"content": ""}]
        agent = await self._agent()
        history = list(agent.history)
        with self.assertRaises(compaction.CompactionError):
            await agent.compact_now()
        self.assertEqual(agent.history, history)

    async def test_a_prefix_the_window_cannot_take_is_only_sent_serialized(self) -> None:
        agent = await self._agent("mystery-1", compaction_enabled=False,
                                  compaction_context_window=2_600)
        await agent.compact_now()

        self.assertEqual(len(self.sent), 3)
        self.assertIn("<conversation>", self.sent[-1]["messages"][-1]["content"])

    async def test_cancelling_the_request_leaves_history_and_log_alone(self) -> None:
        agent = await self._agent()
        history, log = list(agent.history), agent.session.path.read_bytes()
        self.hold = asyncio.Event()
        task = asyncio.ensure_future(agent.compact_now())
        while len(self.sent) < 3:
            await asyncio.sleep(0.01)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

        self.assertEqual(agent.history, history)
        self.assertEqual(agent.session.path.read_bytes(), log)
        self.assertEqual(len(self.sent), 3)
        self.hold = None
        self.assertIsNotNone(await agent.compact_now(), "and it can be compacted again")


class CompactionTokenCountTest(unittest.IsolatedAsyncioTestCase):
    """Counting tokens serializes the whole history, so it stays off the loop."""

    @staticmethod
    def _agent(cwd: Path, **settings) -> Agent:
        session = make_session(cwd)
        session.append_system_prompt("snapshot")
        return Agent.open(cwd=cwd, session=session, config=Config(**settings))

    async def test_an_unknown_window_counts_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            # "test:stub" is not a model anyone has a window on record for and there is no
            # override, so auto-compaction is off and counting is wasted work.
            agent = self._agent(Path(directory), model="test:stub")
            with patch("paimon.compaction.count_tokens") as count:
                self.assertIsNone(await agent._maybe_compact())
            count.assert_not_called()

    async def test_the_count_runs_in_a_worker_thread(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            agent = self._agent(Path(directory), model="test:stub",
                                compaction_context_window=1_000,
                                compaction_reserve_tokens=0)
            threads: list[threading.Thread] = []

            def count(*args, **kwargs) -> int:
                threads.append(threading.current_thread())
                return 1  # well under the window, so nothing is compacted

            with patch("paimon.compaction.count_tokens", side_effect=count):
                self.assertIsNone(await agent._maybe_compact())

            self.assertEqual(len(threads), 1)
            self.assertIsNot(threads[0], threading.main_thread())


class UsageAnchorTest(unittest.IsolatedAsyncioTestCase):
    """COMPACT-1: provider-reported usage drives the context count when
    available; the chars/4 heuristic only covers what came after it."""

    def _agent(self, cwd: Path) -> Agent:
        session = make_session(cwd)
        session.append_system_prompt("snapshot")
        return Agent.open(cwd=cwd, session=session, config=Config(model="test:stub"))

    async def test_count_prefers_the_anchor_and_estimates_only_the_suffix(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            agent = self._agent(Path(directory))
            agent._append_message(ModelRequest(parts=[UserPromptPart(content="x" * 100_000)]))
            agent._usage_anchor = (len(agent.history), 5_000)

            self.assertEqual(await agent.count_context_tokens(), 5_000)

            agent._append_message(ModelRequest(parts=[UserPromptPart(content="y" * 400)]))
            count = await agent.count_context_tokens()
            self.assertGreater(count, 5_000)
            self.assertLess(count, 5_600, "only the appended suffix is estimated")

    async def test_a_completed_request_sets_the_anchor(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with patch("paimon.agent.build_model", return_value=stub_model()):
                agent = self._agent(Path(directory))
                [event async for event in agent.run("go")]
            self.assertIsNotNone(agent._usage_anchor)
            self.assertEqual(agent._usage_anchor[0], len(agent.history))

    async def test_compaction_drops_the_anchor(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            agent = self._agent(Path(directory))
            agent._append_message(ModelRequest(parts=[UserPromptPart(content="old")]))
            recent = ModelResponse(parts=[TextPart(content="recent")])
            agent._append_message(recent)
            agent._usage_anchor = (2, 9_000)
            result = compaction.CompactionResult("checkpoint", [recent], 100, 0)
            with patch("paimon.agent.build_model", return_value=stub_model()), \
                    patch("paimon.agent.compaction.compact", new=AsyncMock(return_value=result)):
                await agent.compact_now()
            self.assertIsNone(agent._usage_anchor)


class OverflowRecoveryTest(unittest.IsolatedAsyncioTestCase):
    """COMPACT-1: a provider context-overflow compacts and retries once."""

    async def test_overflow_compacts_and_retries_once(self) -> None:
        from pydantic_ai.exceptions import ModelHTTPError

        attempts = 0

        async def stream(messages, info):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise ModelHTTPError(400, "stub", {"message": "context length exceeded"})
            yield "done"

        result = compaction.CompactionResult("checkpoint", [], 100, 10)

        async def fake_compact(force: bool = False):
            return result if force else None

        with tempfile.TemporaryDirectory() as directory:
            cwd = Path(directory)
            session = make_session(cwd)
            session.append_system_prompt("snapshot")
            with (
                patch("paimon.agent.build_model",
                      return_value=FunctionModel(stream_function=stream)),
                patch("paimon.agent.Agent._maybe_compact", new=AsyncMock(side_effect=fake_compact)),
            ):
                agent = Agent.open(cwd=cwd, session=session, config=Config(model="test:stub"))
                events = [event async for event in agent.run("go")]

            self.assertEqual(attempts, 2, "the request is retried after compaction")
            self.assertEqual("".join(e.text for e in events if isinstance(e, TextDelta)), "done")
            records = session_records(session)
            self.assertTrue([r for r in records if r["type"] == "context_overflow"])
            self.assertEqual(records[-1]["outcome"], "success")

    async def test_a_second_overflow_is_raised_not_looped(self) -> None:
        from pydantic_ai.exceptions import ModelHTTPError

        attempts = 0

        async def stream(messages, info):
            nonlocal attempts
            attempts += 1
            raise ModelHTTPError(400, "stub", {"message": "context length exceeded"})
            yield  # pragma: no cover - makes this an async generator

        result = compaction.CompactionResult("checkpoint", [], 100, 10)

        async def fake_compact(force: bool = False):
            return result if force else None

        with tempfile.TemporaryDirectory() as directory:
            cwd = Path(directory)
            session = make_session(cwd)
            session.append_system_prompt("snapshot")
            with (
                patch("paimon.agent.build_model",
                      return_value=FunctionModel(stream_function=stream)),
                patch("paimon.agent.Agent._maybe_compact", new=AsyncMock(side_effect=fake_compact)),
            ):
                agent = Agent.open(cwd=cwd, session=session, config=Config(model="test:stub"))
                with self.assertRaises(ModelHTTPError):
                    [event async for event in agent.run("go")]

            self.assertEqual(attempts, 2, "exactly one retry, then the error surfaces")

    async def test_the_overflow_retry_leaves_every_transient_retry(self) -> None:
        from pydantic_ai.exceptions import ModelHTTPError

        from paimon import retry

        attempts = 0

        async def stream(messages, info):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise ModelHTTPError(400, "stub", {"message": "context length exceeded"})
            if attempts <= retry.MAX_ATTEMPTS:  # the compacted request and all but its last retry
                raise ModelHTTPError(503, "stub", {"message": "overloaded"})
            yield "done"

        result = compaction.CompactionResult("checkpoint", [], 100, 10)

        async def fake_compact(force: bool = False):
            return result if force else None

        with tempfile.TemporaryDirectory() as directory:
            cwd = Path(directory)
            session = make_session(cwd)
            session.append_system_prompt("snapshot")
            with (
                patch("paimon.agent.build_model",
                      return_value=FunctionModel(stream_function=stream)),
                patch("paimon.agent.Agent._maybe_compact", new=AsyncMock(side_effect=fake_compact)),
                patch("paimon.agent.retry.backoff", return_value=0),
            ):
                agent = Agent.open(cwd=cwd, session=session, config=Config(model="test:stub"))
                events = [event async for event in agent.run("go")]

            self.assertEqual(attempts, retry.MAX_ATTEMPTS + 1)
            self.assertEqual("".join(e.text for e in events if isinstance(e, TextDelta)), "done")


class CompactionFailureTest(unittest.IsolatedAsyncioTestCase):
    """A failed compaction must not silently disable the safety net for the turn."""

    async def _run_with(self, failure: Exception) -> tuple[list, AsyncMock]:
        with tempfile.TemporaryDirectory() as directory:
            cwd = Path(directory)
            session = make_session(cwd)
            session.append_system_prompt("snapshot")
            # write_todos needs no confirmation, so the turn takes two model
            # requests and therefore two compaction checks.
            arguments = '{"todos": [{"content": "x", "status": "pending"}]}'
            compact = AsyncMock(side_effect=[failure, None])
            with (
                patch("paimon.agent.build_model",
                      return_value=stub_model("write_todos", arguments)),
                patch("paimon.agent.Agent._maybe_compact", new=compact),
            ):
                agent = Agent.open(cwd=cwd, session=session, config=Config(model="test:stub"))
                events = [event async for event in agent.run("go")]
            return events, compact

    async def test_transient_failure_is_retried_on_the_next_step(self) -> None:
        events, compact = await self._run_with(httpx.ConnectError("dropped"))

        self.assertEqual(compact.await_count, 2)
        self.assertEqual(len([e for e in events if isinstance(e, ContextCompactionFailed)]), 1)

    async def test_a_failure_that_will_not_fix_itself_stops_for_the_turn(self) -> None:
        events, compact = await self._run_with(ValueError("no context window"))

        self.assertEqual(compact.await_count, 1)
        self.assertEqual(len([e for e in events if isinstance(e, ContextCompactionFailed)]), 1)
