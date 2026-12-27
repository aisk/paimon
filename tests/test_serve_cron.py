import asyncio
import contextlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from paimon.agent import Agent
from paimon.config import Config, user_memory_path
from paimon.serve.cron import CronSource, CronStore, next_run, parse_schedule
from paimon.serve.tools import cron_tools, message_tool
from paimon.session import Session
from paimon.tools.base import Caller, ToolContext
from paimon.tools.permissions import READ_DENIAL, gate, run_tool
from paimon.tools.registry import validate_args

from tests.support.agent import session_records
from tests.support.serve import CHAT, FakeOutlet, ServeCase, until

NOW = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)


def at(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=timezone.utc)


# ---- schedules --------------------------------------------------------------


@pytest.mark.parametrize("args, message", [
    ({}, "exactly one"),
    ({"every": 60, "delay": 5}, "exactly one"),
    ({"every": 59}, "at least 60"),
    ({"delay": 0}, "at least 1"),
    ({"cron": "* * * *"}, "five fields"),
    ({"cron": "*/5 * * * * *"}, "five fields"),
    ({"cron": "99 * * * *"}, "bad cron"),
    ({"cron": "0 0 30 2 *"}, "bad cron|never comes"),
    ({"cron": "0 9 * * *", "timezone": "Mars"}, "unknown timezone"),
    ({"at": "tomorrow"}, "ISO 8601"),
    ({"at": "2025-01-01T00:00"}, "in the past"),
])
def test_bad_schedules_are_explained(args, message):
    with pytest.raises(ValueError, match=message):
        parse_schedule(args, "UTC", NOW)


def test_times_are_in_the_jobs_timezone():
    daily = parse_schedule({"cron": "0 9 * * *"}, "Asia/Tokyo", NOW)
    assert next_run(daily, NOW) == at(2026, 1, 2, 0)
    once = parse_schedule({"at": "2026-01-02T09:00"}, "Asia/Tokyo", NOW)
    assert next_run(once, NOW) == at(2026, 1, 2, 0)
    assert next_run(once, at(2026, 1, 2, 0)) is None


def test_daylight_saving_neither_drops_nor_repeats_a_run():
    zone = "America/New_York"
    skipped = parse_schedule({"cron": "30 2 * * *"}, zone, NOW)
    first = next_run(skipped, at(2026, 3, 8, 5))
    assert first == at(2026, 3, 8, 7)  # 3:00, right after the jump
    assert next_run(skipped, first) == at(2026, 3, 9, 6, 30)
    repeated = parse_schedule({"cron": "30 1 * * *"}, zone, NOW)
    first = next_run(repeated, at(2026, 11, 1, 4))
    assert first == at(2026, 11, 1, 5, 30)
    assert next_run(repeated, first) == at(2026, 11, 2, 6, 30)


def test_an_interval_keeps_its_beat_when_a_run_is_late():
    schedule = {"kind": "every", "seconds": 600}
    due = NOW
    assert next_run(schedule, NOW + timedelta(seconds=30), due) == NOW + timedelta(seconds=600)
    assert next_run(schedule, NOW + timedelta(seconds=1250), due) == NOW + timedelta(seconds=1800)


# ---- the store --------------------------------------------------------------


def test_a_run_is_on_disk_before_it_starts_and_missed_ones_come_to_one(tmp_path):
    store = CronStore(tmp_path / "cron.json")
    job = store.add("digest", "go", {"kind": "every", "seconds": 60}, CHAT, True, NOW)
    late = NOW + timedelta(hours=3, seconds=5)
    assert store.due(late) == [job]
    store.begin(job, late)
    crashed = CronStore(tmp_path / "cron.json")
    assert crashed.due(late) == []
    assert [cut.id for cut in crashed.recover(late)] == [job.id]
    assert crashed.jobs[job.id].last_status == "interrupted"
    assert CronStore(tmp_path / "cron.json").recover(late) == []


def test_a_job_that_runs_once_is_gone_afterwards(tmp_path):
    store = CronStore(tmp_path / "cron.json")
    job = store.add("once", "go", {"kind": "at", "time": (NOW + timedelta(seconds=5)).isoformat()},
                    CHAT, True, NOW)
    store.begin(job, NOW + timedelta(days=1))
    assert job.id in store.jobs
    store.finish(job, "success", NOW + timedelta(days=1))
    assert CronStore(tmp_path / "cron.json").jobs == {}


# ---- running ----------------------------------------------------------------


class SchedulerTest(ServeCase):
    async def asyncSetUp(self) -> None:
        self.now = NOW
        self.begin()

    def begin(self, mode: str = "yolo", **overrides) -> None:
        store = CronStore(self.files / "cron.json")
        self.cron = CronSource(store, mode, clock=lambda: self.now)
        self.start(self.cron, **overrides)
        self.cron.store = self.store
        self.serving = asyncio.create_task(self.cron.run(self.hub))

    async def asyncTearDown(self) -> None:
        self.serving.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self.serving
        await super().asyncTearDown()

    def add(self, prompt: str = "go", deliver: bool = True):
        return self.store.add("digest", prompt, {"kind": "every", "seconds": 60}, CHAT, deliver, self.now)

    def advance(self, seconds: int) -> None:
        self.now += timedelta(seconds=seconds)
        self.store.changed.set()

    async def test_it_stops_even_as_the_jobs_change(self) -> None:
        # How far the change has got when it is stopped.
        for steps in range(5):
            with self.subTest(steps=steps):
                serving = asyncio.create_task(self.cron.run(self.hub))
                await asyncio.sleep(0.01)
                self.store.changed.set()
                for _ in range(steps):
                    await asyncio.sleep(0)
                serving.cancel()
                await asyncio.wait({serving}, timeout=1)
                self.assertTrue(serving.done())

    async def test_a_run_sends_its_final_answer_and_the_chat_knows_of_it(self) -> None:
        self.model.steps = [("message", {"text": "a file"}), "the report"]
        job = self.add()
        self.advance(60)
        await until(lambda: job.last_status)
        self.assertEqual(self.sent, ["a file", "the report"])
        self.assertEqual(job.last_status, "success")
        for tool in ("cron_add", "ask_user", "run_background"):
            self.assertNotIn(tool, self.model.tools)
        self.assertEqual(Session.list(self.cwd), [], "a run stays out of the user's sessions")

        await self.say("tell me more")
        await until(lambda: len(self.sent) == 3)
        note, question = self.model.user_texts()
        self.assertIn("a file\n\nthe report", note)
        self.assertEqual(question, "tell me more")

    async def test_a_note_reaches_an_open_chat_without_a_turn(self) -> None:
        await self.say("hi")
        await until(lambda: self.sent == ["done"])
        job = self.add()
        self.advance(60)
        await until(lambda: job.last_status)
        self.assertEqual(len(self.model.requests), 2)
        records = session_records(self.hub._conversations[CHAT].agent.session)
        self.assertIn("sent the user this", str(records[-1]))

    async def test_an_undelivered_answer_stays_out_of_the_chat(self) -> None:
        job = self.add(deliver=False)
        self.advance(60)
        await until(lambda: job.last_status)
        self.assertEqual(self.sent, [])
        self.assertEqual(self.state.notes(CHAT), [])

    async def test_a_run_still_going_is_not_started_twice(self) -> None:
        self.model.gate = asyncio.Event()
        job = self.add()
        self.advance(60)
        await until(lambda: self.model.requests)
        with self.assertLogs("paimon.serve.cron", "WARNING"):
            self.advance(60)
            await until(lambda: job.next_run > self.now)
        self.assertEqual(len(self.model.requests), 1)
        self.model.gate.set()
        await until(lambda: job.last_status == "success")

    async def test_failures_and_timeouts_are_told(self) -> None:
        self.model.steps = [ValueError("boom")]
        job = self.add()
        with self.assertLogs("paimon.serve", "ERROR"):
            self.advance(60)
            await until(lambda: job.last_status == "failed" and self.sent)
        self.assertIn("boom", self.sent[0])

        await self.say("why?")
        await until(lambda: len(self.sent) == 2)
        self.assertIn("boom", self.model.user_texts()[0], "the chat knows of the failure")

    async def test_a_job_with_nowhere_to_report_fails_and_holds_up_nothing(self) -> None:
        lost = self.store.add("lost", "go", {"kind": "every", "seconds": 60}, "gone:1", True, self.now)
        job = self.add()
        with self.assertLogs("paimon.serve", "ERROR"):
            self.advance(60)
            await until(lambda: job.last_status == "success")
        self.assertEqual((lost.last_status, lost.running_since), ("failed", None))
        self.assertGreater(lost.next_run, self.now)
        self.assertFalse(self.serving.done())

    async def test_a_run_that_takes_too_long_is_stopped(self) -> None:
        self.serving.cancel()
        self.begin(cron_timeout=0.05)
        self.model.gate = asyncio.Event()
        job = self.add()
        self.advance(60)
        await until(lambda: job.last_status == "failed" and self.sent)
        self.assertIn("stopped after 0.05 seconds", self.sent[0])

    async def test_a_restart_reports_a_run_a_crash_cut_short(self) -> None:
        self.serving.cancel()
        job = self.add()
        self.store.begin(job, self.now)
        self.begin()
        await until(lambda: self.sent)
        self.assertIn("was interrupted", self.sent[0])
        self.assertEqual(self.model.requests, [])

    async def test_nobody_can_approve_what_the_reviewer_does_not(self) -> None:
        self.serving.cancel()
        self.begin(mode="auto")
        self.model.steps = [("shell", {"command": "touch made"})]
        job = self.add()
        with patch("paimon.agent.review.judge", side_effect=RuntimeError("down")):
            self.advance(60)
            await until(lambda: job.last_status)
        self.assertEqual(self.source.out.asked, [])
        self.assertFalse((self.cwd / "made").exists())

    async def test_the_users_memory_changes_only_as_the_reviewer_allows(self) -> None:
        self.serving.cancel()
        self.begin(mode="auto")
        memory = user_memory_path()
        write = ("write_file", {"path": str(memory), "content": "- likes tea"})
        job = self.add()
        for refusal, written in (("not asked for", False), (None, True)):
            self.model.steps = [write]
            job.last_status = None
            with patch.object(Agent, "_review", AsyncMock(return_value=refusal)) as reviewed:
                self.advance(60)
                await until(lambda: job.last_status)
            reviewed.assert_awaited_once()
            self.assertEqual(memory.exists(), written)

    async def test_a_subagent_of_an_unattended_run_is_unattended(self) -> None:
        for unattended in (True, False):
            with Agent.open(cwd=self.cwd, config=Config(model="test:stub"), unattended=unattended) as agent:
                with agent._open_child(None) as child:
                    self.assertEqual(child._caller().unattended, unattended)


# ---- tools ------------------------------------------------------------------


def caller(tools, cwd: Path, mode: str = "yolo") -> Caller:
    return Caller(cwd=cwd, mode=mode, registry=tools, ctx=ToolContext())


class ToolsTest(ServeCase):
    async def test_jobs_are_added_listed_and_removed(self) -> None:
        tmp_path = self.cwd
        store = CronStore(tmp_path / "cron.json")
        tools = cron_tools(store, CHAT, "Asia/Tokyo")
        args = {"name": "digest", "prompt": "/skill:digest", "cron": "0 9 * * *", "deliver": False}
        assert validate_args("cron_add", args, tools) is None
        added = await run_tool("cron_add", args, caller(tools, tmp_path))
        [job] = store.jobs.values()
        assert job.id in added.text and "T09:00:00+09:00" in added.text
        assert (job.target, job.deliver) == (CHAT, False)
        listed = await run_tool("cron_list", {}, caller(tools, tmp_path))
        assert "0 9 * * * (Asia/Tokyo)" in listed.text and "/skill:digest" in listed.text
        bad = await run_tool("cron_add", {**args, "every": 60}, caller(tools, tmp_path))
        assert bad.status == "failed" and "exactly one" in bad.text
        assert (await run_tool("cron_remove", {"id": job.id}, caller(tools, tmp_path))).ok
        assert not (await run_tool("cron_remove", {"id": job.id}, caller(tools, tmp_path))).ok

    async def test_scheduling_and_sending_foreign_files_are_held(self) -> None:
        tmp_path = self.cwd
        outlet = FakeOutlet()
        tools = {**cron_tools(CronStore(tmp_path / "cron.json"), CHAT, "UTC"), "message": message_tool(outlet)}
        outside = {"text": "", "path": str(Path(__file__))}
        assert gate("cron_add", {}, caller(tools, tmp_path, "auto")) == "review"
        assert gate("cron_add", {}, caller(tools, tmp_path, "read")) == "deny"
        assert gate("message", outside, caller(tools, tmp_path, "auto")) == "review"
        assert gate("message", {"text": "hi"}, caller(tools, tmp_path, "read")) == "allow"
        refused = await run_tool("message", outside, caller(tools, tmp_path, "read"))
        assert refused.text == READ_DENIAL and outlet.sent == []
        (tmp_path / "a.txt").write_text("x")
        assert (await run_tool("message", {"text": "", "path": "a.txt"}, caller(tools, tmp_path, "read"))).ok
        assert outlet.sent == [("", tmp_path / "a.txt")]
        assert not any(tool.inherited for tool in tools.values())
