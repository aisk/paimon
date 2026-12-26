import asyncio
from unittest.mock import patch

from paimon.serve import conversation as conversation_module
from paimon.serve.source import FatalSourceError
from paimon.session import Session

from tests.support.agent import session_records
from tests.support.serve import CHAT, FakeSource, ServeCase, until


class ChatTest(ServeCase):
    async def test_a_message_is_answered_in_a_session_that_outlives_the_process(self) -> None:
        self.model.steps = ["hello"]
        await self.say("hi")
        await until(lambda: self.sent == ["hello"])
        agent = self.hub._conversations[CHAT].agent
        self.assertTrue(agent.system_prompt.endswith("On a phone."))
        self.assertIn("personal assistant", agent.system_prompt)
        self.assertTrue({"message", "cron_add", "ask_user", "spawn_agent"} <= set(self.model.tools))
        self.assertNotIn("run_background", self.model.tools)
        await self.hub._shut_down()
        self.assertTrue(self.source.closed)

        self.start()
        await self.say("again")
        await until(lambda: self.sent == ["done"])
        self.assertEqual(self.model.user_texts(), ["hi", "again"])

    async def test_text_between_tool_calls_is_sent_as_it_comes(self) -> None:
        self.model.steps = [("message", {"text": "look"}), "bye"]
        await self.say("go")
        await until(lambda: len(self.sent) == 2)
        self.assertEqual(self.sent, ["look", "bye"])

    async def test_new_starts_over(self) -> None:
        await self.say("hi")
        await until(lambda: self.sent == ["done"])
        await self.say("", kind="new")
        await self.say("fresh")
        await until(lambda: len(self.sent) == 3)
        self.assertEqual(self.model.user_texts(), ["fresh"])
        self.assertEqual(len(Session.list(self.cwd)), 2)

    async def test_a_message_during_a_turn_joins_it_or_follows_it(self) -> None:
        self.model.gate = asyncio.Event()
        await self.say("one")
        await until(lambda: self.model.requests)
        await self.say("two")
        await self.say("three")
        self.model.gate.set()
        await until(lambda: len(self.sent) == 2)
        self.assertEqual(self.model.user_texts(), ["one", "two\n\nthree"])

    async def test_stop_ends_the_turn_and_drops_what_waits(self) -> None:
        self.model.gate = asyncio.Event()
        await self.say("one")
        await until(lambda: self.model.requests)
        await self.say("two")
        await self.say("", kind="stop")
        await until(lambda: self.sent == ["Stopped."])
        await self.quiet()
        await self.say("", kind="stop")
        self.assertEqual(self.sent[-1], "Nothing is running.")
        self.assertEqual(len(self.model.requests), 1)

    async def test_a_failed_turn_is_told_and_the_chat_goes_on(self) -> None:
        self.model.steps = [ValueError("boom"), "fine"]
        with self.assertLogs("paimon.serve", "ERROR"):
            await self.say("one")
            await until(lambda: self.sent)
        self.assertIn("boom", self.sent[0])
        await self.quiet()
        await self.say("two")
        await until(lambda: self.sent[-1] == "fine")

    async def test_an_answer_that_cannot_be_sent_does_not_fail_the_turn(self) -> None:
        self.source.out.fail = True
        with self.assertLogs("paimon.serve", "ERROR"):
            await self.say("one")
            await until(lambda: self.model.requests)
            await self.quiet()
        self.assertTrue(self.hub._conversations[CHAT].driver.result.finished)

    async def test_a_session_open_elsewhere_is_left_alone(self) -> None:
        other = Session.create(self.cwd)
        self.state.bind(CHAT, other)
        other.lock()
        self.addCleanup(other.unlock)
        await self.say("hi")
        self.assertIn("open in another Paimon", self.sent[0])
        self.assertEqual(self.model.requests, [])

    async def test_a_session_that_cannot_be_resumed_gives_way_to_a_new_one(self) -> None:
        self.state.bind(CHAT, Session.create(self.cwd))  # has no system prompt
        with self.assertLogs("paimon.serve", "ERROR"):
            await self.say("hi")
        await until(lambda: len(self.sent) == 2)
        self.assertIn("could not resume", self.sent[0])
        self.assertEqual(self.sent[1], "done")

    async def test_the_prompt_is_refreshed_after_a_silence_only(self) -> None:
        await self.say("hi")
        await until(lambda: self.sent)
        await self.quiet()
        agent = self.hub._conversations[CHAT].agent
        (self.cwd / "MEMORY.md").write_text("new fact")
        await self.say("soon")
        await until(lambda: len(self.sent) == 2)
        await self.quiet()
        self.assertNotIn("new fact", agent.system_prompt)
        with patch.object(conversation_module, "REFRESH_IDLE", 0):
            await self.say("later")
        self.assertIn("new fact", agent.system_prompt)


class QuestionTest(ServeCase):
    COMMAND = ("shell", {"command": "touch made"})

    async def ask_to_run(self, pick) -> None:
        """A held command, with no reviewer to be had, so the user is asked."""
        self.source.out.pick = pick
        self.model.steps = [self.COMMAND]
        with patch("paimon.agent.review.judge", side_effect=RuntimeError("no reviewer")):
            await self.say("go", mode="auto")
            await until(lambda: self.sent)

    async def test_a_held_call_waits_for_the_button(self) -> None:
        await self.ask_to_run(0)
        self.assertTrue((self.cwd / "made").exists())
        text, options = self.source.out.asked[0]
        self.assertIn("touch made", text)
        self.assertEqual(options, ["Allow", "Deny"])

    async def test_deny_and_no_answer_both_refuse(self) -> None:
        for pick in (1, None):
            with self.subTest(pick=pick):
                self.sent.clear()
                await self.ask_to_run(pick)
                await self.quiet()
                self.assertFalse((self.cwd / "made").exists())

    async def test_ask_user_takes_a_button_or_a_typed_answer(self) -> None:
        question = ("ask_user", {"question": "Which?", "options": ["red", "blue"]})
        self.model.steps = [question]
        self.source.out.pick = 1
        await self.say("go")
        await until(lambda: self.sent)
        self.assertIn("User answered: blue", str(self.model.requests[-1]))
        await self.quiet()

        self.model.steps = [question]
        self.source.out.pick = asyncio.get_running_loop().create_future()
        await self.say("again")
        await until(lambda: len(self.source.out.asked) == 2)
        await self.say("green")
        await until(lambda: len(self.sent) == 2)
        self.assertIn("User answered: green", str(self.model.requests[-1]))


class ProcessTest(ServeCase):
    async def test_shutting_down_records_the_turn_and_says_so(self) -> None:
        self.model.gate = asyncio.Event()
        stop = asyncio.Event()
        serving = asyncio.create_task(self.hub.run(stop))
        await self.say("one")
        await until(lambda: self.model.requests)
        session = self.hub._conversations[CHAT].agent.session
        stop.set()
        await serving
        self.assertEqual(self.sent, ["Stopped: Paimon is shutting down."])
        ends = [record for record in session_records(session) if record["type"] == "turn_end"]
        self.assertEqual([end["outcome"] for end in ends], ["interrupted"])
        self.assertFalse(session.locked)

    async def test_a_source_that_breaks_is_started_again_unless_it_is_hopeless(self) -> None:
        class Broken(FakeSource):
            name = "broken"
            runs = 0

            async def run(self, hub) -> None:
                self.runs += 1
                raise RuntimeError("oops") if self.runs < 3 else FatalSourceError("bad token")

        broken = Broken()
        self.start(broken)
        with patch("paimon.serve.hub.retry.backoff", return_value=0), \
                self.assertLogs("paimon.serve", "ERROR"), self.assertRaises(FatalSourceError):
            await self.hub.run(asyncio.Event())
        self.assertEqual(broken.runs, 3)
        self.assertTrue(self.source.closed)
