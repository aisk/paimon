import asyncio
import contextlib
import logging
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx

from paimon.mentions import mentioned_images
from paimon.serve.source import FatalSourceError, Policy
from paimon.serve.state import State
from paimon.serve.telegram import TelegramApi, TelegramError, TelegramSource

from tests.support.serve import FakeTelegram, until

TOKEN = "123:SECRET"
PARSE_ERROR = (400, {"ok": False, "error_code": 400, "description": "Bad Request: can't parse entities"})


def message(text: str | None = "hi", sender: int = 7, chat_type: str = "private", **fields) -> dict:
    body = {"message_id": 5, "from": {"id": sender}, "chat": {"id": sender, "type": chat_type}, **fields}
    return {"update_id": 10, "message": body if text is None else {**body, "text": text}}


class FakeHub:
    def __init__(self) -> None:
        self.events: list = []

    async def emit(self, event) -> None:
        self.events.append(event)


class TelegramCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.server = FakeTelegram()
        self.api = TelegramApi(TOKEN, self.server.client)
        self.state = State(self.directory / "state.json")
        self.source = TelegramSource(self.api, frozenset({7}), Policy("auto", True), self.state,
                                     self.directory / "in box")
        self.outlet = self.source.outlet("telegram:7")
        self.hub = FakeHub()
        self.sleeps: list[float] = []

        async def sleep(seconds: float) -> None:
            self.sleeps.append(seconds)

        patcher = patch("paimon.serve.telegram.asyncio.sleep", sleep)
        # Only the module's own waits: the attribute is shared, so what the
        # tests themselves need is kept aside.
        self.fast = patcher

    async def asyncTearDown(self) -> None:
        await self.api.close()


class ApiTest(TelegramCase):
    async def test_a_transport_error_does_not_carry_the_token(self) -> None:
        self.server.replies["getMe"] = [httpx.ConnectError(f"https://api.telegram.org/bot{TOKEN}/getMe")]
        with self.assertRaises(TelegramError) as caught:
            await self.api.once("getMe")
        error = caught.exception
        self.assertNotIn("SECRET", str(error))
        self.assertIsNone(error.__context__)
        self.assertIsNone(error.__cause__)

    async def test_a_rate_limit_is_waited_out(self) -> None:
        self.server.replies["sendMessage"] = [
            (429, {"ok": False, "error_code": 429, "description": "slow", "parameters": {"retry_after": 3}})]
        with self.fast:
            await self.outlet.send("hi")
        self.assertEqual(self.sleeps, [3])
        self.assertEqual(len(self.server.of("sendMessage")), 2)

    async def test_a_refusal_is_not_tried_again(self) -> None:
        self.server.replies["sendMessage"] = [(403, {"ok": False, "error_code": 403, "description": "blocked"})]
        with self.assertRaisesRegex(TelegramError, "blocked"):
            await self.outlet.send("hi")
        self.assertEqual(len(self.server.of("sendMessage")), 1)


class OutletTest(TelegramCase):
    async def test_markup_that_is_refused_goes_out_as_plain_text(self) -> None:
        self.server.replies["sendMessage"] = [PARSE_ERROR]
        await self.outlet.send("**a**")
        first, second = self.server.of("sendMessage")
        self.assertEqual((first["text"], first["parse_mode"]), ("<b>a</b>", "HTML"))
        self.assertEqual(second["text"], "**a**")
        self.assertNotIn("parse_mode", second)

    async def test_pictures_go_as_photos_and_the_rest_as_documents(self) -> None:
        for name in ("a.png", "b.txt"):
            (self.directory / name).write_bytes(b"content")
            await self.outlet.send("", self.directory / name)
        self.assertEqual([name for name, _ in self.server.calls], ["sendPhoto", "sendDocument"])
        self.assertIn(b'filename="b.txt"', self.server.of("sendDocument")[0]["form"])

    async def test_a_button_answers_a_question_once(self) -> None:
        asking = asyncio.create_task(self.outlet.choose("run <x>?", ["Allow", "Deny"], 5))
        await until(lambda: self.server.of("sendMessage"))
        sent = self.server.of("sendMessage")[0]
        self.assertEqual(sent["text"], "run <x>?")
        data = sent["reply_markup"]["inline_keyboard"][1][0]["callback_data"]

        await self.source._pressed({"id": "s", "from": {"id": 8}, "data": data})
        self.assertFalse(asking.done(), "a stranger's press must not count")
        await self.source._pressed({"id": "q", "from": {"id": 7}, "data": data})
        self.assertEqual(await asking, 1)
        self.assertTrue(self.server.of("editMessageText")[0]["text"].endswith("→ Deny"))
        await self.source._pressed({"id": "late", "from": {"id": 7}, "data": data})
        self.assertIn("no longer open", self.server.of("answerCallbackQuery")[-1]["text"])

    async def test_a_question_nobody_answers_is_closed(self) -> None:
        self.assertIsNone(await self.outlet.choose("ok?", ["Allow"], 0.01))
        self.assertEqual(self.source.questions, {})
        self.assertIn("no answer in time", self.server.of("editMessageText")[0]["text"])


class InboundTest(TelegramCase):
    async def test_only_private_messages_of_allowed_users_are_taken(self) -> None:
        with self.assertLogs("paimon.serve.telegram", logging.WARNING) as logs:
            await self.source._update(self.hub, message(sender=8))
            await self.source._update(self.hub, message(sender=8))
        await self.source._update(self.hub, message(chat_type="group"))
        self.assertEqual(self.hub.events, [])
        self.assertEqual(self.server.calls, [])
        self.assertEqual(len(logs.output), 1, "a stranger is logged once")
        await self.source._update(self.hub, message())
        event = self.hub.events[0]
        self.assertEqual((event.conversation, event.text, event.kind), ("telegram:7", "hi", "message"))

    async def test_commands(self) -> None:
        for text in ("/new", "/stop@some_bot now", "/skill:x y"):
            await self.source._update(self.hub, message(text))
        self.assertEqual([(e.kind, e.text) for e in self.hub.events],
                         [("new", ""), ("stop", ""), ("message", "/skill:x y")])

    async def test_a_photo_arrives_as_a_mention_of_the_saved_file(self) -> None:
        self.server.replies["getFile"] = [{"file_path": "photos/1.jpg"}]
        await self.source._update(self.hub, message(
            None, caption="what is it", photo=[{"file_id": "small"}, {"file_id": "big"}]))
        self.assertEqual(self.server.of("getFile")[0]["file_id"], "big")
        text = self.hub.events[0].text
        saved = self.directory / "in box" / "7" / "5-photo.jpg"
        self.assertEqual(saved.read_bytes(), b"file body")
        self.assertTrue(text.startswith("what is it\n@"))
        # The mention parses back to the file, spaces and all.
        saved.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
        self.assertEqual(len(mentioned_images(text, Path("/"))), 1)

    async def test_a_file_name_cannot_leave_the_inbox(self) -> None:
        self.server.replies["getFile"] = [{"file_path": "d/1"}]
        await self.source._update(self.hub, message(
            None, document={"file_id": "f", "file_name": "../../.ssh/config"}))
        saved = [path for path in self.directory.rglob("*") if path.is_file() and "5-" in path.name]
        self.assertEqual([path.parent for path in saved], [self.directory / "in box" / "7"])

    async def test_a_quoted_reply_and_what_cannot_be_read(self) -> None:
        await self.source._update(self.hub, message("why?", reply_to_message={"text": "x" * 400}))
        self.assertTrue(self.hub.events[0].text.startswith('[replying to: "xxx'))
        self.assertTrue(self.hub.events[0].text.endswith('…"]\nwhy?'))
        await self.source._update(self.hub, message(None, sticker={}))
        self.assertEqual(len(self.hub.events), 1)
        self.assertIn("only read text", self.server.of("sendMessage")[0]["text"])


class PollTest(TelegramCase):
    async def test_the_offset_is_saved_before_an_update_is_handled(self) -> None:
        self.server.replies["getUpdates"] = [[message("one")]]
        seen = []

        async def emit(event) -> None:
            seen.append(State(self.directory / "state.json").telegram_offsets["123"])
            raise RuntimeError("and a failure does not end the polling")

        self.hub.emit = emit
        running = asyncio.create_task(self.source.run(self.hub))
        with self.assertLogs("paimon.serve.telegram", logging.ERROR):
            await until(lambda: len(self.server.of("getUpdates")) == 2)
        self.assertEqual(seen, [11])
        self.assertEqual(self.server.of("getUpdates")[1]["offset"], 11)
        running.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await running

    async def test_another_bot_starts_from_its_own_place(self) -> None:
        self.state.telegram_offsets["999"] = 5000
        running = asyncio.create_task(self.source.run(self.hub))
        await until(lambda: self.server.of("getUpdates"))
        self.assertEqual(self.server.of("getUpdates")[0]["offset"], 0)
        running.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await running

    async def test_it_goes_on_after_an_outage_and_gives_up_on_a_bad_token(self) -> None:
        self.server.replies["getUpdates"] = [
            httpx.ReadTimeout("x"), (502, {}), (409, {"ok": False, "error_code": 409, "description": "conflict"}),
            (401, {"ok": False, "error_code": 401, "description": "Unauthorized"})]
        with self.fast, self.assertLogs("paimon.serve.telegram", logging.WARNING):
            with self.assertRaises(FatalSourceError):
                await self.source.run(self.hub)
        self.assertEqual(len(self.sleeps), 3)
        self.assertEqual(self.sleeps[2], 30)
