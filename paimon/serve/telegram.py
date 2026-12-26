"""Telegram, over its HTTP Bot API: a chat with the bot is a conversation."""

import asyncio
import contextlib
import logging
import mimetypes
import random
import re
import secrets
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from .. import retry
from ..errors import PaimonError
from .markup import split, to_html
from .source import Event, FatalSourceError, Outlet, Policy
from .state import State

if TYPE_CHECKING:
    from .hub import Hub

log = logging.getLogger(__name__)

NAME = "telegram"

# Added to the system prompt of a session started from a chat.
CHAT_CONTEXT = """The user is talking to you through Telegram, probably on a phone, and you run
as a resident process. What you write is sent to them as messages: keep it short,
and use no tables. They see neither your tool calls nor this machine's screen. To
send a picture or any other file, call message with its path; an image linked in
your text is not shown. Notes that a scheduled job sent the user something are
records of what they have already received."""

_COMMANDS = [{"command": "new", "description": "Start a new session"},
             {"command": "stop", "description": "Stop what is running"}]

_POLL_SECONDS = 50
_MAX_ATTEMPTS = 4
_MAX_BACKOFF = 60.0
_MAX_DOWNLOAD = 20 * 1024 * 1024
_MAX_PHOTO = 10 * 1024 * 1024
_MAX_UPLOAD = 50 * 1024 * 1024
_MAX_QUOTE = 300


class TelegramError(PaimonError):
    """A Bot API call that failed. ``code`` is the HTTP status, 0 for a
    request that got no answer.

    Built from the method and what Telegram said, never from the httpx error,
    whose text holds the request's URL and with it the bot token.
    """

    def __init__(self, method: str, code: int, description: str, retry_after: float = 0) -> None:
        super().__init__(f"Telegram {method} failed: {description}" + (f" ({code})" if code else ""))
        self.code = code
        self.description = description
        self.retry_after = retry_after

    @property
    def transient(self) -> bool:
        return self.code in (0, 429) or self.code >= 500


class TelegramApi:
    def __init__(self, token: str, client: httpx.AsyncClient | None = None) -> None:
        # The public half of the token.
        self.bot_id = token.partition(":")[0]
        self._base = f"https://api.telegram.org/bot{token}"
        self._files = f"https://api.telegram.org/file/bot{token}"
        self._client = client or httpx.AsyncClient()

    async def close(self) -> None:
        await self._client.aclose()

    async def once(self, method: str, *, wait: float = 30, files: dict | None = None,
                   **params) -> object:
        """One request, and its result. ``wait`` bounds it, in seconds; the
        rest of the arguments are Telegram's."""
        failure = None
        try:
            # A form when there is a file to upload, where every field is text.
            body = {"data": params, "files": files} if files else {"json": params}
            response = await self._client.post(f"{self._base}/{method}", timeout=wait, **body)
        except httpx.HTTPError as exc:
            failure = type(exc).__name__
        # Raised out here, so the httpx error is not kept as its context.
        if failure is not None:
            raise TelegramError(method, 0, failure)
        try:
            answer = response.json()
        except ValueError:
            answer = {}
        if isinstance(answer, dict) and answer.get("ok"):
            return answer.get("result")
        answer = answer if isinstance(answer, dict) else {}
        raise TelegramError(method, answer.get("error_code") or response.status_code,
                            str(answer.get("description") or "no reason given"),
                            (answer.get("parameters") or {}).get("retry_after", 0))

    async def call(self, method: str, **kwargs) -> object:
        """``once``, tried again when the failure may pass. A message whose
        answer was lost is sent twice rather than not at all."""
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            try:
                return await self.once(method, **kwargs)
            except TelegramError as exc:
                if attempt == _MAX_ATTEMPTS or not exc.transient:
                    raise
                delay = exc.retry_after or retry.backoff(attempt)
            await asyncio.sleep(delay)
        raise AssertionError("unreachable")

    async def download(self, file_id: str, dest: Path) -> None:
        """Save a file the user sent."""
        info = await self.call("getFile", file_id=file_id)
        failure, chunks, size = None, [], 0
        try:
            async with self._client.stream("GET", f"{self._files}/{info['file_path']}", timeout=60) as response:
                if response.status_code != 200:
                    failure = f"HTTP {response.status_code}"
                else:
                    async for chunk in response.aiter_bytes():
                        size += len(chunk)
                        if size > _MAX_DOWNLOAD:
                            failure = "the file is too large"
                            break
                        chunks.append(chunk)
        except httpx.HTTPError as exc:
            failure = type(exc).__name__
        if failure is not None:
            raise TelegramError("download", 0, failure)
        dest.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(dest.write_bytes, b"".join(chunks))


class TelegramOutlet(Outlet):
    def __init__(self, source: "TelegramSource", chat_id: int) -> None:
        self._source = source
        self._api = source.api
        self.chat_id = chat_id

    async def send(self, text: str, file: Path | None = None) -> None:
        # One sender at a time, so the pieces of two messages do not mix.
        async with self._source.sending:
            for piece in split(text):
                await self._piece(piece)
            if file is not None:
                await self._file(file)

    async def _piece(self, text: str) -> None:
        try:
            await self._api.call("sendMessage", chat_id=self.chat_id, text=to_html(text),
                                 parse_mode="HTML", link_preview_options={"is_disabled": True})
        except TelegramError as exc:
            if exc.code != 400:
                raise
            # Most likely markup it could not parse; as plain text it reads fine.
            await self._api.call("sendMessage", chat_id=self.chat_id, text=text,
                                 link_preview_options={"is_disabled": True})

    async def _file(self, path: Path) -> None:
        size = path.stat().st_size
        if size > _MAX_UPLOAD:
            raise TelegramError("sendDocument", 413, "a bot can send files of up to 50 MB")
        data = await asyncio.to_thread(path.read_bytes)
        kind = mimetypes.guess_type(path.name)[0] or ""
        if kind in ("image/png", "image/jpeg", "image/webp") and size <= _MAX_PHOTO:
            try:
                await self._api.call("sendPhoto", chat_id=self.chat_id, wait=120,
                                     files={"photo": (path.name, data)})
                return
            except TelegramError as exc:
                if exc.code != 400:  # an odd shape, say, which a document may have
                    raise
        await self._api.call("sendDocument", chat_id=self.chat_id, wait=120,
                             files={"document": (path.name, data)})

    async def busy(self) -> None:
        await self._api.once("sendChatAction", chat_id=self.chat_id, action="typing")

    async def choose(self, text: str, options: list[str], timeout: float) -> int | None:
        nonce = secrets.token_hex(4)
        *before, last = split(text)
        keyboard = [[{"text": option[:60], "callback_data": f"{nonce}:{index}"}]
                    for index, option in enumerate(options)]
        picked: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        self._source.questions[nonce] = picked
        sent, outcome = None, "no longer needed"
        try:
            # Plain text: what is asked about must be shown exactly as it is.
            async with self._source.sending:
                for piece in before:
                    await self._api.call("sendMessage", chat_id=self.chat_id, text=piece)
                sent = await self._api.call("sendMessage", chat_id=self.chat_id, text=last,
                                            reply_markup={"inline_keyboard": keyboard})
            try:
                index = await asyncio.wait_for(picked, timeout)
            except asyncio.TimeoutError:
                outcome = "no answer in time"
                return None
            if not 0 <= index < len(options):
                return None
            outcome = options[index]
            return index
        finally:
            del self._source.questions[nonce]
            if sent is not None:
                with contextlib.suppress(TelegramError):
                    await self._api.once("editMessageText", chat_id=self.chat_id, wait=5,
                                         message_id=sent["message_id"], text=f"{last}\n\n→ {outcome}")


class TelegramSource:
    """Private chats of the users in ``allow``; everyone else is ignored."""

    name = NAME

    def __init__(self, api: TelegramApi, allow: frozenset[int], policy: Policy, state: State,
                 inbox: Path) -> None:
        self.api = api
        self.sending = asyncio.Lock()
        # Questions waiting for a button, by the nonce their buttons carry.
        self.questions: dict[str, asyncio.Future[int]] = {}
        self._allow = allow
        self._policy = policy
        self._state = state
        self._inbox = inbox
        self._strangers: set[int] = set()

    def outlet(self, conversation: str) -> Outlet:
        return TelegramOutlet(self, int(conversation.partition(":")[2]))

    async def close(self) -> None:
        await self.api.close()

    async def run(self, hub: "Hub") -> None:
        with contextlib.suppress(TelegramError):
            await self.api.once("setMyCommands", commands=_COMMANDS)
        failures = 0
        while True:
            try:
                updates = await self.api.once(
                    "getUpdates", wait=_POLL_SECONDS + 10, timeout=_POLL_SECONDS,
                    offset=self._state.telegram_offsets.get(self.api.bot_id, 0),
                    allowed_updates=["message", "callback_query"])
            except TelegramError as exc:
                if exc.code in (401, 404):
                    raise FatalSourceError("Telegram does not know this bot token") from None
                failures += 1
                delay = exc.retry_after or min(_MAX_BACKOFF, 2.0 ** (failures - 1)) * random.uniform(0.5, 1)
                if exc.code == 409:
                    delay = 30.0  # someone else is polling with this token
                log.warning("%s; trying again in %.0fs", exc, delay)
                await asyncio.sleep(delay)
                continue
            failures = 0
            if updates:
                # Before they are handled: a message lost to a crash can be
                # sent again, while one handled twice may do its work twice.
                self._state.telegram_offsets[self.api.bot_id] = updates[-1]["update_id"] + 1
                self._state.save()
            for update in updates:
                try:
                    await self._update(hub, update)
                except Exception:  # noqa: BLE001 — the next update may be fine
                    log.exception("could not handle an update")

    async def _update(self, hub: "Hub", update: dict) -> None:
        if (query := update.get("callback_query")) is not None:
            await self._pressed(query)
        elif (message := update.get("message")) is not None:
            await self._message(hub, message)

    def _allowed(self, user: dict) -> bool:
        user_id = user.get("id")
        if user_id in self._allow:
            return True
        if user_id not in self._strangers:
            self._strangers.add(user_id)
            log.warning("ignoring Telegram user %s, who is not in serve.telegram.allow", user_id)
        return False

    async def _pressed(self, query: dict) -> None:
        if not self._allowed(query.get("from") or {}):
            return
        nonce, _, index = str(query.get("data") or "").partition(":")
        question = self.questions.get(nonce)
        live = question is not None and not question.done() and index.isdigit()
        if live:
            question.set_result(int(index))
        with contextlib.suppress(TelegramError):
            await self.api.once("answerCallbackQuery", callback_query_id=query["id"],
                                text="" if live else "This question is no longer open.")

    async def _message(self, hub: "Hub", message: dict) -> None:
        chat = message["chat"]
        if chat.get("type") != "private" or not self._allowed(message.get("from") or {}):
            return
        conversation = f"{NAME}:{chat['id']}"
        outlet = self.outlet(conversation)

        def event(text: str, kind: str = "message") -> Event:
            return Event(conversation, text, outlet, self._policy, kind=kind, context=CHAT_CONTEXT)

        text = message.get("text") or message.get("caption") or ""
        command = text.split()[0].split("@")[0] if text.strip() else ""
        if command in ("/new", "/stop"):
            await hub.emit(event("", command[1:]))
            return
        if command == "/start":  # what the client sends when the chat is opened
            await outlet.send("Hello! Send a message to begin; /new starts over, /stop interrupts.")
            return
        try:
            attached = await self._attachment(message, chat["id"])
        except TelegramError as exc:
            await outlet.send(f"I could not get that file: {exc.description}")
            return
        if attached is not None:
            escaped = str(attached).replace(" ", "\\ ")
            text = f"{text}\n@{escaped}".strip()
        if not text:
            await outlet.send("I can only read text, photos and files.")
            return
        quoted = message.get("reply_to_message") or {}
        quote = quoted.get("text") or quoted.get("caption")
        if quote:
            quote = quote if len(quote) <= _MAX_QUOTE else quote[:_MAX_QUOTE] + "…"
            text = f'[replying to: "{quote}"]\n{text}'
        await hub.emit(event(text))

    async def _attachment(self, message: dict, chat_id: int) -> Path | None:
        """The photo or file of a message, saved to the inbox."""
        if photos := message.get("photo"):
            found, name = photos[-1], "photo.jpg"  # sizes come smallest first
        elif found := message.get("document"):
            name = found.get("file_name") or "file"
        else:
            return None
        if (found.get("file_size") or 0) > _MAX_DOWNLOAD:
            raise TelegramError("getFile", 0, "a bot can receive files of up to 20 MB")
        # The name is the sender's; only its harmless part becomes a path.
        safe = re.sub(r"[^\w.-]+", "_", name).lstrip(".")[-80:] or "file"
        path = self._inbox / str(chat_id) / f"{message['message_id']}-{safe}"
        await self.api.download(found["file_id"], path)
        return path
