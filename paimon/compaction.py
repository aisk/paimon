"""Small, loss-tolerant context compaction helpers.

The session log remains append-only.  Compaction only changes the list of
messages sent to the model: old messages become a checkpoint summary while a
recent suffix is kept verbatim.
"""

import asyncio
import json
import weakref
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from genai_prices.data_snapshot import get_snapshot
from pydantic_ai.exceptions import ModelEmptyResponseError, ModelHTTPError
from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model
from pydantic_ai.usage import RequestUsage

from . import retry
from .errors import PaimonError
from .images import IMAGE_TOKENS, content_text, replace_images
from .llm import request_once, request_settings, response_text
from .session import summary_message


class CompactionError(PaimonError):
    """A checkpoint could not be made. The context is left as it was."""


# Characters kept of a tool result, and of each text among a call's arguments,
# where the summary is asked for over the conversation as text.
_TOOL_TEXT_LIMIT = 2_000

# Room a summary request leaves in the window for the answer, thinking
# included. Not sent as a cap: a thinking model would spend it before the first
# word, and a summary cut short is refused.
_SUMMARY_ROOM = 8_192

# Further room kept free in the window, for estimates that run low.
_SUMMARY_SLACK = 2_000

# Input bound for the summary request when the model's window is unknown.
_DEFAULT_SUMMARY_INPUT_TOKENS = 60_000

# How many compactions may be in flight at once. Every agent in the process
# shares one event loop, and compaction is the largest request any of them
# sends: without a ceiling, eight panes filling up together fire eight
# whole-history requests at the provider at the same moment, which is exactly
# when a rate limit is least affordable (three failures and compaction is off
# for the rest of that turn).
_MAX_CONCURRENT_COMPACTIONS = 3

# Keyed by event loop: an asyncio primitive binds to the loop that first blocks
# on it, and the test suite runs a fresh loop per test.
_slots: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _slot() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    semaphore = _slots.get(loop)
    if semaphore is None:
        semaphore = _slots[loop] = asyncio.Semaphore(_MAX_CONCURRENT_COMPACTIONS)
    return semaphore


@dataclass
class CompactionResult:
    summary: str
    kept_messages: list[ModelMessage]
    tokens_before: int
    tokens_after: int
    # What asking for the summary cost, a first request that brought none
    # included.
    usage: RequestUsage | None = None
    # The summary message the new context opens with. Built once, so the
    # context that is measured, the one that becomes the history and the one
    # the log persists all open with the very same message, timestamp included.
    checkpoint: ModelRequest = field(init=False)

    def __post_init__(self) -> None:
        self.checkpoint = summary_message(self.summary)

    @property
    def messages(self) -> list[ModelMessage]:
        """The context that replaces the old one: checkpoint plus recent tail."""
        return [self.checkpoint, *self.kept_messages]


def _window_by_name(model_name: str) -> int | None:
    """The window genai-prices records for this model name under any provider.

    pydantic-ai matches on the provider as well, which misses a known model
    served from an endpoint it does not recognize: a proxy, a local gateway.
    """
    try:
        _, info = get_snapshot().find_provider_model(model_name, None, None, None)
    except LookupError:
        return None
    return info.context_window


def context_window(model: Model | None, fallback: int | None = None) -> int | None:
    """The window to compact against: what is on record, else the fallback.

    The record is pydantic-ai's own profile for the model, filled from
    genai-prices.  The fallback is one number for the whole config, so it
    only stands in for a model the record does not know: agents on different
    models share a config, and a known model must keep its own window.  None
    means the window is unknown, which disables auto-compaction; callers
    surface that state rather than let it look like compaction is working.
    """
    known = model is not None and (model.context_window or _window_by_name(model.model_name))
    if known:
        return known
    return fallback if fallback and fallback > 0 else None


def count_tokens(messages: list[ModelMessage], tool_schemas: list[dict] | None = None,
                 system_prompt: str | None = None) -> int:
    """Approximate context tokens as serialized UTF-8 bytes / 4.

    Bytes rather than characters: CJK text runs about one token per
    character, and at three UTF-8 bytes each the byte count keeps the
    estimate close where a character count would be several times too low.
    The estimate must cover everything a request actually sends, so the
    system prompt (absent from the history) is counted here too.
    """
    raw = ModelMessagesTypeAdapter.dump_python(messages, mode="json")
    # Metadata is never sent (a "!" run keeps its output there a second time),
    # so it is no part of the context. The dump is already a copy.
    for message in raw:
        message.pop("metadata", None)
        for part in message.get("parts") or []:
            part.pop("metadata", None)
            # An image costs what its pixels do, not what its base64 weighs.
            if isinstance(part.get("content"), list):
                part["content"] = replace_images(part["content"], "x" * IMAGE_TOKENS * 4)
    payload = json.dumps(raw, ensure_ascii=False)
    if tool_schemas:
        payload += json.dumps(tool_schemas, ensure_ascii=False, default=str)
    if system_prompt:
        payload += system_prompt
    return max(1, (len(payload.encode("utf-8")) + 3) // 4)


def should_compact(tokens: int, window: int | None, reserve_tokens: int) -> bool:
    return window is not None and tokens > window - reserve_tokens


def _is_tool_return(message: ModelMessage) -> bool:
    return isinstance(message, ModelRequest) and any(
        isinstance(part, ToolReturnPart) for part in message.parts
    )


def find_cut_index(messages: list[ModelMessage], keep_recent_tokens: int) -> int:
    """Find the first recent message to retain.

    The walk is intentionally approximate.  A tool-return request is never used
    as a boundary, so a model response stays attached to all of its results.
    """
    accumulated = 0
    for index in range(len(messages) - 1, -1, -1):
        accumulated += count_tokens([messages[index]])
        if accumulated < keep_recent_tokens:
            continue

        cut = index
        while cut > 0 and _is_tool_return(messages[cut]):
            cut -= 1
        return cut
    return 0


def _clip(text: str) -> str:
    if len(text) <= _TOOL_TEXT_LIMIT:
        return text
    return f"{text[:_TOOL_TEXT_LIMIT]}\n[{len(text) - _TOOL_TEXT_LIMIT} more characters left out of this summary request]"


def _clip_args(args: object) -> object:
    """A call's arguments with each long text in them cut: a file's content
    goes, the path beside it stays."""
    if isinstance(args, str):
        return _clip(args)
    if isinstance(args, dict):
        return {key: _clip_args(value) for key, value in args.items()}
    if isinstance(args, list):
        return [_clip_args(value) for value in args]
    return args


def _call_args(args: object) -> object:
    """The arguments as the model gave them, parsed where they are JSON."""
    if isinstance(args, str):
        try:
            return json.loads(args)
        except json.JSONDecodeError:
            pass
    return args


def _entry(label: str, text: str) -> str:
    """One entry of the conversation as text. Its further lines are indented,
    so that a tool result with "[User]:" in it is not read as the user."""
    return f"[{label}]: " + text.replace("\n", "\n  ")


def _serialize_messages(messages: list[ModelMessage]) -> str:
    """The conversation as text for the summary prompt, an entry per part, with
    reasoning dropped and long tool arguments and results cut.

    Only what the model was sent is in it: a part's metadata is paimon's own
    bookkeeping (a "!" run's output again, in full, a script's nested calls).
    """
    entries: list[str] = []
    for message in messages:
        for part in message.parts:
            if isinstance(part, ThinkingPart):
                continue
            if isinstance(part, ToolCallPart):
                args = json.dumps(_clip_args(_call_args(part.args)), ensure_ascii=False)
                entries.append(_entry("Tool call", f"{part.tool_name} {args}"))
                continue
            text = content_text(replace_images(getattr(part, "content", None), "[image]"))
            if isinstance(part, ToolReturnPart):
                outcome = "" if part.outcome == "success" else f", {part.outcome}"
                entries.append(_entry(f"Result of {part.tool_name}{outcome}", _clip(text)))
            elif text:
                entries.append(_entry("Assistant" if isinstance(message, ModelResponse) else "User", text))
    return "\n".join(entries)


def _room(window: int) -> int:
    """Tokens of the window a summary request leaves free, less on a small one."""
    return min(_SUMMARY_ROOM, window // 4) + _SUMMARY_SLACK


def _bounded(serialized: str, window: int | None) -> str:
    """Fit the serialized conversation into the summary request's own window.

    The compaction request must never itself overflow — it is what runs when
    the context is already too big. Keep the head (the goal, the constraints)
    and the tail (recent work) and elide the middle, cut between lines.
    """
    budget_tokens = (window - _room(window) if window
                     else _DEFAULT_SUMMARY_INPUT_TOKENS)
    budget_bytes = max(8_000, budget_tokens * 4)
    byte_length = len(serialized.encode("utf-8"))
    if byte_length <= budget_bytes:
        return serialized
    # Slicing below works on characters, so scale the byte budget by the
    # text's average character width. The budget already carries a
    # 2000-token slack, which absorbs head and tail being wider than the
    # average.
    budget_chars = budget_bytes * len(serialized) // byte_length
    head = serialized[: budget_chars // 4]
    if "\n" in head:
        head = head[: head.rfind("\n")]
    tail = serialized[-(budget_chars - len(head)):]
    cut = tail.find("\n")
    if cut != -1:
        tail = tail[cut + 1:]
    omitted = len(serialized) - len(head) - len(tail)
    return (f"{head}\n[... roughly {omitted} characters from the middle of the "
            f"conversation omitted so this summary request fits the model ...]\n{tail}")


# What a checkpoint must hold, however it is asked for.
_CHECKPOINT = """Be concise, but preserve exact
file paths, commands, errors, user requirements, completed work, and the next steps.

Use these sections:
## Goal
## Constraints
## Progress
## Key Decisions
## Next Steps
## Critical Context"""

# Asked at the end of the conversation itself. Marked so the model answers it
# rather than taking it for the user's next instruction. Tools are ruled out in
# words: they have to stay declared for the prefix to match the cache, and a
# tool_choice against them costs the cache on some providers (Anthropic) and
# is not accepted by others (Z.AI).
CHECKPOINT_PROMPT = f"""[checkpoint] The context is about to be compacted. Summarize the conversation
above as a checkpoint for another model, which will continue the work without seeing it.
Do not continue the conversation or answer its questions, and do not call any tool:
reply with the checkpoint as plain text and nothing else.

{_CHECKPOINT}"""

# Puts a question to the model after a leading part of the conversation, sent
# just as a turn sends it (see Agent._ask_after).
AskAfterFn = Callable[[list[ModelMessage], ModelRequest], Awaitable[ModelResponse]]


async def compact(
    messages: list[ModelMessage],
    *,
    model: Model,
    keep_recent_tokens: int,
    tokens_before: int,
    ask: AskAfterFn | None = None,
    tool_schemas: list[dict] | None = None,
    system_prompt: str | None = None,
    window: int | None = None,
) -> CompactionResult | None:
    """Summarize the old prefix and return a new effective context.

    The summary is asked for through ``ask``, as one more message after the
    old prefix, which the provider has cached from the turns before. Where
    that does not fit or gets no summary, or ``ask`` is None because nothing
    is cached, the prefix is serialized into a request of its own: smaller,
    since long tool arguments and results are cut, and bounded by ``window`` (see
    ``_bounded``; when None a conservative default applies).

    Finding the cut, measuring and serializing the prefix walk the whole
    history, so they run off the event loop, as Agent.count_context_tokens
    does, on a snapshot the loop can keep appending to meanwhile.
    """
    messages = list(messages)
    cut, prefix_tokens = await asyncio.to_thread(
        _split, messages, keep_recent_tokens, tokens_before, tool_schemas, system_prompt)
    if cut <= 0:
        return None
    old = messages[:cut]

    async with _slot():
        summary, usage = "", RequestUsage()
        if ask is not None and _fits(prefix_tokens, window):
            summary = await _summarize_in_place(ask, old, usage)
        if not summary:
            summary = await _summarize_serialized(model, old, window, usage)
    if not summary:
        raise CompactionError("Context compaction returned an empty summary")
    result = CompactionResult(summary, messages[cut:], tokens_before, tokens_after=0, usage=usage)
    result.tokens_after = await asyncio.to_thread(
        count_tokens, result.messages, tool_schemas, system_prompt)
    return result


def _split(messages: list[ModelMessage], keep_recent_tokens: int, tokens_before: int,
           tool_schemas: list[dict] | None, system_prompt: str | None) -> tuple[int, int]:
    """(where the kept suffix starts, the tokens of a request that sends only
    what is before it).

    ``tokens_before`` is mostly the provider's own count, and the estimate
    runs high on the JSON around each message. So the estimate only says which
    share of the context the prefix is: taken as it is, it would find most
    prefixes too large just when the context is full.
    """
    cut = find_cut_index(messages, keep_recent_tokens)
    if cut <= 0:
        return 0, 0
    prefix = count_tokens(messages[:cut], tool_schemas, system_prompt)
    return cut, tokens_before * prefix // (prefix + count_tokens(messages[cut:]))


def _fits(prefix_tokens: int, window: int | None) -> bool:
    """Whether the prefix leaves room for a summary. With no window on record
    the provider is left to say: a refused request is not charged."""
    return window is None or prefix_tokens <= window - _room(window)


async def _summarize_in_place(ask: AskAfterFn, old: list[ModelMessage], usage: RequestUsage) -> str:
    """The checkpoint as the model's next answer in the conversation, "" when
    it has to be asked for the other way. What it cost is added to ``usage``.

    Its length is not capped, a cap being a setting no turn sends. A failure
    that is not about what was sent (credentials, rate limit, network) raises,
    since the serialized request would only meet it again.
    """
    try:
        response = await ask(old, ModelRequest(parts=[UserPromptPart(content=CHECKPOINT_PROMPT)]))
    except ModelEmptyResponseError:
        return ""
    except ModelHTTPError as exc:
        if retry.is_context_overflow(exc) or retry.is_rejection(exc):
            return ""
        raise
    usage.incr(response.usage)
    # Text beside a tool call announces the call; it is no checkpoint. Nor is
    # one that stops halfway: what it left out would be lost for good.
    if response.tool_calls or response.finish_reason == "length":
        return ""
    return response_text(response).strip()


async def _summarize_serialized(model: Model, old: list[ModelMessage], window: int | None,
                                usage: RequestUsage) -> str:
    """The checkpoint asked for in a request of its own, over the prefix as
    text, cut to what the window takes. What it cost is added to ``usage``."""
    conversation = await asyncio.to_thread(lambda: _bounded(_serialize_messages(old), window))
    prompt = f"""Summarize this coding-agent conversation as a checkpoint for another model.
Do not continue the conversation or answer its questions. {_CHECKPOINT}

<conversation>
{conversation}
</conversation>"""
    response = await request_once(
        model,
        [ModelRequest(parts=[
            SystemPromptPart(content="You create context checkpoint summaries for an AI coding agent."),
            UserPromptPart(content=prompt),
        ])],
        request_settings(model),
    )
    usage.incr(response.usage)
    if response.finish_reason == "length":
        raise CompactionError("The context summary was cut off at the model's output limit")
    return response_text(response).strip()
