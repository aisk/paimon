"""Append-only JSONL session persistence.

Listing sessions and rendering a log work on the raw records and need nothing
of pydantic-ai, which takes about a second to import. So it is imported only by
the functions that build or parse messages, to keep ``paimon sessions`` and
``paimon log`` quick.
"""

# Deferred annotations: the ``list`` classmethod shadows the builtin in the
# class body, which would otherwise break ``list[dict]`` annotations below it.
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from datetime import datetime, timezone
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from . import lockfile
from .errors import PaimonError
from .images import content_text

if TYPE_CHECKING:
    from pydantic import TypeAdapter
    from pydantic_ai.messages import ModelMessage, ModelRequest, ToolReturnPart
    from pydantic_ai.usage import RequestUsage

# Paimon writes three kinds of user message the user never typed. Each is
# marked in its ModelRequest's metadata, under this key, as
# {"kind": <kind>, ...fields}: the metadata is persisted with the message but
# never sent to the model, so the mark is what tells them apart from the
# user's own words, while the text keeps a readable prefix for the model.
# Nothing may classify a message by that prefix: the user can type it too.
_MARK = "paimon"

# A compaction checkpoint. Its shape belongs here rather than to whatever
# decides *when* to compact: replaying a log has to rebuild it, and previews
# have to recognize it as not-a-user-message.
SUMMARY = "summary"
SUMMARY_PREFIX = ("The conversation before this point was compacted into this checkpoint "
                  "(the full history remains searchable with the search_history tool):\n\n")

# What became of an agent or a background command this session started. An
# agent's notice carries its final answer, so the model learns the result
# without anything having to interrupt the user.
JOB = "job"
JOB_PREFIX = "[job] "

# A shell command the user ran themselves with the "!" prefix, recorded so the
# model sees what they just did without a turn having to run.
SHELL = "shell"
SHELL_PREFIX = "[shell] "

SYNTHETIC_KINDS = (SUMMARY, JOB, SHELL)

# The session log format this build writes and the highest it reads. Bump it
# when a change would make older Paimons misread the log; headers without a
# version are format 1, from before the field existed. A log from a NEWER
# format refuses to resume instead of being silently misread.
#
# 2: a settled tool call is written as a ``tool_result`` record holding that
#    one slot, instead of a ``replaces`` revision of the whole tool request
#    (which made a batch of N calls cost N² results on disk). An older Paimon
#    would skip those records and replay every call as interrupted, which is
#    what the bump guards against.
SESSION_FORMAT_VERSION = 2

# The first format whose logs may hold ``tool_result`` records.
_TOOL_RESULT_FORMAT = 2


@cache
def _tool_return_adapter() -> TypeAdapter[ToolReturnPart]:
    from pydantic import TypeAdapter
    from pydantic_ai.messages import ToolReturnPart

    return TypeAdapter(ToolReturnPart)


class SessionError(PaimonError):
    """A session cannot be opened. Callers catch this to report and move on."""


class SessionBusyError(SessionError):
    """The session is already active in another process."""


class SessionIncompleteError(SessionError):
    """The session log is missing the system prompt snapshot it needs to resume."""


def _synthetic(kind: str, content: str, **fields: str) -> ModelRequest:
    from pydantic_ai.messages import ModelRequest, UserPromptPart

    return ModelRequest(parts=[UserPromptPart(content=content)],
                        metadata={_MARK: {"kind": kind, **fields}})


def _mark(message: ModelMessage | dict) -> dict:
    """The paimon mark of a message, {} when it has none.

    Takes the message itself or its persisted form, so code reading the raw
    log (previews, ``paimon log``, the history tools) asks the same question
    the same way as code holding the parsed history.
    """
    if isinstance(message, dict):
        metadata = message.get("metadata") if message.get("kind") == "request" else None
    else:
        metadata = message.metadata if getattr(message, "kind", None) == "request" else None
    mark = metadata.get(_MARK) if isinstance(metadata, dict) else None
    return mark if isinstance(mark, dict) else {}


def synthetic_kind(message: ModelMessage | dict) -> str | None:
    """SUMMARY, JOB or SHELL for a user message paimon wrote, else None.

    Previews, titles, replay, "where does a turn start" and the reviewer all
    have to tell these from what the user typed, and all ask here.
    """
    kind = _mark(message).get("kind")
    return kind if kind in SYNTHETIC_KINDS else None


def summary_message(summary: str) -> ModelRequest:
    """The synthetic user message placed at the start of compacted context."""
    return _synthetic(SUMMARY, SUMMARY_PREFIX + summary)


def job_message(summary: str) -> ModelRequest:
    """The synthetic user message carrying one job notice.

    A message of its own rather than something glued onto the user's prompt:
    the first user message is the session's title everywhere it is listed, and
    a turn assembled from several queued prompts has no single place to glue it
    onto anyway.
    """
    return _synthetic(JOB, JOB_PREFIX + summary, text=summary)


def job_text(message: ModelMessage | dict) -> str:
    """The notice a job message carries; "" for any other message."""
    mark = _mark(message)
    text = mark.get("text") if mark.get("kind") == JOB else None
    return text if isinstance(text, str) else ""


def shell_message(command: str, output: str) -> ModelRequest:
    """The synthetic user message carrying a command the user ran themselves.

    The command and its output are one user message rather than a tool call
    and its result: no model asked for this, and a tool result with no call to
    match is exactly the shape providers reject. Both are kept in the mark as
    well, so reading them back never depends on how the text was laid out.
    """
    return _synthetic(SHELL, f"{SHELL_PREFIX}$ {command}\n{output}",
                      command=command, output=output)


def shell_text(message: ModelMessage | dict) -> tuple[str, str]:
    """The (command, output) a shell message carries; empty for any other."""
    mark = _mark(message)
    if mark.get("kind") != SHELL:
        return "", ""
    command, output = mark.get("command"), mark.get("output")
    return (command if isinstance(command, str) else "",
            output if isinstance(output, str) else "")


def dump_message(message: ModelMessage) -> dict:
    """One ModelMessage as plain JSON-compatible data."""
    from pydantic_ai.messages import ModelMessagesTypeAdapter

    return ModelMessagesTypeAdapter.dump_python([message], mode="json")[0]


def load_messages(raw: list) -> list[ModelMessage]:
    from pydantic_ai.messages import ModelMessagesTypeAdapter

    return list(ModelMessagesTypeAdapter.validate_python(raw))


def _repair_orphan_tool_calls(messages: list[ModelMessage]) -> list[ModelMessage]:
    """Pair every tool call with a result, healing crash windows.

    The agent persists the assistant's tool-call response and the pre-seeded
    results as two separate appends, so a SIGKILL or power loss between them
    leaves a response whose calls have no results — a history most providers
    reject on resume. Synthesize an explicit error result for any unanswered
    call. Applied on every load and deterministic, so a repaired history
    replays the same way each time; normally the pre-seeded placeholders
    answer everything and this changes nothing.
    """
    from pydantic_ai.messages import ModelRequest, ModelResponse, RetryPromptPart, ToolCallPart, ToolReturnPart

    remaining = list(messages)
    repaired: list[ModelMessage] = []
    for index, message in enumerate(remaining):
        repaired.append(message)
        if not isinstance(message, ModelResponse):
            continue
        calls = [part for part in message.parts if isinstance(part, ToolCallPart)]
        if not calls:
            continue
        following = remaining[index + 1] if index + 1 < len(remaining) else None
        answered = set()
        if isinstance(following, ModelRequest):
            answered = {part.tool_call_id for part in following.parts
                        if isinstance(part, (ToolReturnPart, RetryPromptPart))}
        missing = [call for call in calls if call.tool_call_id not in answered]
        if not missing:
            continue
        synthesized = [
            ToolReturnPart(tool_name=call.tool_name, tool_call_id=call.tool_call_id,
                           content="Interrupted: the session ended before this tool "
                                   "call produced a result.", outcome="interrupted")
            for call in missing
        ]
        if answered:
            # The next request answers some calls of this response: complete
            # it in place instead of sending two consecutive tool requests.
            remaining[index + 1] = dataclasses.replace(
                following, parts=[*synthesized, *following.parts])
        else:
            repaired.append(ModelRequest(parts=synthesized))
    return repaired


def data_dir() -> Path:
    override = os.environ.get("PAIMON_DATA_HOME")
    if override:
        return Path(override)
    xdg_data = os.environ.get("XDG_DATA_HOME")
    if xdg_data:
        return Path(xdg_data) / "paimon"
    return Path.home() / ".local" / "share" / "paimon"


def sessions_dir() -> Path:
    return data_dir() / "sessions"


def project_key(cwd: Path) -> str:
    """The directory name under which what belongs to ``cwd`` is kept."""
    resolved = cwd.resolve()
    digest = hashlib.sha256(str(resolved).encode()).hexdigest()[:16]
    name = resolved.name or "root"
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
    return f"{safe_name}-{digest}"


def _project_dir(cwd: Path) -> Path:
    return sessions_dir() / project_key(cwd)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resume_hint(session_id: str) -> str:
    """The command that resumes a session, to print when one ends.

    An id prefix is enough for ``--resume`` to find it, and is what the
    session file itself is named after.
    """
    return f"paimon -r {session_id[:8]}"


class Session:
    """A session backed by an append-only JSONL event log."""

    def __init__(self, path: Path, session_id: str, cwd: Path, parent_id: str | None = None):
        self.path = path
        self.id = session_id
        self.cwd = cwd.resolve()
        # The id of the session that spawned this one, when it belongs to a
        # subagent. Children share the project directory with the session that
        # started them, so they are hidden from listings unless asked for.
        self.parent_id = parent_id
        # Whether this session holds the process claim on its file. Claims are
        # refcounted per process, so unlocking twice would drop one somebody
        # else has since taken; this is what makes unlock() idempotent.
        self.locked = False
        # The format the header declares, read once on the first write that
        # depends on it: the header is line 1 of an append-only file, so it
        # never changes under a session.
        self._format: int | None = None

    def lock(self) -> None:
        """Mark this session active: only one agent may run a session.

        Listing and previews never lock; the Agent locks on construction.
        Raises SessionBusyError if the session is already open, here or in
        another process.
        """
        # The process-wide lock refcounts, so it says yes to a second Agent in
        # this same process — which is exactly the case that corrupts a log:
        # two histories evolving apart while both append to one append-only
        # file replay as a single interleaved conversation.
        if lockfile.held(self.path):
            raise SessionBusyError(f"session {self.id[:8]} is already open in this window")
        if not lockfile.acquire(self.path):
            raise SessionBusyError(f"session {self.id[:8]} is already active in another process")
        self.locked = True

    def unlock(self) -> None:
        """Release this session's claim, once; the lock drops with the last holder."""
        if not self.locked:
            return
        self.locked = False
        lockfile.release(self.path)

    @classmethod
    def create(cls, cwd: Path, parent_id: str | None = None) -> "Session":
        session_id = str(uuid4())
        directory = _project_dir(cwd)
        directory.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        session = cls(directory / f"{timestamp}-{session_id[:8]}.jsonl", session_id, cwd,
                      parent_id)
        header = {"type": "session", "version": SESSION_FORMAT_VERSION, "id": session_id,
                  "cwd": str(session.cwd), "created_at": _now()}
        if parent_id:
            header["parent_id"] = parent_id
        session.append(header)
        return session

    def fork(self) -> "Session":
        """Copy this session's log into a new session with a fresh id.

        The copy keeps every line except the old header verbatim, so ``log``
        line numbers stay aligned between the two sessions.
        """
        session_id = str(uuid4())
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = self.path.parent / f"{timestamp}-{session_id[:8]}.jsonl"
        header = {"type": "session", "version": SESSION_FORMAT_VERSION, "id": session_id,
                  "cwd": str(self.cwd), "created_at": _now()}
        # A fork of a subagent's transcript is still subagent material, so it
        # inherits the parent and stays out of the listings for the same reason.
        if self.parent_id:
            header["parent_id"] = self.parent_id
        lines = [json.dumps(header, ensure_ascii=False, separators=(",", ":"))]
        with self.path.open(encoding="utf-8") as file:
            for line in file:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    record = None
                if isinstance(record, dict) and record.get("type") == "session":
                    continue
                lines.append(line.rstrip("\n"))
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, ("\n".join(lines) + "\n").encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        return Session(path, session_id, self.cwd, self.parent_id)

    @classmethod
    def list(cls, cwd: Path, include_children: bool = False) -> list["Session"]:
        """Sessions that have at least one message, newest first by mtime.

        Reads each log only far enough to see the header and a first message,
        so listing stays cheap with many long sessions.

        Sessions started by a subagent are left out by default. They share this
        project directory with the session that spawned them — the directory is
        keyed by cwd, and a subagent inherits its parent's — so an afternoon of
        parallel work would otherwise bury the user's own sessions, and
        ``paimon -c`` would resume one of them.
        """
        directory = _project_dir(cwd)
        if not directory.is_dir():
            return []
        paths = sorted(directory.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
        sessions = []
        for path in paths:
            records = cls._iter_records(path)
            header = next(records, None)
            if (header is None or header.get("type") != "session"
                    or not isinstance(header.get("id"), str)):
                continue
            parent_id = header.get("parent_id")
            parent_id = parent_id if isinstance(parent_id, str) else None
            if parent_id and not include_children:
                continue
            if any(record.get("type") == "message" for record in records):
                sessions.append(cls(path, header["id"], cwd, parent_id))
        return sessions

    @staticmethod
    def _iter_records(path: Path):
        """The log's records in order, skipping unparseable lines.

        An unreadable file yields nothing; consumers that can stop early
        (previews, listing) should iterate this instead of _read_records.
        """
        try:
            with path.open(encoding="utf-8") as file:
                for line in file:
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(record, dict):
                        yield record
        except OSError:
            return

    @staticmethod
    def _read_records(path: Path) -> list[dict]:
        return list(Session._iter_records(path))

    def entries(self) -> list[tuple[int, dict | None]]:
        """Every physical line of the log as ``(seq, record)``.

        Seq is the 1-based line number, stable because the log is append-only;
        a corrupt line stays in place as ``(seq, None)`` so numbering never
        shifts. Unlike _iter_records this raises OSError on an unreadable
        file: every caller names this specific log and wants the failure.
        """
        entries: list[tuple[int, dict | None]] = []
        with self.path.open(encoding="utf-8") as file:
            for seq, line in enumerate(file, 1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    record = None
                entries.append((seq, record if isinstance(record, dict) else None))
        return entries

    def format_version(self) -> int:
        """The log format the header declares; pre-versioning logs are 1."""
        header = next(self._iter_records(self.path), None)
        if header is None or header.get("type") != "session":
            return SESSION_FORMAT_VERSION
        version = header.get("version")
        return version if isinstance(version, int) and version > 0 else 1

    def require_supported_format(self) -> None:
        """Refuse to resume a log written in a newer format.

        Raises SessionError; reading commands (log, sessions) stay usable on
        best effort, but resuming would append records a newer Paimon then
        misreads, so that is where the door closes.
        """
        version = self.format_version()
        if version > SESSION_FORMAT_VERSION:
            raise SessionError(
                f"session {self.id[:8]} uses log format v{version}, written by a newer "
                f"Paimon; this build reads up to v{SESSION_FORMAT_VERSION}. "
                "The log was left untouched.")

    def messages(self) -> list[ModelMessage]:
        raw_messages: list[dict] = []
        positions: dict[str, int] = {}
        for record in self._iter_records(self.path):
            if record.get("type") == "tool_result":
                # One settled slot of a tool request appended earlier. A target
                # that is unknown, or behind a compaction checkpoint (whose
                # snapshot already holds the final parts), is skipped, the
                # same way a stray ``replaces`` is.
                target, index, part = record.get("of"), record.get("index"), record.get("part")
                if target in positions and isinstance(index, int) and isinstance(part, dict):
                    parts = raw_messages[positions[target]].get("parts")
                    if isinstance(parts, list) and 0 <= index < len(parts):
                        parts[index] = part
                continue
            if record.get("type") == "compaction":
                summary = record.get("summary")
                kept_messages = record.get("kept_messages")
                if isinstance(summary, str) and isinstance(kept_messages, list):
                    kept = [message for message in kept_messages if isinstance(message, dict)]
                    # The checkpoint exactly as the live history held it,
                    # timestamp and mark included, so a replay is the context
                    # the agent had. Rebuilt from the summary for a record
                    # that does not carry one.
                    checkpoint = record.get("checkpoint")
                    if not isinstance(checkpoint, dict):
                        checkpoint = dump_message(summary_message(summary))
                    raw_messages = [checkpoint, *kept]
                    # Compaction snapshots are final: later replacement records
                    # only refer to messages appended after this checkpoint.
                    positions = {}
                continue

            message = record.get("message")
            if record.get("type") != "message" or not isinstance(message, dict):
                continue
            replaced = record.get("replaces")
            if replaced in positions:
                raw_messages[positions[replaced]] = message
            else:
                if isinstance(record.get("id"), str):
                    positions[record["id"]] = len(raw_messages)
                raw_messages.append(message)
        try:
            loaded = load_messages(raw_messages)
        except Exception as exc:
            # Most likely a pydantic-ai upgrade changed the message schema:
            # surface it as the session-level condition it is, with the log
            # intact, instead of a validation traceback.
            raise SessionError(
                f"session {self.id[:8]} holds messages this Paimon cannot parse "
                f"({type(exc).__name__}); the log was left untouched") from exc
        return _repair_orphan_tool_calls(loaded)

    def system_prompt(self) -> str | None:
        """The latest system prompt snapshot stored for this session."""
        return self.system_prompt_parts()[0]

    def system_prompt_parts(self) -> tuple[str | None, str | None]:
        """(latest prompt snapshot, its user-appended suffix), None when absent."""
        content: str | None = None
        appended: str | None = None
        for record in self._iter_records(self.path):
            if record.get("type") == "system_prompt" and isinstance(record.get("content"), str):
                content = record["content"]
                raw = record.get("appended")
                appended = raw if isinstance(raw, str) and raw else None
        return content, appended

    def created_at(self) -> str | None:
        """ISO timestamp from the session header record, if present."""
        header = next(self._iter_records(self.path), None)
        if (header is not None and header.get("type") == "session"
                and isinstance(header.get("created_at"), str)):
            return header["created_at"]
        return None

    def first_user_text(self) -> str | None:
        """The first user message, for picker previews."""
        for record in self._iter_records(self.path):
            message = record.get("message")
            if record.get("type") != "message" or not isinstance(message, dict):
                continue
            if message.get("kind") != "request" or synthetic_kind(message) is not None:
                continue
            for part in message.get("parts") or []:
                if isinstance(part, dict) and part.get("part_kind") == "user-prompt":
                    content = content_text(part.get("content"))
                    if content:
                        return content
        return None

    def append_system_prompt(self, content: str, appended: str | None = None) -> None:
        """Persist a system prompt snapshot.

        ``appended`` is the user-supplied role suffix (--append-system-prompt)
        stored separately so a resume can rebuild the dynamic parts of the
        prompt (date, environment, AGENTS.md) while keeping the role intact.
        The log keeps every snapshot; ``system_prompt()`` reads the latest,
        the older ones remain as the audit trail of what each turn ran with.
        """
        record = {
            "type": "system_prompt",
            "timestamp": _now(),
            "content": content,
        }
        if appended:
            record["appended"] = appended
        self.append(record)

    def append_message(self, message: ModelMessage, replaces: str | None = None) -> str:
        record_id = str(uuid4())
        record = {"type": "message", "id": record_id, "timestamp": _now(), "message": dump_message(message)}
        if replaces:
            record["replaces"] = replaces
        self.append(record)
        return record_id

    def append_tool_result(self, request_id: str, index: int, request: ModelRequest) -> None:
        """Persist slot ``index`` of the tool request appended as ``request_id``,
        now that its call has settled.

        Only that one part is written, so a batch of N calls costs N results
        on disk rather than N revisions of all N. A log whose header predates
        the ``tool_result`` record gets a whole-request ``replaces`` revision
        instead: the header cannot be rewritten in an append-only file, and an
        older Paimon resuming that log must still read every result.
        """
        if self._format is None:
            self._format = self.format_version()
        if self._format < _TOOL_RESULT_FORMAT:
            self.append_message(request, replaces=request_id)
            return
        self.append({"type": "tool_result", "of": request_id, "index": index,
                     "timestamp": _now(),
                     "part": _tool_return_adapter().dump_python(request.parts[index], mode="json")})

    def append_meta(self, kind: str, **fields) -> None:
        """Persist a lifecycle record that is not part of the conversation.

        Used for turn outcomes (``turn_end``), retries and compaction
        failures. ``messages()`` ignores every record type it does not know,
        so these are visible to ``paimon log`` and the history tools without
        ever entering the LLM context. Fields that are None are dropped.
        """
        record = {"type": kind, "timestamp": _now()}
        record.update({key: value for key, value in fields.items() if value is not None})
        self.append(record)

    def append_compaction(self, summary: str, kept_messages: list[ModelMessage], tokens_before: int,
                          *, checkpoint: ModelRequest | None = None,
                          usage: RequestUsage | None = None) -> None:
        """Persist a checkpoint without deleting any earlier JSONL records.

        ``checkpoint`` is the summary message the compacted context opens
        with, persisted as is so every replay gives back that same message;
        built from ``summary`` when the caller holds none. ``usage`` is what
        the summary cost, kept so that a log shows whether it was read from
        the provider's cache.
        """
        checkpoint = checkpoint or summary_message(summary)
        record = {
            "type": "compaction",
            "id": str(uuid4()),
            "timestamp": _now(),
            "summary": summary,
            "checkpoint": dump_message(checkpoint),
            "kept_messages": [dump_message(message) for message in kept_messages],
            "tokens_before": tokens_before,
        }
        if usage is not None:
            record["usage"] = {name: getattr(usage, name) for name in (
                "input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens")}
        self.append(record)

    def append(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, line.encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
