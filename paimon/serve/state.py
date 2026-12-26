"""What the resident mode remembers across restarts, except for its jobs.

Kept per working directory, like the sessions it points to.
"""

import json
from pathlib import Path

from ..config import write_atomic
from ..errors import PaimonError
from ..session import Session

VERSION = 1
_MAX_NOTES = 20


class StateError(PaimonError):
    """A state file that cannot be read. Never replaced with an empty one."""


def read_state_file(path: Path) -> dict:
    """The object in ``path``, {} when there is no such file."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise StateError(f"cannot read {path}: {exc}. Fix or remove it") from exc
    if not isinstance(data, dict) or data.get("version") != VERSION:
        raise StateError(f"{path} is not in a format this version reads. Fix or remove it")
    return data


def write_state_file(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, json.dumps({"version": VERSION, **data}, indent=2, ensure_ascii=False))


class State:
    """The session each conversation is in, and how far Telegram was read."""

    def __init__(self, path: Path) -> None:
        self.path = path
        data = read_state_file(path)
        # By bot: each numbers its messages by itself, so one bot's place in
        # its queue would make another drop messages unread.
        self.telegram_offsets: dict[str, int] = data.get("telegram_offsets", {})
        self._sessions: dict[str, dict] = data.get("conversations", {})
        # Notes for conversations that were not open, oldest first.
        self._notes: dict[str, list[str]] = data.get("notes", {})

    def save(self) -> None:
        write_state_file(self.path, {"telegram_offsets": self.telegram_offsets,
                                     "conversations": self._sessions, "notes": self._notes})

    def session(self, conversation: str) -> Session | None:
        """The session the conversation was last in, if it is still there."""
        entry = self._sessions.get(conversation)
        if entry is None or not Path(entry["path"]).is_file():
            return None
        return Session(Path(entry["path"]), entry["id"], Path(entry["cwd"]))

    def bind(self, conversation: str, session: Session) -> None:
        self._sessions[conversation] = {"id": session.id, "path": str(session.path),
                                        "cwd": str(session.cwd)}
        self.save()

    def unbind(self, conversation: str) -> None:
        if self._sessions.pop(conversation, None) is not None:
            self.save()

    def add_note(self, conversation: str, text: str) -> None:
        notes = self._notes.setdefault(conversation, [])
        notes.append(text)
        del notes[:-_MAX_NOTES]
        self.save()

    def notes(self, conversation: str) -> list[str]:
        return list(self._notes.get(conversation, ()))

    def drop_notes(self, conversation: str) -> None:
        if self._notes.pop(conversation, None) is not None:
            self.save()
