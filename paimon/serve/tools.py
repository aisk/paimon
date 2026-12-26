"""The tools only the resident mode has. Each is bound to one conversation.

None is inherited: a subagent reports to the agent that started it, not to
the user.
"""

from datetime import datetime
from pathlib import Path
from typing import NotRequired
from zoneinfo import ZoneInfo

from pydantic import ConfigDict, with_config
from typing_extensions import TypedDict

from ..tools.base import Tool, ToolContext
from ..tools.files import resolve_path
from ..tools.result import ToolError
from .cron import CronStore, describe, parse_schedule, utcnow
from .source import Outlet

_spec = with_config(ConfigDict(use_attribute_docstrings=True))


@_spec
class MessageArgs(TypedDict):
    text: str
    """The message, in Markdown. May be empty when a file is sent."""
    path: NotRequired[str]
    """A file or picture to send along, relative to the working directory or absolute (optional)."""


def message_tool(outlet: Outlet) -> Tool:
    async def run(args: dict, cwd: Path, mode: str, ctx: ToolContext) -> str:
        text, path = args["text"].strip(), args.get("path")
        file = resolve_path(path, cwd) if path else None
        if file is not None and not file.is_file():
            raise ToolError(f"Error: no such file: {path}")
        if not text and file is None:
            raise ToolError("Error: nothing to send")
        try:
            await outlet.send(text, file)
        except Exception as exc:  # noqa: BLE001 — the model can try another way
            raise ToolError(f"Error: not sent: {exc}") from exc
        return "Sent."

    return Tool(
        # Gated like any read of ``path``: a file outside the working
        # directory is held before it is sent anywhere.
        access="read", inherited=False, params=MessageArgs, run=run,
        description=("Send the user a message now, optionally with a file or picture. What you write in "
                     "your answer reaches them anyway unless you were told otherwise, so use this for "
                     "files, or for what must arrive as a message of its own; do not repeat it."))


@_spec
class CronAddArgs(TypedDict):
    name: str
    """A short name for the job."""
    prompt: str
    """What the agent is asked to do at each run. It must be self-contained: the run knows nothing of
    this conversation. It may begin with /skill:name."""
    cron: NotRequired[str]
    """Five-field cron expression, e.g. '0 9 * * *' for every day at nine."""
    every: NotRequired[int]
    """Seconds between runs, at least 60."""
    at: NotRequired[str]
    """Run once at this ISO 8601 time, in the job's timezone unless it carries an offset."""
    delay: NotRequired[int]
    """Run once, this many seconds from now."""
    timezone: NotRequired[str]
    """IANA timezone of cron and at (optional, defaults to the user's)."""
    deliver: NotRequired[bool]
    """Send the user each run's final answer (optional, default true). With false only what the run sends
    with the message tool reaches them."""


@_spec
class CronListArgs(TypedDict):
    pass


@_spec
class CronRemoveArgs(TypedDict):
    id: str
    """The job's id, as cron_list shows it."""


def cron_tools(store: CronStore, target: str, timezone: str) -> dict[str, Tool]:
    """The tools that manage jobs. A new one reports to ``target``."""
    zone = ZoneInfo(timezone)

    def local(when: datetime | None) -> str:
        return when.astimezone(zone).isoformat(timespec="seconds") if when is not None else "never"

    def add(args: dict, cwd: Path, mode: str, ctx: ToolContext) -> str:
        now = utcnow()
        if not args["prompt"].strip():
            raise ToolError("Error: prompt is empty")
        try:
            schedule = parse_schedule(args, timezone, now)
        except ValueError as exc:
            raise ToolError(f"Error: {exc}") from None
        job = store.add(args["name"].strip() or "job", args["prompt"], schedule, target,
                        args.get("deliver", True), now)
        return f"Added job {job.id}. It is {local(now)} now; the first run is at {local(job.next_run)}."

    def show(args: dict, cwd: Path, mode: str, ctx: ToolContext) -> str:
        blocks = []
        for job in store.jobs.values():
            state = "running now" if job.running_since else f"next run {local(job.next_run)}"
            last = f", last run {local(job.last_run)} ({job.last_status})" if job.last_run else ""
            quiet = "" if job.deliver else ", final answer not sent"
            blocks.append(f"{job.id} {job.name}: {describe(job.schedule)}, {state}{last}{quiet}\n{job.prompt}")
        return "\n\n".join([f"It is {local(utcnow())} now.", *(blocks or ["There are no scheduled jobs."])])

    def remove(args: dict, cwd: Path, mode: str, ctx: ToolContext) -> str:
        if not store.remove(args["id"]):
            raise ToolError(f"Error: no job {args['id']!r}")
        return "Removed."

    return {
        "cron_add": Tool(
            # Held like a background command: the prompt goes on to run later,
            # over and over, with nobody watching.
            access="background", inherited=False, params=CronAddArgs, run=add,
            description=("Schedule work: at each run a new agent is given the prompt, in this working "
                         "directory. Give exactly one of cron, every, at and delay.")),
        "cron_list": Tool(access="none", inherited=False, params=CronListArgs, run=show,
                          description="List the scheduled jobs, with the current time."),
        "cron_remove": Tool(access="none", inherited=False, params=CronRemoveArgs, run=remove,
                            description="Delete a scheduled job. A run under way is not stopped."),
    }
