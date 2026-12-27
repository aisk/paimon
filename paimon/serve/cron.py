"""Scheduled jobs: when they run, what is kept of them, and the source that starts them."""

import asyncio
import contextlib
import logging
import math
import secrets
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Callable
from zoneinfo import ZoneInfo

from cronsim import CronSim, CronSimError

from ..turns import Outcome
from .source import Event, Outlet, Policy, RunReport
from .state import StateError, read_state_file, write_state_file

if TYPE_CHECKING:
    from .hub import Hub

log = logging.getLogger(__name__)

NAME = "cron"
MIN_INTERVAL = 60
# The longest the scheduler sleeps, so a changed clock or a suspended machine
# is noticed within a minute.
_MAX_SLEEP = 60.0
_MAX_NOTE = 8_000


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ---- schedules --------------------------------------------------------------
# {"kind": "cron", "expr", "tz"}, {"kind": "every", "seconds"} or
# {"kind": "at", "time"}, as they are stored.


def parse_schedule(args: dict, default_tz: str, now: datetime) -> dict:
    """The schedule in a cron_add call. Raises ValueError with what is wrong,
    in words the model can act on."""
    given = [key for key in ("cron", "every", "at", "delay") if args.get(key) is not None]
    if len(given) != 1:
        raise ValueError("give exactly one of cron, every, at and delay")
    kind, value = given[0], args[given[0]]
    zone_name = args.get("timezone") or default_tz
    try:
        zone = ZoneInfo(zone_name)
    except (KeyError, ValueError, OSError):
        raise ValueError(f"unknown timezone {zone_name!r}; use an IANA name such as Asia/Tokyo") from None
    if kind == "cron":
        if len(value.split()) != 5:
            raise ValueError("cron needs five fields: minute hour day month weekday")
        schedule = {"kind": "cron", "expr": value, "tz": zone_name}
        try:
            next_run(schedule, now)
        except CronSimError as exc:
            raise ValueError(f"bad cron expression {value!r}: {exc}") from None
        except StopIteration:
            raise ValueError(f"{value!r} never comes") from None
        return schedule
    if kind == "every":
        if value < MIN_INTERVAL:
            raise ValueError(f"every must be at least {MIN_INTERVAL} seconds")
        return {"kind": "every", "seconds": value}
    if kind == "delay":
        if value < 1:
            raise ValueError("delay must be at least 1 second")
        when = now + timedelta(seconds=value)
    else:
        try:
            when = datetime.fromisoformat(value)
        except ValueError:
            raise ValueError(f"at must be an ISO 8601 time, not {value!r}") from None
        if when.tzinfo is None:
            when = when.replace(tzinfo=zone)
        if when <= now:
            raise ValueError(f"{value} is in the past; it is {now.astimezone(zone).isoformat(timespec='seconds')}")
    return {"kind": "at", "time": when.astimezone(timezone.utc).isoformat()}


def next_run(schedule: dict, after: datetime, due: datetime | None = None) -> datetime | None:
    """The first time after ``after``, None when there is none left.

    ``due`` is the run being replaced: an interval keeps counting from it, so
    a late run does not shift the ones that follow.
    """
    if schedule["kind"] == "cron":
        # On the zone's own clock: a time the clocks skip in spring runs right
        # after the jump, and one they repeat in autumn runs once.
        local = after.astimezone(ZoneInfo(schedule["tz"]))
        return next(CronSim(schedule["expr"], local)).astimezone(timezone.utc)
    if schedule["kind"] == "every":
        seconds = schedule["seconds"]
        start = due or after
        steps = max(1, math.floor((after - start).total_seconds() / seconds) + 1)
        return start + timedelta(seconds=steps * seconds)
    when = datetime.fromisoformat(schedule["time"])
    return when if when > after else None


def describe(schedule: dict) -> str:
    if schedule["kind"] == "cron":
        return f"cron {schedule['expr']} ({schedule['tz']})"
    if schedule["kind"] == "every":
        return f"every {schedule['seconds']}s"
    return "once"


# ---- jobs -------------------------------------------------------------------


@dataclass
class Job:
    id: str
    name: str
    prompt: str
    schedule: dict
    # The conversation it reports to.
    target: str
    # Whether the final answer is sent there, or only what the job sends itself.
    deliver: bool
    next_run: datetime | None
    # Set while it runs, so a run cut short by a crash is known afterwards.
    running_since: datetime | None = None
    last_run: datetime | None = None
    last_status: str | None = None


_TIMES = ("next_run", "running_since", "last_run")


def _load_job(data: dict) -> Job:
    times = {key: datetime.fromisoformat(data[key]) if data.get(key) else None for key in _TIMES}
    return Job(**{**data, **times})


class CronStore:
    """The jobs, on disk after every change."""

    def __init__(self, path: Path) -> None:
        self.path = path
        try:
            self.jobs = {job["id"]: _load_job(job) for job in read_state_file(path).get("jobs", [])}
        except (KeyError, TypeError, ValueError) as exc:
            raise StateError(f"{path} holds a job that cannot be read ({exc}). Fix or remove it") from exc
        # Set when the scheduler should look again.
        self.changed = asyncio.Event()

    def _save(self) -> None:
        def plain(job: Job) -> dict:
            data = asdict(job)
            return {**data, **{key: data[key].isoformat() if data[key] else None for key in _TIMES}}

        write_state_file(self.path, {"jobs": [plain(job) for job in self.jobs.values()]})
        self.changed.set()

    def add(self, name: str, prompt: str, schedule: dict, target: str, deliver: bool,
            now: datetime) -> Job:
        job = Job(secrets.token_hex(3), name, prompt, schedule, target, deliver,
                  next_run(schedule, now))
        self.jobs[job.id] = job
        self._save()
        return job

    def remove(self, job_id: str) -> bool:
        if self.jobs.pop(job_id, None) is None:
            return False
        self._save()
        return True

    def due(self, now: datetime) -> list[Job]:
        jobs = [job for job in self.jobs.values() if job.next_run is not None and job.next_run <= now]
        return sorted(jobs, key=lambda job: job.next_run)

    def begin(self, job: Job, now: datetime) -> None:
        """Record a run before it starts, and when the next one is.

        In this order a crash can cost a run but never repeat one, and the
        fires missed while the process was down come to a single late run.
        """
        job.next_run = next_run(job.schedule, now, job.next_run)
        job.running_since = now
        self._save()

    def skip(self, job: Job, now: datetime) -> None:
        job.next_run = next_run(job.schedule, now, job.next_run)
        self._save()

    def finish(self, job: Job, status: str, now: datetime) -> None:
        job.running_since = None
        job.last_run, job.last_status = now, status
        if job.next_run is None:  # it was to run once
            self.jobs.pop(job.id, None)
        self._save()

    def recover(self, now: datetime) -> list[Job]:
        """Close the runs a crash cut short, and return their jobs."""
        cut = [job for job in self.jobs.values() if job.running_since is not None]
        for job in cut:
            self.finish(job, "interrupted", now)
        return cut


# ---- the source -------------------------------------------------------------


class CronSource:
    """Starts jobs when they are due, each run in a session of its own.

    Not in the conversation it reports to: that would hold the chat up, fill
    its context with the job's tool output, and put questions to a user who is
    not there. What a run sent is left there as a note instead, so a reply to
    it finds the agent informed.
    """

    name = NAME

    def __init__(self, store: CronStore, mode: str, clock: Callable[[], datetime] = utcnow) -> None:
        self.store = store
        self._mode = mode
        self._clock = clock
        self._recovered = False

    def outlet(self, conversation: str) -> Outlet:
        raise ValueError("a scheduled job has no user to send to")

    async def close(self) -> None:
        pass

    async def run(self, hub: "Hub") -> None:
        # Once per process: run is called again after a failure, when what is
        # marked as running may well be running.
        if not self._recovered:
            self._recovered = True
            for job in self.store.recover(self._clock()):
                await self._tell(hub, job, "was interrupted when Paimon stopped, and was not run again.")
        while True:
            self.store.changed.clear()
            now = self._clock()
            for job in self.store.due(now):
                if job.running_since is not None:
                    log.warning("job %s is still running, its next run is skipped", job.id)
                    self.store.skip(job, now)
                    continue
                due = job.next_run
                self.store.begin(job, now)
                try:
                    event = self._event(hub, job, due, now)
                except ValueError as exc:  # its target is nowhere this process can send
                    log.error("job %s: could not run: %s", job.id, exc)
                    self.store.finish(job, "failed", now)
                    continue
                await hub.emit(event)
            self.store.changed.clear()
            waits = [(job.next_run - self._clock()).total_seconds()
                     for job in self.store.jobs.values() if job.next_run is not None]
            # Not wait_for: on Python 3.11 it swallows a cancellation that comes
            # just as the jobs change, and the scheduler would never stop.
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(max(0.0, min([_MAX_SLEEP, *waits]))):
                    await self.store.changed.wait()

    def _event(self, hub: "Hub", job: Job, due: datetime, now: datetime) -> Event:
        async def done(report: RunReport) -> None:
            await self._done(hub, job, report)

        delivery = ("Your final answer is sent to the user as a message, so make it the report itself "
                    "and do not send it with the message tool as well."
                    if job.deliver else
                    "Your final answer is not sent to anyone; what the user should see goes through the "
                    "message tool.")
        context = (f'You are running the scheduled job "{job.name}" ({job.id}). It was due at '
                   f"{due.astimezone().isoformat(timespec='seconds')} and it is now "
                   f"{now.astimezone().isoformat(timespec='seconds')}. Nobody is watching and nobody can "
                   f"answer a question or approve anything. {delivery}")
        return Event(f"{NAME}:{job.id}", job.prompt, hub.outlet(job.target),
                     Policy(self._mode, interactive=False, relay="final" if job.deliver else "none",
                            ephemeral=True),
                     context=context, done=done)

    async def _done(self, hub: "Hub", job: Job, report: RunReport) -> None:
        self.store.finish(job, report.result.outcome.value, self._clock())
        if report.sent:
            text = "\n\n".join(report.sent)
            if len(text) > _MAX_NOTE:
                text = f"{text[:_MAX_NOTE]}\n[cut; the whole run: paimon log {report.session_id[:8]}]"
            hub.note(job.target, f'the scheduled job "{job.name}" ({job.id}) sent the user this:\n{text}')
        if report.result.outcome is Outcome.FAILED:
            await self._tell(hub, job, f"failed: {report.result.error}")
        elif report.result.outcome is Outcome.INTERRUPTED:
            await self._tell(hub, job, "was interrupted because Paimon is stopping.")

    async def _tell(self, hub: "Hub", job: Job, what: str) -> None:
        text = f'Scheduled job "{job.name}" {what}'
        try:
            await hub.outlet(job.target).send(text)
            hub.note(job.target, f"the user was sent this about job {job.id}:\n{text}")
        except Exception as exc:  # noqa: BLE001 — the job's own record still has it
            log.error("job %s: could not report: %s", job.id, exc)
