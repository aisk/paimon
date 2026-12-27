"""Machine-facing subcommands: probe and provision without opening the UI.

These exist so another program (a shell script, a calling code agent) can
check whether Paimon is ready and log it in non-interactively. Apart from
``serve``, which hands over to paimon.serve, nothing here talks to the network: ``status`` constructs the configured model offline to
prove the provider SDK and its credentials resolve, ``login`` and ``model``
validate shape and persist, the first real turn is what proves the credentials
work.

Exit codes: ``status`` exits 0 when the configured model is constructible
with resolvable credentials and 1 when not;
``login`` and ``model`` exit 0 on success and 1 on any refusal, with the
reason on stderr;
``log`` exits 0 on success and 1 when the session cannot be found.
``serve`` runs until it is stopped; see paimon.serve.main.

paimon.llm brings in pydantic-ai, which takes about a second, so only the
commands that look at a provider import it, and do so when they run.
"""

import argparse
import json
import os
import sys
from importlib import metadata
from pathlib import Path

from .config import UNSET, Config, config_path
from .errors import PaimonError
from .logtext import render_record, settled_parts, superseded_seqs
from .session import Session, synthetic_kind


def resolve_session(prefix: str) -> Session:
    """The unique session of the current directory matching the id prefix.

    Subagent sessions are included here and nowhere else: naming an id is
    deliberate, while everything that picks a session on the user's behalf
    (--continue, the listings, the picker) must not land on one.
    """
    matches = [session for session in Session.list(Path.cwd(), include_children=True)
               if session.id.startswith(prefix)]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ValueError(f"no session matching '{prefix}' in this directory")
    raise ValueError(f"ambiguous session id '{prefix}' ({len(matches)} matches)")


def latest_session() -> Session:
    sessions = Session.list(Path.cwd())
    if not sessions:
        raise ValueError("no session in this directory")
    return sessions[0]


def version() -> str:
    try:
        return metadata.version("paimon")
    except metadata.PackageNotFoundError:
        return "unknown"


def _ready_error(config: Config) -> str | None:
    """Why the configured model cannot be constructed, or None when it can.

    Construction is offline: it resolves the provider SDK and its credentials
    (stored or environment variables) without sending a request, so a missing
    key is caught here instead of mid-turn. The credential values themselves
    never appear in the message.
    """
    from .llm import build_model

    api_base, api_key = config.provider_auth()
    try:
        build_model(config.model, api_base=api_base, api_key=api_key)
    except Exception as exc:
        return str(exc)
    return None


def status(argv: list) -> int:
    """Report whether Paimon is ready to run, without creating anything."""
    parser = argparse.ArgumentParser(
        prog="paimon status",
        description="Show login state and configuration. Exits 0 when the "
                    "configured model can be constructed with resolvable "
                    "credentials, 1 when login or credentials are still needed.",
    )
    parser.add_argument("--json", action="store_true", help="one JSON object on stdout")
    args = parser.parse_args(argv)

    try:
        config = Config.load()
    except PaimonError as exc:
        print(f"paimon: {exc}", file=sys.stderr)
        return 1
    from .llm import KILO_PROVIDER, LOGIN_PROVIDERS, signed_in_plans

    configured = bool(config.model)
    error = _ready_error(config) if configured else "no model configured"
    ready = error is None
    api_base, api_key = config.provider_auth()
    providers = list(dict.fromkeys([*config.providers, *signed_in_plans()]))
    if args.json:
        # The api_key itself is deliberately absent: status output is meant
        # to be pasted into logs and other agents' contexts.
        print(json.dumps({
            "version": version(),
            "configured": configured,
            "ready": ready,
            "error": error,
            "model": config.model,
            "api_base": api_base,
            "api_key_set": bool(api_key),
            "providers": providers,
            "safe_commands": config.safe_commands,
            "config_path": str(config_path()),
            "sessions_here": len(Session.list(Path.cwd())),
        }, ensure_ascii=False))
    elif configured:
        provider = config.model.replace("/", ":", 1).partition(":")[0]
        if provider in LOGIN_PROVIDERS:
            key_note = f"{LOGIN_PROVIDERS[provider]} plan"
        else:
            key_note = "api key set" if api_key else (
                "free models only" if provider == KILO_PROVIDER else "no api key stored")
        print(f"paimon {version()}")
        print(f"model: {config.model} ({key_note})")
        if api_base:
            print(f"api base: {api_base}")
        if providers:
            print(f"logged in: {', '.join(providers)}")
        if not config.safe_commands:
            print("safe read-only commands: off (strict)")
        print(f"config: {config_path()}")
        print(f"sessions here: {len(Session.list(Path.cwd()))}")
        if not ready:
            print(f"not ready: {error}")
    elif providers:
        print(f"paimon {version()}")
        print(f"logged in: {', '.join(providers)}")
        print("no model selected, run 'paimon model provider:name'")
    else:
        print(f"paimon {version()}")
        print("not logged in — run 'paimon' for interactive setup, or "
              "'paimon login --model provider:name --api-key-env VAR'")
    return 0 if ready else 1


def _read_api_key(args: argparse.Namespace) -> str | None:
    """The key named by the flags, or None when no key flag was passed.

    Raises ValueError with the reason when a flag was passed but yields
    nothing — an empty key silently stored would fail much later, mid-turn.
    """
    if args.api_key_env:
        key = os.environ.get(args.api_key_env, "").strip()
        if not key:
            raise ValueError(f"environment variable {args.api_key_env} is unset or empty")
        return key
    if args.api_key_stdin:
        key = sys.stdin.read().strip()
        if not key:
            raise ValueError("no api key arrived on stdin")
        return key
    return None


def _accept_notice(provider: str, accepted: bool) -> bool:
    """Show the risk a plan's sign-in carries and have it accepted first.

    A plan with no NOTICE needs nothing. With no terminal to answer on, only
    --accept-risk lets the sign-in go ahead: a script must not take the risk
    by default just because nobody could be asked.
    """
    import importlib

    notice = getattr(importlib.import_module(f".{provider}", __package__), "NOTICE", None)
    if not notice:
        return True
    print(f"paimon: {notice}\n", file=sys.stderr)
    if accepted:
        return True
    if not sys.stdin.isatty():
        print("paimon: nothing to confirm this on, pass --accept-risk to sign in anyway", file=sys.stderr)
        return False
    print("Sign in anyway? [y/N] ", end="", file=sys.stderr, flush=True)
    if sys.stdin.readline().strip().lower() in ("y", "yes"):
        return True
    print("paimon: sign-in cancelled", file=sys.stderr)
    return False


def _browser_login(provider: str) -> None:
    """Sign in to a plan from a terminal: print the address, wait for the
    browser to come back, or for the redirect URL pasted on stdin."""
    import asyncio
    import importlib
    import threading

    from .llm import LOGIN_PROVIDERS

    plan = importlib.import_module(f".{provider}", __package__)

    def show_url(url: str) -> None:
        print(f"Open this address to sign in with {LOGIN_PROVIDERS[provider]}:\n\n{url}\n", file=sys.stderr)
        if sys.stdin.isatty():
            print(f"If the browser cannot reach this machine, paste the final "
                  f"redirect URL ({plan.REDIRECT_URI}...) here.", file=sys.stderr)
        plan.open_browser(url)

    async def run() -> None:
        pasted = None
        if sys.stdin.isatty():
            loop = asyncio.get_running_loop()
            pasted = loop.create_future()

            def read_line() -> None:
                line = sys.stdin.readline()
                if line.strip():
                    loop.call_soon_threadsafe(
                        lambda: pasted.done() or pasted.set_result(line))

            # A daemon thread: a read still blocked on stdin when the browser
            # callback wins must not keep the process alive.
            threading.Thread(target=read_line, daemon=True).start()
        await plan.login(show_url, pasted)

    asyncio.run(run())


def login(argv: list) -> int:
    """Store a provider's credentials from flags instead of the interactive flow.

    The key is never taken on the command line — argv is visible to every
    process on the machine. Fields not passed keep their current values.
    """
    parser = argparse.ArgumentParser(
        prog="paimon login",
        description="Log in to a provider without the UI. Fields not passed keep their "
                    "current values. 'paimon model' picks the model to run on.",
    )
    parser.add_argument("provider", nargs="?", metavar="PROVIDER",
                        help="provider to log in to, e.g. 'zai'")
    parser.add_argument("--model", metavar="PROVIDER:NAME",
                        help="in place of PROVIDER: log in to this model's provider and "
                             "make it the default model, e.g. 'zai:glm-4.7'")
    parser.add_argument("--api-base", metavar="URL",
                        help="endpoint override for the provider (pass '' to clear a stored one)")
    key_source = parser.add_mutually_exclusive_group()
    key_source.add_argument("--api-key-env", metavar="VAR",
                            help="read the API key from this environment variable")
    key_source.add_argument("--api-key-stdin", action="store_true",
                            help="read the API key from stdin")
    parser.add_argument("--force", action="store_true",
                        help="set an unreadable config aside and log in fresh")
    parser.add_argument("--accept-risk", action="store_true",
                        help="sign in to a plan whose provider does not support it (antigravity) "
                             "without being asked to confirm")
    args = parser.parse_args(argv)
    from .llm import LOGIN_PROVIDERS, require_provider, split_model_string

    try:
        if bool(args.provider) == bool(args.model):
            raise ValueError("name the provider to log in to, or pass --model provider:name "
                             "to make that model the default as well")
        provider = args.provider or split_model_string(args.model)[0]
        require_provider(provider)
        api_key = _read_api_key(args)
        nothing_passed = args.api_base is None and api_key is None
        if provider in LOGIN_PROVIDERS and not nothing_passed:
            raise ValueError(f"{provider} signs in through the browser and takes no api base or key")
        if provider not in LOGIN_PROVIDERS and args.provider and nothing_passed:
            raise ValueError(
                f"nothing to store for {provider}: pass --api-key-env, --api-key-stdin or --api-base. "
                f"A key the provider reads from its own environment variable needs no login, "
                f"'paimon model {provider}:name' selects it")
    except ValueError as exc:
        print(f"paimon: {exc}", file=sys.stderr)
        return 1
    # Before the config is touched: a declined sign-in leaves everything as it was.
    if provider in LOGIN_PROVIDERS and not _accept_notice(provider, args.accept_risk):
        return 1

    try:
        config = Config.load()
    except PaimonError as exc:
        # The only recovery path the CLI offers for a damaged config: without
        # it the file can only be repaired by hand, since every command
        # (deliberately) refuses to touch it.
        if not args.force:
            print(f"paimon: {exc}", file=sys.stderr)
            print("paimon: pass --force to set the unreadable config aside and log in fresh. "
                  "Every stored key and login goes with it", file=sys.stderr)
            return 1
        # Kept rather than deleted: it holds every provider's key and the
        # browser logins, which a hand repair can still get back.
        path = config_path()
        aside = path.with_name(path.name + ".broken")
        try:
            path.replace(aside)
        except FileNotFoundError:
            pass
        except OSError as replace_exc:
            print(f"paimon: cannot set {path} aside: {replace_exc}", file=sys.stderr)
            return 1
        else:
            print(f"paimon: the unreadable config was kept as {aside}", file=sys.stderr)
        config = Config()
    try:
        if provider in LOGIN_PROVIDERS:
            _browser_login(provider)
        config.save(
            model=args.model or UNSET,
            provider=provider,
            # An absent flag keeps the stored value; only an explicit '' clears it.
            api_base=args.api_base if args.api_base is not None else UNSET,
            api_key=api_key if api_key is not None else UNSET,
        )
    except PaimonError as exc:
        print(f"paimon: {exc}", file=sys.stderr)
        return 1
    print(f"logged in: {args.model or provider}")
    return 0


def model(argv: list) -> int:
    """Set the default model, leaving every credential alone."""
    parser = argparse.ArgumentParser(
        prog="paimon model",
        description="Set the default model. Credentials are not touched, 'paimon login' stores those.",
    )
    parser.add_argument("model", metavar="PROVIDER:NAME", help="model to use, e.g. 'zai:glm-4.7'")
    args = parser.parse_args(argv)
    from .llm import require_provider, split_model_string

    try:
        require_provider(split_model_string(args.model)[0])
        Config.load().save(model=args.model)
    except (ValueError, PaimonError) as exc:
        print(f"paimon: {exc}", file=sys.stderr)
        return 1
    print(f"model: {args.model}")
    return 0


def _preview(text: str | None, limit: int = 60) -> str:
    line = " ".join((text or "").split())
    return line if len(line) <= limit else line[: limit - 1] + "…"


def sessions(argv: list) -> int:
    """List the sessions of the current directory, newest first."""
    parser = argparse.ArgumentParser(
        prog="paimon sessions",
        description="List resumable sessions in this directory, newest first.",
    )
    parser.add_argument("--json", action="store_true", help="one JSON array on stdout")
    args = parser.parse_args(argv)

    found = Session.list(Path.cwd())
    if args.json:
        print(json.dumps([{
            "id": session.id,
            "created_at": session.created_at(),
            "preview": _preview(session.first_user_text()),
            "path": str(session.path),
        } for session in found], ensure_ascii=False))
        return 0
    if not found:
        print("no sessions in this directory", file=sys.stderr)
        return 0
    for session in found:
        created = session.created_at() or ""
        print(f"{session.id[:8]}  {created:25}  {_preview(session.first_user_text())}".rstrip())
    return 0


def _is_turn_start(record: dict | None) -> bool:
    """True for a message that opens a turn: a real user prompt, not one
    paimon wrote (same test as Session.first_user_text)."""
    if not record or record.get("type") != "message":
        return False
    message = record.get("message")
    if (not isinstance(message, dict) or message.get("kind") != "request"
            or synthetic_kind(message) is not None):
        return False
    for part in message.get("parts") or []:
        content = part.get("content") if isinstance(part, dict) else None
        if (isinstance(part, dict) and part.get("part_kind") == "user-prompt"
                and isinstance(content, str)):
            return True
    return False


def log(argv: list) -> int:
    """Render a session's JSONL event log, whole or incrementally.

    Seq numbers are physical line numbers (1-based), stable because the log is
    append-only; corrupt lines keep their number so cursors never shift. A
    caller that saved ``log_end`` from a ``--output-format result`` run passes
    it to ``--after`` to see exactly what happened since.

    The log stores revisions (a tool result is pre-seeded as an interrupted
    placeholder and settled when the tool finishes), which are storage detail
    rather than events: rendered output folds them, showing each result once,
    at the seq where its final version was written. ``--json`` is the audit
    view and keeps every physical record.
    """
    parser = argparse.ArgumentParser(
        prog="paimon log",
        description="Show a session's event log. Each line is prefixed with its "
                    "seq; pass the highest seq already seen to --after to get "
                    "only what is new. Superseded revisions are folded away; "
                    "--json shows the raw records including them.",
    )
    parser.add_argument("session", nargs="?", metavar="ID",
                        help="session id prefix (default: the latest session here)")
    window = parser.add_mutually_exclusive_group()
    window.add_argument("--after", type=int, metavar="SEQ",
                        help="only records with seq greater than SEQ")
    window.add_argument("--turns", type=int, metavar="N", help="only the last N turns")
    window.add_argument("--tail", type=int, metavar="N", help="only the last N records")
    parser.add_argument("--json", action="store_true",
                        help="raw records, one JSON object per line with a seq field")
    parser.add_argument("--full", action="store_true",
                        help="full content instead of one clipped line per part")
    args = parser.parse_args(argv)
    if args.after is not None and args.after < 0:
        parser.error("--after must be >= 0")
    for flag, value in (("--turns", args.turns), ("--tail", args.tail)):
        if value is not None and value < 1:
            parser.error(f"{flag} must be >= 1")

    try:
        session = resolve_session(args.session) if args.session else latest_session()
    except ValueError as exc:
        print(f"paimon: {exc}", file=sys.stderr)
        return 1

    try:
        entries = session.entries()
    except OSError as exc:
        print(f"paimon: cannot read {session.path}: {exc}", file=sys.stderr)
        return 1

    # Over the whole log, before any window: a --after window may hold the
    # replacement while the placeholder it supersedes lies before the cursor.
    superseded = superseded_seqs(entries)
    settled = settled_parts(entries)

    if args.after is not None:
        entries = [entry for entry in entries if entry[0] > args.after]
    elif args.turns is not None:
        starts = [i for i, (_, record) in enumerate(entries) if _is_turn_start(record)]
        entries = entries[starts[max(0, len(starts) - args.turns)]:] if starts else []
    elif args.tail is not None:
        entries = entries[-args.tail:]

    for seq, record in entries:
        if args.json:
            payload = {"seq": seq, "corrupt": True} if record is None else {"seq": seq, **record}
            print(json.dumps(payload, ensure_ascii=False, default=str))
        else:
            if seq in superseded:
                continue
            for line in render_record(seq, record, args.full, settled.get(seq, ())):
                print(line)
    return 0


# Where each calling agent discovers user-level skills.
SKILL_DIRS = {
    "claude": Path(".claude") / "skills" / "paimon",
    "codex": Path(".codex") / "skills" / "paimon",
}


def install_skill(argv: list) -> int:
    """Copy the bundled SKILL.md to where a calling agent will find it.

    A copy rather than a symlink: uv/pipx tool upgrades replace the package
    directory, and a skill that dangles until the next install-skill run is
    worse than one that lags a version behind.
    """
    parser = argparse.ArgumentParser(
        prog="paimon install-skill",
        description="Teach a calling code agent how to drive Paimon.",
    )
    parser.add_argument("--target", choices=sorted(SKILL_DIRS), default="claude",
                        help="which agent's skill directory to install into (default: claude)")
    parser.add_argument("--dest", metavar="DIR", default=None,
                        help="install into this directory instead of the --target default")
    args = parser.parse_args(argv)

    source = Path(__file__).parent / "skill" / "SKILL.md"
    directory = Path(args.dest).expanduser() if args.dest else Path.home() / SKILL_DIRS[args.target]
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / "SKILL.md"
    destination.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"installed: {destination}")
    return 0


def serve(argv: list) -> int:
    """Stay running and answer over Telegram."""
    # Imported here: it brings in the whole agent, which no other command needs.
    from .serve.main import main

    return main(argv)


# Dispatched by cli.main before its own parser runs; each entry takes the
# remaining argv and returns the process exit code.
REGISTRY = {
    "status": status,
    "login": login,
    "model": model,
    "sessions": sessions,
    "log": log,
    "install-skill": install_skill,
    "serve": serve,
}
