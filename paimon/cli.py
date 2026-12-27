"""Command-line entry point: argument parsing and launch modes.

The agent, the UI and what they are built on take over a second to import, so
each launch mode imports its own once it is known to be the one that runs.
Nothing imported at the top here may bring in pydantic-ai or Textual.
"""

import argparse
import shlex
import sys
from pathlib import Path

from . import commands
from . import herdr, progstatus
from . import telemetry
from .config import MODES, THINKING_LEVELS, Config, RunOptions
from .errors import PaimonError
from .session import SessionError, resume_hint


def _check_flag_combinations(parser: argparse.ArgumentParser, args: argparse.Namespace,
                             headless: bool) -> None:
    """Reject the flags that only apply to the other launch mode, or to each other."""
    if args.textual_debug and headless:
        parser.error("--textual-debug only applies to the Textual UI")
    if args.output_format != "text" and not headless:
        parser.error("--output-format only applies to --print")
    for flag, value in (("--timeout", args.timeout), ("--max-tool-calls", args.max_tool_calls)):
        if value is not None:
            if not headless:
                parser.error(f"{flag} only applies to --print")
            if value < 0 or (flag == "--timeout" and value == 0):
                parser.error(f"{flag} must be positive")
    if args.append_system_prompt is not None:
        if not headless:
            parser.error("--append-system-prompt only applies to --print")
        if args.continue_latest or args.resume is not None:
            parser.error("--append-system-prompt cannot be combined with --continue/--resume: "
                         "the system prompt is persisted when the session is created")
        if not args.append_system_prompt.strip():
            parser.error("--append-system-prompt needs a non-empty value")
    if headless and args.resume == "":
        parser.error("--resume needs a session id with --print (the picker needs a terminal)")


def main() -> None:
    # Subcommands are dispatched before the flag parser: they have their own
    # argument sets and none of the launch-mode logic below applies to them.
    argv = sys.argv[1:]
    if argv and argv[0] in commands.REGISTRY:
        telemetry.record_launch(argv[0])
        sys.exit(commands.REGISTRY[argv[0]](argv[1:]))

    parser = argparse.ArgumentParser(
        description="Paimon terminal code agent",
        epilog="commands: status (login state and configuration), "
               "login (log in to a provider without the UI), model (set the default model), "
               "sessions (list resumable sessions), "
               "log (inspect a session's event log), "
               "install-skill (teach a calling code agent how to drive paimon), "
               "serve (stay running and answer over Telegram)",
    )
    parser.add_argument("-r", "--resume", nargs="?", const="", default=None, metavar="ID",
                        help="resume a session: with a session id prefix resume it directly, "
                             "without a value open a session picker")
    parser.add_argument("-c", "--continue", dest="continue_latest", action="store_true",
                        help="resume the most recent session in this directory")
    parser.add_argument("--model", default=None, metavar="PROVIDER:NAME",
                        help="model for this run only; the configured one is untouched")
    parser.add_argument("--thinking", choices=THINKING_LEVELS, default=None,
                        help="how hard the model thinks, for this run only; ignored by a "
                             "model that offers no such setting")
    parser.add_argument("-p", "--print", nargs="?", const="", default=None, metavar="PROMPT",
                        dest="prompt",
                        help="run one prompt without the UI and exit; with no value the "
                             "prompt is read from stdin")
    parser.add_argument("--output-format", choices=("text", "json", "result"), default="text",
                        help="output for --print: text (default), one JSON event per line, "
                             "or just the final result as one JSON object")
    parser.add_argument("--timeout", type=float, default=None, metavar="SECS",
                        help="with --print: give up after this many seconds (exit 124)")
    parser.add_argument("--max-tool-calls", type=int, default=None, metavar="N",
                        help="with --print: stop a turn before its N+1th tool call (exit 4); "
                             "each agent it starts gets the same budget")
    parser.add_argument("--append-system-prompt", default=None, metavar="TEXT",
                        help="with --print: add TEXT (e.g. a role definition) to the end of "
                             "the new session's system prompt; persisted with the session, "
                             "so not combinable with --continue/--resume")
    parser.add_argument("--mode", choices=MODES, default="yolo",
                        help="permission mode: read (only reads in cwd and clearly read-only "
                             "commands), auto (edits in cwd too; a reviewer model decides "
                             "everything else), yolo (no checks; the default)")
    parser.add_argument("--strict", action="store_true",
                        help="hold every shell command, even clearly read-only ones "
                             "(overrides the safe_commands config for this run)")
    parser.add_argument("--skill", action="append", default=[], metavar="PATH", dest="skills",
                        help="load skills from this SKILL.md file or directory too (repeatable)")
    parser.add_argument("--no-skills", action="store_true",
                        help="skip the default skill locations (--skill paths still load)")
    parser.add_argument("--no-web-search", action="store_true",
                        help="do not give the model the web_search tool")
    parser.add_argument("--no-code-mode", action="store_true",
                        help="do not give the model the run_code tool (sandboxed Python "
                             "scripts that call its other tools)")
    parser.add_argument("--web", action="store_true",
                        help="serve the app in a browser instead of the terminal")
    parser.add_argument("--port", type=int, default=8000,
                        help="port for --web (default: 8000)")
    parser.add_argument("--textual-debug", action="store_true",
                        help="give the agent powerful tools to inspect and modify its live Textual UI")
    # Set when the UI is launched with a stdin that is not a terminal, which
    # would otherwise be read as "run headless" (textual-serve pipes stdin).
    parser.add_argument("--tui", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--ehe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.ehe:
        print("エヘッてなんだよ！！")
        return

    if args.continue_latest and args.resume is not None:
        parser.error("--continue and --resume cannot be combined")
    # Loaded here, once: everything downstream just carries the instance, and
    # the run options beside it.
    try:
        config = Config.load()
    except PaimonError as exc:
        if args.output_format != "text":
            from . import headless as headless_mode

            # Machine formats promise init/result lines even for this failure.
            sys.exit(headless_mode.fail(str(exc), args.output_format))
        print(f"paimon: {exc}", file=sys.stderr)
        sys.exit(1)
    run_options = RunOptions(strict=args.strict, no_web_search=args.no_web_search,
                             no_code_mode=args.no_code_mode, skills=tuple(args.skills),
                             no_skills=args.no_skills, thinking=args.thinking)
    if args.model is not None:
        from .llm import split_model_string

        try:
            split_model_string(args.model)
        except ValueError as exc:
            parser.error(str(exc))

    # The one launch switch a relaunch needs that is not a run option.
    debug_flags = ("--textual-debug",) if args.textual_debug else ()

    # Decided before touching stdin so serving the UI never consumes a pipe.
    if args.web:
        if args.prompt is not None:
            parser.error("--web and --print cannot be combined")
        from textual_serve.server import Server

        # The same switches a resumed session is relaunched with, all from
        # RunOptions, so none of them can be forgotten here.
        flags = ["--tui", *run_options.flags(), *debug_flags]
        if args.mode != "yolo":
            flags += ["--mode", args.mode]
        if args.model:
            flags += ["--model", args.model]
        if args.continue_latest:
            flags += ["--continue"]
        if args.resume is not None:
            flags += ["--resume"] if args.resume == "" else ["--resume", args.resume]
        command = shlex.join([sys.executable, "-m", "paimon", *flags])
        telemetry.record_launch("web", model=args.model or config.model)
        Server(command, port=args.port).serve()
        return

    piped_stdin = not args.tui and not sys.stdin.isatty()
    headless = args.prompt is not None or piped_stdin
    _check_flag_combinations(parser, args, headless)
    if headless:
        from . import headless as headless_mode

    try:
        if args.continue_latest:
            resume_session = commands.latest_session()
        else:
            resume_session = commands.resolve_session(args.resume) if args.resume else None
    except ValueError as exc:
        if headless:
            sys.exit(headless_mode.fail(str(exc), args.output_format))
        print(f"paimon: {exc}", file=sys.stderr)
        sys.exit(1)

    if headless:
        piped = headless_mode.read_stdin() if piped_stdin else ""
        if not (args.prompt or "").strip() and not piped.strip():
            parser.error("nothing to do: pass a prompt to --print or pipe one on stdin")
        telemetry.record_launch("headless", model=args.model or config.model)
        sys.exit(headless_mode.run(
            prompt=args.prompt or "", piped=piped, cwd=Path.cwd(), mode=args.mode,
            session=resume_session, output_format=args.output_format, config=config,
            run_options=run_options, model=args.model, timeout=args.timeout,
            max_tool_calls=args.max_tool_calls, append_system_prompt=args.append_system_prompt,
        ))

    from .agent import Agent
    from .app import PaimonApp

    # The --tui relaunch under --web was already counted by the server.
    if not args.tui:
        telemetry.record_launch("tui", model=args.model or config.model)
    debug_bridge = toolset = None
    if args.textual_debug:
        from .textual_debug import TextualDebugBridge
        from .tools.registry import REGISTRY

        debug_bridge = TextualDebugBridge()
        toolset = {**REGISTRY, **debug_bridge.toolset()}
    try:
        # --model is the first agent's own; the app hands it on to the
        # conversations opened after it, until a model is picked in the app.
        agent = Agent.open(cwd=Path.cwd(), session=resume_session, mode=args.mode, config=config,
                           run_options=run_options, toolset=toolset, model_override=args.model)
    except SessionError as exc:
        print(f"paimon: {exc}", file=sys.stderr)
        sys.exit(1)
    # Not under --tui: there the Herdr pane holds the web server, not the agent.
    reporter = None if args.tui else herdr.Reporter.from_env()
    app = PaimonApp(agent, resumed=resume_session is not None, pick_session=args.resume == "",
                    reporter=reporter, resume_flags=debug_flags,
                    program_status=not args.tui)
    if debug_bridge is not None:
        debug_bridge.attach(app)
    try:
        app.run()
    finally:
        # Also on the way out of a crash: that is when knowing how to get the
        # conversation back matters most. Skipped under --tui, where the
        # streams belong to textual-serve rather than to a user.
        if not args.tui:
            # The stream Textual's driver wrote the reports to.
            terminal = sys.__stdout__ if sys.platform == "win32" else sys.__stderr__
            if terminal is not None and terminal.isatty():
                terminal.write(progstatus.CLEAR)
                terminal.flush()
            for pane in app.sessions:
                if pane.agent.history:
                    print(f"resume: {resume_hint(pane.agent.session.id)}", file=sys.stderr)


if __name__ == "__main__":
    main()
