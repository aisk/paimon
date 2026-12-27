import asyncio
import contextlib
import dataclasses
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.models.function import FunctionModel

from paimon import cli
from paimon.config import Config, RunOptions
from paimon.session import Session, _project_dir
from tests.support.agent import stub_model


class CliTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict("os.environ", {"PAIMON_DATA_HOME": tmp.name})
        env.start()
        self.addCleanup(env.stop)
        self.cwd = Path(tmp.name) / "project"
        self.cwd.mkdir()
        cwd = patch("paimon.cli.Path.cwd", return_value=self.cwd)
        cwd.start()
        self.addCleanup(cwd.stop)
        # A terminal by default, so tests opt into headless explicitly rather
        # than inheriting it from however the suite was launched.
        self._set_stdin(tty=True)

    def _set_stdin(self, *, tty: bool, data: bytes = b"") -> None:
        stdin = patch("sys.stdin", SimpleNamespace(isatty=lambda: tty, buffer=io.BytesIO(data)))
        stdin.start()
        self.addCleanup(stdin.stop)

    def _session(self, session_id: str) -> Session:
        directory = _project_dir(self.cwd)
        directory.mkdir(parents=True, exist_ok=True)
        session = Session(directory / f"{session_id[:8]}.jsonl", session_id, self.cwd)
        session.append({"type": "session", "id": session_id,
                        "cwd": str(self.cwd), "created_at": "2026-07-24T00:00:00+00:00"})
        session.append_message(ModelRequest(parts=[UserPromptPart(content="hi")]))
        return session

    def _main_exit(self, *argv: str) -> tuple[int, str]:
        stderr = io.StringIO()
        with patch("sys.argv", ["paimon", *argv]), contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as ctx:
                cli.main()
        return ctx.exception.code, stderr.getvalue()

    def _main_output(self, *argv: str, model: str | None = "test:stub",
                     tool: str | None = None, stub=None, arguments: str = "{}",
                     config: Config | None = None) -> tuple[int, str, str]:
        """Run main() headless against a stubbed model, capturing both streams.

        Compaction is off by default: the stub model has no known context
        window, and the warning that state prints would land in every test's
        stderr (it has a test of its own).
        """
        config = config or Config(model=model, compaction_enabled=False)
        out, err = io.StringIO(), io.StringIO()
        with patch("sys.argv", ["paimon", *argv]), \
                patch("paimon.headless.Config.load", return_value=config), \
                patch("paimon.agent.build_model", return_value=stub or stub_model(tool, arguments)), \
                patch("paimon.agent.build_system_prompt", return_value="sys"), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as ctx:
                cli.main()
        return ctx.exception.code, out.getvalue(), err.getvalue()


class ResumeResolutionTest(CliTestCase):
    def test_unknown_prefix_exits_1(self) -> None:
        code, stderr = self._main_exit("--resume", "ffffffff")
        self.assertEqual(code, 1)
        self.assertIn("no session matching", stderr)

    def test_ambiguous_prefix_exits_1(self) -> None:
        self._session("abc11111-0000-0000-0000-000000000000")
        self._session("abc22222-0000-0000-0000-000000000000")
        code, stderr = self._main_exit("--resume", "abc")
        self.assertEqual(code, 1)
        self.assertIn("ambiguous", stderr)


class WebForwardingTest(CliTestCase):
    def _serve_command(self, *argv: str) -> str:
        captured: dict = {}

        class FakeServer:
            def __init__(self, command: str, port: int = 8000) -> None:
                captured["command"] = command

            def serve(self) -> None:
                pass

        fake_module = SimpleNamespace(Server=FakeServer)
        with patch("sys.argv", ["paimon", *argv]), \
                patch.dict("sys.modules", {"textual_serve.server": fake_module}):
            cli.main()
        return captured["command"]

    def test_forwards_resume_id(self) -> None:
        self.assertIn("--resume 3f2a", self._serve_command("--web", "--resume", "3f2a"))

    def test_forwards_bare_resume(self) -> None:
        self.assertTrue(self._serve_command("--web", "--resume").endswith("--resume"))

    def test_forwards_tui_flag(self) -> None:
        # textual-serve gives the child a piped stdin, which would otherwise
        # be read as "run headless" and exit immediately.
        self.assertIn("--tui", self._serve_command("--web"))

    def test_forwards_model_override(self) -> None:
        self.assertIn("--model test:stub", self._serve_command("--web", "--model", "test:stub"))

    def test_forwards_continue(self) -> None:
        self.assertIn("--continue", self._serve_command("--web", "-c"))

    def test_forwards_strict(self) -> None:
        self.assertIn("--strict", self._serve_command("--web", "--strict"))

    def test_forwards_textual_debug(self) -> None:
        self.assertIn("--textual-debug", self._serve_command("--web", "--textual-debug"))

    def test_forwards_the_skill_switches(self) -> None:
        command = self._serve_command("--web", "--skill", "extra", "--no-skills")
        self.assertIn("--skill extra", command)
        self.assertIn("--no-skills", command)


class TextualDebugCliTest(CliTestCase):
    def test_debug_tools_are_off_by_default_and_added_only_by_flag(self) -> None:
        agent = SimpleNamespace(session=SimpleNamespace(id="unused"), history=[])

        class FakeApp:
            sessions = []

            def __init__(self, opened, **kwargs) -> None:
                pass

            def run(self) -> None:
                pass

        for argv, enabled in (([], False), (["--textual-debug"], True)):
            with patch("sys.argv", ["paimon", *argv]), \
                    patch("paimon.agent.Agent.open", return_value=agent) as opened, \
                    patch("paimon.app.PaimonApp", FakeApp):
                cli.main()
            toolset = opened.call_args.kwargs["toolset"]
            self.assertEqual(toolset is not None, enabled)
            if enabled:
                self.assertIn("textual_exec", toolset)
                self.assertIn("textual_inspect", toolset)

    def test_textual_debug_is_rejected_headless(self) -> None:
        code, stderr = self._main_exit("--textual-debug", "-p", "hi")
        self.assertEqual(code, 2)
        self.assertIn("only applies to the Textual UI", stderr)


class TuiExitTest(CliTestCase):
    """The UI also has to tell the user how to get the conversation back."""

    def _run_tui(self, *argv: str, history: list | None = None, crash: bool = False) -> str:
        session = SimpleNamespace(id="9c1e40aa-0000-0000-0000-000000000000")
        agent = SimpleNamespace(session=session, history=[1] if history is None else history)

        class FakeApp:
            def __init__(self, opened, **kwargs) -> None:
                self.sessions = [SimpleNamespace(agent=opened)]

            def run(self) -> None:
                if crash:
                    raise RuntimeError("boom")

        stderr = io.StringIO()
        with patch("sys.argv", ["paimon", *argv]), patch("paimon.app.PaimonApp", FakeApp), \
                patch("paimon.agent.Agent.open", return_value=agent), \
                contextlib.redirect_stderr(stderr):
            if crash:
                with self.assertRaises(RuntimeError):
                    cli.main()
            else:
                cli.main()
        return stderr.getvalue()

    def test_resume_command_is_printed_on_exit(self) -> None:
        self.assertIn("paimon -r 9c1e40aa", self._run_tui())

    def test_untouched_session_prints_nothing(self) -> None:
        self.assertEqual(self._run_tui(history=[]), "")

    def test_resume_command_survives_a_crash(self) -> None:
        self.assertIn("paimon -r 9c1e40aa", self._run_tui(crash=True))

    def test_nothing_is_printed_under_tui_flag(self) -> None:
        # --tui means textual-serve owns these streams.
        self.assertEqual(self._run_tui("--tui"), "")


class HeadlessArgumentTest(CliTestCase):
    def test_web_and_print_conflict(self) -> None:
        code, stderr = self._main_exit("--web", "-p", "hi")
        self.assertEqual(code, 2)
        self.assertIn("cannot be combined", stderr)

    def test_output_format_without_print_is_rejected(self) -> None:
        code, stderr = self._main_exit("--output-format", "json")
        self.assertEqual(code, 2)
        self.assertIn("only applies to --print", stderr)

    def test_bare_resume_with_print_is_rejected(self) -> None:
        code, stderr = self._main_exit("-p", "hi", "-r")
        self.assertEqual(code, 2)
        self.assertIn("needs a session id", stderr)

    def test_empty_prompt_is_rejected(self) -> None:
        code, stderr = self._main_exit("-p", "   ")
        self.assertEqual(code, 2)
        self.assertIn("nothing to do", stderr)

    def test_unknown_resume_prefix_still_exits_1(self) -> None:
        code, stderr = self._main_exit("-p", "hi", "-r", "ffffffff")
        self.assertEqual(code, 1)
        self.assertIn("no session matching", stderr)

    def test_continue_and_resume_conflict(self) -> None:
        code, stderr = self._main_exit("-c", "-r", "abcd")
        self.assertEqual(code, 2)
        self.assertIn("cannot be combined", stderr)

    def test_unqualified_model_is_a_usage_error(self) -> None:
        code, stderr = self._main_exit("--model", "gpt-5")
        self.assertEqual(code, 2)
        self.assertIn("provider:model", stderr)

    def test_append_system_prompt_without_print_is_rejected(self) -> None:
        code, stderr = self._main_exit("--append-system-prompt", "role")
        self.assertEqual(code, 2)
        self.assertIn("only applies to --print", stderr)

    def test_append_system_prompt_with_continue_is_rejected(self) -> None:
        code, stderr = self._main_exit("-p", "hi", "-c", "--append-system-prompt", "role")
        self.assertEqual(code, 2)
        self.assertIn("cannot be combined", stderr)

    def test_append_system_prompt_with_resume_is_rejected(self) -> None:
        code, stderr = self._main_exit("-p", "hi", "-r", "abcd", "--append-system-prompt", "role")
        self.assertEqual(code, 2)
        self.assertIn("cannot be combined", stderr)

    def test_blank_append_system_prompt_is_rejected(self) -> None:
        code, stderr = self._main_exit("-p", "hi", "--append-system-prompt", "   ")
        self.assertEqual(code, 2)
        self.assertIn("non-empty", stderr)


def _slow_model() -> FunctionModel:
    async def stream(messages, info):
        await asyncio.sleep(30)
        yield "late"

    return FunctionModel(stream_function=stream)


class GuardRailTest(CliTestCase):
    def test_timeout_exits_124(self) -> None:
        code, out, err = self._main_output("-p", "hi", "--output-format", "json",
                                           "--timeout", "0.2", stub=_slow_model())
        self.assertEqual(code, 124)
        result = json.loads(out.splitlines()[-1])
        self.assertEqual(result["subtype"], "timeout")
        self.assertTrue(result["is_error"])
        self.assertTrue(result["session_id"])

    def test_tool_budget_exits_4_before_the_tool_runs(self) -> None:
        code, out, err = self._main_output("-p", "run it", "--output-format", "json",
                                           "--max-tool-calls", "0", tool="shell")
        self.assertEqual(code, 4)
        lines = [json.loads(line) for line in out.splitlines()]
        self.assertEqual(lines[-1]["subtype"], "max_tool_calls")
        types = [line["type"] for line in lines]
        self.assertIn("tool_use", types)  # the caller sees which call blew the budget
        results = [line for line in lines if line["type"] == "tool_result"]
        # ... and an explicit refusal proving it never executed
        self.assertTrue(results)
        for result in results:
            self.assertIn("Not executed", result["result"])

    def test_tool_budget_counts_agent_handled_tools(self) -> None:
        """HEADLESS-1: write_todos produces no ToolStart but must still count."""
        arguments = '{"todos": [{"content": "x", "status": "pending"}]}'
        code, out, err = self._main_output("-p", "plan it", "--output-format", "json",
                                           "--max-tool-calls", "0",
                                           tool="write_todos", arguments=arguments)
        self.assertEqual(code, 4)
        lines = [json.loads(line) for line in out.splitlines()]
        self.assertEqual(lines[-1]["subtype"], "max_tool_calls")
        self.assertNotIn("todos", [line["type"] for line in lines],
                         "the refused write_todos must not update the todo list")

    def test_session_is_resumable_after_a_budget_stop(self) -> None:
        self._main_output("-p", "run it", "--max-tool-calls", "0", tool="shell")
        session = Session.list(self.cwd)[0]
        code, out, err = self._main_output("-p", "again", "-c")
        self.assertEqual(code, 0)
        self.assertEqual([s.id for s in Session.list(self.cwd)], [session.id])

    def test_unusable_data_home_keeps_the_result_protocol(self) -> None:
        """HEADLESS-2: a startup failure must still produce the result line."""
        blocker = self.cwd / "not-a-dir"
        blocker.write_text("just a file")
        with patch.dict("os.environ", {"PAIMON_DATA_HOME": str(blocker)}):
            code, out, err = self._main_output("-p", "hi", "--output-format", "result")
        self.assertEqual(code, 1)
        result = json.loads(out)  # stdout is exactly one JSON object
        self.assertEqual(result["subtype"], "error")
        self.assertTrue(result["is_error"])
        self.assertIsNone(result["session_id"])
        self.assertIsNone(result["log_end"])

    def test_unusable_data_home_keeps_the_json_protocol(self) -> None:
        blocker = self.cwd / "not-a-dir"
        blocker.write_text("just a file")
        with patch.dict("os.environ", {"PAIMON_DATA_HOME": str(blocker)}):
            code, out, err = self._main_output("-p", "hi", "--output-format", "json")
        self.assertEqual(code, 1)
        lines = [json.loads(line) for line in out.splitlines()]
        self.assertEqual(lines[0]["type"], "init")
        self.assertIsNone(lines[0]["session_id"])
        self.assertEqual(lines[-1]["type"], "result")

    def test_corrupt_session_resume_keeps_the_result_protocol(self) -> None:
        session = self._session("abcd1111-0000-0000-0000-000000000000")
        session.append_system_prompt("sys")
        session.append({"type": "message", "id": "bad",
                        "message": {"kind": "nonsense"}})
        code, out, err = self._main_output("-r", "abcd", "-p", "go",
                                           "--output-format", "result")
        self.assertEqual(code, 1)
        result = json.loads(out)
        self.assertEqual(result["subtype"], "error")
        self.assertEqual(result["session_id"], session.id)

    def test_corrupt_config_keeps_the_result_protocol(self) -> None:
        config_home = self.cwd / "confighome"
        config_home.mkdir(parents=True)
        (config_home / "config.json").write_text("{broken")
        out, err = io.StringIO(), io.StringIO()
        self._set_stdin(tty=True)
        with patch.dict("os.environ", {"PAIMON_CONFIG_HOME": str(config_home)}), \
                patch("sys.argv", ["paimon", "-p", "hi", "--output-format", "result"]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as ctx:
                cli.main()
        self.assertEqual(ctx.exception.code, 1)
        result = json.loads(out.getvalue())
        self.assertEqual(result["subtype"], "error")
        self.assertIn("not valid JSON", result["error"])

    def test_a_setting_of_the_wrong_type_is_reported_without_a_traceback(self) -> None:
        config_home = self.cwd / "confighome"
        config_home.mkdir(parents=True)
        (config_home / "config.json").write_text('{"safe_commands": "false"}')
        out, err = io.StringIO(), io.StringIO()
        self._set_stdin(tty=True)
        with patch.dict("os.environ", {"PAIMON_CONFIG_HOME": str(config_home)}), \
                patch("sys.argv", ["paimon", "-p", "hi"]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as ctx:
                cli.main()
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("safe_commands must be true or false", err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())

    def test_timeout_without_print_is_rejected(self) -> None:
        code, stderr = self._main_exit("--timeout", "5")
        self.assertEqual(code, 2)
        self.assertIn("only applies to --print", stderr)

    def test_negative_tool_budget_is_rejected(self) -> None:
        code, stderr = self._main_exit("-p", "hi", "--max-tool-calls", "-1")
        self.assertEqual(code, 2)
        self.assertIn("must be positive", stderr)

    def test_zero_timeout_is_rejected(self) -> None:
        code, stderr = self._main_exit("-p", "hi", "--timeout", "0")
        self.assertEqual(code, 2)
        self.assertIn("must be positive", stderr)


class HeadlessRunTest(CliTestCase):
    def test_unknown_window_disables_compaction_with_a_warning(self) -> None:
        """COMPACT-1: 'enabled but silently inert' must announce itself."""
        code, out, err = self._main_output("-p", "hi", config=Config(model="test:stub"))
        self.assertEqual(code, 0)
        self.assertIn("context window unknown", err)
        self.assertIn("auto-compaction is off", err)
        self.assertEqual(out, "done\n", "the warning stays off stdout")

    def test_a_configured_window_prints_no_warning(self) -> None:
        code, out, err = self._main_output(
            "-p", "hi", config=Config(model="test:stub",
                                      compaction_context_window=100_000))
        self.assertEqual(code, 0)
        self.assertNotIn("context window unknown", err)

    def test_missing_model_exits_1_without_creating_a_session(self) -> None:
        code, out, err = self._main_output("-p", "hi", model=None)
        self.assertEqual(code, 1)
        self.assertIn("log in", err)
        self.assertEqual(out, "")
        self.assertEqual(Session.list(self.cwd), [])

    def test_answer_goes_to_stdout_and_session_is_persisted(self) -> None:
        code, out, err = self._main_output("-p", "hi")
        self.assertEqual(code, 0)
        self.assertEqual(out, "done\n")
        sessions = Session.list(self.cwd)
        self.assertEqual(len(sessions), 1)
        self.assertIn(f"paimon -r {sessions[0].id[:8]}", err)

    def test_json_output_is_one_object_per_line(self) -> None:
        code, out, err = self._main_output("-p", "hi", "--output-format", "json")
        self.assertEqual(code, 0)
        lines = [json.loads(line) for line in out.splitlines()]
        self.assertEqual(lines[0]["type"], "init")
        self.assertEqual(lines[0]["model"], "test:stub")
        self.assertEqual(lines[0]["mode"], "yolo")
        self.assertEqual(lines[-1]["type"], "result")
        self.assertEqual(lines[-1]["text"], "done")
        self.assertEqual(err, "")

    def test_result_output_is_exactly_one_object_with_log_end(self) -> None:
        code, out, err = self._main_output("-p", "hi", "--output-format", "result")
        self.assertEqual(code, 0)
        lines = out.splitlines()
        self.assertEqual(len(lines), 1)
        result = json.loads(lines[0])
        self.assertEqual(result["type"], "result")
        self.assertEqual(result["text"], "done")
        sessions = Session.list(self.cwd)
        self.assertEqual(result["session_id"], sessions[0].id)
        # log_end is the session log's line count, the cursor for `paimon log --after`.
        with sessions[0].path.open(encoding="utf-8") as file:
            self.assertEqual(result["log_end"], sum(1 for _ in file))
        self.assertEqual(err, "")

    def test_denied_tool_still_exits_0(self) -> None:
        code, out, err = self._main_output(
            "-p", "run it", "--mode", "read", tool="shell", model="test:stub",
            arguments='{"command": "rm -rf build"}',
        )
        self.assertEqual(code, 0)
        self.assertIn("denied", err)
        self.assertIn("--mode yolo", err)

    def test_resume_appends_to_the_same_session(self) -> None:
        self._main_output("-p", "hi")
        session = Session.list(self.cwd)[0]
        before = len(session.messages())

        code, out, err = self._main_output("-p", "again", "-r", session.id[:4])
        self.assertEqual(code, 0)
        self.assertEqual([s.id for s in Session.list(self.cwd)], [session.id])
        self.assertGreater(len(Session.list(self.cwd)[0].messages()), before)

    def test_model_override_reaches_the_run_without_saving(self) -> None:
        code, out, err = self._main_output("-p", "hi", "--output-format", "json",
                                           "--model", "test:other")
        self.assertEqual(code, 0)
        init = json.loads(out.splitlines()[0])
        self.assertEqual(init["model"], "test:other")

    def test_continue_resumes_the_latest_session(self) -> None:
        self._main_output("-p", "hi")
        session = Session.list(self.cwd)[0]
        before = len(session.messages())

        code, out, err = self._main_output("-p", "again", "-c")
        self.assertEqual(code, 0)
        self.assertEqual([s.id for s in Session.list(self.cwd)], [session.id])
        self.assertGreater(len(Session.list(self.cwd)[0].messages()), before)

    def test_continue_without_sessions_exits_1(self) -> None:
        code, out, err = self._main_output("-p", "hi", "-c")
        self.assertEqual(code, 1)
        self.assertIn("no session in this directory", err)

    def test_busy_session_exits_1(self) -> None:
        session = self._session("abc11111-0000-0000-0000-000000000000")
        session.append_system_prompt("sys")
        # The lock is refcounted per process, so a same-process lock would not
        # collide; refuse it outright to stand in for another process.
        with patch("paimon.session.lockfile.acquire", return_value=False):
            code, out, err = self._main_output("-p", "hi", "-r", "abc11111")
        self.assertEqual(code, 1)
        self.assertIn("already active", err)

    def test_append_system_prompt_is_persisted_with_the_session(self) -> None:
        code, out, err = self._main_output("-p", "hi", "--append-system-prompt", "Be a reviewer.")
        self.assertEqual(code, 0)
        session = Session.list(self.cwd)[0]
        self.assertEqual(session.system_prompt(), "sys\n\nBe a reviewer.")

        # A resume without the flag keeps the appended role.
        code, out, err = self._main_output("-p", "again", "-c")
        self.assertEqual(code, 0)
        self.assertEqual(Session.list(self.cwd)[0].system_prompt(), "sys\n\nBe a reviewer.")

    def test_piped_stdin_without_print_becomes_the_prompt(self) -> None:
        self._set_stdin(tty=False, data="日志内容".encode())
        captured: dict = {}

        def fake_run(**kwargs):
            captured.update(kwargs)
            return 0

        with patch("sys.argv", ["paimon"]), patch("paimon.headless.run", fake_run):
            with self.assertRaises(SystemExit) as ctx:
                cli.main()
        self.assertEqual(ctx.exception.code, 0)
        self.assertEqual(captured["prompt"], "")
        self.assertEqual(captured["piped"], "日志内容")

    def test_piped_stdin_is_combined_with_the_prompt(self) -> None:
        self._set_stdin(tty=False, data=b"log line")
        code, out, err = self._main_output("-p", "summarize")
        self.assertEqual(code, 0)
        session = Session.list(self.cwd)[0]
        prompt = session.messages()[0].parts[0].content
        self.assertIn("<piped_input>\nlog line\n</piped_input>", prompt)
        self.assertLess(prompt.index("log line"), prompt.index("summarize"))



class RunOptionsFlagsTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict("os.environ", {"PAIMON_DATA_HOME": tmp.name, "PAIMON_CONFIG_HOME": tmp.name})
        env.start()
        self.addCleanup(env.stop)

    def _launched(self, *argv: str) -> tuple[Config, RunOptions]:
        """The config and run options a headless launch hands on."""
        captured: dict = {}

        def fake_run(**kwargs):
            captured.update(kwargs)
            return 0

        config = Config(model="test:stub", skills=["from-config"])
        with patch("sys.argv", ["paimon", "-p", "hi", *argv]),                 patch("paimon.cli.Config.load", return_value=config),                 patch("paimon.headless.run", fake_run):
            with self.assertRaises(SystemExit):
                cli.main()
        return captured["config"], captured["run_options"]

    def test_nothing_is_overridden_by_default(self) -> None:
        self.assertEqual(self._launched()[1], RunOptions())

    def test_flags_become_run_options_and_leave_the_config_alone(self) -> None:
        config, options = self._launched("--strict", "--no-web-search", "--no-code-mode",
                                         "--no-skills", "--skill", "a", "--skill", "b/SKILL.md")
        self.assertEqual(options, RunOptions(strict=True, no_web_search=True, no_code_mode=True,
                                             skills=("a", "b/SKILL.md"), no_skills=True))
        self.assertEqual(config, Config(model="test:stub", skills=["from-config"]))
        self.assertEqual(options.skill_paths(config), ["from-config", "a", "b/SKILL.md"])
        self.assertFalse(options.safe_commands(config))
        self.assertFalse(options.code_mode(config))

    def test_every_run_option_survives_a_relaunch_with_its_flags(self) -> None:
        # A field RunOptions.flags() leaves out would be dropped by --web and
        # by a resumed session. A field of a new type needs a sample here.
        samples = {bool: True, "bool": True, tuple[str, ...]: ("x",), "tuple[str, ...]": ("x",),
                   str | None: "high", "str | None": "high"}
        for field in dataclasses.fields(RunOptions):
            with self.subTest(field=field.name):
                self.assertIn(field.type, samples, f"no sample value for {field.name}")
                options = RunOptions(**{field.name: samples[field.type]})
                self.assertNotEqual(options, RunOptions())
                self.assertEqual(self._launched(*options.flags())[1], options)


class StartupImportTest(CliTestCase):
    """What a command does not need must not slow its start down."""

    def _loaded(self, *argv: str, code: str = "from paimon.cli import main; main()") -> set[str]:
        """The heavy packages a fresh interpreter has imported once it ran ``code``."""
        script = ("import atexit, sys\n"
                  "atexit.register(lambda: print('LOADED', *({'pydantic_ai', 'textual'} & set(sys.modules))))\n"
                  + code)
        done = subprocess.run([sys.executable, "-c", script, *argv], capture_output=True, text=True,
                              encoding="utf-8", stdin=subprocess.DEVNULL, timeout=60, cwd=self.cwd)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("LOADED", done.stdout, done.stderr)
        return set(done.stdout.rpartition("LOADED")[2].split())

    def test_commands_that_ask_no_model_load_neither_the_agent_nor_the_ui(self) -> None:
        self._session("abc11111-0000-0000-0000-000000000000")
        for argv in (["--help"], ["sessions", "--json"], ["log", "abc"], ["status", "--help"]):
            with self.subTest(argv=argv):
                self.assertEqual(self._loaded(*argv), set())

    def test_headless_does_not_load_the_ui(self) -> None:
        self.assertEqual(self._loaded(code="import paimon.headless"), {"pydantic_ai"})
