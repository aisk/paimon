import asyncio
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from pydantic_ai.messages import ModelRequest, ToolReturnPart, UserPromptPart

from paimon.session import job_message
from paimon.tools.base import MAX_OUTPUT, Caller, ToolContext
from paimon.config import MODES
from paimon.tools.permissions import READ_DENIAL, USER_DENIAL, gate, run_tool
from paimon.tools.registry import (REGISTRY, _read_history, _search_history, execute_tool,
                                   validate_args)
from paimon.tools.result import ToolError
from paimon.tools.shell import _shell
from tests.support.agent import make_session
from tests.support.shell import modelled_shell, sleeper


class RunToolTest(unittest.IsolatedAsyncioTestCase):
    """run_tool is the enforcement point: gating cannot be bypassed by omitting the hooks."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.outside = Path(tmp.name).resolve()
        self.cwd = self.outside / "project"
        self.cwd.mkdir()
        # A write auto mode does not let through on its own.
        self.held = {"path": "../a.txt", "content": "hi"}

    async def test_read_mode_refuses_without_asking_anyone(self) -> None:
        confirm = AsyncMock(return_value=True)
        review = AsyncMock(return_value=None)
        result = await run_tool("write_file", {"path": "a.txt", "content": "hi"},
                                Caller(cwd=self.cwd, mode="read", confirm=confirm, review=review))
        confirm.assert_not_awaited()
        review.assert_not_awaited()
        self.assertEqual(result.status, "denied")
        self.assertEqual(result.text, READ_DENIAL)
        self.assertFalse((self.cwd / "a.txt").exists())

    async def test_auto_mode_runs_what_the_reviewer_lets_through(self) -> None:
        confirm = AsyncMock(return_value=False)
        review = AsyncMock(return_value=None)
        result = await run_tool("write_file", self.held,
                                Caller(cwd=self.cwd, mode="auto", confirm=confirm, review=review))
        review.assert_awaited_once_with("write_file", self.held)
        confirm.assert_not_awaited()
        self.assertEqual(result.status, "success")
        self.assertEqual((self.outside / "a.txt").read_text(), "hi")

    async def test_auto_mode_reports_the_reviewers_refusal(self) -> None:
        review = AsyncMock(return_value="Denied by the reviewer: no.")
        result = await run_tool("write_file", self.held, Caller(cwd=self.cwd, mode="auto", review=review))
        self.assertEqual(result.status, "denied")
        self.assertEqual(result.text, "Denied by the reviewer: no.")
        self.assertFalse((self.outside / "a.txt").exists())

    async def test_without_reviewer_or_confirm_hook_held_calls_are_denied(self) -> None:
        result = await run_tool("write_file", self.held, Caller(cwd=self.cwd, mode="auto"))
        self.assertEqual(result.status, "denied")
        self.assertEqual(result.text, USER_DENIAL)
        self.assertFalse((self.outside / "a.txt").exists())

    async def test_without_a_reviewer_the_confirm_hook_decides(self) -> None:
        confirm = AsyncMock(return_value=True)
        result = await run_tool("write_file", self.held, Caller(cwd=self.cwd, mode="auto", confirm=confirm))
        confirm.assert_awaited_once()
        self.assertEqual(result.status, "success")
        self.assertIn("Wrote", result.text)
        self.assertEqual((self.outside / "a.txt").read_text(), "hi")

    async def test_allowed_calls_skip_the_hooks(self) -> None:
        (self.cwd / "a.txt").write_text("hi")
        confirm = AsyncMock(return_value=False)
        review = AsyncMock(return_value="no")
        result = await run_tool("read_file", {"path": "a.txt"},
                                Caller(cwd=self.cwd, mode="read", confirm=confirm, review=review))
        confirm.assert_not_awaited()
        review.assert_not_awaited()
        self.assertEqual(result.status, "success")
        self.assertIn("hi", result.text)

    @modelled_shell
    async def test_safe_command_runs_in_read_mode(self) -> None:
        result = await run_tool("shell", {"command": "ls"}, Caller(cwd=self.cwd, mode="read"))
        self.assertEqual(result.status, "success")
        self.assertNotEqual(result.text, READ_DENIAL)

    async def test_strict_denies_safe_command(self) -> None:
        result = await run_tool("shell", {"command": "ls"}, Caller(cwd=self.cwd, mode="read", safe_commands=False))
        self.assertEqual(result.status, "denied")
        self.assertEqual(result.text, READ_DENIAL)

    async def test_shell_timeout_terminates_and_reaps_process_tree(self) -> None:
        with (
            patch("paimon.tools.shell._COMMAND_TIMEOUT", 0.05),
            patch("paimon.tools.shell._KILL_GRACE", 0.05),
            patch("paimon.tools.shell._KILL_TIMEOUT", 0.5),
        ):
            result = await _shell({"command": sleeper(ignore_term=True)}, self.cwd)

        self.assertIn("(timed out after 0.05s)", result.text)
        self.assertEqual((result.status, result.detail), ("failed", "timed out"))


class LineEndingPreservationTest(unittest.TestCase):
    """TOOLS-2: editing changes the target span only — line endings, a missing
    final newline and a UTF-8 BOM all survive."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cwd = Path(tmp.name).resolve()
        self.path = self.cwd / "f.txt"

    def _edit(self, old: str, new: str) -> str:
        from paimon.tools.files import _edit_file
        return _edit_file({"path": "f.txt", "old_string": old, "new_string": new}, self.cwd)

    def test_crlf_file_stays_crlf(self) -> None:
        self.path.write_bytes(b"a\r\nb\r\nc\r\n")
        self.assertIn("Edited", self._edit("b", "B"))
        self.assertEqual(self.path.read_bytes(), b"a\r\nB\r\nc\r\n")

    def test_lf_file_stays_lf(self) -> None:
        self.path.write_bytes(b"a\nb\nc\n")
        self._edit("b", "B")
        self.assertEqual(self.path.read_bytes(), b"a\nB\nc\n")

    def test_missing_final_newline_is_not_added(self) -> None:
        self.path.write_bytes(b"a\nb")
        self._edit("b", "B")
        self.assertEqual(self.path.read_bytes(), b"a\nB")

    def test_utf8_bom_survives(self) -> None:
        self.path.write_bytes(b"\xef\xbb\xbfx\ny\n")
        self._edit("x", "X")
        self.assertEqual(self.path.read_bytes(), b"\xef\xbb\xbfX\ny\n")

    def test_lf_old_string_matches_a_crlf_file(self) -> None:
        """The model reads LF (read_file normalizes), so its old_string spans
        lines with LF; the match must still land on a CRLF file."""
        self.path.write_bytes(b"a\r\nb\r\nc\r\n")
        self._edit("b\nc", "B\nC")
        self.assertEqual(self.path.read_bytes(), b"a\r\nB\r\nC\r\n")

    def test_write_file_keeps_an_existing_files_conventions(self) -> None:
        from paimon.tools.files import _write_file
        self.path.write_bytes(b"\xef\xbb\xbfold\r\n")
        _write_file({"path": "f.txt", "content": "p\nq\n"}, self.cwd)
        self.assertEqual(self.path.read_bytes(), b"\xef\xbb\xbfp\r\nq\r\n")

    def test_write_file_creates_new_files_as_plain_lf_utf8(self) -> None:
        from paimon.tools.files import _write_file
        _write_file({"path": "f.txt", "content": "p\nq\n"}, self.cwd)
        self.assertEqual(self.path.read_bytes(), b"p\nq\n")

    def test_edit_refuses_a_file_that_is_not_utf8(self) -> None:
        """Decoded lossily and written back, every GBK byte outside the edit
        would turn into U+FFFD."""
        original = "中文\nb\n".encode("gbk")
        self.path.write_bytes(original)
        with self.assertRaises(ToolError) as caught:
            self._edit("b", "B")
        result = caught.exception.text
        self.assertTrue(result.startswith("Error:"), result)
        self.assertIn("UTF-8", result)
        self.assertIn("shell", result)
        self.assertEqual(self.path.read_bytes(), original)

    def test_write_file_replaces_a_file_that_is_not_utf8(self) -> None:
        from paimon.tools.files import _write_file
        self.path.write_bytes("café\r\n".encode("latin-1"))
        _write_file({"path": "f.txt", "content": "p\nq\n"}, self.cwd)
        self.assertEqual(self.path.read_bytes(), b"p\r\nq\r\n")

    def test_read_file_shows_a_file_that_is_not_utf8(self) -> None:
        from paimon.tools.files import _read_file
        self.path.write_bytes("café\nb\n".encode("latin-1"))
        result = _read_file({"path": "f.txt"}, self.cwd)
        self.assertIn("caf�", result)
        self.assertIn("b", result)

    def test_read_file_shows_crlf_files_without_stray_carriage_returns(self) -> None:
        from paimon.tools.files import _read_file
        self.path.write_bytes(b"a\r\nb\r\n")
        result = _read_file({"path": "f.txt"}, self.cwd)
        self.assertNotIn("\r", result)
        self.assertIn("a", result)


class ReadFileTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cwd = Path(tmp.name).resolve()
        (self.cwd / "f.txt").write_text("a\nb\nc\n")

    def _read(self, budget: int | None = None, **args) -> str:
        from paimon.tools.files import _read_file
        return _read_file({"path": "f.txt", **args}, self.cwd, budget=budget)

    def test_offset_and_limit_select_a_window(self) -> None:
        self.assertEqual(self._read(offset=2, limit=1), "2  b")

    def test_a_limit_of_zero_is_an_error_not_the_whole_file(self) -> None:
        for limit in (0, -1):
            with self.assertRaisesRegex(ToolError, "limit must be at least 1"):
                self._read(limit=limit)

    def test_an_offset_below_one_is_an_error_not_clamped(self) -> None:
        for offset in (0, -3):
            with self.assertRaisesRegex(ToolError, "1-indexed"):
                self._read(offset=offset)

    def test_lines_are_numbered_the_way_grep_numbers_them(self) -> None:
        """Only LF and CRLF end a line, as in grep and edit_file; a form feed
        or a Unicode separator is part of the line it sits in."""
        from paimon.tools.files import _edit_file
        from paimon.tools.grep import _grep
        path = self.cwd / "f.txt"
        path.write_bytes("one\x0ctwo\r\nthree x\x1c\x85y\r\nfour".encode("utf-8"))
        self.assertEqual(self._read(), "1  one\x0ctwo\n2  three x\x1c\x85y\n3  four")
        self.assertEqual(_grep({"pattern": "four"}, self.cwd), f"{path}:3:four")
        self.assertEqual(self._read(offset=3), "3  four")
        _edit_file({"path": "f.txt", "old_string": "one\x0ctwo\nthree", "new_string": "1"}, self.cwd)
        self.assertEqual(path.read_bytes(), "1 x\x1c\x85y\r\nfour".encode("utf-8"))

    def test_a_final_newline_starts_no_extra_line(self) -> None:
        self.assertEqual(self._read(), "1  a\n2  b\n3  c")
        (self.cwd / "f.txt").write_bytes(b"a\r\nb\r\n\r\n")
        self.assertEqual(self._read(), "1  a\n2  b\n3  ")
        (self.cwd / "f.txt").write_bytes(b"")
        self.assertEqual(self._read(), "(file is empty or offset past end of file)")


    def test_a_long_file_stops_at_a_line_and_says_where_to_read_on(self) -> None:
        (self.cwd / "f.txt").write_text("".join(f"line {n}\n" for n in range(1, 1001)))
        first = self._read(budget=300)

        body, note = first.rsplit("\n", 1)
        self.assertLessEqual(len(body), 300)
        shown = len(body.splitlines())
        self.assertEqual(note, f"... (stopped before line {shown + 1} to keep the result short; "
                               f"read on with offset={shown + 1})")
        self.assertTrue(self._read(offset=shown + 1, budget=300).startswith(
            f"{shown + 1}  line {shown + 1}\n"))
        self.assertNotIn("stopped", self._read(limit=5, budget=300))

    def test_a_first_line_longer_than_the_result_is_cut_short(self) -> None:
        (self.cwd / "f.txt").write_text("x" * 5_000 + "\nafter\n")
        body, note = self._read(budget=1_000).split("\n")

        self.assertEqual(body, "1  " + "x" * 1_000)
        self.assertEqual(note, "... (line 1 is cut short to fit the result; read on with offset=2)")
        self.assertEqual(self._read(offset=2, budget=1_000), "2  after")


class GlobTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cwd = Path(tmp.name).resolve()

    def write(self, relative: str) -> Path:
        path = self.cwd / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x\n")
        return path

    def _glob(self, pattern: str) -> list[str]:
        from paimon.tools.files import _glob
        return _glob({"pattern": pattern}, self.cwd).splitlines()

    def test_ignored_directories_are_skipped_but_files_of_those_names_are_not(self) -> None:
        self.write("build/a.txt")
        self.write("src/node_modules/b.txt")
        build = self.write("scripts/build")
        out = self.write("out")
        self.assertEqual(sorted(self._glob("**/*")), sorted([str(build), str(out)]))

    def test_newest_first(self) -> None:
        old, new = self.write("old.txt"), self.write("new.txt")
        os.utime(old, (1_000_000, 1_000_000))
        os.utime(new, (2_000_000, 2_000_000))
        self.assertEqual(self._glob("*.txt"), [str(new), str(old)])

    def test_a_file_deleted_while_listing_is_left_out(self) -> None:
        kept, gone = self.write("kept.txt"), self.write("gone.txt")
        stat = Path.stat

        def vanishing(path, *args, **kwargs):
            # Still there when the listing checks it, gone when it is timed.
            if path == gone and sys._getframe(1).f_code.co_name == "_glob":
                raise FileNotFoundError(path)
            return stat(path, *args, **kwargs)

        with patch.object(Path, "stat", vanishing):
            self.assertEqual(self._glob("*.txt"), [str(kept)])


    def test_an_ignored_directory_is_never_walked(self) -> None:
        """Filtering afterwards means walking all of node_modules for nothing."""
        self.write("node_modules/dep/deep/a.py")
        kept = self.write("src/a.py")
        listed = []

        def recording(function):
            def listing(path):
                listed.append(Path(path).name)
                return function(path)
            return listing

        with (patch("paimon.tools.files.os.scandir", recording(os.scandir)),
              patch("paimon.tools.files.os.listdir", recording(os.listdir))):
            self.assertEqual(self._glob("**/*.py"), [str(kept)])
        self.assertNotIn("node_modules", listed)
        self.assertNotIn("dep", listed)

    def test_matches_what_path_glob_matches(self) -> None:
        for relative in ("a.py", "b.txt", ".env", "src/a.py", "src/pkg/b.py", "src/pkg/.hidden/c.py",
                         "docs/a.md", "docs/src/d.py"):
            self.write(relative)
        if os.name == "posix":  # making one takes a privilege on Windows
            os.symlink(self.cwd / "src", self.cwd / "link", target_is_directory=True)
        for pattern in ("*", "*.py", "**/*.py", "**/*", "src/**/*.py", "*/a.*", "**/src/*.py",
                        "**/**/b.py", "./src/*.py", "**/.*", "[sd]*/*", "link/*.py", "link/**/*.py",
                        "src/a.py", "nope/*", "src/../docs/*"):
            with self.subTest(pattern=pattern):
                expected = [str(p) for p in self.cwd.glob(pattern) if p.is_file()]
                self.assertEqual(sorted(self._glob(pattern)), sorted(expected) or ["(no files matched)"])

    def test_a_trailing_double_star_lists_everything_below(self) -> None:
        a, b = self.write("src/a.py"), self.write("src/pkg/b.py")
        self.assertEqual(sorted(self._glob("src/**")), sorted([str(a), str(b)]))

    def test_an_absolute_pattern_is_refused_with_what_to_do_instead(self) -> None:
        with self.assertRaisesRegex(ToolError, "pass the directory to search as path"):
            self._glob(str(self.cwd / "*.py"))

    def test_a_walk_that_takes_too_long_is_given_up(self) -> None:
        self.write("src/a.py")
        with (patch("paimon.tools.files._GLOB_TIMEOUT", 0.0),
              self.assertRaisesRegex(ToolError, "glob timed out after 0 seconds")):
            self._glob("**/*.py")


class OffLoopTest(unittest.IsolatedAsyncioTestCase):
    """read_file and glob run in a thread, so neither can freeze the loop."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cwd = Path(tmp.name).resolve()
        (self.cwd / "f.txt").write_text("a\nb\n")

    async def test_they_run_off_the_event_loop(self) -> None:
        from paimon.tools import files
        threads = []

        def recording(function):
            def run(*args, **kwargs):
                threads.append(threading.current_thread())
                return function(*args, **kwargs)
            return run

        with (patch("paimon.tools.registry._read_file", recording(files._read_file)),
              patch("paimon.tools.registry._glob", recording(files._glob))):
            read = await execute_tool("read_file", {"path": "f.txt"}, Caller(cwd=self.cwd, mode="yolo"))
            found = await execute_tool("glob", {"pattern": "*.txt"}, Caller(cwd=self.cwd, mode="yolo"))

        self.assertEqual(read.text, "1  a\n2  b")
        self.assertEqual(found.text, str(self.cwd / "f.txt"))
        self.assertEqual(len(threads), 2)
        self.assertNotIn(threading.main_thread(), threads)

    async def test_a_long_read_comes_back_within_the_output_limit(self) -> None:
        (self.cwd / "f.txt").write_text("".join(f"line {n}\n" for n in range(1, 20_001)))
        result = await execute_tool("read_file", {"path": "f.txt"}, Caller(cwd=self.cwd, mode="yolo"))

        self.assertLessEqual(len(result.text), MAX_OUTPUT)
        self.assertRegex(result.text, r"read on with offset=\d+\)$")
        self.assertNotIn("truncated", result.text)


class ValidateArgsTest(unittest.TestCase):
    """TOOLS-1: one schema check gates every tool call, agent-handled included."""

    def test_valid_args_pass(self) -> None:
        self.assertIsNone(validate_args("shell", {"command": "ls"}, REGISTRY))
        self.assertIsNone(validate_args(
            "write_todos",
            {"todos": [{"content": "x", "status": "pending"}]}, REGISTRY))

    def test_missing_required_argument(self) -> None:
        self.assertIn("missing required argument 'command'",
                      validate_args("shell", {}, REGISTRY))
        self.assertIn("missing required argument 'job_id'",
                      validate_args("read_job", {}, REGISTRY))

    def test_wrong_top_level_type(self) -> None:
        self.assertIn("'todos' must be a valid list",
                      validate_args("write_todos", {"todos": "oops"}, REGISTRY))
        self.assertIn("'command' must be a valid string",
                      validate_args("shell", {"command": 42}, REGISTRY))

    def test_wrong_array_item_shape(self) -> None:
        self.assertIn("'todos[0]' must be a valid dictionary",
                      validate_args("write_todos", {"todos": ["x"]}, REGISTRY))
        self.assertIn("missing required argument 'status'",
                      validate_args("write_todos", {"todos": [{"content": "x"}]}, REGISTRY))

    def test_wrong_enum_value(self) -> None:
        error = validate_args(
            "write_todos", {"todos": [{"content": "x", "status": "bogus"}]}, REGISTRY)
        self.assertIn("'todos[0].status' must be 'pending'", error)

    def test_unknown_extra_keys_pass(self) -> None:
        self.assertIsNone(validate_args("shell", {"command": "ls", "stray": 1}, REGISTRY))

    def test_unknown_tool_is_reported(self) -> None:
        self.assertIn("unknown tool", validate_args("nope", {}, REGISTRY))


class HistoryToolsTest(unittest.TestCase):
    """search_history/read_history see the whole log, compaction included."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cwd = Path(tmp.name).resolve()
        self.session = make_session(self.cwd)
        self.ctx = ToolContext(session=self.session)

    def _user(self, text: str) -> str:
        return self.session.append_message(ModelRequest(parts=[UserPromptPart(content=text)]))

    def _tool_return(self, tool_name: str, content: str) -> str:
        part = ToolReturnPart(tool_name=tool_name, content=content, tool_call_id="call-1")
        return self.session.append_message(ModelRequest(parts=[part]))

    def test_search_finds_content_from_before_a_compaction(self) -> None:
        self._user("the database password lives in vault.yaml")
        self.session.append_compaction("earlier work summarized", [], 1000)
        self._user("carry on")
        result = _search_history({"query": "vault"}, self.ctx)
        self.assertIn("vault.yaml", result)
        self.assertIn("[2] user", result, "the hit keeps its pre-compaction seq")

    def test_compaction_summaries_match_but_kept_messages_do_not_double_count(self) -> None:
        message = ModelRequest(parts=[UserPromptPart(content="unique-marker in a kept message")])
        self.session.append_message(message)
        self.session.append_compaction("summary mentions unique-marker too", [message], 1000)
        result = _search_history({"query": "unique-marker"}, self.ctx)
        self.assertIn("2 matching parts", result,
                      "one hit for the original record, one for the summary, none for kept_messages")
        self.assertIn("compaction summary", result)

    def test_a_settled_slot_is_searched_and_read_at_its_own_seq(self) -> None:
        request = ModelRequest(parts=[
            ToolReturnPart(tool_name="shell", content="Interrupted by user.", tool_call_id=call_id)
            for call_id in ("call-1", "call-2")])
        record_id = self.session.append_message(request)
        for index in (0, 1):
            request.parts[index].content = f"settled output {index}"
            self.session.append_tool_result(record_id, index, request)

        self.assertIn("No matches", _search_history({"query": "Interrupted"}, self.ctx))
        result = _search_history({"query": "settled output 1"}, self.ctx)
        self.assertIn("[4] tool_result shell", result)
        placeholder = _read_history({"seq": 2}, self.ctx)
        self.assertNotIn("Interrupted by user.", placeholder)
        self.assertIn("seq 3, 4", placeholder)
        self.assertIn("settled output 0", _read_history({"seq": 3}, self.ctx))

    def test_a_replaced_record_is_searched_only_in_its_final_form(self) -> None:
        record_id = self._tool_return("shell", "first-draft output")
        replacement = ModelRequest(parts=[ToolReturnPart(
            tool_name="shell", content="final output", tool_call_id="call-1")])
        self.session.append_message(replacement, replaces=record_id)
        self.assertIn("No matches", _search_history({"query": "first-draft"}, self.ctx))
        result = _search_history({"query": "final output"}, self.ctx)
        self.assertIn("[3]", result, "the hit carries the replacement line's seq")

    def test_the_history_tools_own_output_is_not_searched(self) -> None:
        self._tool_return("search_history", "[2] user: needle from an earlier search")
        self._tool_return("shell", "a real needle")
        result = _search_history({"query": "needle"}, self.ctx)
        self.assertIn("1 matching part", result)
        self.assertIn("tool_result shell", result)

    def test_an_invalid_regex_falls_back_to_a_literal_search(self) -> None:
        self._user("weird chars: a[b")
        result = _search_history({"query": "a[b"}, self.ctx)
        self.assertIn("searched literally", result)
        self.assertIn("a[b", result)

    def test_a_corrupt_line_keeps_later_seq_numbers_in_place(self) -> None:
        self._user("before the corruption")
        with self.session.path.open("a", encoding="utf-8") as file:
            file.write("this is not json\n")
        self._user("after the corruption")
        result = _search_history({"query": "after the corruption"}, self.ctx)
        self.assertIn("[4] user", result)
        self.assertIn("<corrupt>", _read_history({"seq": 3}, self.ctx))

    def test_max_results_truncation_reports_the_total(self) -> None:
        for i in range(5):
            self._user(f"needle number {i}")
        result = _search_history({"query": "needle", "max_results": 2}, self.ctx)
        self.assertIn("5 matching parts", result)
        self.assertIn("showing the first 2", result)
        self.assertEqual(len(result.splitlines()), 3)

    def test_read_history_returns_full_records_by_seq(self) -> None:
        self._user("short question")
        self._tool_return("shell", "line one\nline two")
        result = _read_history({"seq": 2, "count": 2}, self.ctx)
        self.assertIn("[2] user  short question", result)
        self.assertIn("line one\nline two", result, "full mode keeps newlines")

    def test_read_history_does_not_return_a_superseded_revision(self) -> None:
        """LOG-1: the pre-seeded interrupted placeholder must not be handed to
        the model as if the interruption really happened."""
        record_id = self._tool_return("shell", "Interrupted by user.")
        replacement = ModelRequest(parts=[ToolReturnPart(
            tool_name="shell", content="ok (exit code 0)", tool_call_id="call-1")])
        self.session.append_message(replacement, replaces=record_id)
        result = _read_history({"seq": 2}, self.ctx)
        self.assertNotIn("Interrupted by user.", result)
        self.assertIn("superseded revision", result)
        self.assertIn("seq 3", result)
        self.assertIn("ok (exit code 0)", _read_history({"seq": 3}, self.ctx))

    def test_read_history_rejects_a_seq_outside_the_log(self) -> None:
        self._user("only entry")
        for seq in (99, 0):
            with self.assertRaisesRegex(ToolError, "out of range"):
                _read_history({"seq": seq}, self.ctx)

    def test_read_history_stops_at_its_output_budget_with_a_note(self) -> None:
        self._user("x" * (MAX_OUTPUT - 2000))
        self._user("y" * (MAX_OUTPUT - 2000))
        result = _read_history({"seq": 2, "count": 2}, self.ctx)
        self.assertLess(len(result), MAX_OUTPUT)
        self.assertIn("stopped before seq 3", result)

    def test_a_single_oversized_record_is_truncated_rather_than_dropped(self) -> None:
        self._user("z" * (MAX_OUTPUT + 5000))
        result = _read_history({"seq": 2}, self.ctx)
        self.assertLess(len(result), MAX_OUTPUT)
        self.assertIn("record truncated", result)

    def test_both_tools_error_readably_without_a_session(self) -> None:
        ctx = ToolContext()
        for name, args in (("search_history", {"query": "x"}), ("read_history", {"seq": 1})):
            result = asyncio.run(execute_tool(name, args, Caller(cwd=self.cwd, mode="yolo", ctx=ctx)))
            self.assertEqual((result.text, result.status),
                             ("Error: no session log available", "failed"))

    def test_a_job_notice_is_labelled_as_one_not_as_the_user(self) -> None:
        self.session.append_message(job_message("agent ab12 finished:\nneedle found"))
        self._user("[job] needle typed by the user")
        result = _search_history({"query": "needle"}, self.ctx)
        self.assertIn("[2] job: ", result)
        self.assertIn("[3] user: ", result)

    def test_history_tools_are_always_allowed_reads(self) -> None:
        for mode in MODES:
            self.assertEqual(gate("search_history", {"query": "x"}, Caller(cwd=self.cwd, mode=mode)), "allow")
            self.assertEqual(gate("read_history", {"seq": 1}, Caller(cwd=self.cwd, mode=mode)), "allow")


class CallSummaryTest(unittest.TestCase):
    """How a call of every tool reads on one line: (args, the TUI entry's
    summary, the raw detail headless output, ``paimon log`` and nested-call
    records show)."""

    CASES = {
        "read_file": ({"path": "a.py", "offset": 3, "limit": 20}, "a.py · from line 3 · up to 20 lines", "a.py"),
        "write_file": ({"path": "x.py", "content": "a\nb\nc"}, "x.py · 3 lines", "x.py"),
        "edit_file": ({"path": "e.py", "old_string": "a\nb\nc", "new_string": "a\nB\nc\nd"},
                      "e.py · +2 −1", "e.py"),
        "glob": ({"pattern": "**/*.py", "path": "."}, "**/*.py", "."),
        "grep": ({"pattern": "def \\w+", "path": "src"}, "def \\w+ in src", "src"),
        "web_search": ({"query": "textual 8"}, "textual 8", "textual 8"),
        "shell": ({"command": "ls  -la\n| wc"}, "ls -la | wc", "ls  -la\n| wc"),
        "search_history": ({"query": "marker"}, "1 argument", "marker"),
        "read_history": ({"seq": 4}, "1 argument", '{"seq": 4}'),
        "write_todos": ({"todos": []}, "1 argument", '{"todos": []}'),
        "ask_user": ({"question": "which?", "options": ["a"]}, "which?", "which?"),
        "spawn_agent": ({"prompt": "do x"}, "do x", '{"prompt": "do x"}'),
        "list_models": ({}, "0 arguments", "{}"),
        "run_background": ({"command": ""}, "(empty command)", '{"command": ""}'),
        "read_job": ({"job_id": "j1", "mode": "all"}, "j1", '{"job_id": "j1", "mode": "all"}'),
        "stop_job": ({"job_id": "j1"}, "j1", '{"job_id": "j1"}'),
        "run_code": ({"code": "print(1)\nprint(2)"}, "print(1) print(2)", "print(1)\nprint(2)"),
        "textual_inspect": ({}, "active screen", "{}"),
        "textual_eval": ({"expression": "app.screen"}, "app.screen", '{"expression": "app.screen"}'),
        "textual_exec": ({"code": "x = 1"}, "x = 1", "x = 1"),
        "textual_apply_css": ({"css": "Screen {}"}, "1 argument", '{"css": "Screen {}"}'),
        "textual_screenshot": ({"path": "s.svg"}, "s.svg", "s.svg"),
        # Replayed from an old session log: no tool goes by that name any more.
        "gone_tool": ({"path": "old.py", "x": 1}, "old.py", "old.py"),
    }

    def test_every_tool_is_covered(self) -> None:
        from paimon.textual_debug import TextualDebugBridge
        self.assertLessEqual({*REGISTRY, *TextualDebugBridge().toolset()}, set(self.CASES))

    def test_each_call_reads_as_it_always_has(self) -> None:
        from paimon.logtext import summarize_call
        from paimon.ui import tool_call_summary
        for name, (args, entry, raw) in self.CASES.items():
            with self.subTest(name):
                self.assertEqual(tool_call_summary(name, args), entry)
                self.assertEqual(summarize_call(args), raw)
