import dataclasses
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from paimon import config as config_module
from paimon.agent import Agent, AgentBusyError
from paimon.config import Config, user_memory_path
from paimon.prompt import MEMORY_MAX_CHARS, build_system_prompt
from paimon.session import job_message, job_text
from paimon.tools.registry import REGISTRY

from tests.support.agent import session_records, stub_model


class PromptCase(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.cwd = Path(directory.name)

    def open(self, config: Config | None = None, **kwargs) -> Agent:
        agent = Agent.open(cwd=self.cwd, config=config or Config(model="test:stub"), **kwargs)
        self.addCleanup(agent.close)
        return agent


class IntroTest(PromptCase):
    def test_a_configured_intro_replaces_the_opening_and_reaches_children(self) -> None:
        agent = self.open(Config(model="test:stub", intro="You are a gardener."))
        child = agent._open_child(None)
        self.addCleanup(child.close)
        for prompt in (agent.system_prompt, child.system_prompt):
            self.assertTrue(prompt.startswith("You are a gardener.\n\nGuidelines:"))

    def test_intro_is_read_from_the_config_file(self) -> None:
        path = config_module.config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"intro": "Hello.", "serve": {"mode": "read"}, "theme": "x"}))
        self.assertEqual(Config.load().intro, "Hello.")
        self.assertEqual(config_module.read_section("serve"), {"mode": "read"})
        self.assertEqual(config_module.read_section("theme"), {})
        self.assertEqual(config_module.read_section("missing"), {})


class MemoryTest(PromptCase):
    def write_user_memory(self, text: str) -> Path:
        path = user_memory_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def test_without_files_only_an_agent_that_can_write_hears_of_memory(self) -> None:
        self.assertNotIn("MEMORY.md", build_system_prompt(self.cwd, tool_names={"read_file"}))
        prompt = build_system_prompt(self.cwd)
        self.assertNotIn("<memory", prompt)
        self.assertIn(f"{user_memory_path()}: the user's memory", prompt)
        self.assertIn("does not exist yet", prompt)
        self.assertIn("This directory keeps no memory of its own", prompt)
        self.assertFalse(user_memory_path().exists())

    def test_the_memory_file_is_loaded_and_its_upkeep_asked_of_who_can_edit(self) -> None:
        (self.cwd / "MEMORY.md").write_text("- likes tea", encoding="utf-8")
        prompt = build_system_prompt(self.cwd)
        self.assertIn("\n- likes tea\n</memory>", prompt)
        self.assertIn("long-term memory", prompt)
        self.assertNotIn("keeps no memory of its own", prompt)
        reader = build_system_prompt(self.cwd, tool_names={"read_file"})
        self.assertIn("likes tea", reader)
        self.assertIn("not current truth", reader)
        self.assertNotIn("long-term memory", reader)

    def test_the_users_memory_comes_before_the_directorys(self) -> None:
        self.write_user_memory("- answers in French")
        (self.cwd / "MEMORY.md").write_text("- deploys on Friday", encoding="utf-8")
        prompt = build_system_prompt(self.cwd)
        self.assertLess(prompt.index("answers in French"), prompt.index("deploys on Friday"))
        self.assertNotIn("does not exist yet", prompt)

    def test_an_unattended_agent_reads_memory_but_is_not_asked_to_keep_it(self) -> None:
        self.write_user_memory("- answers in French")
        (self.cwd / "MEMORY.md").write_text("- deploys on Friday", encoding="utf-8")
        for unattended in (True, False):
            agent = self.open(unattended=unattended)
            self.assertIn("answers in French", agent.system_prompt)
            self.assertIn("deploys on Friday", agent.system_prompt)
            self.assertEqual("long-term memory" in agent.system_prompt, not unattended)
            self.assertFalse(agent.refresh_prompt(), "a refresh composes the same prompt")

    def test_the_users_memory_is_loaded_once_in_its_own_directory(self) -> None:
        path = self.write_user_memory("- answers in French")
        prompt = build_system_prompt(path.parent)
        self.assertEqual(prompt.count("answers in French"), 1)
        self.assertNotIn("keeps no memory of its own", prompt)

    def test_only_the_head_of_a_long_one_is_loaded(self) -> None:
        (self.cwd / "MEMORY.md").write_text("a" * MEMORY_MAX_CHARS + "TAIL", encoding="utf-8")
        prompt = build_system_prompt(self.cwd)
        self.assertNotIn("TAIL", prompt)
        self.assertIn(f"MEMORY.md is {MEMORY_MAX_CHARS + 4} characters", prompt)


class RefreshTest(PromptCase):
    def snapshots(self, agent: Agent) -> int:
        return sum(record["type"] == "system_prompt" for record in session_records(agent.session))

    def test_refresh_records_a_changed_prompt_once_and_keeps_the_role(self) -> None:
        agent = self.open(append_system_prompt="Role.")
        self.assertFalse(agent.refresh_prompt())
        self.assertEqual(self.snapshots(agent), 1)
        (self.cwd / "MEMORY.md").write_text("new fact", encoding="utf-8")
        self.assertTrue(agent.refresh_prompt())
        self.assertIn("new fact", agent.system_prompt)
        self.assertTrue(agent.system_prompt.endswith("Role."))
        self.assertEqual(self.snapshots(agent), 2)
        self.assertEqual(agent.session.system_prompt_parts(), (agent.system_prompt, "Role."))


class MidTurnTest(unittest.IsolatedAsyncioTestCase):
    async def test_refresh_and_record_are_refused_during_a_turn(self) -> None:
        with tempfile.TemporaryDirectory() as directory, \
                patch("paimon.agent.build_model", return_value=stub_model()), \
                Agent.open(cwd=Path(directory), config=Config(model="test:stub")) as agent:
            events = agent.run("hi")
            await anext(events)
            with self.assertRaises(AgentBusyError):
                agent.refresh_prompt()
            with self.assertRaises(AgentBusyError):
                agent.record(job_message("x"))
            await events.aclose()
            agent.record(job_message("later"))
            self.assertEqual(job_text(agent.history[-1]), "later")


class InheritedToolTest(PromptCase):
    def test_a_tool_that_is_not_inherited_stays_with_its_agent(self) -> None:
        own = dataclasses.replace(REGISTRY["glob"], inherited=False)
        agent = self.open(toolset={**REGISTRY, "own": own})
        child = agent._open_child(None)
        self.addCleanup(child.close)
        self.assertIn("own", agent.toolset)
        self.assertNotIn("own", child.toolset)
        self.assertIn("glob", child.toolset)
