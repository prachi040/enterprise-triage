import asyncio
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import autonomous_agents as agents
import filesystem_mcp_server as filesystem


class FakeTool:
    def __init__(self, name, calls, replies):
        self.name, self.calls, self.replies = name, calls, replies

    async def ainvoke(self, args):
        self.calls.append((self.name, args))
        if self.name == "get_local_triage_files":
            return json.dumps({"items": getattr(self, "files", [{"subject": "notes.txt"}])})
        if self.name == "list_folders":
            return json.dumps({"items": []})
        if self.name == "write_briefing":
            return json.dumps({"status": "success", "path": "briefings/daily_briefing.md"})
        if self.name == "get_unread_gmail_messages":
            return json.dumps([{"message_id": "real", "subject": "Real subject", "sender_email": "a@example.com"}])
        if self.name == "search_linkedin_jobs":
            return '{"url":"https://example.com/1","title":"Engineer","company":"Example"}\n{"url":"https://example.com/2","title":"Other","company":"Example"}'
        if self.name == "send_self_dm":
            return json.dumps({"channel": "D123", "ts": str(len(self.calls))})
        if self.name == "get_self_dm_replies":
            return json.dumps([{"text": self.replies.pop(0)}] if self.replies else [])
        if self.name == "move_file":
            return json.dumps({"status": "success"})
        return json.dumps({"status": "success"})


class FakeAgent:
    async def ainvoke(self, state, **kwargs):
        message = state["messages"][0].content
        if "Analyze these unread" in message:
            content = 'Email summary\n```json\n[{"message_id":"real","subject":"Fake subject","priority":"P1","summary":"Action"}]\n```'
        else:
            content = ('File summary\n```json\n[{"filename":"notes.txt","folder":"topics"},'
                       '{"filename":"fake.txt","folder":"topics"},{"filename":"../outside","folder":"topics"}]\n```')
        return {"messages": [SimpleNamespace(content=content)]}


class AutonomousAgentTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []
        self.replies = []
        self.scripts = []
        tool_names = {
            "filesystem_mcp_server.py": ["get_local_triage_files", "list_folders", "write_briefing", "move_file"],
            "gmail_mcp_server.py": ["get_unread_gmail_messages", "trash_gmail_message", "mark_gmail_read", "send_gmail_reply"],
            "playwright_linkedin_mcp_server.py": ["search_linkedin_jobs", "prepare_linkedin_application"],
            "slack_mcp_server.py": ["send_self_dm", "get_self_dm_replies"],
        }

        async def load(script):
            self.scripts.append(script)
            return [FakeTool(name, self.calls, self.replies) for name in tool_names[script]]

        self.patchers = [
            patch.object(agents, "load_mcp_tools", side_effect=load),
            patch.object(agents, "create_agent", return_value=FakeAgent()),
            patch.object(agents, "company_llm", SimpleNamespace(ainvoke=AsyncMock(return_value=SimpleNamespace(content="Briefing")))),
        ]
        for patcher in self.patchers:
            patcher.start()
        self.addCleanup(lambda: [patcher.stop() for patcher in reversed(self.patchers)])
        self.real_sleep = asyncio.sleep

        async def fast_sleep(_):
            await self.real_sleep(0.01)

        sleep = patch.object(agents.asyncio, "sleep", new=fast_sleep)
        sleep.start()
        self.addCleanup(sleep.stop)

    def test_selection_defaults_aliases_and_validation(self):
        self.assertEqual(agents.parse_agent_names(None), ["gmail", "linkedin", "filesystem"])
        self.assertEqual(agents.parse_args(["--agent", "fs", "--agent", "gmail,fs"]).selected, ["filesystem", "gmail"])
        self.assertEqual(agents.parse_args(["linkedin", "--no-slack"]).selected, ["linkedin"])
        with self.assertRaises(ValueError):
            agents.parse_agent_names(["invalid"])

    async def test_selected_graph_loads_only_selected_integrations(self):
        graph = await agents.build_autonomous_graph(["gmail"], slack=False)
        self.assertEqual(self.scripts, ["gmail_mcp_server.py"])
        self.assertEqual(set(graph.nodes), {"__start__", "gmail_agent", "supervisor"})
        result = await graph.ainvoke({})
        self.assertEqual(result["final_briefing"], "Briefing")
        self.assertEqual([name for name, _ in self.calls], ["get_unread_gmail_messages"])

    async def test_read_only_filesystem_previews_real_moves_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TRIAGE_FS_BASE_DIR": tmp}):
            Path(tmp, "notes.txt").write_text("notes")
            graph = await agents.build_autonomous_graph(["filesystem"], slack=False)
            with contextlib.redirect_stdout(io.StringIO()) as output:
                result = await graph.ainvoke({})
            self.assertEqual(result["proposed_moves"], [])
            self.assertTrue(Path(tmp, "notes.txt").exists())
            self.assertIn("notes.txt → topics/", output.getvalue())
            self.assertNotIn("fake.txt", output.getvalue())
            self.assertNotIn("move_file", [name for name, _ in self.calls])
            self.assertNotIn("write_briefing", [name for name, _ in self.calls])

    async def test_filesystem_moves_only_after_explicit_slack_approval(self):
        self.replies.extend(["1"])
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TRIAGE_FS_BASE_DIR": tmp}):
            Path(tmp, "notes.txt").write_text("notes")
            graph = await agents.build_autonomous_graph(["filesystem"], slack=True, approval_timeout=1)
            await graph.ainvoke({})
            moves = [args for name, args in self.calls if name == "move_file"]
            self.assertEqual(moves, [{"source": "notes.txt", "destination": "topics/notes.txt"}])
            prompts = [args["text"] for name, args in self.calls if name == "send_self_dm"]
            self.assertTrue(any("Do you want me to move" in text and "notes.txt" in text for text in prompts))
            self.assertFalse(any("fake.txt" in text for text in prompts))

    async def test_filesystem_uses_screenshots_fallback_for_unusable_model_plan(self):
        filename = "Screenshot 2026-12-21 at 10.15.00 PM.png"
        empty_agent = SimpleNamespace(ainvoke=AsyncMock(return_value={
            "messages": [SimpleNamespace(content="Organize screenshots into date-based subfolders.\n```json\n[]\n```")]}))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TRIAGE_FS_BASE_DIR": tmp}), \
                patch.object(FakeTool, "files", [{"subject": filename}], create=True), \
                patch.object(agents, "create_agent", return_value=empty_agent):
            Path(tmp, filename).write_bytes(b"png")
            Path(tmp, "Screenshots").mkdir()
            self.replies.append("yes")
            graph = await agents.build_autonomous_graph(["filesystem"], slack=True, approval_timeout=1)
            with contextlib.redirect_stdout(io.StringIO()) as output:
                await graph.ainvoke({})
            moves = [args for name, args in self.calls if name == "move_file"]
            self.assertEqual(moves, [{"source": filename, "destination": f"Screenshots/{filename}"}])
            self.assertIn(filename, output.getvalue())
            self.assertIn("filename/type rules", output.getvalue())

    async def test_explicit_yes_moves_without_slack_and_custom_folder(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TRIAGE_FS_BASE_DIR": tmp}):
            Path(tmp, "notes.txt").write_text("notes")
            graph = await agents.build_autonomous_graph(["filesystem"], slack=False, filesystem_auto_approve=True,
                                                        filesystem_folder="my_folder", filesystem_limit=0)
            await graph.ainvoke({})
            self.assertEqual([args for name, args in self.calls if name == "move_file"],
                             [{"source": "notes.txt", "destination": "my_folder/notes.txt"}])
            self.assertNotIn("slack_mcp_server.py", self.scripts)
            self.assertEqual([args for name, args in self.calls if name == "get_local_triage_files"],
                             [{"subdirectory": "", "limit": 0}])

    async def test_gmail_confirms_delete_and_uses_real_subject(self):
        self.replies.extend(["delete 1", "yes", "done"])
        graph = await agents.build_autonomous_graph(["gmail"], slack=True, approval_timeout=1)
        await graph.ainvoke({})
        self.assertEqual([args for name, args in self.calls if name == "trash_gmail_message"],
                         [{"message_id": "real"}])
        prompts = [args["text"] for name, args in self.calls if name == "send_self_dm"]
        self.assertTrue(any("Do you want me to move #1 Real subject to Trash?" in text for text in prompts))
        self.assertFalse(any("Fake subject" in text for text in prompts))

    async def test_linkedin_confirms_before_preparing_and_never_submits(self):
        self.replies.extend(["apply 1", "yes"])
        graph = await agents.build_autonomous_graph(["linkedin"], slack=True, approval_timeout=1, linkedin_playwright=True)
        await graph.ainvoke({})
        prepared = [args for name, args in self.calls if name == "prepare_linkedin_application"]
        self.assertEqual(prepared, [{"job_url": "https://example.com/1", "resume_path": ""}])
        prompts = [args["text"] for name, args in self.calls if name == "send_self_dm"]
        self.assertTrue(any("Do you want me to open and pre-fill" in text for text in prompts))
        self.assertTrue(any("never submit" in text for text in prompts))

    async def test_linkedin_timeout_does_not_prepare(self):
        graph = await agents.build_autonomous_graph(["linkedin"], slack=True, approval_timeout=1, linkedin_playwright=True)
        await graph.ainvoke({})
        self.assertNotIn("prepare_linkedin_application", [name for name, _ in self.calls])


class McpLoggingTests(unittest.TestCase):
    def test_protocol_noise_is_hidden_unless_debug(self):
        command = ("import asyncio, autonomous_agents as a; a.configure_logging(%s); "
                   "asyncio.run(a.load_mcp_tools('filesystem_mcp_server.py'))")
        for debug in (False, True):
            result = subprocess.run([sys.executable, "-c", command % debug], cwd=agents.project_dir,
                                    capture_output=True, text=True, check=True)
            self.assertEqual("Processing request of type ListToolsRequest" in result.stderr, debug)

    def test_filesystem_lists_binary_files_and_rejects_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(filesystem, "BASE_DIR", Path(tmp).resolve()):
            Path(tmp, "report.pdf").write_bytes(b"\xff\x00")
            Path(tmp, "keep.txt").write_text("keep")
            Path(tmp, "target").mkdir()
            Path(tmp, "target/keep.txt").write_text("existing")
            items = json.loads(filesystem.get_local_triage_files())["items"]
            self.assertEqual({item["subject"] for item in items}, {"report.pdf", "keep.txt"})
            self.assertIn("Binary file", next(item for item in items if item["subject"] == "report.pdf")["snippet"])
            result = json.loads(filesystem.move_file("keep.txt", "target/keep.txt"))
            self.assertEqual(result["status"], "error")
            self.assertEqual(Path(tmp, "target/keep.txt").read_text(), "existing")


if __name__ == "__main__":
    unittest.main()
