import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from langchain_core.messages import HumanMessage, SystemMessage

import autonomous_agents
from copilot_model import CopilotChatModel, login_copilot


class CopilotModelTests(unittest.IsolatedAsyncioTestCase):
    async def test_copilot_disables_tools_and_passes_model_and_system_prompt(self):
        from copilot.session_events import AssistantMessageData

        session = AsyncMock()
        session.send_and_wait.return_value = SimpleNamespace(data=AssistantMessageData(content="OK", message_id="1"))
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.get_auth_status.return_value = SimpleNamespace(is_authenticated=True)
        client.create_session.return_value = session
        with patch("copilot.CopilotClient", return_value=client) as constructor:
            model = CopilotChatModel(model_name="gpt-5")
            result = await model.ainvoke([SystemMessage(content="Follow this"), HumanMessage(content="Hello")])
        self.assertEqual(result.content, "OK")
        self.assertEqual(constructor.call_args.kwargs["mode"], "coding-agent")
        self.assertIsNone(constructor.call_args.kwargs["github"])
        self.assertIsNotNone(constructor.call_args.kwargs["runtime"])
        options = client.create_session.await_args.kwargs
        self.assertEqual(options["model"], "gpt-5")
        self.assertEqual(options["system_message"], {"mode": "replace", "content": "Follow this"})
        self.assertEqual(options["tools"], {"available_tools": [], "definitions": []})
        self.assertFalse(options["enable_config_discovery"])
        session.send_and_wait.assert_awaited_once_with("HUMAN:\nHello", timeout=120)
        session.disconnect.assert_awaited_once()

    async def test_empty_copilot_response_fails_explicitly(self):
        session = AsyncMock()
        session.send_and_wait.return_value = None
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.get_auth_status.return_value = SimpleNamespace(is_authenticated=True)
        client.create_session.return_value = session
        with patch("copilot.CopilotClient", return_value=client):
            with self.assertRaisesRegex(RuntimeError, "no assistant response"):
                await CopilotChatModel().ainvoke([HumanMessage(content="Hello")])

    async def test_login_uses_sdk_device_flow(self):
        from copilot.rpc import AccountAuthenticateStepKind

        client = AsyncMock()
        client.__aenter__.return_value = client
        client.get_auth_status.return_value = SimpleNamespace(is_authenticated=False)
        client.rpc.account.authenticate.begin.return_value = SimpleNamespace(flow_id="flow")
        client.rpc.account.authenticate.advance.side_effect = [
            SimpleNamespace(kind=AccountAuthenticateStepKind.DEVICE_CODE, verification_uri="https://github.com/login/device",
                            url=None, user_code="ABCD-EFGH", interval=1, expires_in=60),
            SimpleNamespace(kind=AccountAuthenticateStepKind.COMPLETED),
        ]
        with patch("copilot_model.copilot_client", return_value=client), \
                patch("copilot_model.webbrowser.open") as browser, \
                patch("copilot_model.asyncio.sleep", new=AsyncMock()), \
                patch("builtins.print") as output:
            await login_copilot()
        self.assertEqual(client.rpc.account.authenticate.begin.await_args.args[0].to_dict(),
                         {"kind": "gitHub", "method": "device-code"})
        browser.assert_called_once_with("https://github.com/login/device")
        self.assertTrue(any("ABCD-EFGH" in str(call) for call in output.call_args_list))

    def test_provider_selection_and_openai_compatibility(self):
        self.assertIsInstance(autonomous_agents.build_llm("copilot"), CopilotChatModel)
        self.assertEqual(autonomous_agents.build_llm("copilot", "gpt-5").model_name, "gpt-5")
        self.assertIsInstance(autonomous_agents.build_llm("openai-compatible"), autonomous_agents.ChatOpenAI)
        self.assertEqual(autonomous_agents.parse_args(["--llm", "copilot", "--model", "gpt-5"]).model, "gpt-5")


if __name__ == "__main__":
    unittest.main()
