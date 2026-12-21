import unittest
from unittest.mock import AsyncMock, Mock, patch

import slack_mcp_server as slack


class SlackApprovalTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_own_dm_and_human_replies_are_accepted(self):
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.post.return_value = Mock()
        client.get.return_value = Mock()
        client.post.return_value.json.return_value = {"ok": True, "channel": {"id": "D123"}}
        client.get.return_value.json.return_value = {"ok": True, "messages": [
            {"type": "message", "user": "U123", "text": "newer", "ts": "3"},
            {"type": "message", "user": "B123", "text": "bot", "ts": "2"},
            {"type": "message", "user": "U123", "text": "older", "ts": "1"},
            {"type": "message", "user": "U999", "text": "other human", "ts": "0.5"},
        ]}
        with patch.object(slack, "SLACK_TOKEN", "test"), patch.object(slack, "MY_USER_ID", "U123"), \
                patch.object(slack.httpx, "AsyncClient", return_value=client):
            replies = await slack.get_self_dm_replies("D123", "0")
        self.assertEqual([reply["text"] for reply in replies], ["older", "newer"])

    async def test_refuses_another_dm_channel(self):
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.post.return_value = Mock()
        client.post.return_value.json.return_value = {"ok": True, "channel": {"id": "D123"}}
        with patch.object(slack, "SLACK_TOKEN", "test"), patch.object(slack, "MY_USER_ID", "U123"), \
                patch.object(slack.httpx, "AsyncClient", return_value=client):
            with self.assertRaisesRegex(ValueError, "Only your own"):
                await slack.get_self_dm_replies("D999", "0")
        client.get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
