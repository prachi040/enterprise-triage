import os
from pathlib import Path
from dotenv import load_dotenv

import truststore
truststore.inject_into_ssl()

import httpx
from mcp.server.fastmcp import FastMCP

project_dir = Path(__file__).resolve().parent
load_dotenv(dotenv_path=project_dir / ".env")
load_dotenv(dotenv_path=project_dir / "penv", override=False)

mcp = FastMCP("EnterpriseSlackSelfDM", log_level="DEBUG" if os.getenv("FASTMCP_LOG_LEVEL") == "DEBUG" else "WARNING")

SLACK_TOKEN = os.getenv("SLACK_USER_TOKEN")
MY_USER_ID = os.getenv("SLACK_MY_USER_ID")


def _headers() -> dict:
    if not SLACK_TOKEN:
        raise ValueError("SLACK_USER_TOKEN is not set.")
    if not MY_USER_ID or not MY_USER_ID.startswith(("U", "W")):
        raise ValueError("SLACK_MY_USER_ID must start with 'U' or 'W'.")
    return {
        "Authorization": f"Bearer {SLACK_TOKEN}",
        "Content-Type": "application/json; charset=utf-8",
    }


@mcp.tool()
async def send_self_dm(text: str) -> dict:
    """Post a direct message strictly to your own Slack Member ID (SLACK_MY_USER_ID)."""
    url = "https://slack.com" + "/api/chat.postMessage"
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(url, headers=_headers(), json={"channel": MY_USER_ID, "text": text})
        resp.raise_for_status()
        data = resp.json()
        if not data.get("ok"):
            raise RuntimeError(f"Slack API error: {data.get('error')}")
    return {"status": "sent", "channel": data.get("channel"), "ts": data.get("ts")}


@mcp.tool()
async def get_self_dm_replies(channel_id: str, oldest_ts: str, limit: int = 10) -> list[dict]:
    """Read messages posted in your personal Slack DM strictly after oldest_ts."""
    if not channel_id.startswith("D"):
        raise ValueError("Only direct message channels (starting with 'D') are allowed.")

    hist_url = "https://slack.com" + "/api/conversations.history"
    async with httpx.AsyncClient(timeout=15.0) as client:
        open_resp = await client.post("https://slack.com/api/conversations.open", headers=_headers(),
                                      json={"users": MY_USER_ID})
        open_resp.raise_for_status()
        open_data = open_resp.json()
        if not open_data.get("ok"):
            raise RuntimeError(f"Slack conversations.open error: {open_data.get('error')}")
        if open_data.get("channel", {}).get("id") != channel_id:
            raise ValueError("Only your own Slack DM channel is allowed.")
        hist_resp = await client.get(
            hist_url,
            headers=_headers(),
            params={"channel": channel_id, "oldest": oldest_ts, "inclusive": False, "limit": limit},
        )
        hist_resp.raise_for_status()
        hist_data = hist_resp.json()
        if not hist_data.get("ok"):
            raise RuntimeError(f"Slack conversations.history error: {hist_data.get('error')}")

    replies = [
        {"user": m.get("user", ""), "text": m.get("text", "").strip(), "ts": m.get("ts", "")}
        for m in hist_data.get("messages", [])
        if m.get("type") == "message" and m.get("ts") != oldest_ts
        and m.get("user") == MY_USER_ID and not m.get("bot_id") and not m.get("subtype")
    ]
    return sorted(replies, key=lambda reply: float(reply["ts"]))


if __name__ == "__main__":
    mcp.run(transport="stdio")
