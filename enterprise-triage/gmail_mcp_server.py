import base64
import hashlib
import os
import secrets
import sys
import time
import urllib.parse
import webbrowser
from email.message import EmailMessage
from email.utils import parseaddr
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from dotenv import load_dotenv

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import httpx
from bs4 import BeautifulSoup
from mcp.server.fastmcp import FastMCP

GMAIL_MESSAGES_URL = "https://gmail." + "googleapis.com/gmail/v1/users/me/messages"
OAUTH_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"
GMAIL_OAUTH_SCOPE = "https://www.googleapis.com/auth/gmail.modify"
GMAIL_WEB_INBOX_URL = "https://mail.google.com/mail/u/0/#inbox/"

project_dir = Path(__file__).resolve().parent
load_dotenv(dotenv_path=project_dir / ".env")
load_dotenv(dotenv_path=project_dir / "penv", override=False)

mcp = FastMCP("EnterpriseGmail", log_level="DEBUG" if os.getenv("FASTMCP_LOG_LEVEL") == "DEBUG" else "WARNING")

# In-memory token cache so we don't hit Google's token endpoint on every API call
_TOKEN_CACHE: dict[str, str | float] = {
    "access_token": os.getenv("GMAIL_ACCESS_TOKEN", ""),
    "expires_at": 0.0,
}


async def _refresh_access_token(client: httpx.AsyncClient) -> str:
    """Exchanges GMAIL_REFRESH_TOKEN for a fresh short-lived access token."""
    client_id = os.getenv("GMAIL_CLIENT_ID")
    client_secret = os.getenv("GMAIL_CLIENT_SECRET")
    refresh_token = os.getenv("GMAIL_REFRESH_TOKEN")

    if not all([client_id, client_secret, refresh_token]):
        raise ValueError(
            "Gmail access token expired and refresh credentials are missing. "
            "Set GMAIL_CLIENT_ID, GMAIL_CLIENT_SECRET, and GMAIL_REFRESH_TOKEN in .env."
        )

    resp = await client.post(
        OAUTH_TOKEN_URL,
        data={
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        },
    )
    if resp.status_code != 200:
        raise RuntimeError(
            f"Google token refresh failed ({resp.status_code}): {resp.text}. "
            "Run 'python gmail_mcp_server.py --auth' to generate a matching refresh token."
        )
    data = resp.json()

    new_token = data["access_token"]
    expires_in = float(data.get("expires_in", 3600))
    _TOKEN_CACHE["access_token"] = new_token
    # Refresh 60 seconds early to prevent mid-request expiry
    _TOKEN_CACHE["expires_at"] = time.time() + max(60.0, expires_in - 60.0)
    return new_token


async def _get_valid_gmail_token(client: httpx.AsyncClient, force_refresh: bool = False) -> str:
    """Returns a valid Gmail access token, refreshing automatically when needed."""
    cached = str(_TOKEN_CACHE.get("access_token") or "")
    expires_at = float(_TOKEN_CACHE.get("expires_at") or 0.0)

    if force_refresh or not cached or (expires_at > 0.0 and time.time() >= expires_at):
        if os.getenv("GMAIL_REFRESH_TOKEN"):
            return await _refresh_access_token(client)
        if not cached:
            raise ValueError("GMAIL_ACCESS_TOKEN is not set and no GMAIL_REFRESH_TOKEN is available.")

    return cached


async def _gmail_request(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    **kwargs,
) -> httpx.Response:
    """Executes a Gmail API request and retries once with a refreshed token on HTTP 401."""
    token = await _get_valid_gmail_token(client)
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    resp = await client.request(method, url, headers=headers, **kwargs)

    if resp.status_code == 401 and os.getenv("GMAIL_REFRESH_TOKEN"):
        token = await _get_valid_gmail_token(client, force_refresh=True)
        headers["Authorization"] = f"Bearer {token}"
        resp = await client.request(method, url, headers=headers, **kwargs)

    resp.raise_for_status()
    return resp


def extract_body(payload: dict) -> str:
    """Recursively extract and clean plain/HTML text from a Gmail message payload."""
    body_data = ""
    if "parts" in payload:
        for part in payload["parts"]:
            mime = part.get("mimeType", "")
            if mime == "text/plain" and "data" in part.get("body", {}):
                body_data = part["body"]["data"]
                break
            elif mime == "text/html" and "data" in part.get("body", {}):
                body_data = part["body"]["data"]
            elif "parts" in part:
                nested = extract_body(part)
                if nested:
                    return nested
    elif "data" in payload.get("body", {}):
        body_data = payload["body"]["data"]

    if not body_data:
        return ""

    decoded = base64.urlsafe_b64decode(body_data).decode("utf-8", errors="ignore")
    soup = BeautifulSoup(decoded, "html.parser")
    return " ".join(soup.get_text(separator=" ").split())[:1500]


def _build_oauth_authorization_url(
    client_id: str,
    redirect_uri: str,
    state: str,
    code_challenge: str,
) -> str:
    params = urllib.parse.urlencode({
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": GMAIL_OAUTH_SCOPE,
        "access_type": "offline",
        "prompt": "consent",
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    })
    return f"{OAUTH_AUTH_URL}?{params}"


@mcp.tool()
async def get_unread_gmail_messages(limit: int = 15) -> list[dict]:
    """Fetch recent unread Gmail messages for the authenticated user."""
    async with httpx.AsyncClient(timeout=20.0) as client:
        list_resp = await _gmail_request(
            client,
            "GET",
            GMAIL_MESSAGES_URL,
            params={"q": "is:unread -category:promotions", "maxResults": limit},
        )
        message_refs = list_resp.json().get("messages", [])

        results = []
        for ref in message_refs:
            msg_id = ref["id"]
            msg_resp = await _gmail_request(
                client,
                "GET",
                f"{GMAIL_MESSAGES_URL}/{msg_id}",
                params={"format": "full"},
            )
            msg = msg_resp.json()

            header_list = msg.get("payload", {}).get("headers", [])
            headers_map = {h["name"].lower(): h["value"] for h in header_list}
            raw_from = headers_map.get("from", "Unknown")
            _, sender_email = parseaddr(raw_from)

            results.append({
                "source": "gmail",
                "message_id": msg_id,
                "thread_id": msg.get("threadId", ""),
                "sender": raw_from,
                "sender_email": sender_email,
                "to_recipients": headers_map.get("to", ""),
                "cc_recipients": headers_map.get("cc", ""),
                "labels": msg.get("labelIds", []),
                "list_unsubscribe": bool(headers_map.get("list-unsubscribe")),
                "precedence": headers_map.get("precedence", ""),
                "subject": headers_map.get("subject", "(No Subject)"),
                "received_at": headers_map.get("date", ""),
                "snippet": extract_body(msg.get("payload", {})) or msg.get("snippet", ""),
                "deep_link": f"{GMAIL_WEB_INBOX_URL}{msg_id}",
            })

    return results


@mcp.tool()
async def trash_gmail_message(message_id: str) -> dict:
    """Move a Gmail message to Trash (recoverable)."""
    url = f"{GMAIL_MESSAGES_URL}/{message_id}/trash"
    async with httpx.AsyncClient(timeout=15.0) as client:
        await _gmail_request(client, "POST", url)
    return {"status": "trashed", "message_id": message_id}


@mcp.tool()
async def mark_gmail_read(message_id: str) -> dict:
    """Mark a Gmail message as read by removing the UNREAD label."""
    url = f"{GMAIL_MESSAGES_URL}/{message_id}/modify"
    async with httpx.AsyncClient(timeout=15.0) as client:
        await _gmail_request(client, "POST", url, json={"removeLabelIds": ["UNREAD"]})
    return {"status": "marked_read", "message_id": message_id}


@mcp.tool()
async def send_gmail_reply(
    to_email: str,
    subject: str,
    body: str,
    thread_id: str = "",
) -> dict:
    """Send an email reply (threaded when thread_id is provided)."""
    url = f"{GMAIL_MESSAGES_URL}/send"

    msg = EmailMessage()
    msg.set_content(body)
    msg["To"] = to_email
    msg["Subject"] = subject if subject.lower().startswith("re:") else f"Re: {subject}"

    raw_bytes = base64.urlsafe_b64encode(msg.as_bytes()).decode("utf-8")
    payload: dict = {"raw": raw_bytes}
    if thread_id:
        payload["threadId"] = thread_id

    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await _gmail_request(client, "POST", url, json=payload)
        data = resp.json()

    return {"status": "sent", "id": data.get("id"), "threadId": data.get("threadId")}


def run_oauth_setup():
    """Run the installed-app OAuth flow to obtain a Gmail refresh token."""
    client_id = os.getenv("GMAIL_CLIENT_ID")
    client_secret = os.getenv("GMAIL_CLIENT_SECRET")
    if not client_id or not client_secret:
        raise ValueError("Set GMAIL_CLIENT_ID and GMAIL_CLIENT_SECRET in .env / penv first.")

    auth_code = None
    oauth_error = None
    oauth_state = secrets.token_urlsafe(32)
    code_verifier = secrets.token_urlsafe(64)
    code_challenge = base64.urlsafe_b64encode(
        hashlib.sha256(code_verifier.encode("ascii")).digest()
    ).rstrip(b"=").decode("ascii")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            nonlocal auth_code, oauth_error
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            received_state = query.get("state", [""])[0]
            if not secrets.compare_digest(received_state, oauth_state):
                oauth_error = "OAuth state validation failed."
            elif query.get("error"):
                oauth_error = f"Google authorization failed: {query['error'][0]}"
            else:
                auth_code = query.get("code", [None])[0]
                if not auth_code:
                    oauth_error = "Google did not return an authorization code."

            self.send_response(400 if oauth_error else 200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            message = (
                "Authorization failed. Return to the terminal for details."
                if oauth_error
                else "Authorization complete. You can close this tab."
            )
            self.wfile.write(message.encode("utf-8"))

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.timeout = 300
    redirect_uri = f"http://127.0.0.1:{server.server_address[1]}"
    auth_url = _build_oauth_authorization_url(
        client_id,
        redirect_uri,
        oauth_state,
        code_challenge,
    )

    try:
        print("Opening browser for Google authorization.")
        webbrowser.open(auth_url)
        server.handle_request()
    finally:
        server.server_close()

    if oauth_error:
        raise RuntimeError(oauth_error)
    if not auth_code:
        raise TimeoutError("Google OAuth timed out before returning an authorization code.")

    resp = httpx.post(
        OAUTH_TOKEN_URL,
        data={
            "client_id": client_id,
            "client_secret": client_secret,
            "code": auth_code,
            "code_verifier": code_verifier,
            "grant_type": "authorization_code",
            "redirect_uri": redirect_uri,
        },
        timeout=15.0,
    )
    resp.raise_for_status()
    data = resp.json()
    refresh_token = data.get("refresh_token")
    if not refresh_token:
        raise RuntimeError(f"Google OAuth did not return a refresh token: {data.get('error', 'unknown error')}")
    print(f"\nAuthorization succeeded. Add this to your local .env:\nGMAIL_REFRESH_TOKEN={refresh_token}")


if __name__ == "__main__":
    if "--auth" in sys.argv:
        run_oauth_setup()
    else:
        mcp.run(transport="stdio")