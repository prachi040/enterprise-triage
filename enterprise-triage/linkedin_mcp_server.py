import os
import re
import urllib.parse
from pathlib import Path

import requests
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

project_dir = Path(__file__).resolve().parent
load_dotenv(dotenv_path=project_dir / ".env")
load_dotenv(dotenv_path=project_dir / "penv", override=False)

mcp = FastMCP(
    "EnterpriseLinkedIn",
    log_level="DEBUG" if os.getenv("FASTMCP_LOG_LEVEL") == "DEBUG" else "WARNING",
)

LINKEDIN_API_BASE = "https://api.linkedin.com"
LINKEDIN_ACCESS_TOKEN = os.getenv("LINKEDIN_ACCESS_TOKEN", "").strip()


def _oauth_headers(rest_api: bool = False) -> dict[str, str]:
    if not LINKEDIN_ACCESS_TOKEN:
        raise RuntimeError("LINKEDIN_ACCESS_TOKEN is not set in .env.")
    headers = {
        "Authorization": f"Bearer {LINKEDIN_ACCESS_TOKEN}",
        "Content-Type": "application/json",
    }
    if rest_api:
        headers["X-Restli-Protocol-Version"] = "2.0.0"
        headers["LinkedIn-Version"] = "202601"
    return headers


def _get_userinfo() -> dict:
    resp = requests.get(
        f"{LINKEDIN_API_BASE}/v2/userinfo",
        headers=_oauth_headers(),
        timeout=15,
    )
    if resp.status_code == 401:
        raise RuntimeError("LINKEDIN_ACCESS_TOKEN is invalid or expired (401). Regenerate it via get_linkedin_token.py.")
    if resp.status_code != 200:
        raise RuntimeError(f"LinkedIn API error ({resp.status_code}): {resp.text}")

    content_type = resp.headers.get("Content-Type", "").split(";", 1)[0].strip()
    try:
        data = resp.json()
    except ValueError as exc:
        details = f"; Content-Type: {content_type}" if content_type else ""
        raise RuntimeError(
            f"LinkedIn API returned invalid JSON from /v2/userinfo (HTTP {resp.status_code}{details}). "
            "Expected a JSON object."
        ) from exc
    if not isinstance(data, dict):
        raise RuntimeError("LinkedIn API returned an invalid /v2/userinfo response: expected a JSON object.")
    if not isinstance(data.get("sub"), str) or not data["sub"].strip():
        raise RuntimeError("Member 'sub' missing or invalid in /v2/userinfo response.")
    return data


def _get_member_sub() -> str:
    return _get_userinfo()["sub"]


def _linkedin_url_post_urn(value: str) -> str | None:
    parsed = urllib.parse.urlparse(value)
    if parsed.scheme not in ("http", "https") or parsed.hostname not in ("linkedin.com", "www.linkedin.com"):
        return None
    for part in (parsed.path, parsed.query):
        match = re.search(r"urn:li:(?:share|ugcPost):[A-Za-z0-9_-]+", urllib.parse.unquote(part))
        if match:
            return match.group()
    slug = re.search(r"(?:^|[-_/])(share|ugcPost)[-_](\d+)(?=$|[-/])", parsed.path, re.I)
    if slug:
        kind = "share" if slug.group(1).lower() == "share" else "ugcPost"
        return f"urn:li:{kind}:{slug.group(2)}"
    return None


def normalize_linkedin_post_urn(value: str) -> str:
    value = value.strip()
    slack_link = re.fullmatch(r"<(https?://[^|>]+)(?:\|[^>]*)?>", value)
    if slack_link:
        value = slack_link.group(1)
    if re.fullmatch(r"urn:li:(?:share|ugcPost):[A-Za-z0-9_-]+", value):
        return value
    parsed = urllib.parse.urlparse(value)
    urn = _linkedin_url_post_urn(value)
    if urn:
        return urn
    if parsed.scheme in ("http", "https") and parsed.hostname in ("lnkd.in", "www.lnkd.in"):
        current = value
        visited = set()
        for _ in range(5):
            if current in visited:
                break
            visited.add(current)
            try:
                resp = requests.head(current, allow_redirects=False, timeout=10)
            except requests.RequestException as exc:
                raise ValueError("Could not resolve the LinkedIn short link. Provide the post URN instead.") from exc
            location = resp.headers.get("Location")
            if not location:
                break
            current = urllib.parse.urljoin(current, location)
            urn = _linkedin_url_post_urn(current)
            if urn:
                return urn
            target = urllib.parse.urlparse(current)
            if (target.scheme not in ("http", "https")
                    or target.hostname not in ("lnkd.in", "www.lnkd.in", "linkedin.com", "www.linkedin.com")):
                break
    raise ValueError(
        "LinkedIn deletion requires a post URN such as urn:li:share:123 or urn:li:ugcPost:123. "
        "This link did not reveal a supported post URN; use a LinkedIn post URL containing the URN or the URN itself."
    )


@mcp.tool()
def get_my_linkedin_profile() -> dict:
    """Verify LinkedIn OAuth 2.0 token and return profile info (requires openid, profile, email scopes)."""
    data = _get_userinfo()
    return {
        "authenticated": True,
        "member_sub": data["sub"],
        "author_urn": f"urn:li:person:{data['sub']}",
        "name": data.get("name"),
        "given_name": data.get("given_name"),
        "family_name": data.get("family_name"),
        "email": data.get("email"),
        "email_verified": data.get("email_verified"),
        "picture": data.get("picture"),
    }


@mcp.tool()
def post_linkedin_update(
    text: str,
    visibility: str = "PUBLIC",
    article_url: str = "",
    article_title: str = "",
) -> dict:
    """Publish a text or link post to LinkedIn (requires openid, profile, and w_member_social scopes)."""
    member_sub = _get_member_sub()
    author_urn = f"urn:li:person:{member_sub}"

    payload: dict = {
        "author": author_urn,
        "commentary": text,
        "visibility": visibility if visibility in ("PUBLIC", "CONNECTIONS") else "PUBLIC",
        "distribution": {
            "feedDistribution": "MAIN_FEED",
            "targetEntities": [],
            "thirdPartyDistributionChannels": [],
        },
        "lifecycleState": "PUBLISHED",
        "isReshareDisabledByAuthor": False,
    }

    if article_url.strip():
        payload["content"] = {
            "article": {
                "source": article_url.strip(),
                "title": article_title.strip() or article_url.strip(),
            }
        }

    resp = requests.post(
        f"{LINKEDIN_API_BASE}/rest/posts",
        headers=_oauth_headers(rest_api=True),
        json=payload,
        timeout=20,
    )
    if resp.status_code in (200, 201):
        return {
            "status": "published",
            "post_urn": resp.headers.get("x-restli-id", ""),
            "author": author_urn,
        }
    raise RuntimeError(f"LinkedIn post failed ({resp.status_code}): {resp.text}")


@mcp.tool()
def delete_linkedin_post(post_urn: str) -> dict:
    """Delete a LinkedIn post by its URN, e.g., urn:li:share:123 or urn:li:ugcPost:123 (requires w_member_social)."""
    post_urn = normalize_linkedin_post_urn(post_urn)
    encoded_urn = urllib.parse.quote(post_urn, safe="")
    resp = requests.delete(
        f"{LINKEDIN_API_BASE}/rest/posts/{encoded_urn}",
        headers=_oauth_headers(rest_api=True),
        timeout=15,
    )
    if resp.status_code in (200, 204):
        return {"status": "deleted", "post_urn": post_urn}
    raise RuntimeError(f"Failed to delete post ({resp.status_code}): {resp.text}")


if __name__ == "__main__":
    mcp.run(transport="stdio")
