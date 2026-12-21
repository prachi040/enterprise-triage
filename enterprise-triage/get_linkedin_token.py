import os
import urllib.parse
import webbrowser
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

LINKEDIN_CLIENT_ID = os.getenv("LINKEDIN_CLIENT_ID", "").strip()
LINKEDIN_CLIENT_SECRET = os.getenv("LINKEDIN_CLIENT_SECRET", "").strip()

if not LINKEDIN_CLIENT_ID or not LINKEDIN_CLIENT_SECRET:
    raise SystemExit("Set LINKEDIN_CLIENT_ID and LINKEDIN_CLIENT_SECRET in .env")

REDIRECT_URI = "http://localhost:8000/callback"
SCOPES = "openid profile email w_member_social"

# 1. Build and open the LinkedIn authorization URL
auth_params = {
    "response_type": "code",
    "client_id": LINKEDIN_CLIENT_ID,
    "redirect_uri": REDIRECT_URI,
    "state": "random_csrf_string_123",
    "scope": SCOPES,
}
auth_url = f"https://www.linkedin.com/oauth/v2/authorization?{urllib.parse.urlencode(auth_params)}"

print("Opening LinkedIn login in your browser...")
print(f"If it doesn't open automatically, visit:\n{auth_url}\n")
webbrowser.open(auth_url)

# 2. Paste the full redirect URL from your browser's address bar
redirect_response = input("Paste the full URL from your browser's address bar after approving:\n> ").strip()

parsed_url = urllib.parse.urlparse(redirect_response)
query_params = urllib.parse.parse_qs(parsed_url.query)

if "code" not in query_params:
    raise ValueError(f"No 'code' found in URL. Error details: {query_params}")

auth_code = query_params["code"][0]

# 3. Exchange the authorization code for a 60-day access token
token_response = requests.post(
    "https://www.linkedin.com/oauth/v2/accessToken",
    data={
        "grant_type": "authorization_code",
        "code": auth_code,
        "client_id": LINKEDIN_CLIENT_ID,
        "client_secret": LINKEDIN_CLIENT_SECRET,
        "redirect_uri": REDIRECT_URI,
    },
    headers={"Content-Type": "application/x-www-form-urlencoded"},
)

print(f"HTTP Status: {token_response.status_code}")
if not token_response.text.strip():
    raise RuntimeError("LinkedIn returned an empty response. Check CLIENT_SECRET and URL.")

token_data = token_response.json()

if "access_token" in token_data:
    print("\nSuccess! Save this token in your .env file:")
    print(f"LINKEDIN_ACCESS_TOKEN={token_data['access_token']}")
    print(f"Expires in: {token_data.get('expires_in', 0) // 86400} days")
else:
    print("\nFailed to get token:", token_data)
