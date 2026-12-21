import unittest
from urllib.parse import parse_qs, urlparse

from gmail_mcp_server import (
    GMAIL_OAUTH_SCOPE,
    OAUTH_AUTH_URL,
    _build_oauth_authorization_url,
)


class GmailOAuthAuthorizationUrlTests(unittest.TestCase):
    def test_builds_installed_app_authorization_url_with_pkce_and_state(self):
        redirect_uri = "http://127.0.0.1:54321"
        state = "test-state"
        code_challenge = "test-code-challenge"

        url = _build_oauth_authorization_url(
            "client-id",
            redirect_uri,
            state,
            code_challenge,
        )

        parsed_url = urlparse(url)
        params = parse_qs(parsed_url.query)
        self.assertEqual(f"{parsed_url.scheme}://{parsed_url.netloc}{parsed_url.path}", OAUTH_AUTH_URL)
        self.assertEqual(params["client_id"], ["client-id"])
        self.assertEqual(params["redirect_uri"], [redirect_uri])
        self.assertEqual(params["scope"], [GMAIL_OAUTH_SCOPE])
        self.assertEqual(params["state"], [state])
        self.assertEqual(params["code_challenge"], [code_challenge])
        self.assertEqual(params["code_challenge_method"], ["S256"])


if __name__ == "__main__":
    unittest.main()
