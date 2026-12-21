# Autonomous Multi-Agent Enterprise Triage & Career Assistant (MCP + LangGraph)

An autonomous multi-agent system built with **LangGraph** and the **Model Context Protocol (MCP)** that orchestrates **4 specialized MCP servers** (`Gmail`, `Slack`, `Filesystem`, `LinkedIn`) to:
1. Triage unread emails and local workspace documents into **P0 / P1 / P2** executive briefings.
2. Search matching LinkedIn jobs using your authenticated session and rank them by relevance.
3. Deliver interactive **Human-in-the-Loop (HITL)** approval menus directly to your private Slack DM. The agent asks before moving files, changing mail, sending replies, or opening job applications for manual review.

---

## Architecture (4 MCP Servers + Parallel LangGraph)

* **`gmail_mcp_server.py`**: Fetches unread messages, auto-refreshes Google OAuth tokens via `GMAIL_REFRESH_TOKEN`, marks messages read, moves threads to Trash, and sends threaded replies.
* **`playwright_linkedin_mcp_server.py`**: Uses a local Playwright browser profile (`.linkedin_chrome_profile/`) to read your profile and search jobs. Approved applications are pre-filled in a visible browser for your review; optional auto-submit is available for LinkedIn Easy Apply with separate Slack approval.
* **`filesystem_mcp_server.py`**: Scans a sandboxed workspace directory (`TRIAGE_FS_BASE_DIR`), ignores hidden system files (`.localized`, `.DS_Store`), saves daily markdown briefings, and safely moves approved files into topic folders. Text files are previewed; binary files (such as PDFs) are listed by filename and metadata for organization without extracting their contents.
* **`slack_mcp_server.py`**: Locked down to post and poll replies strictly inside your private Slack DM (`SLACK_MY_USER_ID`).
* **`autonomous_agents.py`**: Runs selected agents in parallel, synthesizes a unified briefing via `supervisor`, and walks sequentially through Slack approval gates for selected agents only. No agent selection runs all three; `--no-slack` runs without notifications or integration writes.

---

## Quickstart (minimal setup)

### 1. Install and run (no Gmail/Slack/LinkedIn credentials required for a local read-only trial)
Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run:
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>/enterprise-triage
uv sync
uv run autonomous_agents.py --agent filesystem --no-slack
```

The default filesystem workspace is `enterprise-triage/workspace/` (created automatically); put a few sample files there to try it. The default LLM is local Ollama (`qwen2.5:7b`); install Ollama and run `ollama pull qwen2.5:7b` if you have not already. Alternatively set `COMPANY_LLM_BASE_URL`, `COMPANY_LLM_API_KEY` and `COMPANY_LLM_MODEL` in `.env` for a cloud provider. You do **not** need Chromium, Gmail OAuth, or Slack to run this local trial.

Use `uv run autonomous_agents.py --setup --agent filesystem --no-slack` to create `.env` if missing and check only that selection. `--check-setup` checks configuration without creating anything or contacting external services. To set up a different selection, change `--agent` (or omit it to check all). Never commit `.env`.

---

## Step-by-Step Credential & Session Setup

### 1. LLM Provider (Copilot, Local Ollama, or Cloud API)
* **Option — GitHub Copilot (no Qwen):**
  Use your GitHub Copilot account/subscription (the SDK uses the same usage allowance as Copilot CLI; a free tier may have limited usage). The Python SDK is installed by `uv sync`; it downloads its matching runtime on first use. Sign in directly without installing the CLI or Node.js:
  ```bash
  uv run autonomous_agents.py --copilot-login
  ```
  The command opens GitHub's device authorization page and prints a short code; enter that code in your browser and approve access. Alternatively, if you already have the CLI:
  ```bash
  npm install -g @github/copilot
  copilot
  # At the Copilot prompt, run /login and follow the GitHub device flow.
  ```
  Alternatively, use a fine-grained GitHub personal access token with **Copilot Requests** permission, under your personal account, in `COPILOT_GITHUB_TOKEN`. Do not put a token in Git or share it. See [Copilot CLI installation](https://docs.github.com/en/copilot/how-tos/copilot-cli/set-up-copilot-cli/install-copilot-cli) and [SDK authentication](https://github.com/microsoft/copilot-sdk/blob/main/docs/auth/authenticate.md).
  ```bash
  uv run autonomous_agents.py --llm copilot --llm-test
  uv run autonomous_agents.py --llm copilot --agent filesystem --no-slack
  ```
  The test sends only `Reply with exactly OK.` and does not run Gmail, Slack, LinkedIn, or filesystem integrations. For a persistent setting, add `TRIAGE_LLM_PROVIDER=copilot` to `.env`; optionally set `COPILOT_MODEL=auto` (the default) or an available model ID. For example, if available to your account: `--llm copilot --model gpt-5`. This is the standalone agent's model; it is separate from the model selected in this VS Code chat. When using Copilot, prompts/data supplied to the agent are sent to Copilot for processing; use local Ollama if that is not desired.
* **Option A — Local Ollama:**
  Ollama processes prompts locally. Gmail, Slack, and LinkedIn still receive the data needed for their integrations.
  ```bash
  curl -fsSL https://ollama.com | sh
  ollama pull qwen2.5:7b
  ```
  Set in `.env`:
  ```env
  COMPANY_LLM_BASE_URL=http://localhost:11434/v1
  COMPANY_LLM_API_KEY=ollama
  COMPANY_LLM_MODEL=qwen2.5:7b
  ```
* **Option B — Fast Cloud API (OpenAI / Groq / OpenRouter):**
  Create an account with your chosen provider and copy a key from its dashboard: [OpenAI API keys](https://platform.openai.com/api-keys), [Groq API keys](https://console.groq.com/keys), or [OpenRouter keys](https://openrouter.ai/settings/keys). Set `COMPANY_LLM_API_KEY` to that provider's key (not a Gmail or Slack token), and choose a model available to your account. For example, Groq uses `https://api.groq.com/openai/v1`:
  ```env
  COMPANY_LLM_BASE_URL=https://api.groq.com/openai/v1
  COMPANY_LLM_API_KEY=gsk_your_api_key
  COMPANY_LLM_MODEL=llama-3.3-70b-versatile
  ```
  The OpenAI base URL is `https://api.openai.com/v1`; OpenRouter's is `https://openrouter.ai/api/v1`. Cloud LLMs receive the data sent to them for analysis; local Ollama avoids sending prompts to a cloud LLM, but Gmail, Slack, and LinkedIn still process their own integration data.

### 2. Gmail OAuth (Auto-Refreshing Token)

Use your **own Google Cloud project and your own Google account**. The links below are Google's public setup pages; they do not contain anyone's credentials.

| What you need | Where to get it | What to put in `.env` |
|---|---|---|
| OAuth Client ID | Google Auth platform → Clients → your **Desktop app** client | `GMAIL_CLIENT_ID` (usually ends in `.apps.googleusercontent.com`) |
| OAuth Client Secret | The same client; shown when created or in its details | `GMAIL_CLIENT_SECRET` |
| Refresh token | The local `--auth` helper below (recommended), or your own OAuth Playground client | `GMAIL_REFRESH_TOKEN` |
| Access token | Optional: obtained automatically from the refresh token | `GMAIL_ACCESS_TOKEN` can stay blank |

The **Google Cloud project ID** (for example, `enterprise-triage` in the sample URL) is **not** the OAuth Client ID. A generic **API key** or a service-account JSON key is not a substitute for this setup.

#### A. Create the Google Cloud project and enable Gmail

1. Open [Google Cloud Console](https://console.cloud.google.com/). Sign in with the Google account that will own the project.
2. In the top project selector, choose **New project**, give it a name (for example, `my-gmail-triage`), and click **Create**. Select that project afterward. If you already have a project, use it instead.
3. Open [Enable the Gmail API](https://console.cloud.google.com/apis/enableflow;apiid=gmail.googleapis.com), confirm the project at the top, and click **Enable** if it is not already enabled. You can also search for **Gmail API** under **APIs & Services → Library**.

#### B. Configure the OAuth consent screen and audience

1. Open [Google Auth platform → Audience](https://console.developers.google.com/auth/audience). The project-specific example is [Audience for `enterprise-triage`](https://console.cloud.google.com/auth/audience?project=enterprise-triage&authuser=1); replace `enterprise-triage` with **your** project ID, and use the project selector if you are signed in with multiple Google accounts. The `authuser=1` in that example only selects the second signed-in account; omit it if it opens the wrong account.
2. If prompted, click **Get started**. Enter an **App name** and **User support email** under **Branding**. Add your own email under **Contact information** and accept the Google API Services User Data Policy if you agree.
3. Under **Audience**, choose **External** for a personal Gmail account. **Internal** is only available for eligible Google Workspace organizations and restricts use to that organization.
4. Keep an External app in **Testing** while setting it up. Under **Audience → Test users**, click **Add users**, enter the exact Gmail address that will authorize the agent, and save it. This is necessary if the app is in Testing.
5. Under **Google Auth platform → Data Access**, add `https://www.googleapis.com/auth/gmail.modify` if it is not already listed. This is the scope the agent requests. It can read mail, mark it read, move it to Trash, and send replies; it does **not** permit immediate permanent deletion. The scope is **restricted** and public distribution may require Google verification, additional review, or a security assessment; do not publish the app just to make a personal test work. See [Gmail scopes](https://developers.google.com/workspace/gmail/api/auth/scopes) and [Google's consent-screen guide](https://developers.google.com/workspace/guides/configure-oauth-consent).

#### C. Get your Client ID and Client Secret

1. Open [Google Auth platform → Clients](https://console.developers.google.com/auth/clients), or use **APIs & Services → Credentials → Create credentials → OAuth client ID** if your console shows that menu.
2. Click **Create client** (or **Create credentials → OAuth client ID**), choose **Desktop app**, and name it something like `Gmail Triage Desktop`.
3. Click **Create**. Copy the **Client ID** and **Client secret** from the dialog, or open the client later to find them. If you download a JSON file, the values are under `installed.client_id` and `installed.client_secret`; the file is not required by this project.
4. In your local `.env`, set those two values:
   ```dotenv
   GMAIL_CLIENT_ID=your-client-id.apps.googleusercontent.com
   GMAIL_CLIENT_SECRET=your-client-secret
   GMAIL_REFRESH_TOKEN=
   GMAIL_ACCESS_TOKEN=
   ```
   Use your real values, without surrounding quotes or spaces. Do not commit `.env` or share these values.

#### D. Get your refresh token (recommended: local helper)

1. In the project directory, run:
   ```bash
   uv run python gmail_mcp_server.py --auth
   ```
2. The helper opens your browser. Choose the Gmail account you added as a test user and approve the requested access. If Google shows an unverified-app warning for your own test project, verify that it is your project and the account is correct before continuing; if access is blocked, check that the account is on the test-user list.
3. The browser returns to a temporary local address (`127.0.0.1` with a random port); return to the terminal when it says authorization is complete. The helper prints `GMAIL_REFRESH_TOKEN=...`.
4. Copy **only the token value** into `GMAIL_REFRESH_TOKEN` in `.env`. Leave `GMAIL_ACCESS_TOKEN` blank: the agent exchanges the refresh token for short-lived access tokens automatically. The terminal helper uses PKCE and does **not** require a fixed web redirect URI.
5. Verify the configuration and run Gmail without Slack if you only want to test reading:
   ```bash
   uv run autonomous_agents.py --agent gmail --no-slack --check-setup
   uv run autonomous_agents.py --agent gmail --no-slack
   ```
   The setup check does not contact Google; the second command actually reads Gmail. The `--no-slack` option prevents Gmail writes and Slack notifications.

#### E. Optional: Google OAuth 2.0 Playground

[Google OAuth 2.0 Playground](https://developers.google.com/oauthplayground/) is useful for manually inspecting a token exchange. For regular setup, prefer the local helper above. If you use the Playground:

1. Create a **separate OAuth client** of type **Web application** in [Google Auth platform → Clients](https://console.developers.google.com/auth/clients). Under **Authorized redirect URIs**, add exactly `https://developers.google.com/oauthplayground` (no trailing slash). Save it. Do not use the Desktop client from step C for this flow.
2. In [OAuth 2.0 Playground](https://developers.google.com/oauthplayground/), open the gear icon → **OAuth 2.0 configuration**. Check **Use your own OAuth credentials** and enter the **Web application's** Client ID and Client secret. Choose **Access type: Offline** and **Force prompt: Consent Screen**. The Playground says it proxies the request and receives those credentials; never paste credentials or tokens into shared links, chat, or a public issue.
3. In **Step 1**, select **Gmail API v1** → `https://www.googleapis.com/auth/gmail.modify`, or paste that exact scope into the input. Click **Authorize APIs**, select your test user, and approve.
4. In **Step 2**, click **Exchange authorization code for tokens**. Copy the **Refresh token** into `GMAIL_REFRESH_TOKEN`. The **Access token** is short-lived and is not the value you need for ongoing use. If no refresh token appears, check that Offline and Consent Screen are selected, then restart authorization.
5. A refresh token belongs to the **same client** that issued it. If you use the Playground Web client, set `GMAIL_CLIENT_ID` and `GMAIL_CLIENT_SECRET` in `.env` to that Web client's values too; do not mix them with the Desktop client. For subsequent local `--auth` runs, use the Desktop client ID/secret again and replace the refresh token.

Google's Playground warns that it automatically revokes refresh tokens issued using its default credentials after 24 hours. Using your own credentials avoids that default Playground behavior; it does **not** remove Google's restrictions for apps in Testing. Never share a Playground link with **Include OAuth credentials and OAuth tokens** checked.

### 3. Slack Bot Setup
1. Open [Your Slack apps](https://api.slack.com/apps) and click **Create New App → From scratch**. Name it (for example, `Triage Agent`) and choose your workspace.
2. Open **OAuth & Permissions → Scopes → Bot Token Scopes** and add:
   * `chat:write`
   * `im:history`
   * `im:read`
   * `im:write`
3. Click **Install to Workspace**, review and approve the requested permissions, then copy the **Bot User OAuth Token** (`xoxb-...`) from **OAuth & Permissions** into `SLACK_USER_TOKEN`. If you add scopes later, reinstall/re-authorize the app.
4. In Slack, open **your own profile** → **More (…) → Copy member ID**. Put it in `SLACK_MY_USER_ID`; it usually starts with `U` (some Enterprise Grid IDs start with `W`). Do not use the bot's ID or a channel ID. The agent only accepts replies from this member in their own DM.
5. To skip Slack completely, use `--no-slack`; it disables Slack messages and approvals. For Gmail-only use, it also disables mail writes.

### 4. LinkedIn Browser Profile
Browser job search and application preparation are opt-in: set `LINKEDIN_USE_PLAYWRIGHT=true` in `.env` or pass `--linkedin-playwright`. By default, the autonomous agent uses the official LinkedIn OAuth profile via `LINKEDIN_ACCESS_TOKEN` instead. Create a local Playwright browser profile on the machine where the agents run when enabling browser mode. Do not copy cookies or a logged-in browser profile from another person or machine.

1. Run the one-time login helper:
   ```bash
   uv run python playwright_linkedin_mcp_server.py --login
   ```
2. A Playwright Chromium window opens. Sign in to LinkedIn yourself, wait for the feed to load, then press **Enter** in the terminal.
3. The helper stores the signed-in profile under `.linkedin_chrome_profile/` by default. This session data is local, ignored by Git, and must not be shared. You can set `LINKEDIN_PROFILE_DIR` to use a different local directory.
4. Configure job search preferences in `.env`. Keep any resume outside the repository; leave `LINKEDIN_RESUME_PATH=` blank to use the resume saved to your LinkedIn account:
   ```env
   LINKEDIN_PROFILE_DIR=./.linkedin_chrome_profile
   LINKEDIN_JOB_KEYWORDS=
   LINKEDIN_JOB_LOCATION=
   LINKEDIN_RESUME_PATH=
   ```
5. Install Chromium once: `uv run playwright install chromium`.

> **Security Note:** Never share or commit `.env`, `penv`, `.linkedin_chrome_profile/`, `linkedin_state.json`, `candidate_profile.json`, or a personal resume. Each user must create their own local credentials, browser profile, and candidate profile.

To customize Easy Apply answers, copy `candidate_profile.example.json` to `candidate_profile.json` and fill it with your own details. The personal file is ignored by Git; do not publish it.

---

## Running & Interactive Slack Commands

```bash
uv run autonomous_agents.py                              # all three agents
uv run autonomous_agents.py --agent gmail               # Gmail only
uv run autonomous_agents.py --agent linkedin             # LinkedIn only
uv run autonomous_agents.py --agent filesystem           # filesystem only
uv run autonomous_agents.py --agents gmail,filesystem    # selected agents
uv run autonomous_agents.py --interactive                # choose at runtime
uv run autonomous_agents.py --agent gmail --no-slack    # Gmail read-only; no Slack or mail changes
uv run autonomous_agents.py --agent gmail --save-report  # save local briefing as well
uv run autonomous_agents.py --agent filesystem --directory incoming
uv run autonomous_agents.py --agent filesystem --folder screenshots --limit 0
uv run autonomous_agents.py --agent filesystem --folder screenshots --limit 0 --yes
uv run autonomous_agents.py --agent gmail --debug        # MCP/HTTP diagnostics (verbose)
```

Normal output shows numbered steps: what is being read, counts/results, and what is waiting for approval or was completed. MCP request types and HTTP calls are hidden by default; `--debug` (or `--verbose`) shows them. Reports are printed to the terminal; with the filesystem agent and Slack enabled they are also saved to `briefings/daily_briefing.md` in the configured workspace. `--save-report` saves for any selection, including with `--no-slack`. `--no-slack` never sends Slack messages or performs Gmail/LinkedIn changes; by default the filesystem agent only previews proposed moves. Slack approvals wait 15 minutes per prompt; adjust using `--approval-timeout 300` and `--poll-seconds 5`.

Filesystem scans the latest 15 files by default. `--limit 0` scans all top-level files in the selected directory; `--folder screenshots` explicitly selects a destination for every scanned file. The agent lists real filenames, reuses existing folders, and falls back to filename/type-based grouping when the model fails to provide usable moves (for example, screenshots go to `screenshots`). By default it asks for Slack approval. `--yes` explicitly authorizes moving all proposed files without waiting for Slack; it also works with `--no-slack`. Without `--yes`, `--no-slack` only previews moves. The agent never overwrites an existing destination or follows symlinks. If a file has no safe destination, it is left untouched.

When the agents post action menus to your Slack DM, reply directly with:
* **Gmail Actions:**
  * Every non-promotional unread email is offered for Slack review, even when the model identifies no actionable items. Promotions and newsletters are excluded; if an email has no reply address, you can still mark it read or move it to Trash.
  * Explicit deadlines are listed as a Gmail TODO list in the terminal, Slack menu, and briefing. Dates are shown as written in the email (for example, `tomorrow` or `25 Dec`); dates are not invented.
  * `reply 1` — drafts an AI reply for email `#1`; confirm with `send`, provide `edit: <text>`, or `cancel`.
  * `delete 2` — asks “Do you want me to move [subject] to Trash?”; confirm with `yes` or `no`.
  * `read 1, 3` — asks before marking emails `#1` and `#3` as read; confirm with `yes` or `no`.
  * `done` — skips remaining emails
* **LinkedIn Actions:**
  * `apply 1, 2` — asks whether to open/pre-fill the selected jobs; confirm with `yes` or `no`. By default, approved jobs open in a visible browser for your review; **the automation never clicks Submit by default**. If you choose to apply, review the information and submit manually; close the browser tab when finished so the workflow can continue.
  * `skip` — skips job applications
  * Optional automatic submission: `uv run autonomous_agents.py --agent linkedin --linkedin-playwright --linkedin-auto-submit`. The agent asks separately in Slack before submitting each selected LinkedIn Easy Apply job. It fills known profile answers, can ask in Slack for missing required answers, and does not submit when an answer is missing or LinkedIn reports a validation error. External company portals are never submitted automatically. Use `--no-slack` only for read-only runs; it cannot be combined with auto-submit.
  * In default OAuth mode, `post <text>` publishes only after Slack approval; `delete <post URL or URN>` deletes only after approval. LinkedIn post URLs and `lnkd.in/p/...` short links are resolved to a `urn:li:share:...` or `urn:li:ugcPost:...` URN before deletion. To delete several posts, send one `delete <URL>` line per post in the same Slack message.
* **Filesystem Actions:**
  * The DM asks “Do you want me to move the following files into these folders?” and lists each real filename and destination; no moves occur without approval.
  * `yes` or `all` — approves and moves all proposed files into topic folders
  * `1, 2` — moves only specific file numbers
  * `no` — skips file moves

Slack actions are only accepted from your own member ID in your personal DM. If an approval expires, no action is taken; rerun the agent to start again. For cloud-hosted runs, no terminal/browser access is needed for read-only Gmail/filesystem/LinkedIn search, but preparing LinkedIn applications requires a desktop session.

### Filling LinkedIn Easy Apply questions

Copy `candidate_profile.example.json` to `candidate_profile.json` and fill in your actual answers (the file is ignored by Git). The `questions` object supports exact question labels when a generic field cannot identify the question. For example, use `expected_salary` for salary, `notice_period_days` for notice period, `willing_to_relocate` for Yes/No relocation questions, and `ai_ml_years` for hands-on AI/ML experience. An exact label in `questions` takes precedence. Values are never guessed or invented. If a required question is unknown during auto-submit mode, Slack asks for the answer and retries; if you reply `skip` or do not reply, it does not submit. LinkedIn may still require a manual review if it reports a validation error or the agent cannot reach a submit button.

---

## Troubleshooting

* **LinkedIn session expired / redirects to `/login`:** Run `uv run python playwright_linkedin_mcp_server.py --login` on the same machine to sign in again to the local `.linkedin_chrome_profile/`.
* **Gmail `401 Unauthorized` on `/token`:** Ensure `GMAIL_CLIENT_ID`, `GMAIL_CLIENT_SECRET`, and `GMAIL_REFRESH_TOKEN` in `.env` have no surrounding quotes or spaces and come from the same Google Cloud OAuth client. Do not paste the entire `GMAIL_REFRESH_TOKEN=...` line as the value.
* **Gmail `400 Bad Request` (`invalid_grant`):** For an External app in *Testing*, Google refresh tokens expire after 7 days. Reauthorize with `--auth` as needed, or if you intend to publish, switch **Google Auth platform → Audience → Publishing status** to **In production** and regenerate the token. Publishing does not remove verification requirements for restricted scopes; for personal testing, it is simpler to remain in Testing and reauthorize when needed.
* **Google says `access_denied` / `403: access_denied`:** Verify that the Gmail account is listed under **Audience → Test users**, that the correct project is selected, and that the app is not blocked by a Google Workspace administrator.
* **No refresh token returned:** Choose **Offline** access and force consent in the Playground, or rerun the local helper. If necessary, remove the app's prior access under [Google Account → Third-party connections](https://myaccount.google.com/connections), then authorize again. The local helper requests offline access and consent.
* **Playwright `Executable doesn't exist`:** Run `uv run playwright install chromium` once after `uv sync`.
* **LinkedIn application review on a headless server:** Application preparation requires a desktop browser so you can review and submit manually. Job search can run without a visible review window; application preparation cannot.
