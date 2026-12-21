import asyncio
import os
import webbrowser
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


def _message_text(message: BaseMessage) -> str:
    if isinstance(message.content, str):
        return message.content
    return "\n".join(part["text"] for part in message.content
                     if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str))


def copilot_client():
    from copilot import CopilotClient, RuntimeConnection

    base = Path(os.getenv("TRIAGE_COPILOT_HOME", "~/.copilot")).expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    github = {"token": os.environ["COPILOT_GITHUB_TOKEN"], "use_logged_in_user": False} \
        if os.getenv("COPILOT_GITHUB_TOKEN") else None
    return CopilotClient(mode="coding-agent", github=github,
                         runtime=RuntimeConnection.for_default(base_directory=str(base)))


async def login_copilot() -> None:
    from copilot.rpc import (AccountAuthenticateAdvanceRequest, AccountAuthenticateBeginRequest,
                             AccountAuthenticateBeginRequestKind, AccountAuthenticateFlow,
                             AccountAuthenticateStepKind, AuthenticateMethod)

    async with copilot_client() as client:
        auth = await client.get_auth_status()
        if auth.is_authenticated:
            print("Copilot is already signed in.", flush=True)
            return
        flow = await client.rpc.account.authenticate.begin(AccountAuthenticateBeginRequest(
            kind=AccountAuthenticateBeginRequestKind.GIT_HUB,
            method=AuthenticateMethod.DEVICE_CODE,
        ))
        try:
            print("Opening GitHub's device authorization flow. Complete it in your browser.", flush=True)
            shown = False
            deadline = None
            while True:
                step = await client.rpc.account.authenticate.advance(
                    AccountAuthenticateAdvanceRequest(flow_id=flow.flow_id), timeout=300)
                if step.kind == AccountAuthenticateStepKind.DEVICE_CODE:
                    if not shown:
                        print(f"Open {step.verification_uri or step.url} and enter code: {step.user_code}", flush=True)
                        if step.verification_uri or step.url:
                            webbrowser.open(step.verification_uri or step.url)
                        shown = True
                        if step.expires_in:
                            deadline = asyncio.get_running_loop().time() + step.expires_in
                    if deadline is not None and asyncio.get_running_loop().time() >= deadline:
                        raise TimeoutError("Copilot sign-in timed out; run --copilot-login again.")
                    await asyncio.sleep(max(1, step.interval or 5))
                elif step.kind == AccountAuthenticateStepKind.OPEN_URL:
                    print(f"Open {step.url} to continue.", flush=True)
                    if step.url:
                        webbrowser.open(step.url)
                    await asyncio.sleep(max(1, step.interval or 5))
                elif step.kind == AccountAuthenticateStepKind.PLAINTEXT_CONSENT_REQUIRED:
                    print("GitHub Copilot requested permission to store credentials in plaintext; "
                          "this project will not enable that without your confirmation.", flush=True)
                    if input("Allow plaintext credential storage? [y/N]: ").strip().lower() not in ("y", "yes"):
                        raise RuntimeError("Copilot sign-in cancelled; plaintext credential storage was not approved.")
                    response = await client.rpc.account.authenticate.advance(
                        AccountAuthenticateAdvanceRequest(flow_id=flow.flow_id, allow_plaintext=True), timeout=300)
                    if response.kind == AccountAuthenticateStepKind.COMPLETED:
                        print("Copilot sign-in complete.", flush=True)
                        return
                    if response.kind == AccountAuthenticateStepKind.FAILED:
                        raise RuntimeError(f"Copilot sign-in failed: {response.message or response.reason}")
                    if response.kind == AccountAuthenticateStepKind.PLAINTEXT_CONSENT_REQUIRED:
                        raise RuntimeError("Copilot could not save credentials; try the CLI login or a token instead.")
                elif step.kind == AccountAuthenticateStepKind.COMPLETED:
                    print("Copilot sign-in complete.", flush=True)
                    return
                elif step.kind == AccountAuthenticateStepKind.FAILED:
                    raise RuntimeError(f"Copilot sign-in failed: {step.message or step.reason}")
        except BaseException:
            await client.rpc.account.authenticate.cancel(AccountAuthenticateFlow(flow_id=flow.flow_id))
            raise


class CopilotChatModel(BaseChatModel):
    model_name: str = "auto"
    timeout: float = 120

    @property
    def _llm_type(self) -> str:
        return "github-copilot"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": self.model_name}

    async def _agenerate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                         run_manager: Any = None, **kwargs: Any) -> ChatResult:
        from copilot.rpc import AccountKind, AccountSetActiveRequest
        from copilot.session_events import AssistantMessageData

        system = "\n\n".join(_message_text(message) for message in messages if message.type == "system")
        conversation = "\n\n".join(
            f"{message.type.upper()}:\n{_message_text(message)}" for message in messages if message.type != "system"
        )
        if not conversation.strip():
            raise ValueError("Copilot received an empty prompt.")
        if stop:
            raise ValueError("Copilot does not support stop sequences in this integration.")

        async with copilot_client() as client:
            auth = await client.get_auth_status()
            if not auth.is_authenticated:
                accounts = await client.rpc.account.list()
                saved = [account for account in accounts if account.supports_inference and
                         account.kind in (AccountKind.GIT_HUB, AccountKind.GIT_HUB_ENTERPRISE_CLOUD)]
                if not saved:
                    raise RuntimeError("Copilot is not signed in. Run `uv run autonomous_agents.py --copilot-login`, "
                                       "or set COPILOT_GITHUB_TOKEN to a GitHub token with Copilot Requests permission.")
                if len(saved) > 1:
                    raise RuntimeError("Multiple saved Copilot accounts are available; run `copilot` and `/login` "
                                       "to choose a default, or set COPILOT_GITHUB_TOKEN.")
            else:
                saved = []
            session = await client.create_session(
                model=self.model_name,
                system_message={"mode": "replace", "content": system} if system else None,
                enable_config_discovery=False,
                tools={"available_tools": [], "definitions": []},
                skills={"enabled": False},
                mcp={"enable_apps": False, "servers": {}},
                instructions={"skip_custom_instructions": True},
                agents={"included_builtin_agents": []},
            )
            try:
                if saved:
                    await session.rpc.account.set_active(AccountSetActiveRequest(account_id=saved[0].account_id))
                response = await session.send_and_wait(conversation, timeout=self.timeout)
            finally:
                await session.disconnect()
        if not response or not isinstance(response.data, AssistantMessageData) or not response.data.content.strip():
            raise RuntimeError("Copilot returned no assistant response.")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=response.data.content))])

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                  run_manager: Any = None, **kwargs: Any) -> ChatResult:
        return asyncio.run(self._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs))
