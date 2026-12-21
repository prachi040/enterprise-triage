# Autonomous Enterprise Triage

The runnable project and complete setup guide are in [enterprise-triage](./enterprise-triage/README.md).

Quick local trial (no Gmail, Slack, or LinkedIn credentials):

```bash
cd enterprise-triage
uv sync
uv run autonomous_agents.py --agent filesystem --no-slack
```

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Ollama](https://ollama.com/) first, then run `ollama pull qwen2.5:7b`, or configure a cloud LLM as described in the project guide. Use `--agent gmail` or `--agent linkedin` to run just that integration; omit `--agent` to run all three.