from unittest.mock import MagicMock, patch

from run_agent import AIAgent


def _make_copilot_agent():
    with patch("run_agent.OpenAI") as mock_openai:
        mock_openai.return_value = MagicMock()
        agent = AIAgent(
            api_key="gh-token",
            base_url="https://api.githubcopilot.com",
            provider="copilot",
            model="gpt-5.4",
            # This fixture represents the exact authenticated catalog row for
            # gpt-5.4, which advertises /responses.
            api_mode="codex_responses",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
    return agent


def test_copilot_agent_init_never_calls_static_model_normalization(monkeypatch):
    """Exact catalog authority must survive every ordinary init branch."""
    from hermes_cli.model_normalize import normalize_model_for_provider

    authorized_catalog_id = "openai/gpt-5"
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly",
        lambda: {
            "model": {
                "provider": "copilot",
                "default": authorized_catalog_id,
                "context_length": 400_000,
            }
        },
    )

    with (
        patch("run_agent.OpenAI", return_value=MagicMock()),
        patch("run_agent.get_tool_definitions", return_value=[]),
        patch(
            "hermes_cli.model_normalize.normalize_model_for_provider",
            wraps=normalize_model_for_provider,
        ) as normalize_model,
    ):
        agent = AIAgent(
            api_key="gh-token",
            base_url="https://api.githubcopilot.com",
            provider="copilot",
            model=authorized_catalog_id,
            api_mode="codex_responses",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )

    normalize_model.assert_not_called()
    assert agent.model == authorized_catalog_id
    assert agent._build_api_kwargs(
        [{"role": "user", "content": "keep exact authority"}]
    )["model"] == authorized_catalog_id


def test_non_copilot_agent_init_preserves_provider_normalization():
    """Closing Copilot authority must not weaken ordinary provider aliases."""
    with patch("run_agent.OpenAI", return_value=MagicMock()):
        agent = AIAgent(
            api_key="deepseek-test-key",
            base_url="https://api.deepseek.com/v1",
            provider="deepseek",
            model="deepseek-r1",
            api_mode="chat_completions",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )

    assert agent.model == "deepseek-v4-flash"


def test_request_client_adds_copilot_vision_header_for_native_image_payload():
    agent = _make_copilot_agent()
    built_kwargs = []

    def fake_create(kwargs, *, reason, shared):
        built_kwargs.append(dict(kwargs))
        return MagicMock()

    api_kwargs = {
        "model": "gpt-5.4",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this image?"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                ],
            }
        ],
    }

    agent.client = object()
    with patch.object(agent, "_is_openai_client_closed", return_value=False), patch.object(
        agent, "_create_openai_client", side_effect=fake_create
    ):
        agent._create_request_openai_client(reason="test", api_kwargs=api_kwargs)

    headers = built_kwargs[-1]["default_headers"]
    assert headers["Copilot-Vision-Request"] == "true"




