"""Tests for Copilot runtime api_mode resolution."""

from __future__ import annotations

from types import SimpleNamespace

import pytest


def test_copilot_runtime_api_mode_uses_target_model_over_stale_config_default(monkeypatch):
    """MoA/fallback slots must derive Copilot api_mode from the slot model.

    Repro: user's main/default Copilot model is GPT-5.5 (Responses API), but a
    MoA reference slot is Copilot Claude Opus (Chat Completions). Runtime
    resolution previously looked only at model.default and returned
    codex_responses for the Claude slot, causing Copilot to reject it with
    "model ... does not support Responses API".
    """
    from hermes_cli import runtime_provider as rp

    monkeypatch.setattr(
        "hermes_cli.models.fetch_authenticated_github_model_catalog_entries",
        lambda **_kwargs: [
            {
                "id": "claude-opus-4.8",
                "supported_endpoints": ["/chat/completions"],
            }
        ],
    )

    assert rp._copilot_runtime_api_mode(
        {"provider": "copilot", "default": "gpt-5.5"},
        "token",
        target_model="claude-opus-4.8",
    ) == "chat_completions"


def test_copilot_runtime_api_mode_still_uses_default_without_target(monkeypatch):
    from hermes_cli import runtime_provider as rp

    monkeypatch.setattr(
        "hermes_cli.models.fetch_authenticated_github_model_catalog_entries",
        lambda **_kwargs: [
            {
                "id": "gpt-5.5",
                "supported_endpoints": ["/responses"],
            }
        ],
    )

    assert rp._copilot_runtime_api_mode(
        {"provider": "copilot", "default": "gpt-5.5"},
        "token",
    ) == "codex_responses"


def test_copilot_runtime_api_mode_ignores_stale_persisted_mode(monkeypatch):
    """Executable catalog authority must beat a stale persisted api_mode."""
    from hermes_cli import runtime_provider as rp

    monkeypatch.setattr(
        "hermes_cli.models.fetch_authenticated_github_model_catalog_entries",
        lambda **_kwargs: [
            {
                "id": "grok-4.5",
                "model_picker_enabled": True,
                "supported_endpoints": ["/responses"],
                "capabilities": {"type": "chat"},
            }
        ],
    )

    assert (
        rp._copilot_runtime_api_mode(
            {
                "provider": "copilot",
                "default": "grok-4.5",
                "api_mode": "chat_completions",
            },
            "token",
            target_model="grok-4.5",
        )
        == "codex_responses"
    )


def test_copilot_runtime_api_mode_fails_closed_without_exact_authenticated_catalog_entry(
    monkeypatch,
):
    """A configured/model-name heuristic is not executable runtime evidence."""
    from hermes_cli import runtime_provider as rp

    monkeypatch.setattr(
        "hermes_cli.models.fetch_authenticated_github_model_catalog_entries",
        lambda **_kwargs: None,
    )

    with pytest.raises(RuntimeError, match="authenticated Copilot catalog"):
        rp._copilot_runtime_api_mode(
            {"provider": "copilot", "default": "gpt-5.5"},
            "token",
            target_model="gpt-5.5",
        )


def test_copilot_runtime_api_mode_refuses_unadvertised_alias(monkeypatch):
    """A normalized/namespace alias cannot borrow another entry's authority."""
    from hermes_cli import runtime_provider as rp

    monkeypatch.setattr(
        "hermes_cli.models.fetch_authenticated_github_model_catalog_entries",
        lambda **_kwargs: [{"id": "gpt-5.5", "supported_endpoints": ["/responses"]}],
    )

    with pytest.raises(RuntimeError, match="no executable exact entry"):
        rp._copilot_runtime_api_mode(
            {"provider": "copilot", "default": "openai/gpt-5.5"},
            "token",
            target_model="openai/gpt-5.5",
        )


@pytest.mark.parametrize(
    "entries",
    [
        [
            {"id": "gpt-5.5", "supported_endpoints": ["/responses"]},
            {"id": "gpt-5.5", "supported_endpoints": ["/chat/completions"]},
        ],
        [
            {"id": "gpt-5.5", "supported_endpoints": ["/responses"]},
            {"id": "gpt-5.5", "supported_endpoints": ["/responses"]},
        ],
    ],
)
def test_copilot_runtime_api_mode_refuses_duplicate_exact_entries(
    monkeypatch,
    entries,
):
    """Catalog response order cannot resolve duplicate executable authority."""
    from hermes_cli import runtime_provider as rp

    monkeypatch.setattr(
        "hermes_cli.models.fetch_authenticated_github_model_catalog_entries",
        lambda **_kwargs: entries,
    )

    with pytest.raises(RuntimeError, match="duplicate exact entries"):
        rp._copilot_runtime_api_mode(
            {"provider": "copilot", "default": "gpt-5.5"},
            "token",
            target_model="gpt-5.5",
        )


def test_copilot_runtime_api_mode_refuses_duplicate_exact_entries_from_wire(
    monkeypatch,
):
    """The authenticated fetch seam must preserve duplicates for refusal."""
    from hermes_cli import models
    from hermes_cli import runtime_provider as rp

    class CatalogResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return (
                b'{"data":['
                b'{"id":"gpt-5.5","supported_endpoints":["/responses"]},'
                b'{"id":"gpt-5.5","supported_endpoints":["/chat/completions"]}'
                b"]}"
            )

    models._github_model_catalog_cache = None
    models._github_model_catalog_cache_key = None
    models._github_model_catalog_cache_time = 0.0
    monkeypatch.setattr(
        models,
        "_urlopen_model_catalog_request",
        lambda *_args, **_kwargs: CatalogResponse(),
    )

    with pytest.raises(RuntimeError, match="duplicate exact entries"):
        rp._copilot_runtime_api_mode(
            {"provider": "copilot", "default": "gpt-5.5"},
            "token",
            target_model="gpt-5.5",
        )


@pytest.mark.parametrize(
    "entry",
    [
        {
            "id": "gpt-5.5",
            "model_picker_enabled": False,
            "supported_endpoints": ["/responses"],
        },
        {
            "id": "gpt-5.5",
            "capabilities": {"type": "embedding"},
            "supported_endpoints": ["/responses"],
        },
    ],
)
def test_copilot_runtime_api_mode_refuses_non_executable_exact_entry(
    monkeypatch,
    entry,
):
    """An exact ID is insufficient when its catalog row is not executable chat."""
    from hermes_cli import runtime_provider as rp

    monkeypatch.setattr(
        "hermes_cli.models.fetch_authenticated_github_model_catalog_entries",
        lambda **_kwargs: [entry],
    )

    with pytest.raises(RuntimeError, match="no executable exact entry"):
        rp._copilot_runtime_api_mode(
            {"provider": "copilot", "default": "gpt-5.5"},
            "token",
            target_model="gpt-5.5",
        )


def test_copilot_runtime_api_mode_requires_nonblank_authenticated_credential(
    monkeypatch,
):
    """Executable authority may never come from an anonymous catalog fetch."""
    from hermes_cli import runtime_provider as rp

    monkeypatch.setattr(
        "hermes_cli.models.fetch_authenticated_github_model_catalog_entries",
        lambda **_kwargs: pytest.fail("blank credentials must not fetch a catalog"),
    )

    with pytest.raises(RuntimeError, match="authenticated Copilot credential"):
        rp._copilot_runtime_api_mode(
            {"provider": "copilot", "default": "gpt-5.5"},
            "   ",
            target_model="gpt-5.5",
        )


def test_copilot_runtime_api_mode_refuses_malformed_endpoint_container(monkeypatch):
    """An endpoint string is not the catalog's endpoint-list schema."""
    from hermes_cli import runtime_provider as rp

    monkeypatch.setattr(
        "hermes_cli.models.fetch_authenticated_github_model_catalog_entries",
        lambda **_kwargs: [{"id": "gpt-5.5", "supported_endpoints": "/responses"}],
    )

    with pytest.raises(RuntimeError, match="malformed executable endpoints"):
        rp._copilot_runtime_api_mode(
            {"provider": "copilot", "default": "gpt-5.5"},
            "token",
            target_model="gpt-5.5",
        )


def test_copilot_runtime_api_mode_fails_closed_when_catalog_fetch_raises(monkeypatch):
    """Transport/parser failures cannot fall back to a model-name heuristic."""
    from hermes_cli import runtime_provider as rp

    def fail_fetch(**_kwargs):
        raise OSError("catalog unavailable")

    monkeypatch.setattr(
        "hermes_cli.models.fetch_authenticated_github_model_catalog_entries",
        fail_fetch,
    )

    with pytest.raises(RuntimeError, match="authenticated Copilot catalog"):
        rp._copilot_runtime_api_mode(
            {"provider": "copilot", "default": "gpt-5.5"},
            "token",
            target_model="gpt-5.5",
        )


@pytest.mark.parametrize("model_name", ["gpt-5.5", "grok-4.5"])
def test_copilot_runtime_api_mode_refuses_ambiguous_dual_endpoint_entry(
    monkeypatch,
    model_name,
):
    """Identical dual-endpoint evidence cannot route differently by model name."""
    from hermes_cli import runtime_provider as rp

    monkeypatch.setattr(
        "hermes_cli.models.fetch_authenticated_github_model_catalog_entries",
        lambda **_kwargs: [
            {
                "id": model_name,
                "supported_endpoints": ["/chat/completions", "/responses"],
            }
        ],
    )

    with pytest.raises(RuntimeError, match="ambiguous executable endpoints"):
        rp._copilot_runtime_api_mode(
            {"provider": "copilot", "default": model_name},
            "token",
            target_model=model_name,
        )


@pytest.mark.parametrize("credential_source", ["pool", "explicit", "env", "hermes-auth-store"])
@pytest.mark.parametrize(
    ("configured_model", "target_model", "expected_mode"),
    [
        ("gpt-5.5", "claude-opus-4.8", "chat_completions"),
        ("gpt-5.5", "gemini-3-pro-preview", "chat_completions"),
        ("claude-opus-4.8", "gpt-5.5", "codex_responses"),
    ],
)
def test_resolver_routes_copilot_by_target_model_for_every_credential_path(
    monkeypatch,
    credential_source,
    configured_model,
    target_model,
    expected_mode,
):
    """The public resolver must propagate the target through every auth path."""
    from hermes_cli import models
    from hermes_cli import runtime_provider as rp

    model_cfg = {"provider": "copilot", "default": configured_model}
    monkeypatch.setattr(rp, "_get_model_config", lambda: model_cfg)
    monkeypatch.setattr(rp, "resolve_provider", lambda *_args, **_kwargs: "copilot")
    # Keep this a real exact-catalog decision without making a live request.
    endpoint = (
        "/responses" if expected_mode == "codex_responses" else "/chat/completions"
    )
    monkeypatch.setattr(
        models,
        "fetch_authenticated_github_model_catalog_entries",
        lambda **_kwargs: [
            {
                "id": target_model,
                "supported_endpoints": [endpoint],
            }
        ],
    )

    kwargs = {"requested": "copilot", "target_model": target_model}
    if credential_source == "pool":
        entry = SimpleNamespace(
            runtime_api_key="pool-token",
            access_token="pool-token",
            runtime_base_url="https://api.githubcopilot.com",
            base_url="https://api.githubcopilot.com",
            source="pool",
        )
        pool = SimpleNamespace(
            has_credentials=lambda: True,
            select=lambda: entry,
        )
        monkeypatch.setattr(rp, "load_pool", lambda _provider: pool)
    elif credential_source == "explicit":
        kwargs["explicit_api_key"] = "explicit-token"
        monkeypatch.setattr(
            rp,
            "load_pool",
            lambda _provider: pytest.fail("explicit credentials must bypass the pool"),
        )
    else:
        monkeypatch.setattr(rp, "load_pool", lambda _provider: None)
        monkeypatch.setattr(
            rp,
            "resolve_api_key_provider_credentials",
            lambda _provider: {
                "api_key": f"{credential_source}-token",
                "base_url": "https://api.githubcopilot.com",
                "source": credential_source,
            },
        )

    runtime = rp.resolve_runtime_provider(**kwargs)

    assert runtime["provider"] == "copilot"
    assert runtime["api_mode"] == expected_mode
    assert runtime["source"] == credential_source
