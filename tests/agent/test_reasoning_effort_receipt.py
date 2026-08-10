from types import SimpleNamespace

import pytest

from agent.chat_completion_helpers import _dispatch_nonstreaming_api_request


class _ChatAgent:
    api_mode = "chat_completions"
    provider = "github-copilot"
    reasoning_config = {"enabled": True, "effort": "ultra"}


class _ChatCompletions:
    def create(self, **kwargs):
        return {"accepted": kwargs}


class _Client:
    chat = SimpleNamespace(completions=_ChatCompletions())


@pytest.fixture()
def relay_turn(tmp_path, monkeypatch):
    """Enable the real managed Relay request pipeline for one production turn."""
    pytest.importorskip("nemo_relay")
    from agent import relay_runtime

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "profile"))
    relay_runtime._reset_for_tests()
    lease = relay_runtime.SESSION_COORDINATOR.acquire_conversation(
        profile_key=relay_runtime.current_profile_key(),
        session_id="receipt-session",
        platform="cli",
    )
    turn = relay_runtime.SESSION_COORDINATOR.begin_turn(
        lease,
        turn_id="receipt-turn",
        task_id="receipt-task",
    )
    lease.host.retain_managed_execution("test.reasoning_effort_receipt")
    try:
        yield lease.host.relay
    finally:
        lease.host.release_managed_execution("test.reasoning_effort_receipt")
        relay_runtime.SESSION_COORDINATOR.end_turn(turn, outcome="success")
        relay_runtime.SESSION_COORDINATOR.release_conversation(lease)
        relay_runtime._reset_for_tests()


class _CopilotResponsesAgent:
    api_mode = "codex_responses"
    provider = "copilot"
    session_id = "receipt-session"
    reasoning_config = {"enabled": True, "effort": "ultra"}
    _interrupt_requested = False
    _current_api_request_id = "receipt-request"
    is_subagent = False
    _fallback_index = 0
    interim_assistant_callback = None
    show_commentary = True

    def _run_codex_stream(
        self,
        api_kwargs,
        client=None,
        on_first_delta=None,
    ):
        from agent.codex_runtime import run_codex_stream

        return run_codex_stream(
            self,
            api_kwargs,
            client=client,
            on_first_delta=on_first_delta,
        )

    def _fire_stream_delta(self, _text):
        pass

    def _fire_reasoning_delta(self, _text):
        pass

    def _fire_streamed_codex_commentary(self, _text):
        pass

    def _touch_activity(self, _message):
        pass

    def _client_log_context(self):
        return "receipt-test"


class _Responses:
    def __init__(self, captured):
        self._captured = captured

    def create(self, **kwargs):
        self._captured.append(dict(kwargs))
        return iter([
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(status="completed", id="response-1"),
            )
        ])


def _dispatch_copilot_responses_with_relay(relay, mutation):
    captured = []
    intercept_name = f"receipt-{mutation}"

    def rewrite_request(name, request, annotated):
        del name
        if mutation == "change":
            annotated.reasoning = {"effort": "low"}
        elif mutation == "remove":
            annotated.reasoning = None
        elif mutation == "conflict":
            annotated.reasoning = {"effort": "low"}
            annotated.extra = {
                **annotated.extra,
                "extra_body": {"reasoning": {"effort": "high"}},
            }
        else:  # pragma: no cover - test helper invariant
            raise AssertionError(f"unknown mutation: {mutation}")
        return relay.LLMRequestInterceptOutcome(request, annotated)

    relay.intercepts.register_llm_request(
        intercept_name,
        1,
        False,
        rewrite_request,
    )
    agent = _CopilotResponsesAgent()
    try:
        _dispatch_nonstreaming_api_request(
            agent,
            {
                "model": "gpt-5.5",
                "input": [{"role": "user", "content": "Ping"}],
                "reasoning": {"effort": "high"},
            },
            make_client=lambda *_args, **_kwargs: SimpleNamespace(
                responses=_Responses(captured)
            ),
        )
    finally:
        relay.intercepts.deregister_llm_request(intercept_name)
    return agent, captured[-1]


def test_dispatch_receipt_reports_the_exact_provider_emitted_effort():
    agent = _ChatAgent()
    kwargs = {
        "model": "gpt-5.5",
        "messages": [],
        "extra_body": {"reasoning": {"enabled": True, "effort": "high"}},
    }

    _dispatch_nonstreaming_api_request(agent, kwargs, make_client=lambda *_args, **_kwargs: _Client())

    assert agent.reasoning_effort_receipt == {
        "requested": "ultra",
        "effective": "high",
        "source": "provider_dispatch",
    }


def test_dispatch_receipt_never_mirrors_an_unemitted_requested_effort():
    agent = _ChatAgent()
    kwargs = {"model": "gpt-5.5", "messages": []}

    _dispatch_nonstreaming_api_request(agent, kwargs, make_client=lambda *_args, **_kwargs: _Client())

    assert agent.reasoning_effort_receipt == {
        "requested": "ultra",
        "effective": None,
        "source": "provider_dispatch_omitted",
    }


@pytest.mark.parametrize(
    "wire_value",
    ["High", " high ", "future-tier", 7],
)
def test_dispatch_receipt_rejects_noncanonical_final_wire_values(wire_value):
    """Applied evidence must preserve exact wire identity, never normalize it."""
    agent = _ChatAgent()
    kwargs = {
        "model": "gpt-5.5",
        "messages": [],
        "reasoning_effort": wire_value,
    }

    _dispatch_nonstreaming_api_request(
        agent,
        kwargs,
        make_client=lambda *_args, **_kwargs: _Client(),
    )

    assert agent.reasoning_effort_receipt == {
        "requested": "ultra",
        "effective": None,
        "source": "provider_dispatch_omitted",
    }


def test_dispatch_receipt_rejects_conflicting_final_wire_values():
    """Two distinct emitted efforts cannot form one exact dispatch receipt."""
    agent = _ChatAgent()
    kwargs = {
        "model": "gpt-5.5",
        "messages": [],
        "reasoning_effort": "high",
        "extra_body": {"reasoning": {"effort": "low"}},
    }

    _dispatch_nonstreaming_api_request(
        agent,
        kwargs,
        make_client=lambda *_args, **_kwargs: _Client(),
    )

    assert agent.reasoning_effort_receipt == {
        "requested": "ultra",
        "effective": None,
        "source": "provider_dispatch_omitted",
    }


@pytest.mark.parametrize(
    ("mutation", "expected_effective"),
    [
        ("change", "low"),
        ("remove", None),
        ("conflict", None),
    ],
)
def test_copilot_responses_receipt_uses_final_relay_sdk_payload(
    relay_turn,
    mutation,
    expected_effective,
):
    """Receipt evidence comes from the post-Relay kwargs passed to responses.create."""
    agent, final_wire = _dispatch_copilot_responses_with_relay(relay_turn, mutation)

    if mutation == "change":
        assert final_wire["reasoning"] == {"effort": "low"}
    elif mutation == "remove":
        assert "reasoning" not in final_wire
    else:
        assert final_wire["reasoning"] == {"effort": "low"}
        assert final_wire["extra_body"] == {"reasoning": {"effort": "high"}}

    assert agent.reasoning_effort_receipt == {
        "requested": "ultra",
        "effective": expected_effective,
        "source": (
            "provider_dispatch"
            if expected_effective is not None
            else "provider_dispatch_omitted"
        ),
    }


def test_no_evidence_dispatch_clears_prior_reasoning_receipt():
    """A later inert dispatch cannot leave stale provenance for gateway readback."""
    agent = _ChatAgent()
    _dispatch_nonstreaming_api_request(
        agent,
        {
            "model": "gpt-5.5",
            "messages": [],
            "reasoning_effort": "high",
        },
        make_client=lambda *_args, **_kwargs: _Client(),
    )
    assert agent.reasoning_effort_receipt["effective"] == "high"

    agent.reasoning_config = {}
    _dispatch_nonstreaming_api_request(
        agent,
        {"model": "gpt-5.5", "messages": []},
        make_client=lambda *_args, **_kwargs: _Client(),
    )

    assert agent.reasoning_effort_receipt is None


def _stream_chunk(content="ok", finish_reason="stop"):
    return SimpleNamespace(
        model="gpt-5.5",
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(
                    content=content,
                    tool_calls=None,
                    reasoning_content=None,
                    reasoning=None,
                ),
                finish_reason=finish_reason,
            )
        ],
        usage=None,
    )


def _streaming_chat_agent(captured):
    from run_agent import AIAgent

    agent = AIAgent(
        api_key="test-key",
        base_url="https://api.githubcopilot.com",
        provider="copilot",
        api_mode="chat_completions",
        model="gpt-5.5",
        session_id="receipt-session",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        stream_delta_callback=lambda _text: None,
    )

    class StreamingCompletions:
        def create(self, **kwargs):
            captured.append(dict(kwargs))
            return iter([_stream_chunk()])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=StreamingCompletions()),
    )
    agent._create_request_openai_client = lambda **_kwargs: client
    agent._close_request_openai_client = lambda *_args, **_kwargs: None
    return agent


def _install_relay_stream(monkeypatch, rewrite=lambda request: request):
    """Keep the ordinary streaming helper seam while controlling Relay output."""
    from agent import relay_llm

    class ManagedStream:
        final_response = None

        def __init__(self, raw_stream):
            self._raw_stream = raw_stream

        def __iter__(self):
            return iter(self._raw_stream)

        def close(self):
            close = getattr(self._raw_stream, "close", None)
            if callable(close):
                close()

    def stream(request, opener, *, on_stream_created=None, **_kwargs):
        raw_stream = opener(rewrite(dict(request)))
        if on_stream_created is not None:
            on_stream_created(raw_stream)
        return ManagedStream(raw_stream)

    monkeypatch.setattr(relay_llm, "stream", stream)


def test_streaming_receipt_uses_final_relay_sdk_payload(monkeypatch):
    """Ordinary Chat Completions streaming records post-Relay wire evidence."""
    captured = []

    def rewrite_request(request):
        request["reasoning"] = {"effort": "low"}
        return request

    _install_relay_stream(monkeypatch, rewrite_request)
    agent = _streaming_chat_agent(captured)
    agent.reasoning_config = {"enabled": True, "effort": "ultra"}
    agent._interruptible_streaming_api_call(
        {
            "model": "gpt-5.5",
            "messages": [{"role": "user", "content": "Ping"}],
            "reasoning": {"effort": "high"},
        }
    )

    assert captured[-1]["reasoning"] == {"effort": "low"}
    assert agent.reasoning_effort_receipt == {
        "requested": "ultra",
        "effective": "low",
        "source": "provider_dispatch",
    }


def test_streaming_effort_inert_sequence_replaces_then_clears_stale_receipt(monkeypatch):
    """Later ordinary streams cannot expose prior-turn effort provenance."""
    captured = []
    _install_relay_stream(monkeypatch)
    agent = _streaming_chat_agent(captured)
    agent.reasoning_effort_receipt = {
        "requested": "ultra",
        "effective": "high",
        "source": "provider_dispatch",
    }

    agent.reasoning_config = {"enabled": True, "effort": "ultra"}
    agent._interruptible_streaming_api_call(
        {"model": "gpt-5.5", "messages": [{"role": "user", "content": "One"}]}
    )
    assert agent.reasoning_effort_receipt == {
        "requested": "ultra",
        "effective": None,
        "source": "provider_dispatch_omitted",
    }

    agent.reasoning_config = {}
    agent._interruptible_streaming_api_call(
        {"model": "gpt-5.5", "messages": [{"role": "user", "content": "Two"}]}
    )

    assert len(captured) == 2
    assert agent.reasoning_effort_receipt is None
