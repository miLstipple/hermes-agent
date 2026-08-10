from types import SimpleNamespace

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
