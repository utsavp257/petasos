import pytest

from harness import providers
from harness.config import ConfigError, load_settings
from harness.costs import tokens_cost
from harness.data.search_indexes import genome_vector_index

EP = ["http://a:11434/v1", "http://b:11434/v1"]


@pytest.fixture(autouse=True)
def _reset():
    providers.reset_health()
    yield
    providers.reset_health()


def _use(monkeypatch, **env):
    s = load_settings({"MONGODB_URI": "mongodb://x", "LLM_ENDPOINTS": ",".join(EP), **env})
    monkeypatch.setattr(providers, "load_settings", lambda: s)
    return s


def test_settings_defaults_free():
    s = load_settings({"MONGODB_URI": "mongodb://x"})
    assert s.llm_provider == "ollama" and s.embed_dims == 768 and s.agent_model == "qwen2.5:7b"
    assert s.llm_endpoints == ["http://localhost:11434/v1"]


def test_endpoint_failover(monkeypatch):
    _use(monkeypatch)
    monkeypatch.setattr(providers, "_check_health", lambda base: base == EP[1])
    assert [providers.chat_endpoint()[0] for _ in range(3)] == [EP[1]] * 3


def test_all_endpoints_down_raises(monkeypatch):
    _use(monkeypatch)
    monkeypatch.setattr(providers, "_check_health", lambda base: False)
    with pytest.raises(ConfigError, match="a:11434.*b:11434"):
        providers.chat_endpoint()


def test_openrouter_endpoint(monkeypatch):
    _use(monkeypatch, LLM_PROVIDER="openrouter", OPENROUTER_API_KEY="k")
    assert providers.chat_endpoint() == ("https://openrouter.ai/api/v1", "k")


def test_genome_index_dims_follow_config():
    s = load_settings({"MONGODB_URI": "mongodb://x"})
    idx = genome_vector_index(s.embed_dims)
    assert idx["definition"]["fields"][0]["numDimensions"] == s.embed_dims == 768


def test_ollama_cost_zero():
    assert tokens_cost("qwen2.5:7b", {"inputTokens": 1000, "outputTokens": 1000}) == 0.0


# --- chat_completion retry / failover ---
import httpx
import openai


class _FakeOpenAI:
    script: list = []
    bases: list = []

    def __init__(self, api_key, base_url, **kw):
        self.base = base_url
        self.chat = self
        self.completions = self

    def create(self, **kw):
        _FakeOpenAI.bases.append(self.base)
        step = _FakeOpenAI.script.pop(0)
        if isinstance(step, Exception):
            raise step
        msg = type("M", (), {"content": step})()
        return type("R", (), {"choices": [type("C", (), {"message": msg, "finish_reason": "stop"})()]})()


def _conn_err():
    return openai.APIConnectionError(request=httpx.Request("POST", "http://a"))


@pytest.fixture
def fake(monkeypatch):
    _FakeOpenAI.script, _FakeOpenAI.bases = [], []
    monkeypatch.setattr(providers, "OpenAI", _FakeOpenAI)
    monkeypatch.setattr(providers.time, "sleep", lambda s: None)
    monkeypatch.setattr(providers, "_check_health", lambda base: True)
    return _FakeOpenAI


def test_single_endpoint_retries_after_failure(monkeypatch, fake):
    _use(monkeypatch, LLM_ENDPOINTS=EP[0])
    fake.script = [_conn_err(), "ok"]
    assert providers.chat_completion([], "m") == "ok"
    assert fake.bases == [EP[0], EP[0]]


def test_failover_to_second_endpoint(monkeypatch, fake):
    _use(monkeypatch)
    fake.script = [_conn_err(), "ok"]
    assert providers.chat_completion([], "m") == "ok"
    assert fake.bases[0] != fake.bases[1]


def test_429_does_not_mark_down(monkeypatch, fake):
    _use(monkeypatch, LLM_ENDPOINTS=EP[0])
    resp = httpx.Response(429, request=httpx.Request("POST", "http://a"))
    fake.script = [openai.RateLimitError("slow", response=resp, body=None), "ok"]
    assert providers.chat_completion([], "m") == "ok"
    assert providers._health.get(EP[0], (0, True))[1] is True


def test_timeout_does_not_mark_down(monkeypatch, fake):
    _use(monkeypatch, LLM_ENDPOINTS=EP[0])
    fake.script = [openai.APITimeoutError(request=httpx.Request("POST", "http://a")), "ok"]
    assert providers.chat_completion([], "m") == "ok"
    assert providers._health.get(EP[0], (0, True))[1] is True
