import httpx
import openai

from harness import agent, providers


class _Coll:
    def __init__(self):
        self.docs = []

    def insert_one(self, d):
        self.docs.append(d)

    def insert_many(self, ds):
        self.docs.extend(ds)


class _DB:
    traces, events = _Coll(), _Coll()


class _Model:
    client_args = {"base_url": "http://dead:11434/v1"}


class _Result:
    metrics = type("M", (), {"accumulated_usage": {"inputTokens": 1, "outputTokens": 1}})()

    def __str__(self):
        return "done"


def test_run_case_fails_over_once_with_fresh_state(monkeypatch):
    marked, states, calls = [], [], []

    class FakeAgent:
        def __init__(self, **kw):
            self.n = len(calls)
            calls.append(self)

        def __call__(self, prompt):
            if self.n == 0:
                raise openai.APIConnectionError(request=httpx.Request("POST", "http://dead"))
            return _Result()

    def fake_tools(db, state):
        states.append(state)
        return []

    monkeypatch.setattr(agent, "Agent", FakeAgent)
    monkeypatch.setattr(agent, "make_model", lambda mid=None: (_Model(), "qwen2.5:7b"))
    monkeypatch.setattr(agent, "build_tools", fake_tools)
    monkeypatch.setattr(agent, "mark_down", marked.append)
    case = {"_id": "c1", "vendor": {"name": "Acme"}, "request": {"amount_usd": 5, "justification": "x"}}
    out = agent.run_case(_DB(), case, {"_id": "g", "policy": {}})
    assert marked == ["http://dead:11434/v1"]
    assert len(calls) == 2 and states[0] is not states[1]
    assert out["error"] is None


def test_is_connection_error_sees_wrapped_cause():
    inner = openai.APIConnectionError(request=httpx.Request("POST", "http://a"))
    try:
        try:
            raise inner
        except Exception as e:
            raise RuntimeError("wrapped") from e
    except RuntimeError as outer:
        assert providers.is_connection_error(outer)
    assert not providers.is_connection_error(openai.APITimeoutError(request=httpx.Request("POST", "http://a")))


def _case():
    return {"_id": "c1", "vendor": {"name": "Acme"}, "request": {"amount_usd": 5, "justification": "x"}}


def test_run_case_records_error_when_model_cannot_be_built(monkeypatch):
    from harness.config import ConfigError
    built = []

    def no_model(mid=None):
        built.append(1)
        raise ConfigError("No healthy LLM endpoint among: http://dead")

    monkeypatch.setattr(agent, "make_model", no_model)
    monkeypatch.setattr(agent, "build_tools", lambda db, state: [])
    monkeypatch.setattr(agent, "mark_down", lambda base: None)
    db = _DB()
    out = agent.run_case(db, _case(), {"_id": "g", "policy": {}})
    assert len(built) == 2  # retried once through the connection-retry path
    assert out["decision"] == "error" and "ConfigError" in out["error"] and not out["forced"]
    assert db.traces.docs[-1]["decision"] == "error"


def test_run_case_recovers_when_model_build_fails_once(monkeypatch):
    from harness.config import ConfigError
    built = []

    class FakeAgent:
        def __init__(self, **kw):
            pass

        def __call__(self, prompt):
            return _Result()

    def flaky(mid=None):
        built.append(1)
        if len(built) == 1:
            raise ConfigError("No healthy LLM endpoint")
        return _Model(), "qwen2.5:7b"

    monkeypatch.setattr(agent, "Agent", FakeAgent)
    monkeypatch.setattr(agent, "make_model", flaky)
    monkeypatch.setattr(agent, "build_tools", lambda db, state: [])
    out = agent.run_case(_DB(), _case(), {"_id": "g", "policy": {}})
    assert len(built) == 2 and out["error"] is None


def test_run_case_never_raises_on_trace_write_failure(monkeypatch):
    class FakeAgent:
        def __init__(self, **kw):
            pass

        def __call__(self, prompt):
            return _Result()

    class BadColl(_Coll):
        def insert_one(self, d):
            raise RuntimeError("db down")

    class BadDB:
        traces, events = BadColl(), _Coll()

    monkeypatch.setattr(agent, "Agent", FakeAgent)
    monkeypatch.setattr(agent, "make_model", lambda mid=None: (_Model(), "qwen2.5:7b"))
    monkeypatch.setattr(agent, "build_tools", lambda db, state: [])
    out = agent.run_case(BadDB(), _case(), {"_id": "g", "policy": {}})
    assert out["case_id"] == "c1" and out["decision"] == "escalate"
