"""LLM + embedding providers: Ollama endpoint pool (free default) with OpenRouter / Voyage fallbacks."""
import itertools
import time

import httpx
from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError

from harness.config import ConfigError, load_settings

OPENROUTER_BASE = "https://openrouter.ai/api/v1"
HEALTH_TTL_S = 60
HEALTH_TIMEOUT_S = 3
BACKOFF_S = (2, 4, 8)

_health: dict[str, tuple[float, bool]] = {}
_rr = itertools.count()


def reset_health() -> None:
    _health.clear()


def _check_health(base: str) -> bool:
    try:
        return httpx.get(f"{base}/models", timeout=HEALTH_TIMEOUT_S).status_code == 200
    except httpx.HTTPError:
        return False


def _healthy(base: str) -> bool:
    hit = _health.get(base)
    if hit and time.time() - hit[0] < HEALTH_TTL_S:
        return hit[1]
    ok = _check_health(base)
    _health[base] = (time.time(), ok)
    return ok


def _mark_down(base: str) -> None:
    _health[base] = (time.time(), False)


def mark_down(base: str) -> None:
    _mark_down(base)


def is_connection_error(exc: BaseException) -> bool:
    """True for a dead/unreachable endpoint (not a timeout or rate limit), looking through wrapped causes."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, (APITimeoutError, httpx.TimeoutException)):
            return False
        if isinstance(exc, (APIConnectionError, httpx.ConnectError)):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def chat_endpoint() -> tuple[str, str]:
    """(base_url, api_key). Ollama: next healthy endpoint in round-robin order."""
    s = load_settings()
    if s.llm_provider == "openrouter":
        return OPENROUTER_BASE, s.openrouter_api_key or ""
    eps = s.llm_endpoints
    start = next(_rr)
    for i in range(len(eps)):
        base = eps[(start + i) % len(eps)]
        if _healthy(base):
            return base, "ollama"
    # every endpoint marked down: try the one that failed longest ago rather than refusing outright
    # (a cached failure may be stale); only a real re-probe failure raises
    oldest = min(eps, key=lambda b: _health.get(b, (0, False))[0])
    if _check_health(oldest):
        _health[oldest] = (time.time(), True)
        return oldest, "ollama"
    raise ConfigError(f"No healthy LLM endpoint among: {', '.join(eps)}")


def chat_completion(messages: list[dict], model: str, **kw) -> str:
    """One chat turn via the OpenAI-compatible API; retries connection errors / 429 / timeouts with backoff."""
    last: Exception | None = None
    for attempt, delay in enumerate(BACKOFF_S):
        try:
            base, key = chat_endpoint()
        except ConfigError as e:
            last = e
            time.sleep(delay)
            continue
        try:
            client = OpenAI(api_key=key, base_url=base, timeout=120, max_retries=0)
            resp = client.chat.completions.create(model=model, messages=messages, **kw)
            return resp.choices[0].message.content or f"<empty reply, finish_reason={resp.choices[0].finish_reason}>"
        except (APIConnectionError, RateLimitError) as e:
            last = e
            if is_connection_error(e):  # not 429, not a timeout: those say nothing about endpoint health
                _mark_down(base)
            time.sleep(delay)
    raise ConfigError(f"chat completion failed after {len(BACKOFF_S)} tries: {last}")


def embed(texts: list[str]) -> list[list[float]]:
    s = load_settings()
    if s.embed_provider == "voyage":
        import voyageai
        return voyageai.Client(api_key=s.voyage_api_key).embed(texts, model=s.embed_model, input_type="document").embeddings
    last: Exception | None = None
    for base in s.llm_endpoints:
        host = base.removesuffix("/v1")
        try:
            r = httpx.post(f"{host}/api/embed", json={"model": s.embed_model, "input": texts}, timeout=60)
            r.raise_for_status()
            return r.json()["embeddings"]
        except httpx.HTTPError as e:
            last = e
    raise ConfigError(f"embedding failed on all endpoints ({', '.join(s.llm_endpoints)}): {last}")
