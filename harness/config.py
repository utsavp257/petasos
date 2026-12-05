import os
from collections.abc import Mapping
from dataclasses import dataclass

from dotenv import load_dotenv


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    mongodb_uri: str
    mongodb_db: str
    openrouter_api_key: str | None
    agent_model: str | None
    critic_model: str | None
    voyage_api_key: str | None
    llm_provider: str
    llm_endpoints: list[str]
    embed_provider: str
    embed_model: str
    embed_dims: int
    llm_think: bool


DEFAULT_ENDPOINTS = "http://localhost:11434/v1"


def _opt(env: Mapping[str, str], key: str) -> str | None:
    value = env.get(key, "").strip()
    return value or None


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    if env is None:
        load_dotenv()
        env = os.environ
    uri = _opt(env, "MONGODB_URI")
    if not uri:
        raise ConfigError("MONGODB_URI is not set. Copy .env.example to .env and paste your Atlas connection string.")
    llm_provider = (_opt(env, "LLM_PROVIDER") or "ollama").lower()
    embed_provider = (_opt(env, "EMBED_PROVIDER") or "ollama").lower()
    voyage = embed_provider == "voyage"
    endpoints = [e.strip() for e in (_opt(env, "LLM_ENDPOINTS") or DEFAULT_ENDPOINTS).split(",") if e.strip()]
    return Settings(
        mongodb_uri=uri,
        mongodb_db=_opt(env, "MONGODB_DB") or "petasos",
        openrouter_api_key=_opt(env, "OPENROUTER_API_KEY"),
        agent_model=_opt(env, "AGENT_MODEL") or ("qwen2.5:7b" if llm_provider == "ollama" else None),
        critic_model=_opt(env, "CRITIC_MODEL") or ("qwen2.5:7b" if llm_provider == "ollama" else None),
        voyage_api_key=_opt(env, "VOYAGE_API_KEY"),
        llm_provider=llm_provider,
        llm_endpoints=endpoints,
        embed_provider=embed_provider,
        embed_model=_opt(env, "EMBED_MODEL") or ("voyage-3.5-lite" if voyage else "nomic-embed-text"),
        embed_dims=1024 if voyage else 768,
        llm_think=(_opt(env, "LLM_THINK") or "false").lower() in ("1", "true", "yes"),
    )
