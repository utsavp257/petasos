import pytest
from harness.config import load_settings, ConfigError


def test_missing_uri_raises_named_error():
    with pytest.raises(ConfigError, match="MONGODB_URI"):
        load_settings({})


def test_blank_uri_raises_named_error():
    with pytest.raises(ConfigError, match="MONGODB_URI"):
        load_settings({"MONGODB_URI": "   "})


def test_defaults_db_to_petasos():
    s = load_settings({"MONGODB_URI": "mongodb://localhost"})
    assert s.mongodb_db == "petasos"


def test_reads_optional_keys():
    s = load_settings({"MONGODB_URI": "mongodb://x", "MONGODB_DB": "petasos_mock"})
    assert s.mongodb_db == "petasos_mock"


def test_settings_voyage_dims():
    s = load_settings({"MONGODB_URI": "mongodb://x", "EMBED_PROVIDER": "voyage"})
    assert s.embed_dims == 1024 and s.embed_model == "voyage-3.5-lite"


def test_endpoints_parsed_and_no_tavily():
    s = load_settings({"MONGODB_URI": "mongodb://x", "LLM_ENDPOINTS": " http://a/v1 , http://b/v1 "})
    assert s.llm_endpoints == ["http://a/v1", "http://b/v1"]
    assert not hasattr(s, "tavily_api_key")


def test_llm_think_flag():
    assert load_settings({"MONGODB_URI": "mongodb://x"}).llm_think is False
    assert load_settings({"MONGODB_URI": "mongodb://x", "LLM_THINK": "true"}).llm_think is True
