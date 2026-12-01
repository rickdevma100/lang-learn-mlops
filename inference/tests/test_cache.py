"""Unit tests for the SemanticCache module.
"""
from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

# Mock sentence_transformers if not installed
if "sentence_transformers" not in sys.modules:
    try:
        # pyrefly: ignore [missing-import]
        import sentence_transformers
    except ImportError:
        sys.modules["sentence_transformers"] = MagicMock()

# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import pytest

from inference.src.cache import SemanticCache


@patch("redis.Redis")
@patch("sentence_transformers.SentenceTransformer")
def test_cache_init(mock_transformer, mock_redis_class) -> None:
    mock_redis = MagicMock()
    mock_redis_class.return_value = mock_redis

    # Initialize cache (FT.INFO succeeds)
    cache = SemanticCache()

    # Assertions
    assert cache.enabled is True
    mock_redis.execute_command.assert_called_with("FT.INFO", "lang_learn_idx")


@patch("redis.Redis")
@patch("sentence_transformers.SentenceTransformer")
def test_cache_init_create_index(mock_transformer, mock_redis_class) -> None:
    mock_redis = MagicMock()
    mock_redis_class.return_value = mock_redis

    # FT.INFO raises exception (index missing), so FT.CREATE is called
    mock_redis.execute_command.side_effect = [Exception("index not found"), None]

    cache = SemanticCache()

    assert cache.enabled is True
    assert mock_redis.execute_command.call_count == 2
    # Verify the second call is FT.CREATE
    create_args = mock_redis.execute_command.call_args_list[1][0]
    assert create_args[0] == "FT.CREATE"
    assert "lang_learn_idx" in create_args


@patch("redis.Redis")
@patch("sentence_transformers.SentenceTransformer")
def test_cache_lookup_hit(mock_transformer, mock_redis_class) -> None:
    mock_redis = MagicMock()
    mock_redis_class.return_value = mock_redis

    # Mock FT.SEARCH to return a hit (similarity = 0.95 -> score = 0.05)
    mock_redis.execute_command.side_effect = [
        None,  # FT.INFO
        [1, b"dialog:doc_123", [b"response", b"Guten Tag", b"vector_score", b"0.05", b"hit_count", b"0"]]  # FT.SEARCH
    ]

    mock_model = MagicMock()
    mock_model.encode.return_value = np.zeros(384)
    mock_transformer.return_value = mock_model

    cache = SemanticCache()
    is_hit, response, similarity = cache.lookup("coffee", "German", "A1")

    assert is_hit is True
    assert response == "Guten Tag"
    assert similarity == pytest.approx(0.95)
    mock_redis.hincrby.assert_called_once_with("dialog:doc_123", "hit_count", 1)


@patch("redis.Redis")
@patch("sentence_transformers.SentenceTransformer")
def test_cache_lookup_miss_below_threshold(mock_transformer, mock_redis_class) -> None:
    mock_redis = MagicMock()
    mock_redis_class.return_value = mock_redis

    # Mock FT.SEARCH to return similarity = 0.90 -> score = 0.10
    mock_redis.execute_command.side_effect = [
        None,  # FT.INFO
        [1, b"dialog:doc_123", [b"response", b"Guten Tag", b"vector_score", b"0.10", b"hit_count", b"0"]]  # FT.SEARCH
    ]

    mock_model = MagicMock()
    mock_model.encode.return_value = np.zeros(384)
    mock_transformer.return_value = mock_model

    cache = SemanticCache()
    is_hit, response, similarity = cache.lookup("coffee", "German", "A1")

    assert is_hit is False
    assert response is None
    assert similarity == pytest.approx(0.90)
    mock_redis.hincrby.assert_not_called()


@patch("redis.Redis")
@patch("sentence_transformers.SentenceTransformer")
def test_cache_lookup_miss_no_results(mock_transformer, mock_redis_class) -> None:
    mock_redis = MagicMock()
    mock_redis_class.return_value = mock_redis

    mock_redis.execute_command.side_effect = [
        None,  # FT.INFO
        [0]  # FT.SEARCH returns 0 results
    ]

    mock_model = MagicMock()
    mock_model.encode.return_value = np.zeros(384)
    mock_transformer.return_value = mock_model

    cache = SemanticCache()
    is_hit, response, similarity = cache.lookup("coffee", "German", "A1")

    assert is_hit is False
    assert response is None
    assert similarity == 0.0


@patch("redis.Redis")
@patch("sentence_transformers.SentenceTransformer")
def test_cache_store(mock_transformer, mock_redis_class) -> None:
    mock_redis = MagicMock()
    mock_redis_class.return_value = mock_redis
    mock_redis.execute_command.side_effect = [None]  # FT.INFO

    mock_model = MagicMock()
    mock_model.encode.return_value = np.ones(384)
    mock_transformer.return_value = mock_model

    cache = SemanticCache()
    success = cache.store("Guten Tag", "coffee", "German", "A1", 0.85)

    assert success is True
    mock_redis.hset.assert_called_once()
    _, kwargs = mock_redis.hset.call_args
    mapping = kwargs.get("mapping")
    assert mapping["language"] == "German"
    assert mapping["level"] == "A1"
    assert mapping["scenario"] == "coffee"
    assert mapping["response"] == "Guten Tag"
    assert mapping["cefr_score"] == "0.85"
    # Assert TTL was NOT set
    mock_redis.expire.assert_not_called()



@patch("redis.Redis")
@patch("sentence_transformers.SentenceTransformer")
def test_cache_clear(mock_transformer, mock_redis_class) -> None:
    mock_redis = MagicMock()
    mock_redis_class.return_value = mock_redis
    mock_redis.execute_command.side_effect = [None]  # FT.INFO

    # Mock scan_iter to return some keys
    mock_redis.scan_iter.return_value = [b"dialog:key1", b"dialog:key2"]

    cache = SemanticCache()
    success = cache.clear()

    assert success is True
    mock_redis.scan_iter.assert_called_once_with("dialog:*")
    mock_redis.delete.assert_called_once_with(b"dialog:key1", b"dialog:key2")


@patch("redis.Redis")
@patch("sentence_transformers.SentenceTransformer")
def test_cache_clear_by_tenant(mock_transformer, mock_redis_class) -> None:
    mock_redis = MagicMock()
    mock_redis_class.return_value = mock_redis
    mock_redis.execute_command.side_effect = [
        None,  # FT.INFO
        [2, b"dialog:berlin1", b"dialog:berlin2"],  # FT.SEARCH NOCONTENT
    ]

    cache = SemanticCache()
    success = cache.clear(tenant="school-berlin")

    assert success is True
    search_call = mock_redis.execute_command.call_args_list[1][0]
    assert search_call[0] == "FT.SEARCH"
    assert "@tenant:{school\\-berlin}" in search_call[2]
    mock_redis.delete.assert_called_once_with(b"dialog:berlin1", b"dialog:berlin2")


@patch("redis.Redis")
@patch("sentence_transformers.SentenceTransformer")
def test_cache_init_migrates_legacy_index_missing_tenant_fields(mock_transformer, mock_redis_class) -> None:
    mock_redis = MagicMock()
    mock_redis_class.return_value = mock_redis

    # Legacy FT.INFO missing 'tenant' and 'shareable'
    legacy_info = [
        b"index_name", b"lang_learn_idx",
        b"attributes", [
            [b"identifier", b"language", b"attribute", b"language", b"type", b"TAG"],
            [b"identifier", b"level", b"attribute", b"level", b"type", b"TAG"],
            [b"identifier", b"scenario", b"attribute", b"scenario", b"type", b"TEXT"],
            [b"identifier", b"embedding", b"attribute", b"embedding", b"type", b"VECTOR"],
            [b"identifier", b"response", b"attribute", b"response", b"type", b"TEXT"],
            [b"identifier", b"cefr_score", b"attribute", b"cefr_score", b"type", b"NUMERIC"],
            [b"identifier", b"hit_count", b"attribute", b"hit_count", b"type", b"NUMERIC"],
        ],
    ]
    mock_redis.execute_command.side_effect = [legacy_info, None, None]

    cache = SemanticCache()

    assert cache.enabled is True
    assert mock_redis.execute_command.call_count == 3
    assert mock_redis.execute_command.call_args_list[1][0] == ("FT.DROPINDEX", "lang_learn_idx")
    assert mock_redis.execute_command.call_args_list[2][0][0] == "FT.CREATE"


@patch("redis.Redis")
@patch("sentence_transformers.SentenceTransformer")
def test_word_cache_get_set_normalization_and_prompt_isolation(mock_transformer, mock_redis_class) -> None:
    mock_redis = MagicMock()
    mock_redis_class.return_value = mock_redis
    mock_redis.get.return_value = b'{"word":"Hund","meaning":"dog"}'

    cache = SemanticCache()
    hit = cache.get_word("  Hund ", language="German", level="A2")
    assert hit == '{"word":"Hund","meaning":"dog"}'

    cache.set_word("  hund  ", '{"word":"Hund"}', language="German", level="A2")
    setex_key = mock_redis.setex.call_args[0][0]
    get_key = mock_redis.get.call_args[0][0]
    assert setex_key == get_key
    assert setex_key.startswith("word:")

    # Different prompt template gets a distinct cache partition
    cache.get_word("Hund", language="German", level="A2", prompt_template="custom prompt {word}")
    custom_key = mock_redis.get.call_args[0][0]
    assert custom_key != get_key
