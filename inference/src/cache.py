"""Semantic Cache implementation using Redis Stack and multilingual-e5-small embeddings.
"""
from __future__ import annotations

import hashlib
import logging
import os
import uuid
# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
try:
    import redis
except ImportError:
    redis = None

from .config import EMBEDDING_MODEL_PATH, REDIS_HOST, REDIS_PORT

logger = logging.getLogger("lang_learn.cache")


def _escape_tag(value: str) -> str:
    """Escape special punctuation in RediSearch TAG filter values (e.g. hyphens in 'school-berlin')."""
    return (
        value.replace("\\", "\\\\")
        .replace("-", "\\-")
        .replace(" ", "\\ ")
        .replace(":", "\\:")
        .replace(".", "\\.")
    )


class SemanticCache:
    """Semantic Cache for language learning scenarios using Redis Vector Search."""

    def __init__(self) -> None:
        self.enabled = False
        self.model = None
        self.redis_client = None

        try:
            logger.info("Initializing SentenceTransformer embedding model from %s...", EMBEDDING_MODEL_PATH)
            # Offline loading (HF_HUB_OFFLINE=1 should be set in env)
            # pyrefly: ignore [missing-import]
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(EMBEDDING_MODEL_PATH)
            logger.info("Embedding model loaded successfully.")

            logger.info("Connecting to Redis at %s:%d...", REDIS_HOST, REDIS_PORT)
            # Use decode_responses=False so we get binary vectors correctly
            self.redis_client = redis.Redis(
                host=REDIS_HOST,
                port=REDIS_PORT,
                decode_responses=False,
                socket_connect_timeout=2.0,
                socket_keepalive=True
            )
            self.redis_client.ping()
            logger.info("Connected to Redis.")

            self._create_index_if_not_exists()
            self.enabled = True
            logger.info("Semantic cache successfully enabled.")
        except Exception as e:
            logger.exception("Failed to initialize semantic cache, running without cache: %s", e)

    @staticmethod
    def _decode(val: object) -> str:
        return val.decode("utf-8", errors="ignore") if isinstance(val, bytes) else str(val)

    @classmethod
    def _extract_index_fields(cls, info: object) -> set[str] | None:
        """Return indexed attribute names from an FT.INFO response, or None if unavailable."""
        attrs = None
        if isinstance(info, dict):
            attrs = info.get("attributes") or info.get(b"attributes")
        elif isinstance(info, list):
            for i in range(0, len(info) - 1, 2):
                if cls._decode(info[i]) == "attributes":
                    attrs = info[i + 1]
                    break
        if not isinstance(attrs, list):
            return None

        fields: set[str] = set()
        for entry in attrs:
            if isinstance(entry, dict):
                ident = entry.get("identifier") or entry.get(b"identifier") or entry.get("attribute") or entry.get(b"attribute")
                if ident is not None:
                    fields.add(cls._decode(ident))
            elif isinstance(entry, list):
                for i in range(0, len(entry) - 1, 2):
                    if cls._decode(entry[i]) in {"identifier", "attribute"}:
                        fields.add(cls._decode(entry[i + 1]))
        return fields

    def _create_index_if_not_exists(self) -> None:
        """Create (or migrate) the FT vector search index if missing or outdated."""
        required_fields = {"tenant", "shareable", "language", "level", "scenario", "embedding", "response", "cefr_score", "hit_count"}
        try:
            info = self.redis_client.execute_command("FT.INFO", "lang_learn_idx")
            indexed_fields = self._extract_index_fields(info)
            if indexed_fields is None or required_fields.issubset(indexed_fields):
                logger.info("Redis vector search index 'lang_learn_idx' already exists.")
                return
            missing = sorted(required_fields - indexed_fields)
            logger.warning("Redis index 'lang_learn_idx' missing fields %s; recreating index...", missing)
            self.redis_client.execute_command("FT.DROPINDEX", "lang_learn_idx")
        except Exception:
            pass

        logger.info("Creating Redis vector search index 'lang_learn_idx'...")
        # Schema details:
        # - tenant, shareable, language, level: Tags for exact filtering
        # - scenario: Text for metadata
        # - embedding: FLAT vector index, COSINE distance, 384 dimensions
        # - response: Text of the generated dialogue
        # - cefr_score: Numeric metadata
        # - hit_count: Numeric tracker
        cmd = [
            "FT.CREATE", "lang_learn_idx",
            "ON", "HASH",
            "PREFIX", "1", "dialog:",
            "SCHEMA",
            "tenant", "TAG",
            "shareable", "TAG",
            "language", "TAG",
            "level", "TAG",
            "scenario", "TEXT",
            "embedding", "VECTOR", "FLAT", "6",
            "TYPE", "FLOAT32",
            "DIM", "384",
            "DISTANCE_METRIC", "COSINE",
            "response", "TEXT",
            "cefr_score", "NUMERIC",
            "hit_count", "NUMERIC"
        ]
        self.redis_client.execute_command(*cmd)
        logger.info("Redis vector search index 'lang_learn_idx' created.")

    def lookup(
        self,
        scenario: str,
        language: str,
        level: str,
        tenant: str | None = None,
        allow_shared: bool = True,
    ) -> tuple[bool, str | None, float]:
        """Perform tenant-aware semantic lookup in Redis.

        Returns:
            (is_hit, response_text, similarity)
        """
        if not self.enabled or self.model is None or self.redis_client is None:
            return False, None, 0.0

        try:
            # Generate query embedding
            query_text = f"query: {scenario} | language: {language} | level: {level}"
            query_vector = self.model.encode(query_text).astype(np.float32).tobytes()

            effective_tenant = tenant or os.getenv("TENANT_ID", "lang-learn")
            esc_tenant = _escape_tag(effective_tenant)
            esc_lang = _escape_tag(language)
            esc_level = _escape_tag(level)

            # Match entries belonging to this tenant OR entries marked shareable
            if allow_shared:
                tenant_filter = f"(@tenant:{{{esc_tenant}}} | @shareable:{{true}})"
            else:
                tenant_filter = f"@tenant:{{{esc_tenant}}}"

            query_str = (
                f"({tenant_filter} @language:{{{esc_lang}}} @level:{{{esc_level}}})"
                f"=>[KNN 1 @embedding $query_vector AS vector_score]"
            )

            cmd = [
                "FT.SEARCH", "lang_learn_idx",
                query_str,
                "PARAMS", "2", "query_vector", query_vector,
                "SORTBY", "vector_score",
                "DIALECT", "2"
            ]

            res = self.redis_client.execute_command(*cmd)
            if isinstance(res, dict):
                total_hits = res.get(b"total_results", 0)
                if total_hits == 0:
                    return False, None, 0.0

                results_list = res.get(b"results", [])
                if not results_list:
                    return False, None, 0.0

                first_result = results_list[0]
                doc_id_bytes = first_result.get(b"id", b"")
                doc_id = doc_id_bytes.decode("utf-8") if isinstance(doc_id_bytes, bytes) else str(doc_id_bytes)

                extra_attrs = first_result.get(b"extra_attributes", {})
                fields = {}
                for k, v in extra_attrs.items():
                    key_str = k.decode("utf-8") if isinstance(k, bytes) else str(k)
                    fields[key_str] = v
            else:
                if not res or len(res) <= 1:
                    return False, None, 0.0

                total_hits = res[0]
                if total_hits == 0:
                    return False, None, 0.0

                # Document ID and Fields
                doc_id = res[1].decode("utf-8") if isinstance(res[1], bytes) else str(res[1])
                fields_list = res[2]

                fields = {}
                for i in range(0, len(fields_list), 2):
                    key_str = fields_list[i].decode("utf-8") if isinstance(fields_list[i], bytes) else str(fields_list[i])
                    fields[key_str] = fields_list[i+1]

            # Parse score and calculate similarity
            vector_score = float(fields.get("vector_score", b"1.0").decode("utf-8"))
            similarity = 1.0 - vector_score

            # Check threshold
            if similarity > 0.93:
                response = fields.get("response", b"").decode("utf-8")
                # Increment hit count in Redis
                try:
                    self.redis_client.hincrby(doc_id, "hit_count", 1)
                except Exception as ex:
                    logger.warning("Failed to increment hit count for %s: %s", doc_id, ex)

                logger.info("Cache HIT: similarity=%f for scenario=%s", similarity, scenario)
                return True, response, similarity

            logger.info("Cache MISS: closest similarity=%f for scenario=%s", similarity, scenario)
            return False, None, similarity

        except Exception as e:
            logger.error("Error during cache lookup: %s", e)
            return False, None, 0.0

    def store(
        self,
        response: str,
        scenario: str,
        language: str,
        level: str,
        cefr_score: float,
        tenant: str | None = None,
        shareable: bool = True,
    ) -> bool:
        """Store generated response in the semantic cache with tenant metadata."""
        if not self.enabled or self.model is None or self.redis_client is None:
            return False

        try:
            # Generate passage embedding
            passage_text = f"passage: {scenario} | language: {language} | level: {level}"
            embedding = self.model.encode(passage_text).astype(np.float32).tobytes()

            doc_id = str(uuid.uuid4())
            key = f"dialog:{doc_id}"
            effective_tenant = tenant or os.getenv("TENANT_ID", "lang-learn")

            self.redis_client.hset(key, mapping={
                "tenant": effective_tenant,
                "shareable": "true" if shareable else "false",
                "language": language,
                "level": level,
                "scenario": scenario,
                "embedding": embedding,
                "response": response,
                "cefr_score": str(cefr_score),
                "hit_count": "0"
            })
            logger.info(
                "Cached response stored successfully under key: %s (tenant=%s, shareable=%s)",
                key,
                effective_tenant,
                shareable,
            )
            return True
        except Exception as e:
            logger.error("Error storing response in cache: %s", e)
            return False

    def clear(self, tenant: str | None = None) -> bool:
        """Clear dialogue entries under 'dialog:' (optionally scoped to a single tenant)."""
        if not self.enabled or self.redis_client is None:
            return False
        try:
            if tenant:
                esc_tenant = _escape_tag(tenant)
                res = self.redis_client.execute_command(
                    "FT.SEARCH",
                    "lang_learn_idx",
                    f"@tenant:{{{esc_tenant}}}",
                    "NOCONTENT",
                    "LIMIT",
                    "0",
                    "1000",
                )
                keys = []
                if isinstance(res, dict):
                    keys = [r.get(b"id") or r.get("id") for r in res.get(b"results", res.get("results", [])) if isinstance(r, dict)]
                    keys = [k for k in keys if k]
                elif isinstance(res, list) and len(res) > 1:
                    keys = [k for k in res[1:] if isinstance(k, (bytes, str))]
                if keys:
                    self.redis_client.delete(*keys)
                    logger.info("Cleared %d keys from semantic cache for tenant=%s.", len(keys), tenant)
                else:
                    logger.info("No cache keys found to clear for tenant=%s.", tenant)
                return True

            # Unscoped clear (backwards-compatible)
            keys = list(self.redis_client.scan_iter("dialog:*"))
            if keys:
                self.redis_client.delete(*keys)
                logger.info("Cleared %d keys from semantic cache.", len(keys))
            else:
                logger.info("No cache keys found to clear.")
            return True
        except Exception as e:
            logger.error("Error clearing semantic cache: %s", e)
            return False

    # ------------------------------------------------------------------
    # Audio cache (TTS)
    # ------------------------------------------------------------------

    def get_audio(self, text: str, language: str, level: str, speaker: str) -> bytes | None:
        """Retrieve cached MP3 audio from Redis. Returns None on miss or error."""
        if not self.enabled or self.redis_client is None:
            return None
        import hashlib
        key_input = f"{text}|{language}|{level}|{speaker}".encode()
        audio_key = f"audio:{hashlib.md5(key_input).hexdigest()}"
        try:
            cached = self.redis_client.get(audio_key)
            return cached  # bytes or None
        except Exception as e:
            logger.warning("Audio cache get failed: %s", e)
            return None

    def set_audio(
        self,
        text: str,
        language: str,
        level: str,
        speaker: str,
        audio: bytes,
        ttl: int = 2_592_000,  # 30 days
    ) -> None:
        """Store MP3 audio in Redis with a TTL (default 30 days)."""
        if not self.enabled or self.redis_client is None:
            return
        import hashlib
        key_input = f"{text}|{language}|{level}|{speaker}".encode()
        audio_key = f"audio:{hashlib.md5(key_input).hexdigest()}"
        try:
            self.redis_client.setex(audio_key, ttl, audio)
            logger.debug("Audio cached: key=%s size=%d bytes", audio_key, len(audio))
        except Exception as e:
            logger.warning("Audio cache set failed: %s", e)

    # ------------------------------------------------------------------
    # Word explanation cache (exact normalized key)
    # ------------------------------------------------------------------

    @staticmethod
    def _word_key(word: str, language: str, level: str, prompt_template: str = "") -> str:
        norm = word.strip().lower()
        prompt_sig = hashlib.md5(prompt_template.encode("utf-8")).hexdigest()[:8] if prompt_template else "default"
        key_input = f"{norm}|{language}|{level}|{prompt_sig}".encode("utf-8")
        return f"word:{hashlib.md5(key_input).hexdigest()}"

    def get_word(
        self,
        word: str,
        language: str = "German",
        level: str = "A2",
        prompt_template: str = "",
    ) -> str | None:
        """Retrieve cached word explanation JSON from Redis. Returns None on miss."""
        if not self.enabled or self.redis_client is None:
            return None
        word_key = self._word_key(word, language, level, prompt_template)
        try:
            cached = self.redis_client.get(word_key)
            if isinstance(cached, bytes):
                return cached.decode("utf-8")
            return cached
        except Exception as e:
            logger.warning("Word cache get failed: %s", e)
            return None

    def set_word(
        self,
        word: str,
        explanation_json: str,
        language: str = "German",
        level: str = "A2",
        prompt_template: str = "",
        ttl: int = 2_592_000,  # 30 days
    ) -> None:
        """Store word explanation JSON in Redis with a TTL (default 30 days)."""
        if not self.enabled or self.redis_client is None:
            return
        word_key = self._word_key(word, language, level, prompt_template)
        try:
            self.redis_client.setex(word_key, ttl, explanation_json.encode("utf-8"))
            logger.debug("Word cached: key=%s word=%s", word_key, word)
        except Exception as e:
            logger.warning("Word cache set failed: %s", e)

