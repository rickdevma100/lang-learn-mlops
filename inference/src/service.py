"""BentoML service for lang-learn — instrumented with Prometheus metrics.

Run locally (from the inference/ directory):
    cd inference
    bentoml serve src.service:LangLearnService --reload --port 3000

Test:
    curl -X POST http://localhost:3000/scenario_dialogue \\
        -H "Content-Type: application/json" \\
        -d '{"scenario":"bargaining on cup price"}'

Metrics endpoint (auto-exposed by BentoML + prometheus_client):
    curl http://localhost:3000/metrics
"""
from __future__ import annotations

import json
import logging
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Annotated, AsyncGenerator, Generator

import bentoml
# pyrefly: ignore [missing-import]
from bentoml.validators import ContentType
# pyrefly: ignore [missing-import]
from prometheus_client import make_asgi_app

from .config import DIALOGUE_BACKEND, EXPLAIN_WORD_BACKEND, MAX_TOKENS, REPO_ROOT, TEMPERATURE
from .metrics import MODEL_LOADED, USER_FEEDBACK, record_inference, record_cache_lookup
from .prompts import load_prompt
from .runner import generate, generate_stream, warmup
from .backends.external_llama_backend import generate_external, generate_external_stream
from .cache import SemanticCache
from .tts import synthesize_line_sync
from .exam import ExamOrchestrator

logger = logging.getLogger("lang_learn.service")
ERROR_LOG = Path(REPO_ROOT) / "inference" / "last_error.log"


def parse_dialogue(text: str) -> list[dict]:
    normalized = text.strip()
    if not re.match(r"(?i)^Person\s+[AB]", normalized):
        normalized = "Person A:\n" + normalized
        
    parts = re.split(r"(?i)\n*(Person\s+[AB])\s*:?\s*\n*", normalized)
    
    dialogue = []
    for i in range(1, len(parts), 2):
        if i + 1 < len(parts):
            speaker = parts[i].strip()
            if speaker.lower().endswith("a"):
                speaker = "Person A"
            elif speaker.lower().endswith("b"):
                speaker = "Person B"
            
            content = parts[i+1].strip()
            if content:
                # Extract German part and English translation
                subparts = re.split(r"(?i)\n*(?:Translation|English|Englisch)\s*:?\s*\n*", content, maxsplit=1)
                german_part = subparts[0].strip()
                english_part = subparts[1].strip() if len(subparts) > 1 else ""
                
                dialogue.append({
                    "speaker": speaker,
                    "german": german_part,
                    "english": english_part
                })
    return dialogue


def _write_error(prefix: str, exc: BaseException) -> str:
    tb = traceback.format_exc()
    payload = f"=== {prefix} ===\n{type(exc).__name__}: {exc}\n{tb}\n"
    print(payload, file=sys.stderr, flush=True)
    try:
        ERROR_LOG.write_text(payload, encoding="utf-8")
    except Exception:
        pass
    return tb


@bentoml.service(
    name="lang-learn",
    traffic={"timeout": 600},
    resources={"cpu": "4", "memory": "16Gi"},
)
class LangLearnService:
    """Single-replica service exposing language-learning generation APIs."""

    def __init__(self) -> None:
        try:
            warmup()
            MODEL_LOADED.set(1)
        except Exception as e:
            MODEL_LOADED.set(0)
            _write_error("warmup", e)
            raise

        # Initialize semantic cache
        self.cache = SemanticCache()

        # Initialize exam orchestrator
        self.exam_orchestrator = ExamOrchestrator()

        # Load faster-whisper model for speech-to-text
        try:
            # pyrefly: ignore [missing-import]
            from faster_whisper import WhisperModel
            self.whisper_model = WhisperModel(
                "tiny", device="cpu", compute_type="int8"
            )
            logger.info("faster-whisper 'tiny' model loaded successfully")
        except Exception as e:
            logger.warning("Could not load faster-whisper model: %s", e)
            self.whisper_model = None

    @bentoml.api
    def scenario_dialogue(
        self,
        scenario: str,
        max_tokens: int = MAX_TOKENS,
        temperature: float = TEMPERATURE,
        language: str = "German",
        level: str = "A2",
        bypass_cache: bool = False,
        prompt_template: str = "",
        backend: str = "auto",
        tenant_id: str = "lang-learn",
        allow_shared_cache: bool = True,
    ) -> dict:
        """Generate an A1/A2 German dialogue for the given scenario.

        Supports both external Mac Metal llama-server and in-cluster model.
        """
        t0 = time.time()
        use_external = (
            backend.lower() == "external"
            or (backend.lower() == "auto" and DIALOGUE_BACKEND.lower() == "external")
        )
        try:
            # 1. Semantic Cache Lookup (skipped when bypass_cache is True)
            if not bypass_cache:
                is_hit, cached_response, similarity = self.cache.lookup(
                    scenario,
                    language,
                    level,
                    tenant=tenant_id,
                    allow_shared=allow_shared_cache,
                )
                if is_hit and cached_response:
                    latency = time.time() - t0
                    # Record cache hit metric
                    record_cache_lookup("scenario_dialogue", language, level, "hit", similarity)

                    dialogue_turns = parse_dialogue(cached_response)
                    cefr_score = record_inference(
                        endpoint="scenario_dialogue",
                        language=language,
                        level=level,
                        status="success",
                        latency_s=latency,
                        response_text=cached_response,
                        token_count=0,  # Cache hit results in 0 tokens generated
                    )
                    return {
                        "title": "Conversation",
                        "level": level,
                        "cefr_score": cefr_score,
                        "latency_s": round(latency, 2),
                        "dialogue": dialogue_turns,
                        "response": cached_response,
                        "result": cached_response,
                        "cached": True,
                        "cache_similarity": round(similarity, 3),
                    }

                # Record cache miss metric (with closest similarity score if present)
                record_cache_lookup("scenario_dialogue", language, level, "miss", similarity)

            # 2. Generate Dialogue (cache miss or bypass)
            if prompt_template:
                template = prompt_template
            else:
                template = load_prompt("scenario_dialogue.txt")
            prompt = template.format(scenario=scenario)

            text = None
            if use_external:
                try:
                    text = generate_external(prompt, max_tokens=max_tokens, temperature=temperature)
                except Exception as e_ext:
                    logger.warning("External LLM failed for scenario_dialogue, falling back to cluster: %s", e_ext)

            if text is None:
                text = generate(prompt, max_tokens=max_tokens, temperature=temperature)

            latency = time.time() - t0
            token_count = len(text.split())

            cefr_score = record_inference(
                endpoint="scenario_dialogue",
                language=language,
                level=level,
                status="success",
                latency_s=latency,
                response_text=text,
                token_count=token_count,
            )

            # 3. Store in Semantic Cache (skipped when bypass_cache is True
            #    to avoid polluting the cache with benchmark variations)
            if not bypass_cache:
                self.cache.store(
                    text,
                    scenario,
                    language,
                    level,
                    cefr_score,
                    tenant=tenant_id,
                    shareable=not bool(prompt_template),
                )

            dialogue_turns = parse_dialogue(text)

            return {
                "title": "Conversation",
                "level": level,
                "cefr_score": cefr_score,
                "latency_s": round(latency, 2),
                "dialogue": dialogue_turns,
                "response": text,
                "result": text,
                "cached": False,
            }

        except Exception as e:
            latency = time.time() - t0
            record_inference(
                endpoint="scenario_dialogue",
                language=language,
                level=level,
                status="error",
                latency_s=latency,
                response_text="",
                token_count=0,
            )
            tb = _write_error("scenario_dialogue", e)
            return {
                "error": str(e),
                "type": type(e).__name__,
                "traceback": tb,
            }

    @bentoml.api
    def scenario_dialogue_stream(
        self,
        scenario: str,
        max_tokens: int = MAX_TOKENS,
        temperature: float = TEMPERATURE,
        language: str = "German",
        level: str = "A2",
        bypass_cache: bool = False,
        prompt_template: str = "",
        backend: str = "auto",
        tenant_id: str = "lang-learn",
        allow_shared_cache: bool = True,
    ) -> Generator[str, None, None]:
        """SSE streaming variant of scenario_dialogue with dual-backend support.

        Streams dialogue turns as Server-Sent Events as they are parsed
        from the LLM's token stream. Each turn appears on the frontend
        as a chat bubble the moment it is complete.

        Event types:
          - {"type": "turn", "index": N, "turn": {...}}  — a complete dialogue turn
          - {"type": "done", "latency_s": ..., ...}       — final metadata
          - {"type": "error", "error": ..., ...}           — error
        """
        t0 = time.time()
        use_external = (
            backend.lower() == "external"
            or (backend.lower() == "auto" and DIALOGUE_BACKEND.lower() == "external")
        )
        try:
            # 1. Semantic Cache Lookup
            if not bypass_cache:
                is_hit, cached_response, similarity = self.cache.lookup(
                    scenario,
                    language,
                    level,
                    tenant=tenant_id,
                    allow_shared=allow_shared_cache,
                )
                if is_hit and cached_response:
                    latency = time.time() - t0
                    record_cache_lookup("scenario_dialogue", language, level, "hit", similarity)

                    dialogue_turns = parse_dialogue(cached_response)
                    cefr_score = record_inference(
                        endpoint="scenario_dialogue",
                        language=language,
                        level=level,
                        status="success",
                        latency_s=latency,
                        response_text=cached_response,
                        token_count=0,
                    )

                    # Stream cached turns one-by-one instantly
                    for i, turn in enumerate(dialogue_turns):
                        event = json.dumps({
                            "type": "turn",
                            "index": i,
                            "turn": turn,
                        })
                        yield f"data: {event}\n\n"

                    done_event = json.dumps({
                        "type": "done",
                        "latency_s": round(latency, 2),
                        "cefr_score": cefr_score,
                        "level": level,
                        "cached": True,
                        "cache_similarity": round(similarity, 3),
                    })
                    yield f"data: {done_event}\n\n"
                    return

                record_cache_lookup("scenario_dialogue", language, level, "miss", similarity)

            # 2. Build prompt
            if prompt_template:
                template = prompt_template
            else:
                template = load_prompt("scenario_dialogue.txt")
            prompt = template.format(scenario=scenario)

            # 3. Stream tokens and parse dialogue turns progressively
            stream_iter = None
            if use_external:
                try:
                    stream_iter = generate_external_stream(prompt, max_tokens=max_tokens, temperature=temperature)
                except Exception as e_ext:
                    logger.warning("External LLM stream failed for scenario_dialogue, falling back to cluster: %s", e_ext)

            if stream_iter is None:
                if generate_stream is not None:
                    stream_iter = generate_stream(prompt, max_tokens=max_tokens, temperature=temperature)

            if stream_iter is None:
                # Fallback for non-streaming execution
                text = None
                if use_external:
                    try:
                        text = generate_external(prompt, max_tokens=max_tokens, temperature=temperature)
                    except Exception:
                        pass
                if text is None:
                    text = generate(prompt, max_tokens=max_tokens, temperature=temperature)
                latency = time.time() - t0
                token_count = len(text.split())

                cefr_score = record_inference(
                    endpoint="scenario_dialogue",
                    language=language,
                    level=level,
                    status="success",
                    latency_s=latency,
                    response_text=text,
                    token_count=token_count,
                )

                dialogue_turns = parse_dialogue(text)
                for i, turn in enumerate(dialogue_turns):
                    event = json.dumps({"type": "turn", "index": i, "turn": turn})
                    yield f"data: {event}\n\n"

                if not bypass_cache:
                    self.cache.store(
                        text,
                        scenario,
                        language,
                        level,
                        cefr_score,
                        tenant=tenant_id,
                        shareable=not bool(prompt_template),
                    )

                done_event = json.dumps({
                    "type": "done",
                    "latency_s": round(latency, 2),
                    "cefr_score": cefr_score,
                    "level": level,
                    "cached": False,
                })
                yield f"data: {done_event}\n\n"
                return

            # Streaming path: accumulate tokens & detect new turns
            accumulated_text = ""
            sent_turn_count = 0

            for token in stream_iter:
                accumulated_text += token

                # Try to parse dialogue turns from what we have so far
                current_turns = parse_dialogue(accumulated_text)

                # Only send turns that are "complete" — i.e., all except
                # possibly the last one which may still be accumulating.
                # We consider a turn complete if there's a subsequent turn
                # starting after it (or if the LLM is done, handled below).
                complete_count = max(0, len(current_turns) - 1)

                if complete_count > sent_turn_count:
                    for i in range(sent_turn_count, complete_count):
                        event = json.dumps({
                            "type": "turn",
                            "index": i,
                            "turn": current_turns[i],
                        })
                        yield f"data: {event}\n\n"
                    sent_turn_count = complete_count

            # LLM finished — send any remaining unsent turns
            final_turns = parse_dialogue(accumulated_text)
            for i in range(sent_turn_count, len(final_turns)):
                event = json.dumps({
                    "type": "turn",
                    "index": i,
                    "turn": final_turns[i],
                })
                yield f"data: {event}\n\n"

            latency = time.time() - t0
            token_count = len(accumulated_text.split())

            cefr_score = record_inference(
                endpoint="scenario_dialogue",
                language=language,
                level=level,
                status="success",
                latency_s=latency,
                response_text=accumulated_text,
                token_count=token_count,
            )

            if not bypass_cache:
                self.cache.store(
                    accumulated_text,
                    scenario,
                    language,
                    level,
                    cefr_score,
                    tenant=tenant_id,
                    shareable=not bool(prompt_template),
                )

            done_event = json.dumps({
                "type": "done",
                "latency_s": round(latency, 2),
                "cefr_score": cefr_score,
                "level": level,
                "cached": False,
            })
            yield f"data: {done_event}\n\n"

        except Exception as e:
            latency = time.time() - t0
            record_inference(
                endpoint="scenario_dialogue",
                language=language,
                level=level,
                status="error",
                latency_s=latency,
                response_text="",
                token_count=0,
            )
            tb = _write_error("scenario_dialogue_stream", e)
            error_event = json.dumps({
                "type": "error",
                "error": str(e),
                "error_type": type(e).__name__,
                "traceback": tb,
            })
            yield f"data: {error_event}\n\n"

    @bentoml.api
    def clear_cache(self, tenant_id: str = "") -> dict:
        """Clear semantic cache entries from Redis (all entries or scoped by tenant_id)."""
        try:
            success = self.cache.clear(tenant=tenant_id or None)
            return {"status": "success", "cleared": success}
        except Exception as e:
            logger.error("Error clearing cache: %s", e)
            return {"status": "error", "message": str(e)}

    @bentoml.api
    def feedback(
        self,
        endpoint: str,
        language: str,
        level: str,
        rating: str,
    ) -> dict:
        """Record user feedback (thumbs up/down).

        Args:
            endpoint:  The API endpoint the response came from.
            language:  Language of the response (e.g. 'German').
            level:     CEFR level (e.g. 'A2').
            rating:    'up' or 'down'.
        """
        if rating not in ("up", "down"):
            return {"error": "rating must be 'up' or 'down'"}

        USER_FEEDBACK.labels(
            endpoint=endpoint, language=language, level=level, rating=rating
        ).inc()
        return {"status": "recorded", "rating": rating}

    @staticmethod
    def _parse_and_normalize_word(text: str, word: str) -> tuple[dict, bool]:
        """Parse and normalize raw LLM JSON output for explain_word endpoints."""
        cleaned_text = text.strip()
        cleaned_text = re.sub(r"^```(?:json|JSON)?\s*\n?", "", cleaned_text)
        cleaned_text = re.sub(r"\n?\s*```\s*$", "", cleaned_text)
        cleaned_text = cleaned_text.strip()

        parsed_data = None
        try:
            parsed_data = json.loads(cleaned_text)
        except json.JSONDecodeError:
            pass

        if parsed_data is None:
            json_match = re.search(
                r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", cleaned_text, re.DOTALL
            )
            if json_match:
                try:
                    parsed_data = json.loads(json_match.group())
                except json.JSONDecodeError:
                    pass

        is_valid_json = isinstance(parsed_data, dict)
        if not is_valid_json:
            logger.warning(
                "explain_word: Could not parse LLM JSON. Raw response: %s",
                text[:200],
            )
            parsed_data = {
                "word": word,
                "part_of_speech": "unknown",
                "meaning": text.strip(),
                "example_sentence_german": "",
                "example_sentence_english": "",
                "synonyms": [],
            }

        mappings = {
            "example_sentence_sentence_english": "example_sentence_english",
            "example_sentence_english_translation": "example_sentence_english",
            "example_english": "example_sentence_english",
        }
        for alt_key, std_key in mappings.items():
            if alt_key in parsed_data and std_key not in parsed_data:
                parsed_data[std_key] = parsed_data.pop(alt_key)

        parsed_data.setdefault("word", word)
        parsed_data.setdefault("part_of_speech", "unknown")
        parsed_data.setdefault("meaning", "")
        parsed_data.setdefault("example_sentence_german", "")
        parsed_data.setdefault("example_sentence_english", "")
        parsed_data.setdefault("synonyms", [])

        if "examples" in parsed_data and isinstance(parsed_data["examples"], list):
            normalized_examples = []
            for ex in parsed_data["examples"]:
                if isinstance(ex, dict):
                    g = ex.get("german") or ex.get("example_sentence_german") or ex.get("example_german") or ""
                    e = ex.get("english") or ex.get("example_sentence_english") or ex.get("example_english") or ""
                    if g or e:
                        normalized_examples.append({"german": g, "english": e})
                elif isinstance(ex, str) and ex.strip():
                    normalized_examples.append({"german": ex.strip(), "english": ""})
            parsed_data["examples"] = normalized_examples
            if normalized_examples:
                parsed_data.setdefault("example_sentence_german", normalized_examples[0]["german"])
                parsed_data.setdefault("example_sentence_english", normalized_examples[0]["english"])
        elif parsed_data.get("example_sentence_german"):
            parsed_data["examples"] = [{
                "german": parsed_data["example_sentence_german"],
                "english": parsed_data.get("example_sentence_english", ""),
            }]
        else:
            parsed_data["examples"] = []

        return parsed_data, is_valid_json

    @bentoml.api
    def explain_word_stream(
        self,
        word: str,
        max_tokens: int = 600,
        temperature: float = 0.0,
        backend: str = "auto",
        bypass_cache: bool = False,
        prompt_template: str = "",
        tenant_id: str = "lang-learn",
    ) -> Generator[str, None, None]:
        """SSE streaming variant of explain_word with Redis caching and dual-backend support."""
        t0 = time.time()
        use_external = (
            backend.lower() == "external"
            or (backend.lower() == "auto" and EXPLAIN_WORD_BACKEND.lower() == "external")
        )
        try:
            if not bypass_cache:
                cached_json = self.cache.get_word(
                    word, language="German", level="A2", prompt_template=prompt_template
                )
                if cached_json:
                    latency = time.time() - t0
                    record_cache_lookup("explain_word", "German", "A2", "hit", 1.0)
                    record_inference(
                        endpoint="explain_word",
                        language="German",
                        level="A2",
                        status="success",
                        latency_s=latency,
                        response_text=cached_json,
                        token_count=0,
                    )
                    yield f"data: {json.dumps({'type': 'token', 'text': cached_json})}\n\n"
                    yield f"data: {json.dumps({'type': 'done', 'latency_s': round(latency, 3), 'cached': True})}\n\n"
                    return
                record_cache_lookup("explain_word", "German", "A2", "miss", 0.0)

            template = prompt_template or load_prompt("explain_word.txt")
            prompt = template.format(word=word)

            token_stream = None
            if use_external:
                try:
                    token_stream = generate_external_stream(prompt, max_tokens=max_tokens, temperature=temperature)
                except Exception as e_ext:
                    logger.warning("External LLM stream failed for explain_word, falling back to cluster: %s", e_ext)

            if token_stream is None:
                if generate_stream is None:
                    raise RuntimeError("In-cluster streaming backend is not supported or not loaded")
                token_stream = generate_stream(prompt, max_tokens=max_tokens, temperature=temperature)

            accumulated_chunks: list[str] = []
            for token in token_stream:
                accumulated_chunks.append(token)
                event = json.dumps({
                    "type": "token",
                    "text": token
                })
                yield f"data: {event}\n\n"

            full_text = "".join(accumulated_chunks)
            latency = time.time() - t0
            record_inference(
                endpoint="explain_word",
                language="German",
                level="A2",
                status="success",
                latency_s=latency,
                response_text=full_text,
                token_count=len(full_text.split()),
            )
            parsed_data, is_valid_json = self._parse_and_normalize_word(full_text, word)
            if is_valid_json and not bypass_cache:
                self.cache.set_word(
                    word,
                    json.dumps(parsed_data),
                    language="German",
                    level="A2",
                    prompt_template=prompt_template,
                )

            event = json.dumps({
                "type": "done",
                "latency_s": round(latency, 2),
                "cached": False,
            })
            yield f"data: {event}\n\n"

        except Exception as e:
            logger.exception("Error in explain_word_stream")
            event = json.dumps({
                "type": "error",
                "error": str(e)
            })
            yield f"data: {event}\n\n"

    @bentoml.api
    def explain_word(
        self,
        word: str,
        max_tokens: int = 600,
        temperature: float = 0.0,
        backend: str = "auto",
        bypass_cache: bool = False,
        prompt_template: str = "",
        tenant_id: str = "lang-learn",
    ) -> dict:
        """Explain a German word, providing part of speech, meaning, examples, and synonyms.

        Supports Redis exact caching, external Mac Metal llama-server, and in-cluster model.
        """
        t0 = time.time()
        use_external = (
            backend.lower() == "external"
            or (backend.lower() == "auto" and EXPLAIN_WORD_BACKEND.lower() == "external")
        )
        try:
            if not bypass_cache:
                cached_json = self.cache.get_word(
                    word, language="German", level="A2", prompt_template=prompt_template
                )
                if cached_json:
                    try:
                        parsed_cached = json.loads(cached_json)
                        latency = time.time() - t0
                        record_cache_lookup("explain_word", "German", "A2", "hit", 1.0)
                        record_inference(
                            endpoint="explain_word",
                            language="German",
                            level="A2",
                            status="success",
                            latency_s=latency,
                            response_text=cached_json,
                            token_count=0,
                        )
                        parsed_cached["latency_s"] = round(latency, 3)
                        parsed_cached["cached"] = True
                        parsed_cached.setdefault("response", cached_json)
                        return parsed_cached
                    except json.JSONDecodeError:
                        pass
                record_cache_lookup("explain_word", "German", "A2", "miss", 0.0)

            template = prompt_template or load_prompt("explain_word.txt")
            prompt = template.format(word=word)

            text = None
            if use_external:
                try:
                    text = generate_external(prompt, max_tokens=max_tokens, temperature=temperature)
                except Exception as e_ext:
                    logger.warning("External LLM failed for explain_word, falling back to cluster: %s", e_ext)

            if text is None:
                text = generate(prompt, max_tokens=max_tokens, temperature=temperature)

            latency = time.time() - t0
            token_count = len(text.split())

            record_inference(
                endpoint="explain_word",
                language="German",
                level="A2",
                status="success",
                latency_s=latency,
                response_text=text,
                token_count=token_count,
            )

            parsed_data, is_valid_json = self._parse_and_normalize_word(text, word)
            if is_valid_json and not bypass_cache:
                self.cache.set_word(
                    word,
                    json.dumps(parsed_data),
                    language="German",
                    level="A2",
                    prompt_template=prompt_template,
                )

            parsed_data["latency_s"] = round(latency, 2)
            parsed_data["cached"] = False
            parsed_data["response"] = text
            return parsed_data

        except Exception as e:
            latency = time.time() - t0
            record_inference(
                endpoint="explain_word",
                language="German",
                level="A2",
                status="error",
                latency_s=latency,
                response_text="",
                token_count=0,
            )
            tb = _write_error("explain_word", e)
            return {
                "error": str(e),
                "type": type(e).__name__,
                "traceback": tb,
            }

    @bentoml.api
    def rewrite_prompt(
        self,
        base_prompt: str,
        suffix: str,
        max_tokens: int = 1024,
        temperature: float = 0.3,
    ) -> dict:
        """Rewrite the base prompt to incorporate the winner suffix rules using the LLM."""
        meta_prompt = (
            "You are a prompt engineering expert. Your task is to rewrite a base prompt to seamlessly "
            "incorporate additional instructions or rules.\n\n"
            "Original Base Prompt:\n"
            "\"\"\"\n"
            f"{base_prompt}\n"
            "\"\"\"\n\n"
            "Instructions/Rules to incorporate:\n"
            "\"\"\"\n"
            f"{suffix}\n"
            "\"\"\"\n\n"
            "Generate the final prompt. Do not include any explanation or markdown block quotes (such as ```). "
            "Output only the final rewritten prompt text."
        )
        t0 = time.time()
        try:
            text = generate(meta_prompt, max_tokens=max_tokens, temperature=temperature)
            cleaned = text.strip()
            # Clean markdown code blocks if the LLM outputted them anyway
            cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
            cleaned = re.sub(r"\n?```$", "", cleaned)
            cleaned = cleaned.strip()
            
            logger.info("Successfully rewrote prompt via LLM in %.2fs", time.time() - t0)
            return {"prompt": cleaned}
        except Exception as e:
            logger.error("Failed to rewrite prompt: %s", e)
            return {"error": str(e)}

    @bentoml.api
    def reload_prompts(self) -> dict:
        """Clear the prompt LRU cache so prompts are re-read from disk.

        Called by the prompt optimizer after updating the ConfigMap.
        ConfigMap changes propagate to the mounted volume within ~60s,
        so the optimizer waits before calling this endpoint.
        """
        try:
            load_prompt.cache_clear()
            logger.info("Prompt LRU cache cleared — prompts will be re-read from disk.")
            return {
                "status": "reloaded",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        except Exception as e:
            logger.error("Failed to clear prompt cache: %s", e)
            return {"error": str(e)}

    @bentoml.api
    def tts(
        self,
        context: bentoml.Context,
        text: str,
        language: str = "German",
        level: str = "A2",
        speaker: str = "default",
    ) -> Annotated[Path, ContentType("audio/mpeg")]:
        """Synthesize a dialogue line to MP3 audio using edge-tts.

        Checks the Redis audio cache first. Generates via edge-tts on a miss
        and stores the result with a 30-day TTL.

        Args:
            text:     The text to synthesize (German sentence, etc.).
            language: Target language (e.g. 'German').
            level:    CEFR level controlling speech rate (e.g. 'A2').
            speaker:  Voice role — 'person_a', 'person_b', or 'default'.

        Returns:
            MP3 audio file path (served by BentoML as audio/mpeg).
        """
        # 1. Cache hit?
        cached = self.cache.get_audio(text, language, level, speaker)
        if cached:
            logger.debug("TTS audio cache hit for text: %s...", text[:40])
            output_path = Path(context.temp_dir) / "tts.mp3"
            output_path.write_bytes(cached)
            return output_path

        # 2. Synthesize
        audio = synthesize_line_sync(text, language, level, speaker)

        # 3. Store in cache
        if audio:
            self.cache.set_audio(text, language, level, speaker, audio)

        output_path = Path(context.temp_dir) / "tts.mp3"
        output_path.write_bytes(audio)
        return output_path

    @bentoml.api
    def stt(
        self,
        audio: Annotated[Path, ContentType("audio/*")],
        language: str = "de",
    ) -> dict:
        """Transcribe audio to text using faster-whisper.

        Used by Practice Mode for voice input. Accepts any audio format
        supported by FFmpeg (WebM, WAV, MP3, etc.).

        Args:
            audio:    Path to the uploaded audio file.
            language: Language code for transcription (default: 'de' for German).

        Returns:
            Dict with text, language, and duration_s.
        """
        import os

        t0 = time.time()

        if self.whisper_model is None:
            return {
                "error": "Speech-to-text model not available",
                "text": "",
            }

        try:
            segments, info = self.whisper_model.transcribe(
                str(audio),
                language=language,
                beam_size=3,
                vad_filter=True,
            )
            text = " ".join(seg.text.strip() for seg in segments)
            latency = time.time() - t0

            logger.info(
                "STT: transcribed %.1fs audio in %.2fs → '%s'",
                info.duration, latency, text[:80],
            )

            return {
                "text": text,
                "language": info.language,
                "duration_s": round(info.duration, 2),
                "latency_s": round(latency, 2),
            }

        except Exception as e:
            latency = time.time() - t0
            tb = _write_error("stt", e)
            return {
                "error": str(e),
                "text": "",
                "type": type(e).__name__,
                "traceback": tb,
            }
        finally:
            # Explicitly clean up the temp audio file
            try:
                os.unlink(str(audio))
            except OSError:
                pass

    @bentoml.api
    def practice_check(
        self,
        user_text: str,
        expected_english: str,
        scenario: str,
        speaker: str = "Person A",
        preceding_context: str = "",
        language: str = "German",
        level: str = "A2",
        max_tokens: int = 128,
        temperature: float = 0.1,
    ) -> dict:
        """Check a student's practice answer for grammar and context relevance.

        Used by Practice Mode — validates a single German sentence without
        regenerating the dialogue. No Redis caching.

        Args:
            user_text:          The student's German sentence.
            expected_english:   The English translation hint shown to the student.
            scenario:           The conversation scenario (e.g. 'ordering food').
            speaker:            Who the student is speaking as (e.g. 'Person B').
            preceding_context:  The 2-3 dialogue lines before this turn.
            language:           Target language (default: German).
            level:              CEFR level (default: A2).
            max_tokens:         Max tokens for LLM generation.
            temperature:        LLM temperature (low for consistency).

        Returns:
            Dict with grammar_ok, on_topic, feedback, corrected_text, score.
        """
        import json as _json

        t0 = time.time()

        try:
            template = load_prompt("practice_check.txt")
            prompt = template.format(
                level=level,
                scenario=scenario,
                speaker=speaker,
                preceding_context=preceding_context,
                expected_english=expected_english,
                user_text=user_text,
            )

            text = generate(prompt, max_tokens=max_tokens, temperature=temperature)
            latency = time.time() - t0

            # Parse JSON response
            cleaned = text.strip()
            cleaned = re.sub(r"^```(?:json|JSON)?\s*\n?", "", cleaned)
            cleaned = re.sub(r"\n?\s*```\s*$", "", cleaned)
            cleaned = cleaned.strip()

            parsed = None
            try:
                parsed = _json.loads(cleaned)
            except _json.JSONDecodeError:
                json_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
                if json_match:
                    try:
                        parsed = _json.loads(json_match.group())
                    except _json.JSONDecodeError:
                        pass

            if parsed is None:
                logger.warning("practice_check: Could not parse LLM JSON: %s", cleaned[:300])
                return {
                    "error": "Failed to parse LLM response",
                    "raw_response": cleaned[:500],
                    "latency_s": round(latency, 2),
                }

            # Normalize and ensure defaults
            result = {
                "grammar_ok": parsed.get("grammar_ok", True),
                "on_topic": parsed.get("on_topic", True),
                "feedback": parsed.get("feedback", ""),
                "corrected_text": parsed.get("corrected_text"),
                "score": float(parsed.get("score", 1.0)),
                "latency_s": round(latency, 2),
            }

            record_inference(
                endpoint="practice_check",
                language=language,
                level=level,
                status="success",
                latency_s=latency,
                response_text=text,
                token_count=len(text.split()),
            )

            return result

        except Exception as e:
            latency = time.time() - t0
            record_inference(
                endpoint="practice_check",
                language=language,
                level=level,
                status="error",
                latency_s=latency,
                response_text="",
                token_count=0,
            )
            tb = _write_error("practice_check", e)
            return {
                "error": str(e),
                "type": type(e).__name__,
                "traceback": tb,
            }

    # ----------------------------------------------------------------------
    # Goethe A2 Exam Suite Endpoints
    # ----------------------------------------------------------------------

    @bentoml.api
    async def exam_generate_stream(
        self,
        module: str = "lesen",
        level: str = "A2",
    ) -> AsyncGenerator[str, None]:
        """SSE streaming endpoint for progressive Goethe A2 exam paper generation.

        Streams events as each Teil finishes generating:
          - {"type": "init", "paper_id": ..., "module": ..., "total_teils": 4}
          - {"type": "teil", "teil_index": 1, "teil_name": "teil1", "data": {...}}
          - {"type": "done", "paper": {...}}
        """
        t0 = time.time()
        try:
            async for event in self.exam_orchestrator.generate_paper_stream(module=module, level=level):
                yield f"data: {json.dumps(event)}\n\n"
            latency = time.time() - t0
            logger.info("Streamed %s exam paper in %.2fs", module, latency)
        except Exception as e:
            tb = _write_error("exam_generate_stream", e)
            err_event = json.dumps({"type": "error", "error": str(e), "traceback": tb})
            yield f"data: {err_event}\n\n"

    @bentoml.api
    async def exam_generate(
        self,
        module: str = "lesen",
        level: str = "A2",
    ) -> dict:
        """Generate a complete Goethe-Zertifikat A2 exam paper for the requested module.

        Executes only the Teil generators for the requested `module` (e.g. 'lesen' or 'schreiben')
        in parallel via asyncio.gather. Stores paper + answer key in Redis and returns
        the sanitized paper to the client.
        """
        t0 = time.time()
        try:
            paper = await self.exam_orchestrator.generate_paper(module=module, level=level)
            latency = time.time() - t0
            logger.info("Generated %s exam paper (%s) in %.2fs", module, paper.get("paper_id"), latency)
            return paper
        except Exception as e:
            tb = _write_error("exam_generate", e)
            return {
                "error": str(e),
                "type": type(e).__name__,
                "traceback": tb,
            }

    @bentoml.api
    def exam_evaluate_writing(
        self,
        paper: dict,
        answers: dict,
    ) -> dict:
        """Stateless Goethe A2 Schreiben rubric evaluation called by per-school lang-learn-api."""
        from .exam.evaluators import evaluate_writing

        result = evaluate_writing(paper, answers)
        return result.model_dump()

    @bentoml.api
    def exam_evaluate(
        self,
        paper_id: str,
        module: str,
        answers: dict,
        level: str = "A2",
    ) -> dict:
        """Evaluate a completed Goethe A2 exam submission against the Redis answer key or rubric."""
        t0 = time.time()
        try:
            result = self.exam_orchestrator.evaluate_paper(
                paper_id=paper_id,
                module=module,
                user_answers=answers,
                level=level,
            )
            latency = time.time() - t0
            logger.info(
                "Evaluated %s submission for paper %s in %.2fs -> Score: %.1f/25",
                module, paper_id, latency, result.get("module_score", 0.0)
            )
            return result
        except Exception as e:
            tb = _write_error("exam_evaluate", e)
            return {
                "error": str(e),
                "type": type(e).__name__,
                "traceback": tb,
            }

    @bentoml.api
    def exam_history(
        self,
        limit: int = 20,
    ) -> dict:
        """Retrieve recent exam submission history from Redis."""
        try:
            history = self.exam_orchestrator.get_history(limit=limit)
            return {"history": history}
        except Exception as e:
            tb = _write_error("exam_history", e)
            return {
                "error": str(e),
                "type": type(e).__name__,
                "traceback": tb,
            }

    @bentoml.api
    def exam_saved_papers(
        self,
        module: str = "",
        status: str = "all",
        limit: int = 50,
    ) -> dict:
        """List saved Goethe A2 exam question papers stored in Redis."""
        try:
            mod = module.strip().lower() if module else None
            papers = self.exam_orchestrator.list_saved_papers(module=mod, status=status, limit=limit)
            return {"papers": papers}
        except Exception as e:
            tb = _write_error("exam_saved_papers", e)
            return {
                "error": str(e),
                "type": type(e).__name__,
                "traceback": tb,
            }

    @bentoml.api
    def exam_load_paper(
        self,
        paper_id: str,
    ) -> dict:
        """Load a saved Goethe A2 question paper by ID or label alias (sanitized for client)."""
        try:
            paper = self.exam_orchestrator.load_saved_paper(paper_id=paper_id)
            if not paper:
                return {"error": f"Paper '{paper_id}' not found in storage.", "found": False}
            return {"paper": paper, "found": True}
        except Exception as e:
            tb = _write_error("exam_load_paper", e)
            return {
                "error": str(e),
                "type": type(e).__name__,
                "traceback": tb,
            }

    @bentoml.api
    def exam_delete_paper(
        self,
        paper_id: str,
    ) -> dict:
        """Delete a saved exam question paper from Redis."""
        try:
            success = self.exam_orchestrator.delete_saved_paper(paper_id=paper_id)
            return {"success": success, "paper_id": paper_id}
        except Exception as e:
            tb = _write_error("exam_delete_paper", e)
            return {
                "error": str(e),
                "type": type(e).__name__,
                "traceback": tb,
            }

    # ------------------------------------------------------------------
    # Text Pool Management API
    # ------------------------------------------------------------------

    @bentoml.api
    def pool_stats(self) -> dict:
        """Get pool statistics for all Teile."""
        try:
            from .exam.text_pool import TextPool
            pool = TextPool()
            stats = pool.get_pool_stats()
            return {"success": True, "stats": stats}
        except Exception as e:
            tb = _write_error("pool_stats", e)
            return {"error": str(e), "type": type(e).__name__, "traceback": tb}

    @bentoml.api
    def pool_list_texts(self, teil: str) -> dict:
        """List all texts in the pool for a given Teil.

        Args:
            teil: One of 'lesen_teil1', 'lesen_teil2', 'lesen_teil3', 'lesen_teil4'
        """
        try:
            from .exam.text_pool import TextPool
            pool = TextPool()
            texts = pool.list_texts(teil)
            summaries = []
            for i, t in enumerate(texts):
                summary = {
                    "index": i,
                    "title": t.get("title", t.get("sender", f"Text {i+1}")),
                    "full_data": t,
                }
                if "text" in t:
                    summary["text"] = t["text"]
                    summary["word_count"] = len(t["text"].split())
                    summary["preview"] = t["text"][:150] + "..." if len(t["text"]) > 150 else t["text"]
                elif "directory" in t:
                    summary["floors"] = len(t["directory"])
                    summary["directory"] = t["directory"]
                    summary["preview"] = f"Kaufhaus directory with {len(t['directory'])} floors"
                elif "ads" in t:
                    summary["ad_count"] = len(t["ads"])
                    summary["ads"] = t["ads"]
                    summary["preview"] = ", ".join(a.get("title", "") for a in t["ads"][:3]) + "..."
                if "sender" in t:
                    summary["sender"] = t["sender"]
                if "recipient" in t:
                    summary["recipient"] = t["recipient"]
                if "subject" in t:
                    summary["subject"] = t["subject"]
                summaries.append(summary)
            return {"success": True, "teil": teil, "count": len(texts), "texts": summaries}
        except Exception as e:
            tb = _write_error("pool_list_texts", e)
            return {"error": str(e), "type": type(e).__name__, "traceback": tb}

    @bentoml.api
    def pool_add_text(self, teil: str, text_data: str) -> dict:
        """Add a custom text to the pool.

        Args:
            teil: One of 'lesen_teil1', 'lesen_teil2', 'lesen_teil3', 'lesen_teil4'
            text_data: JSON string with the text object to add.
                       For Teil 1: {"title": "...", "text": "..."}
                       For Teil 2: {"title": "...", "directory": [...]}
                       For Teil 3: {"sender": "...", "recipient": "...", "subject": "...", "text": "..."}
                       For Teil 4: {"title": "...", "ads": [...]}
        """
        try:
            from .exam.text_pool import TextPool
            parsed = json.loads(text_data)
            pool = TextPool()
            new_count = pool.add_text(teil, parsed)
            return {"success": True, "teil": teil, "count": new_count}
        except json.JSONDecodeError as e:
            return {"error": f"Invalid JSON: {e}", "success": False}
        except Exception as e:
            tb = _write_error("pool_add_text", e)
            return {"error": str(e), "type": type(e).__name__, "traceback": tb}

    @bentoml.api
    def pool_remove_text(self, teil: str, index: int) -> dict:
        """Remove a text from the pool by index.

        Args:
            teil: One of 'lesen_teil1', 'lesen_teil2', 'lesen_teil3', 'lesen_teil4'
            index: The 0-based index of the text to remove.
        """
        try:
            from .exam.text_pool import TextPool
            pool = TextPool()
            success = pool.remove_text(teil, index)
            return {"success": success, "teil": teil, "removed_index": index}
        except Exception as e:
            tb = _write_error("pool_remove_text", e)
            return {"error": str(e), "type": type(e).__name__, "traceback": tb}
