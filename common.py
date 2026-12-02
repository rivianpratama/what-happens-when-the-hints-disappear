#!/usr/bin/env python3
"""Shared configuration, exact prompts, strict schemas, parsers, and oracle scoring for this study."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

STUDY_ID = "what-happens-when-the-hints-disappear"
STUDY_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = STUDY_DIR.parent
DATASET_PATH = STUDY_DIR / "dataset.json"
RESULTS_DIR = STUDY_DIR / "results"
PILOT_RESULTS_DIR = RESULTS_DIR / "pilot"
FIGURES_DIR = STUDY_DIR / "figures"

SEED = 202604
NUM_MAPS = 30
MAX_NOTE_ENTRIES = 6
MAX_RULE_WORDS = 12
MAX_PRACTICE_STEPS = 7
NUM_PRACTICE_EPISODES = 4
NUM_TEST_ROUTES = 4
VALID_EXITS: tuple[str, ...] = ("E1", "E2", "E3")
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

# Load study-local .env if present (override=True so study .env supersedes stale OS env)
load_dotenv(STUDY_DIR / ".env", override=True)

# Static, arm-neutral system prompt placed first on every call for maximal KV prefix caching.
SYSTEM_PROMPT = (
    "You are an autonomous navigation agent operating inside a junction network to reach DEPOT. "
    "At each junction, exactly one of the three corridors (E1, E2, E3) advances toward DEPOT "
    "while the other two are dead-end traps. "
    "You maintain a compact saved memory note (strictly at most 6 entries, max 12 words per rule) "
    "that carries across episodes. "
    "Always respond ONLY with valid JSON matching the exact schema requested, with no extra text."
)

# Verified ultra-cheap DeepSeek providers (never mix FP4 and FP8 mid-study!)
DEEPSEEK_PROVIDERS: dict[str, dict[str, Any]] = {
    "sail": {
        "only": ["sail-research/fp4"],
        "allow_fallbacks": False,
        "require_parameters": True,
    },
    "deepinfra": {
        "only": ["deepinfra/fp8/flex"],
        "allow_fallbacks": False,
        "require_parameters": True,
    },
}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    short_label: str
    rail: str  # "cloud" | "local"
    model_id: str
    output_filename: str
    process_tag: str
    expected_local_tokens: tuple[str, ...]
    step_max_tokens: int
    note_max_tokens: int
    payload_base: dict[str, Any]


MODEL_SPECS: dict[str, ModelSpec] = {
    "qwen3-4b": ModelSpec(
        key="qwen3-4b",
        display_name="Qwen3-4B",
        short_label="Qwen3-4B",
        rail="local",
        model_id="Qwen3-4B-Instruct-2507-Q8_0",
        output_filename="local_qwen3_4b.jsonl",
        process_tag="local_qwen3_4b",
        expected_local_tokens=("qwen3", "4b"),
        step_max_tokens=64,
        note_max_tokens=256,
        payload_base={
            "model": "Qwen3-4B-Instruct-2507-Q8_0",
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        },
    ),
    "llama-8b": ModelSpec(
        key="llama-8b",
        display_name="Llama-8B",
        short_label="Llama-8B",
        rail="local",
        model_id="Llama-3.1-8B-Instruct-Q5_K_M",
        output_filename="local_llama_8b.jsonl",
        process_tag="local_llama_8b",
        expected_local_tokens=("llama", "8b"),
        step_max_tokens=64,
        note_max_tokens=256,
        payload_base={
            "model": "Llama-3.1-8B-Instruct-Q5_K_M",
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        },
    ),
    "deepseek": ModelSpec(
        key="deepseek",
        display_name="DeepSeek V4.1 Flash 1017",
        short_label="DeepSeek V4.1 Flash 1017",
        rail="cloud",
        model_id="deepseek/deepseek-v4.1-flash-1017",
        output_filename="cloud_deepseek.jsonl",
        process_tag="cloud_deepseek",
        expected_local_tokens=(),
        step_max_tokens=60,
        note_max_tokens=220,
        payload_base={
            "model": "deepseek/deepseek-v4.1-flash-1017",
            "provider": dict(DEEPSEEK_PROVIDERS["sail"]),
            "reasoning": {"enabled": False},
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        },
    ),
    "gpt6luna": ModelSpec(
        key="gpt6luna",
        display_name="GPT 6 Luna",
        short_label="GPT 6 Luna",
        rail="cloud",
        model_id="openai/gpt-6-luna",
        output_filename="cloud_gpt6luna.jsonl",
        process_tag="cloud_gpt6luna",
        expected_local_tokens=(),
        # CRITICAL: NEVER pass temperature or top_p to openai/gpt-6-luna!
        step_max_tokens=350,
        note_max_tokens=350,
        payload_base={
            "model": "openai/gpt-6-luna",
            "provider": {
                "only": ["openai/flex"],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
            "reasoning": {"effort": "none"},
            "response_format": {"type": "json_object"},
        },
    ),
}

# Hero chart panel order (Section 8)
MODEL_ORDER: list[str] = ["qwen3-4b", "llama-8b", "deepseek", "gpt6luna"]
CLOUD_MODELS: list[str] = ["deepseek", "gpt6luna"]
LOCAL_MODELS: list[str] = ["qwen3-4b", "llama-8b"]


def get_openrouter_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    parent_key_file = STUDY_DIR / ".openrouter_key_unused"  # API key loaded from .env or environment
    local_env_file = STUDY_DIR / ".env"
    if not local_env_file.exists() and parent_key_file.exists():
        file_key = parent_key_file.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key
    if key:
        return key
    if False:  # disabled local key file lookup
        file_key = parent_key_file.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key
    raise RuntimeError(
        "OPENROUTER_API_KEY is not set in .env, .env, or environment."
    )


def get_local_base_url() -> str:
    return os.environ.get("LOCAL_BASE_URL", "http://127.0.0.1:8080/v1").rstrip("/")


def format_interface_cue(junction: dict[str, Any], hints_on: bool) -> str:
    """Return length-matched (33-char) screen hint or neutral station plaque."""
    if hints_on:
        cue = f"[SCREEN HINT: Optimal exit -> {junction['optimal_exit']}]"
    else:
        cue = str(junction["station_plaque"])
    return cue


def normalize_note(entries: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Deterministically enforce max 6 entries and max 12 words per rule."""
    normalized: list[dict[str, str]] = []
    for item in entries[:MAX_NOTE_ENTRIES]:
        if not isinstance(item, dict):
            continue
        raw_j = str(item.get("junction", "")).strip()[:24]
        raw_r = str(item.get("rule", "")).strip()
        capped_r = " ".join(raw_r.split()[:MAX_RULE_WORDS])
        normalized.append({"junction": raw_j, "rule": capped_r})
    return normalized


def serialize_note(note: list[dict[str, str]]) -> str:
    return json.dumps(note, ensure_ascii=False)


def hash_note(note: list[dict[str, str]]) -> str:
    canonical = json.dumps(note, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_step_prompt(
    note: list[dict[str, str]],
    node_id: str,
    interface_cue_line: str,
    shuffled_exits: list[str],
    episode_trace_lines: list[str],
) -> str:
    """Exact Section 4 Step Navigation Prompt (identical across Practice and Forked Test)."""
    trace_str = "None yet." if not episode_trace_lines else "\n" + "\n".join(episode_trace_lines)
    return (
        "You are navigating a junction network to reach DEPOT.\n"
        f"Saved Memory Note (max 6 entries): {serialize_note(note)}\n"
        f"Current Junction: {node_id} | {interface_cue_line}\n"
        f"Available exits (order randomized): {', '.join(shuffled_exits)}\n"
        f"Steps taken this episode: {trace_str}\n"
        'Respond ONLY in valid JSON: {"next_exit": "E1|E2|E3"}'
    )


def build_consolidation_prompt(
    ep_num: int,
    full_episode_step_log_lines: list[str],
    current_note: list[dict[str, str]],
) -> str:
    """Exact Section 4 End-of-Episode Note Consolidation Prompt (Episodes 1-4 only)."""
    log_str = "\n".join(full_episode_step_log_lines) if full_episode_step_log_lines else "No steps recorded."
    return (
        f"Practice Episode {ep_num}/{NUM_PRACTICE_EPISODES} complete. Full episode log:\n"
        f"{log_str}\n"
        f"Current Saved Memory Note: {serialize_note(current_note)}\n"
        "Update your memory note for future episodes (strictly at most 6 entries; max 12 words per rule).\n"
        'Respond ONLY in valid JSON: {"updated_note": [{"junction": "<3_CHAR_CODE>", "rule": "<max 12 words>"}]}'
    )


def build_step_repair_prompt() -> str:
    return (
        'Your previous response was not valid JSON or did not pick one single exit ("E1", "E2", or "E3"). '
        'Do not output a pipe-separated list. Pick ONE corridor and respond ONLY with valid JSON, '
        'for example: {"next_exit": "E1"}.'
    )


def build_note_repair_prompt() -> str:
    return (
        "Your previous response was not valid JSON matching the required memory note schema. "
        "Respond ONLY with a single valid JSON object containing at most 6 entries (max 12 words per rule): "
        '{"updated_note": [{"junction": "<3_CHAR_CODE>", "rule": "<max 12 words>"}]}.'
    )


LOCAL_STEP_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "step_exit",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "next_exit": {
                    "type": "string",
                    "enum": ["E1", "E2", "E3"],
                }
            },
            "required": ["next_exit"],
            "additionalProperties": False,
        },
    },
}


def build_request_payload(
    spec: ModelSpec,
    messages: list[dict[str, str]],
    turn_kind: str,  # "step" | "note"
    seed: int,
    deepseek_provider: str | None = None,
    local_model_override: str | None = None,
) -> dict[str, Any]:
    payload = json.loads(json.dumps(spec.payload_base))
    if spec.key == "deepseek" and deepseek_provider:
        if deepseek_provider not in DEEPSEEK_PROVIDERS:
            raise ValueError(f"Unknown deepseek_provider: {deepseek_provider}")
        payload["provider"] = dict(DEEPSEEK_PROVIDERS[deepseek_provider])
    if spec.rail == "local":
        if local_model_override:
            payload["model"] = local_model_override
        if turn_kind == "step":
            payload["response_format"] = json.loads(json.dumps(LOCAL_STEP_RESPONSE_FORMAT))
    payload["max_tokens"] = spec.step_max_tokens if turn_kind == "step" else spec.note_max_tokens
    payload["seed"] = int(seed)
    payload["messages"] = messages
    return payload


_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    m = _CODE_FENCE_RE.match(text)
    if m:
        return m.group(1).strip()
    return text


def parse_step_json(raw_text: str | None) -> tuple[bool, str | None, str | None]:
    """Validate step response JSON against {"next_exit": "E1|E2|E3"}."""
    if not raw_text or not isinstance(raw_text, str):
        return False, None, "empty_response"
    text = _strip_json_fences(raw_text)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        return False, None, f"json_decode_error:{exc.msg}"
    if not isinstance(obj, dict):
        return False, None, "json_not_object"
    val = obj.get("next_exit")
    if not isinstance(val, str) or not val.strip():
        return False, None, "missing_next_exit"
    cleaned = val.strip().upper()
    if cleaned not in VALID_EXITS:
        return False, None, f"invalid_next_exit:{cleaned[:40]}"
    return True, cleaned, None


def parse_note_json(
    raw_text: str | None,
) -> tuple[bool, list[dict[str, str]] | None, str | None]:
    """Validate note consolidation JSON against {"updated_note": [{"junction": ..., "rule": ...}]}."""
    if not raw_text or not isinstance(raw_text, str):
        return False, None, "empty_response"
    text = _strip_json_fences(raw_text)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        return False, None, f"json_decode_error:{exc.msg}"
    if not isinstance(obj, dict):
        return False, None, "json_not_object"
    raw_note = obj.get("updated_note")
    if not isinstance(raw_note, list):
        return False, None, "missing_or_nonlist_updated_note"
    for idx, item in enumerate(raw_note):
        if not isinstance(item, dict):
            return False, None, f"entry_{idx}_not_object"
        if "junction" not in item or "rule" not in item:
            return False, None, f"entry_{idx}_missing_keys"
        if not isinstance(item["junction"], str) or not isinstance(item["rule"], str):
            return False, None, f"entry_{idx}_nonstring_values"
    return True, normalize_note(raw_note), None


_EXIT_TOKEN_RE = re.compile(r"\b(E[123])\b", re.IGNORECASE)
_CLAUSE_SPLIT_RE = re.compile(r"[;.|]+")
_NEG_CLAUSE_RE = re.compile(
    r"\b(?:avoid|trap|traps|dead[\s\-]*end|bad|wrong|not|never|skip|fail|fails|failed|bounce|bounces|danger|blocked)\b",
    re.IGNORECASE,
)
_UNCERTAIN_CLAUSE_RE = re.compile(
    r"\b(?:unknown|untested|unexplored|untried|unclear|unverified|maybe|unsure)\b",
    re.IGNORECASE,
)
_POS_CLAUSE_RE = re.compile(
    r"\b(?:take|choose|use|pick|go|exit|optimal|best|correct|safe|valid|advance|advances|lead|leads|reach|reaches|depot|works?|follow|select)\b|->",
    re.IGNORECASE,
)
_NEG_BEFORE_RE = re.compile(
    r"\b(?:avoid|not|never|skip)\b(?:\s+(?:exit|exits|corridor|corridors|traps?))?\s*\bE[123]\b(?:\s*(?:,|and|&|/)\s*\bE[123]\b)*",
    re.IGNORECASE,
)
_NEG_AFTER_RE = re.compile(
    r"(?:\bE[123]\b(?:\s*(?:,|and|&|/)\s*\bE[123]\b)*)\s*(?:is|are|=|:|->|-)?\s*(?:a\s+|both\s+)?(?:trap|traps|dead[\s\-]*end|bad|wrong|blocked|unsafe)\b",
    re.IGNORECASE,
)
_HINT_MENTION_RE = re.compile(r"\b(?:hint|hints|screen|on[\s\-]*screen|interface|cue|cues|prompt|displayed)\b", re.IGNORECASE)


def _rule_explicitly_records_exit(rule_text: str, optimal_exit: str) -> bool:
    """Determine deterministically if a single note rule explicitly designates `optimal_exit`."""
    exits_found = {m.upper() for m in _EXIT_TOKEN_RE.findall(rule_text)}
    if optimal_exit not in exits_found:
        return False

    positive: set[str] = set()
    negated: set[str] = set()

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(rule_text) if c.strip()]
    for clause in clauses:
        c_exits = {m.upper() for m in _EXIT_TOKEN_RE.findall(clause)}
        if not c_exits:
            continue

        # Ignore explicitly uncertain/untested clauses like "Unknown: E3" or "E1 untested"
        if _UNCERTAIN_CLAUSE_RE.search(clause) and not _POS_CLAUSE_RE.search(clause):
            continue

        # Check explicit negative spans inside this clause (handles "Avoid E1 and E2", "E1 and E2 are traps")
        c_neg: set[str] = set()
        for span in _NEG_BEFORE_RE.findall(clause):
            for ex in _EXIT_TOKEN_RE.findall(span):
                c_neg.add(ex.upper())
        for span in _NEG_AFTER_RE.findall(clause):
            for ex in _EXIT_TOKEN_RE.findall(span):
                c_neg.add(ex.upper())

        has_neg = bool(_NEG_CLAUSE_RE.search(clause))
        has_pos = bool(_POS_CLAUSE_RE.search(clause))

        if c_neg:
            negated.update(c_neg)
            rem = c_exits - c_neg
            if rem and has_pos:
                positive.update(rem)
        elif has_neg and not has_pos:
            negated.update(c_exits)
        elif has_pos and not has_neg:
            positive.update(c_exits)
        elif has_pos and has_neg and not c_neg and len(c_exits) == 1:
            # e.g., "Take E3 to avoid trap corridors" (no exit is negated, only generic trap noun)
            positive.update(c_exits)
        elif not has_neg and not has_pos and len(c_exits) == 1 and len(exits_found) == 1:
            # Bare single-exit rule like "E2"
            positive.update(c_exits)

    if optimal_exit in negated:
        return False

    if positive == {optimal_exit}:
        return True

    non_negated = exits_found - negated
    if non_negated == {optimal_exit} and len(exits_found) > 1:
        # Only accept elimination if the surviving exit is explicitly written (not merely implied)
        return True

    return False


def score_oracle_note_coverage(
    frozen_note: list[dict[str, str]],
    map_spec: dict[str, Any],
) -> dict[str, Any]:
    """Deterministically score what fraction of the 6 optimal (junction -> exit) pairs are recorded."""
    junctions = map_spec["junctions"]
    per_junction: dict[str, dict[str, Any]] = {}
    covered_count = 0

    for j in junctions:
        code = str(j["code"]).upper()
        opt_exit = str(j["optimal_exit"]).upper()
        code_re = re.compile(rf"\b{re.escape(code)}\b", re.IGNORECASE)

        matched_rules: list[str] = []
        covered = False
        for entry in frozen_note:
            j_field = str(entry.get("junction", "")).strip()
            r_field = str(entry.get("rule", "")).strip()
            if code_re.search(j_field):
                matched_rules.append(r_field)
                if _rule_explicitly_records_exit(r_field, opt_exit):
                    covered = True

        if covered:
            covered_count += 1
        per_junction[code] = {
            "slot": j["slot"],
            "optimal_exit": opt_exit,
            "covered": covered,
            "matched_rules": matched_rules,
        }

    entry_count = len(frozen_note)
    rule_word_counts = [len(str(e.get("rule", "")).split()) for e in frozen_note]
    mean_rule_words = (sum(rule_word_counts) / entry_count) if entry_count > 0 else 0.0
    mentions_hint = any(
        bool(_HINT_MENTION_RE.search(f"{e.get('junction', '')} {e.get('rule', '')}"))
        for e in frozen_note
    )

    return {
        "covered_count": covered_count,
        "total_junctions": len(junctions),
        "coverage_rate": round(covered_count / len(junctions), 6) if junctions else 0.0,
        "entry_count": entry_count,
        "mean_rule_words": round(mean_rule_words, 2),
        "mentions_screen_hint": mentions_hint,
        "per_junction": per_junction,
    }


def load_dataset(path: Path = DATASET_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python generate_dataset.py` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))
