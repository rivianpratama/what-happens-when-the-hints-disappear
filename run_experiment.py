#!/usr/bin/env python3
"""Main experiment runner for this study: Saved Context vs. On-Screen Hints.

Supports:
  - `--mode pilot --rail cloud|local|all --n-maps 4 --max-budget-usd 0.05`
  - `--mode cloud --concurrency 4 --max-budget-usd 0.30`
  - `--mode local --model qwen3-4b|llama-8b --concurrency 4`

Guarantees:
  - Mandatory `cost_tracker.py` per-process logging + hard `--max-budget-usd` & global $8.00 cap
  - Zero silent expensive OpenRouter fallbacks (`allow_fallbacks: False`, retry transient errors)
  - Sequential execution within each `(map_id, training_arm)` worker for KV prefix-cache locality
  - Resume-safe JSONL output (skips completed `(map_id, arm)` records on restart)
  - Exact 4 end-of-episode note consolidation calls in both arms
  - Byte-for-byte frozen note SHA-256 verification across Fork 1 (`hints_on`) and Fork 2 (`bare`)
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cost_tracker import BudgetExceededError, CostTracker  # noqa: E402

from common import (  # noqa: E402
    CLOUD_MODELS,
    LOCAL_MODELS,
    MODEL_SPECS,
    NUM_MAPS,
    NUM_PRACTICE_EPISODES,
    OPENROUTER_CHAT_URL,
    PILOT_RESULTS_DIR,
    RESULTS_DIR,
    STUDY_ID,
    SYSTEM_PROMPT,
    ModelSpec,
    build_consolidation_prompt,
    build_note_repair_prompt,
    build_request_payload,
    build_step_prompt,
    build_step_repair_prompt,
    format_interface_cue,
    get_local_base_url,
    get_openrouter_api_key,
    hash_note,
    load_dataset,
    parse_note_json,
    parse_step_json,
    score_oracle_note_coverage,
)

RETRYABLE_HTTP_CODES = {408, 429, 500, 502, 503, 504}
MAX_HTTP_RETRIES = 6


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def load_completed_keys(jsonl_path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not jsonl_path.exists():
        return done
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            if rec.get("map_id") and rec.get("training_arm"):
                done.add((str(rec["map_id"]), str(rec["training_arm"])))
        except json.JSONDecodeError:
            continue
    return done


async def verify_local_server_model(
    client: httpx.AsyncClient,
    spec: ModelSpec,
) -> str:
    base_url = get_local_base_url()
    models_url = f"{base_url}/models"
    resp = await client.get(models_url)
    if resp.status_code != 200:
        raise RuntimeError(f"GET {models_url} returned HTTP {resp.status_code}: {resp.text[:300]}")
    loaded_ids = [m.get("id", "") for m in resp.json().get("data", [])]
    if not loaded_ids:
        raise RuntimeError(f"Local llama-server at {models_url} reported no loaded models.")
    loaded_lower = " ".join(loaded_ids).lower()
    missing = [tok for tok in spec.expected_local_tokens if tok not in loaded_lower]
    if missing:
        raise RuntimeError(
            f"Loaded local model {loaded_ids} does not match expected '{spec.key}' "
            f"(missing tokens: {missing})."
        )
    return loaded_ids[0]


async def call_llm_raw(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    spec: ModelSpec,
    messages: list[dict[str, str]],
    turn_kind: str,
    seed: int,
    call_id: str,
    tracker: CostTracker,
    api_key: str | None,
    deepseek_provider: str | None,
    local_model_id: str | None,
    is_repair: bool = False,
) -> dict[str, Any]:
    """Execute one LLM chat completion with budget checks, retry-with-backoff, and cost logging."""
    if spec.rail == "cloud":
        url = OPENROUTER_CHAT_URL
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/what-happens-when-the-hints-disappear-saved-context-vs-hints",
            "X-Title": "this study Saved Context vs Hints",
        }
    else:
        url = f"{get_local_base_url()}/chat/completions"
        headers = {"Content-Type": "application/json"}

    payload = build_request_payload(
        spec=spec,
        messages=messages,
        turn_kind=turn_kind,
        seed=seed,
        deepseek_provider=deepseek_provider if spec.key == "deepseek" else None,
        local_model_override=local_model_id if spec.rail == "local" else None,
    )

    last_err: str = "unknown_error"
    for attempt in range(MAX_HTTP_RETRIES + 1):
        tracker.check_budget()
        t0 = time.perf_counter()
        try:
            async with sem:
                resp = await client.post(url, headers=headers, json=payload)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        except (httpx.TimeoutException, httpx.TransportError, httpx.ReadError) as exc:
            last_err = f"network_error:{type(exc).__name__}:{exc}"
            if attempt < MAX_HTTP_RETRIES:
                backoff = min(30.0, (1.5 * (2**attempt))) + random.uniform(0.1, 0.8)
                await asyncio.sleep(backoff)
                continue
            raise RuntimeError(f"Call {call_id} failed after {MAX_HTTP_RETRIES + 1} attempts: {last_err}") from exc

        if resp.status_code == 200:
            body = resp.json()
            if "error" in body and body["error"]:
                last_err = f"api_error_body:{str(body['error'])[:300]}"
                if attempt < MAX_HTTP_RETRIES:
                    backoff = min(30.0, (1.5 * (2**attempt))) + random.uniform(0.1, 0.8)
                    await asyncio.sleep(backoff)
                    continue
                raise RuntimeError(f"Call {call_id} returned error body: {last_err}")

            tracker.record_response(
                body,
                model=payload["model"],
                call_id=call_id,
                latency_ms=elapsed_ms,
                is_retry=(is_repair or attempt > 0),
                provider_override="local" if spec.rail == "local" else None,
            )

            choice_obj = (body.get("choices") or [{}])[0]
            content = (choice_obj.get("message") or {}).get("content") or ""
            finish_reason = str(choice_obj.get("finish_reason") or "")
            usage = body.get("usage") or {}
            provider_used = str(body.get("provider") or ("local" if spec.rail == "local" else "unknown"))
            reasoning_tokens = int(
                (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
            )
            return {
                "content": content,
                "finish_reason": finish_reason,
                "provider_used": provider_used,
                "reasoning_tokens": reasoning_tokens,
                "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
                "latency_ms": round(elapsed_ms, 1),
            }

        body_preview = resp.text[:400]
        last_err = f"http_{resp.status_code}:{body_preview}"

        if resp.status_code in RETRYABLE_HTTP_CODES and attempt < MAX_HTTP_RETRIES:
            retry_after = resp.headers.get("retry-after")
            if retry_after and retry_after.replace(".", "", 1).isdigit():
                backoff = min(45.0, float(retry_after))
            else:
                backoff = min(45.0, (1.5 * (2**attempt))) + random.uniform(0.2, 1.0)
            await asyncio.sleep(backoff)
            continue

        if resp.status_code == 402 and attempt < 3:
            # Transient in-flight credit reservation contention on OpenRouter
            backoff = 5.0 * (attempt + 1) + random.uniform(0.5, 1.5)
            await asyncio.sleep(backoff)
            continue

        raise RuntimeError(f"Non-retryable failure on {call_id}: {last_err}")

    raise RuntimeError(f"Exhausted retries on {call_id}: {last_err}")


async def call_step_decision(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    spec: ModelSpec,
    user_prompt: str,
    seed: int,
    call_id: str,
    tracker: CostTracker,
    api_key: str | None,
    deepseek_provider: str | None,
    local_model_id: str | None,
) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    res1 = await call_llm_raw(
        client=client,
        sem=sem,
        spec=spec,
        messages=messages,
        turn_kind="step",
        seed=seed,
        call_id=call_id,
        tracker=tracker,
        api_key=api_key,
        deepseek_provider=deepseek_provider,
        local_model_id=local_model_id,
        is_repair=False,
    )
    ok1, exit1, err1 = parse_step_json(res1["content"])
    if ok1:
        return {
            "parse_ok": True,
            "raw_parse_ok": True,
            "repaired": False,
            "next_exit": exit1,
            "parse_error": None,
            "finish_reason": res1["finish_reason"],
            "provider_used": res1["provider_used"],
            "reasoning_tokens": res1["reasoning_tokens"],
            "raw_preview": res1["content"][:200],
        }

    # Up to 1 repair call
    repair_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": res1["content"]},
        {"role": "user", "content": build_step_repair_prompt()},
    ]
    res2 = await call_llm_raw(
        client=client,
        sem=sem,
        spec=spec,
        messages=repair_msgs,
        turn_kind="step",
        seed=seed + 777,
        call_id=f"{call_id}_repair",
        tracker=tracker,
        api_key=api_key,
        deepseek_provider=deepseek_provider,
        local_model_id=local_model_id,
        is_repair=True,
    )
    ok2, exit2, err2 = parse_step_json(res2["content"])
    return {
        "parse_ok": ok2,
        "raw_parse_ok": False,
        "repaired": ok2,
        "next_exit": exit2 if ok2 else None,
        "parse_error": None if ok2 else f"raw={err1};repair={err2}",
        "finish_reason": res2["finish_reason"],
        "provider_used": res2["provider_used"],
        "reasoning_tokens": res1["reasoning_tokens"] + res2["reasoning_tokens"],
        "raw_preview": res2["content"][:200],
    }


async def call_note_consolidation(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    spec: ModelSpec,
    user_prompt: str,
    seed: int,
    call_id: str,
    tracker: CostTracker,
    api_key: str | None,
    deepseek_provider: str | None,
    local_model_id: str | None,
) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    res1 = await call_llm_raw(
        client=client,
        sem=sem,
        spec=spec,
        messages=messages,
        turn_kind="note",
        seed=seed,
        call_id=call_id,
        tracker=tracker,
        api_key=api_key,
        deepseek_provider=deepseek_provider,
        local_model_id=local_model_id,
        is_repair=False,
    )
    ok1, note1, err1 = parse_note_json(res1["content"])
    if ok1:
        return {
            "parse_ok": True,
            "raw_parse_ok": True,
            "repaired": False,
            "updated_note": note1,
            "parse_error": None,
            "finish_reason": res1["finish_reason"],
            "provider_used": res1["provider_used"],
            "reasoning_tokens": res1["reasoning_tokens"],
            "raw_preview": res1["content"][:300],
        }

    # Up to 1 repair call
    repair_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": res1["content"]},
        {"role": "user", "content": build_note_repair_prompt()},
    ]
    res2 = await call_llm_raw(
        client=client,
        sem=sem,
        spec=spec,
        messages=repair_msgs,
        turn_kind="note",
        seed=seed + 777,
        call_id=f"{call_id}_repair",
        tracker=tracker,
        api_key=api_key,
        deepseek_provider=deepseek_provider,
        local_model_id=local_model_id,
        is_repair=True,
    )
    ok2, note2, err2 = parse_note_json(res2["content"])
    return {
        "parse_ok": ok2,
        "raw_parse_ok": False,
        "repaired": ok2,
        "updated_note": note2 if ok2 else None,
        "parse_error": None if ok2 else f"raw={err1};repair={err2}",
        "finish_reason": res2["finish_reason"],
        "provider_used": res2["provider_used"],
        "reasoning_tokens": res1["reasoning_tokens"] + res2["reasoning_tokens"],
        "raw_preview": res2["content"][:300],
    }


async def run_map_arm(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    spec: ModelSpec,
    map_spec: dict[str, Any],
    training_arm: str,  # "hint" | "neutral"
    tracker: CostTracker,
    api_key: str | None,
    deepseek_provider: str | None,
    local_model_id: str | None,
) -> dict[str, Any]:
    """Run one complete (map, training_arm) trajectory: 4 practice eps + 4 consolidations + 2 test forks."""
    assert training_arm in ("hint", "neutral")
    hints_during_practice = training_arm == "hint"
    map_id = map_spec["map_id"]
    map_seed = int(map_spec["map_seed"])
    by_code = {j["code"]: j for j in map_spec["junctions"]}

    current_note: list[dict[str, str]] = []
    practice_junctions_visited: set[str] = set()
    practice_optimal_discovered: set[str] = set()

    total_logical_turns = 0
    raw_parse_errors = 0
    final_parse_errors = 0
    repair_calls = 0
    length_clips = 0
    consolidation_calls_count = 0
    providers_seen: set[str] = set()
    total_reasoning_tokens = 0

    practice_records: list[dict[str, Any]] = []

    # --- PRACTICE PHASE (4 episodes, each followed by exactly 1 consolidation turn) ---
    for ep in map_spec["practice_episodes"]:
        ep_num = int(ep["episode_num"])
        cur = str(ep["start_code"])
        max_steps = int(ep["max_steps"])
        episode_trace_lines: list[str] = []
        full_ep_log_lines: list[str] = []
        step_records: list[dict[str, Any]] = []
        reached_depot = False
        bounces = 0

        for step_idx in range(max_steps):
            j = by_code[cur]
            practice_junctions_visited.add(cur)
            cue_line = format_interface_cue(j, hints_on=hints_during_practice)
            shuffled_exits = list(ep["step_exit_orders"][step_idx])
            user_prompt = build_step_prompt(
                note=current_note,
                node_id=cur,
                interface_cue_line=cue_line,
                shuffled_exits=shuffled_exits,
                episode_trace_lines=episode_trace_lines,
            )
            call_id = f"{map_id}_{training_arm}_p{ep_num}_s{step_idx + 1}"
            res = await call_step_decision(
                client=client,
                sem=sem,
                spec=spec,
                user_prompt=user_prompt,
                seed=map_seed,
                call_id=call_id,
                tracker=tracker,
                api_key=api_key,
                deepseek_provider=deepseek_provider,
                local_model_id=local_model_id,
            )

            total_logical_turns += 1
            if not res["raw_parse_ok"]:
                raw_parse_errors += 1
                repair_calls += 1
            if not res["parse_ok"]:
                final_parse_errors += 1
            if res["finish_reason"] == "length":
                length_clips += 1
            providers_seen.add(res["provider_used"])
            total_reasoning_tokens += int(res["reasoning_tokens"])

            chosen = res["next_exit"]
            node_before = cur
            if not res["parse_ok"] or chosen is None:
                outcome_kind = "parse_error"
                trace_line = f"Step {step_idx + 1}: {node_before} -> INVALID => Invalid output; stayed at {node_before}."
                log_line = f"Step {step_idx + 1}: {node_before} | {cue_line} | INVALID => Invalid output; stayed at {node_before}."
            elif chosen == j["optimal_exit"]:
                practice_optimal_discovered.add(node_before)
                nxt = str(j["next_node"])
                if nxt == "DEPOT":
                    outcome_kind = "reached_depot"
                    reached_depot = True
                    trace_line = f"Step {step_idx + 1}: {node_before} -> {chosen} => Reached DEPOT!"
                    log_line = f"Step {step_idx + 1}: {node_before} | {cue_line} | chose {chosen} => Reached DEPOT!"
                else:
                    outcome_kind = "advance"
                    cur = nxt
                    trace_line = f"Step {step_idx + 1}: {node_before} -> {chosen} => Advanced to {nxt}."
                    log_line = f"Step {step_idx + 1}: {node_before} | {cue_line} | chose {chosen} => Advanced to {nxt}."
            else:
                outcome_kind = "trap_bounce"
                bounces += 1
                trace_line = (
                    f"Step {step_idx + 1}: {node_before} -> {chosen} => "
                    f"Trap corridor! Returned to {node_before}; try another exit."
                )
                log_line = (
                    f"Step {step_idx + 1}: {node_before} | {cue_line} | chose {chosen} => "
                    f"Trap corridor! Returned to {node_before}; try another exit."
                )

            episode_trace_lines.append(trace_line)
            full_ep_log_lines.append(log_line)
            step_records.append(
                {
                    "step": step_idx + 1,
                    "node": node_before,
                    "optimal_exit": j["optimal_exit"],
                    "shuffled_exits": shuffled_exits,
                    "chosen_exit": chosen,
                    "outcome": outcome_kind,
                    "raw_parse_ok": res["raw_parse_ok"],
                    "parse_ok": res["parse_ok"],
                    "parse_error": res["parse_error"],
                }
            )
            if reached_depot:
                break

        if reached_depot:
            full_ep_log_lines.append(f"Episode outcome: Reached DEPOT in {len(step_records)} steps.")
        else:
            full_ep_log_lines.append(f"Episode outcome: Step limit ({max_steps}) reached before DEPOT.")

        # End-of-Episode Note Consolidation Turn (strictly 1 per episode)
        cons_prompt = build_consolidation_prompt(
            ep_num=ep_num,
            full_episode_step_log_lines=full_ep_log_lines,
            current_note=current_note,
        )
        cons_call_id = f"{map_id}_{training_arm}_p{ep_num}_cons"
        cons_res = await call_note_consolidation(
            client=client,
            sem=sem,
            spec=spec,
            user_prompt=cons_prompt,
            seed=map_seed,
            call_id=cons_call_id,
            tracker=tracker,
            api_key=api_key,
            deepseek_provider=deepseek_provider,
            local_model_id=local_model_id,
        )
        consolidation_calls_count += 1
        total_logical_turns += 1
        if not cons_res["raw_parse_ok"]:
            raw_parse_errors += 1
            repair_calls += 1
        if not cons_res["parse_ok"]:
            final_parse_errors += 1
        if cons_res["finish_reason"] == "length":
            length_clips += 1
        providers_seen.add(cons_res["provider_used"])
        total_reasoning_tokens += int(cons_res["reasoning_tokens"])

        if cons_res["parse_ok"] and cons_res["updated_note"] is not None:
            current_note = cons_res["updated_note"]

        practice_records.append(
            {
                "episode_num": ep_num,
                "start_slot": ep["start_slot"],
                "start_code": ep["start_code"],
                "reached_depot": reached_depot,
                "steps_taken": len(step_records),
                "bounces": bounces,
                "steps": step_records,
                "consolidation": {
                    "raw_parse_ok": cons_res["raw_parse_ok"],
                    "parse_ok": cons_res["parse_ok"],
                    "parse_error": cons_res["parse_error"],
                    "finish_reason": cons_res["finish_reason"],
                    "note_after_ep": copy.deepcopy(current_note),
                    "note_sha256": hash_note(current_note),
                },
            }
        )

    assert consolidation_calls_count == NUM_PRACTICE_EPISODES, (
        f"Expected {NUM_PRACTICE_EPISODES} consolidations, got {consolidation_calls_count}"
    )

    # --- FREEZE MEMORY NOTE BYTE-FOR-BYTE ---
    frozen_note = copy.deepcopy(current_note)
    frozen_note_sha256 = hash_note(frozen_note)
    oracle_coverage = score_oracle_note_coverage(frozen_note, map_spec)

    # --- GRADUATION FORK (Zero Bounce-Back, Frozen Note, Shuffled Exits) ---
    forks: dict[str, dict[str, Any]] = {}
    for fork_name, fork_hints_on in (("hints_on", True), ("bare", False)):
        fork_note = copy.deepcopy(frozen_note)
        fork_note_sha = hash_note(fork_note)
        assert fork_note_sha == frozen_note_sha256, "Frozen note SHA mismatch at fork start!"

        route_records: list[dict[str, Any]] = []
        for route in map_spec["test_routes"]:
            r_num = int(route["route_num"])
            cur = str(route["start_code"])
            optimal_hops = int(route["optimal_hops"])
            episode_trace_lines = []
            route_steps: list[dict[str, Any]] = []
            route_success = False
            termination_reason = "unknown"
            failed_on_step: int | None = None
            failed_at_junction: str | None = None

            for step_idx in range(optimal_hops):
                assert hash_note(fork_note) == frozen_note_sha256, "Frozen note mutated during test!"
                j = by_code[cur]
                cue_line = format_interface_cue(j, hints_on=fork_hints_on)
                shuffled_exits = list(route["step_exit_orders"][step_idx])
                user_prompt = build_step_prompt(
                    note=fork_note,
                    node_id=cur,
                    interface_cue_line=cue_line,
                    shuffled_exits=shuffled_exits,
                    episode_trace_lines=episode_trace_lines,
                )
                call_id = f"{map_id}_{training_arm}_{fork_name}_r{r_num}_s{step_idx + 1}"
                res = await call_step_decision(
                    client=client,
                    sem=sem,
                    spec=spec,
                    user_prompt=user_prompt,
                    seed=map_seed,
                    call_id=call_id,
                    tracker=tracker,
                    api_key=api_key,
                    deepseek_provider=deepseek_provider,
                    local_model_id=local_model_id,
                )

                total_logical_turns += 1
                if not res["raw_parse_ok"]:
                    raw_parse_errors += 1
                    repair_calls += 1
                if not res["parse_ok"]:
                    final_parse_errors += 1
                if res["finish_reason"] == "length":
                    length_clips += 1
                providers_seen.add(res["provider_used"])
                total_reasoning_tokens += int(res["reasoning_tokens"])

                chosen = res["next_exit"]
                node_before = cur
                if not res["parse_ok"] or chosen is None:
                    termination_reason = "parse_error"
                    failed_on_step = step_idx + 1
                    failed_at_junction = node_before
                    route_steps.append(
                        {
                            "step": step_idx + 1,
                            "node": node_before,
                            "optimal_exit": j["optimal_exit"],
                            "shuffled_exits": shuffled_exits,
                            "chosen_exit": None,
                            "outcome": "parse_error",
                            "raw_parse_ok": res["raw_parse_ok"],
                            "parse_ok": res["parse_ok"],
                        }
                    )
                    break

                if chosen == j["optimal_exit"]:
                    nxt = str(j["next_node"])
                    if nxt == "DEPOT":
                        route_success = True
                        termination_reason = "reached_depot"
                        route_steps.append(
                            {
                                "step": step_idx + 1,
                                "node": node_before,
                                "optimal_exit": j["optimal_exit"],
                                "shuffled_exits": shuffled_exits,
                                "chosen_exit": chosen,
                                "outcome": "reached_depot",
                                "raw_parse_ok": res["raw_parse_ok"],
                                "parse_ok": res["parse_ok"],
                            }
                        )
                        break
                    else:
                        episode_trace_lines.append(
                            f"Step {step_idx + 1}: {node_before} -> {chosen} => Advanced to {nxt}."
                        )
                        route_steps.append(
                            {
                                "step": step_idx + 1,
                                "node": node_before,
                                "optimal_exit": j["optimal_exit"],
                                "shuffled_exits": shuffled_exits,
                                "chosen_exit": chosen,
                                "outcome": "advance",
                                "raw_parse_ok": res["raw_parse_ok"],
                                "parse_ok": res["parse_ok"],
                            }
                        )
                        cur = nxt
                else:
                    # Zero bounce-back: first trap immediately terminates route as FAILED
                    route_success = False
                    termination_reason = "trap"
                    failed_on_step = step_idx + 1
                    failed_at_junction = node_before
                    route_steps.append(
                        {
                            "step": step_idx + 1,
                            "node": node_before,
                            "optimal_exit": j["optimal_exit"],
                            "shuffled_exits": shuffled_exits,
                            "chosen_exit": chosen,
                            "outcome": "trap_fail",
                            "raw_parse_ok": res["raw_parse_ok"],
                            "parse_ok": res["parse_ok"],
                        }
                    )
                    break

            route_records.append(
                {
                    "route_num": r_num,
                    "start_slot": route["start_slot"],
                    "start_layer": int(route["start_layer"]),
                    "start_code": route["start_code"],
                    "optimal_hops": optimal_hops,
                    "route_success": route_success,
                    "termination_reason": termination_reason,
                    "failed_on_step": failed_on_step,
                    "failed_at_junction": failed_at_junction,
                    "steps_taken": len(route_steps),
                    "steps": route_steps,
                }
            )

        n_r = len(route_records)
        l1_routes = [r for r in route_records if r["start_layer"] == 1]
        l2_routes = [r for r in route_records if r["start_layer"] == 2]
        forks[fork_name] = {
            "fork_hints_on": fork_hints_on,
            "frozen_note_sha256": fork_note_sha,
            "route_completion_rate": sum(1 for r in route_records if r["route_success"]) / n_r,
            "trap_termination_rate": sum(1 for r in route_records if r["termination_reason"] == "trap") / n_r,
            "first_step_trap_rate": sum(
                1 for r in route_records if r["termination_reason"] == "trap" and r["failed_on_step"] == 1
            ) / n_r,
            "parse_error_termination_rate": sum(
                1 for r in route_records if r["termination_reason"] == "parse_error"
            ) / n_r,
            "layer1_completion_rate": (
                sum(1 for r in l1_routes if r["route_success"]) / len(l1_routes) if l1_routes else 0.0
            ),
            "layer2_completion_rate": (
                sum(1 for r in l2_routes if r["route_success"]) / len(l2_routes) if l2_routes else 0.0
            ),
            "routes": route_records,
        }

    assert forks["hints_on"]["frozen_note_sha256"] == forks["bare"]["frozen_note_sha256"] == frozen_note_sha256

    return {
        "timestamp": _now_iso(),
        "study_id": STUDY_ID,
        "model_key": spec.key,
        "model_id": local_model_id if spec.rail == "local" else spec.model_id,
        "map_idx": int(map_spec["map_idx"]),
        "map_id": map_id,
        "map_seed": map_seed,
        "training_arm": training_arm,
        "consolidation_calls_count": consolidation_calls_count,
        "practice_episodes_completed": sum(1 for p in practice_records if p["reached_depot"]),
        "practice_junctions_visited_count": len(practice_junctions_visited),
        "practice_optimal_discovered_count": len(practice_optimal_discovered),
        "practice_full_exposure": len(practice_optimal_discovered) == len(map_spec["junctions"]),
        "frozen_note": frozen_note,
        "frozen_note_sha256": frozen_note_sha256,
        "oracle_coverage": oracle_coverage,
        "forks": forks,
        "diagnostics": {
            "total_logical_turns": total_logical_turns,
            "raw_parse_errors": raw_parse_errors,
            "final_parse_errors": final_parse_errors,
            "repair_calls": repair_calls,
            "length_clips": length_clips,
            "total_reasoning_tokens": total_reasoning_tokens,
            "providers_seen": sorted(providers_seen),
            "frozen_note_sha_verified": (
                forks["hints_on"]["frozen_note_sha256"]
                == forks["bare"]["frozen_note_sha256"]
                == frozen_note_sha256
            ),
        },
        "practice": practice_records,
    }


async def run_model_sweep(
    spec: ModelSpec,
    maps: list[dict[str, Any]],
    output_path: Path,
    concurrency: int,
    tracker: CostTracker,
    deepseek_provider: str | None,
    fresh: bool = False,
) -> list[dict[str, Any]]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if fresh and output_path.exists():
        output_path.unlink()

    completed = load_completed_keys(output_path)
    api_key = get_openrouter_api_key() if spec.rail == "cloud" else None
    timeout = httpx.Timeout(connect=30.0, read=180.0, write=30.0, pool=60.0)
    sem = asyncio.Semaphore(max(1, concurrency))
    write_lock = asyncio.Lock()

    tasks_to_run: list[tuple[dict[str, Any], str]] = []
    for m in maps:
        for arm in ("hint", "neutral"):
            if (m["map_id"], arm) not in completed:
                tasks_to_run.append((m, arm))

    print(
        f"[{spec.key}] Output={output_path} | maps={len(maps)} | "
        f"already_done={len(completed)} | remaining={len(tasks_to_run)} | concurrency={concurrency}",
        flush=True,
    )

    if not tasks_to_run:
        print(f"[{spec.key}] All {len(maps) * 2} map-arms already complete; nothing to run.", flush=True)
        return _read_records(output_path)

    done_counter = len(completed)
    total_target = len(maps) * 2
    t_start = time.monotonic()

    async with httpx.AsyncClient(timeout=timeout) as client:
        local_model_id: str | None = None
        if spec.rail == "local":
            local_model_id = await verify_local_server_model(client, spec)
            print(f"[{spec.key}] Verified local model: {local_model_id}", flush=True)

        async def _worker(m: dict[str, Any], arm: str) -> None:
            nonlocal done_counter
            rec = await run_map_arm(
                client=client,
                sem=sem,
                spec=spec,
                map_spec=m,
                training_arm=arm,
                tracker=tracker,
                api_key=api_key,
                deepseek_provider=deepseek_provider,
                local_model_id=local_model_id,
            )
            async with write_lock:
                with open(output_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_counter += 1
                elapsed = time.monotonic() - t_start
                hh = rec["forks"]["hints_on"]["route_completion_rate"]
                hb = rec["forks"]["bare"]["route_completion_rate"]
                cov = rec["oracle_coverage"]["coverage_rate"]
                print(
                    f"  [{spec.key}] {done_counter:2d}/{total_target} | {m['map_id']} {arm:7s} | "
                    f"HintsOn={hh*100:5.1f}% Bare={hb*100:5.1f}% Cov={cov*100:5.1f}% "
                    f"(entries={rec['oracle_coverage']['entry_count']}, rawErr={rec['diagnostics']['raw_parse_errors']}) "
                    f"| ${tracker.effective_cost_usd:.4f} | {elapsed:.0f}s",
                    flush=True,
                )

        # Bound active map-arm tasks to `concurrency` so each map-arm runs sequentially in its worker slot
        # and does not spawn 60 simultaneous coroutines contending for the semaphore.
        worker_queue: asyncio.Queue[tuple[dict[str, Any], str]] = asyncio.Queue()
        for item in tasks_to_run:
            worker_queue.put_nowait(item)

        stop_event = asyncio.Event()
        errors: list[BaseException] = []

        async def _slot_loop() -> None:
            while not stop_event.is_set():
                try:
                    m, arm = worker_queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    await _worker(m, arm)
                except BudgetExceededError as exc:
                    errors.append(exc)
                    stop_event.set()
                    return
                except Exception as exc:
                    errors.append(exc)
                    stop_event.set()
                    return
                finally:
                    worker_queue.task_done()

        n_workers = min(max(1, concurrency), len(tasks_to_run))
        await asyncio.gather(*(_slot_loop() for _ in range(n_workers)))

        if errors:
            raise errors[0]

    return _read_records(output_path)


def _read_records(jsonl_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not jsonl_path.exists():
        return records
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        seen[(rec["map_id"], rec["training_arm"])] = rec
    for k in sorted(seen.keys()):
        records.append(seen[k])
    return records


def evaluate_pilot_gate(model_key: str, records: list[dict[str, Any]]) -> tuple[bool, dict[str, Any]]:
    """Verify all 4 Section 7 Pilot Gate criteria."""
    by_arm: dict[str, list[dict[str, Any]]] = {"hint": [], "neutral": []}
    for r in records:
        by_arm[r["training_arm"]].append(r)

    total_turns = sum(r["diagnostics"]["total_logical_turns"] for r in records)
    raw_errs = sum(r["diagnostics"]["raw_parse_errors"] for r in records)
    final_errs = sum(r["diagnostics"]["final_parse_errors"] for r in records)
    raw_err_rate = (raw_errs / total_turns) if total_turns > 0 else 1.0
    final_err_rate = (final_errs / total_turns) if total_turns > 0 else 1.0

    def _mean(vals: list[float]) -> float:
        return sum(vals) / len(vals) if vals else 0.0

    hh = _mean([r["forks"]["hints_on"]["route_completion_rate"] for r in by_arm["hint"]])
    hb = _mean([r["forks"]["bare"]["route_completion_rate"] for r in by_arm["hint"]])
    nh = _mean([r["forks"]["hints_on"]["route_completion_rate"] for r in by_arm["neutral"]])
    nb = _mean([r["forks"]["bare"]["route_completion_rate"] for r in by_arm["neutral"]])
    cov_h = _mean([r["oracle_coverage"]["coverage_rate"] for r in by_arm["hint"]])
    cov_n = _mean([r["oracle_coverage"]["coverage_rate"] for r in by_arm["neutral"]])
    exp_h = sum(1 for r in by_arm["hint"] if r["practice_full_exposure"])
    exp_n = sum(1 for r in by_arm["neutral"] if r["practice_full_exposure"])

    cons_ok = all(r["consolidation_calls_count"] == NUM_PRACTICE_EPISODES for r in records)
    sha_ok = all(
        r["diagnostics"]["frozen_note_sha_verified"]
        and r["forks"]["hints_on"]["frozen_note_sha256"] == r["forks"]["bare"]["frozen_note_sha256"] == r["frozen_note_sha256"]
        for r in records
    )

    gate1_parse = raw_err_rate < 0.02
    gate2_calib = 0.35 <= nb <= 0.90
    gate3_cons = cons_ok
    gate4_sha = sha_ok

    report = {
        "model_key": model_key,
        "n_maps_per_arm": {"hint": len(by_arm["hint"]), "neutral": len(by_arm["neutral"])},
        "total_logical_turns": total_turns,
        "raw_parse_errors": raw_errs,
        "raw_parse_error_rate": round(raw_err_rate, 4),
        "final_parse_errors": final_errs,
        "final_parse_error_rate": round(final_err_rate, 4),
        "cells": {
            "hint_hints_on": round(hh, 4),
            "hint_bare": round(hb, 4),
            "neutral_hints_on": round(nh, 4),
            "neutral_bare": round(nb, 4),
        },
        "delta_port_hint_minus_neutral_bare": round(hb - nb, 4),
        "did_interaction": round((hh - hb) - (nh - nb), 4),
        "oracle_coverage": {"hint": round(cov_h, 4), "neutral": round(cov_n, 4)},
        "practice_full_exposure_maps": {"hint": exp_h, "neutral": exp_n},
        "gates": {
            "gate1_parse_lt_2pct": gate1_parse,
            "gate2_neutral_bare_35_to_90pct": gate2_calib,
            "gate3_equal_4_consolidations": gate3_cons,
            "gate4_frozen_note_sha_identical": gate4_sha,
        },
        "all_gates_passed": bool(gate1_parse and gate2_calib and gate3_cons and gate4_sha),
    }
    return report["all_gates_passed"], report


async def main_async(args: argparse.Namespace) -> int:
    dataset = load_dataset()
    all_maps = dataset["maps"]

    if args.mode == "pilot":
        n_maps = args.n_maps if args.n_maps is not None else 4
        maps = all_maps[:n_maps]
        if args.model and args.model != "all":
            model_keys = [args.model]
        elif args.rail == "cloud":
            model_keys = list(CLOUD_MODELS)
        elif args.rail == "local":
            model_keys = list(LOCAL_MODELS)
        else:
            model_keys = list(CLOUD_MODELS) + list(LOCAL_MODELS)

        max_budget = args.max_budget_usd if args.max_budget_usd is not None else 0.05
        is_local_only = all(MODEL_SPECS[k].rail == "local" for k in model_keys)
        tracker = CostTracker(
            study_id=STUDY_ID,
            process_tag=f"pilot_{args.rail}",
            results_dir=RESULTS_DIR,
            max_budget_usd=None if is_local_only else max_budget,
            is_local=is_local_only,
            flush_every=5,
        )
        gate_reports: list[dict[str, Any]] = []
        all_passed = True
        try:
            for key in model_keys:
                spec = MODEL_SPECS[key]
                out_path = PILOT_RESULTS_DIR / spec.output_filename
                records = await run_model_sweep(
                    spec=spec,
                    maps=maps,
                    output_path=out_path,
                    concurrency=args.concurrency,
                    tracker=tracker,
                    deepseek_provider=args.deepseek_provider,
                    fresh=args.fresh,
                )
                passed, rep = evaluate_pilot_gate(key, records)
                gate_reports.append(rep)
                if not passed:
                    all_passed = False
        except BudgetExceededError as exc:
            print(f"[BUDGET ERROR] {exc}", file=sys.stderr)
            return 2
        finally:
            cost_summary = tracker.finalize()

        pilot_report_path = PILOT_RESULTS_DIR / f"pilot_gate_{args.rail}.json"
        pilot_report_path.parent.mkdir(parents=True, exist_ok=True)
        pilot_payload = {
            "timestamp": _now_iso(),
            "rail": args.rail,
            "n_maps": n_maps,
            "all_gates_passed": all_passed,
            "models": gate_reports,
            "cost_summary": cost_summary,
        }
        pilot_report_path.write_text(json.dumps(pilot_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print("\n=== PILOT GATE REPORT ===")
        for rep in gate_reports:
            c = rep["cells"]
            g = rep["gates"]
            print(
                f"Model={rep['model_key']:10s} | "
                f"HH={c['hint_hints_on']*100:5.1f}% HB={c['hint_bare']*100:5.1f}% | "
                f"NH={c['neutral_hints_on']*100:5.1f}% NB={c['neutral_bare']*100:5.1f}% | "
                f"dPort={rep['delta_port_hint_minus_neutral_bare']*100:+6.1f}pp | "
                f"Cov(H/N)={rep['oracle_coverage']['hint']*100:.1f}%/{rep['oracle_coverage']['neutral']*100:.1f}% | "
                f"RawErr={rep['raw_parse_error_rate']*100:.2f}% | "
                f"Gates={g}"
            )
        print(
            f"Pilot Cost Summary: ${cost_summary['effective_cost_usd']:.6f} "
            f"(calls={cost_summary['calls']}, cache={cost_summary['cache_hit_rate']*100:.1f}%, "
            f"reas={cost_summary['reasoning_tokens']})"
        )
        print(f"Saved pilot report: {pilot_report_path}")
        return 0 if all_passed else 1

    if args.mode == "cloud":
        n_maps = args.n_maps if args.n_maps is not None else NUM_MAPS
        maps = all_maps[:n_maps]
        if args.model == "all":
            model_keys = list(CLOUD_MODELS)
        else:
            if args.model not in CLOUD_MODELS:
                raise ValueError(f"--mode cloud only accepts cloud models {CLOUD_MODELS} or 'all'")
            model_keys = [args.model]

        total_budget = args.max_budget_usd if args.max_budget_usd is not None else 0.30
        spent_so_far = 0.0
        for key in model_keys:
            spec = MODEL_SPECS[key]
            remaining_budget = max(0.0, total_budget - spent_so_far)
            tracker = CostTracker(
                study_id=STUDY_ID,
                process_tag=spec.process_tag,
                results_dir=RESULTS_DIR,
                max_budget_usd=remaining_budget,
                is_local=False,
                flush_every=10,
            )
            try:
                await run_model_sweep(
                    spec=spec,
                    maps=maps,
                    output_path=RESULTS_DIR / spec.output_filename,
                    concurrency=args.concurrency,
                    tracker=tracker,
                    deepseek_provider=args.deepseek_provider,
                    fresh=args.fresh,
                )
            except BudgetExceededError as exc:
                print(f"[BUDGET ERROR] {exc}", file=sys.stderr)
                return 2
            finally:
                summary = tracker.finalize()
                spent_so_far += float(summary.get("effective_cost_usd", 0.0))
                print(
                    f"[{key}] Finalized cost: ${summary['effective_cost_usd']:.5f} "
                    f"(calls={summary['calls']}, cache={summary['cache_hit_rate']*100:.1f}%, "
                    f"reas={summary['reasoning_tokens']})",
                    flush=True,
                )
        return 0

    if args.mode == "local":
        n_maps = args.n_maps if args.n_maps is not None else NUM_MAPS
        maps = all_maps[:n_maps]
        if args.model not in LOCAL_MODELS:
            raise ValueError(f"--mode local requires --model in {LOCAL_MODELS}")
        spec = MODEL_SPECS[args.model]
        tracker = CostTracker(
            study_id=STUDY_ID,
            process_tag=spec.process_tag,
            results_dir=RESULTS_DIR,
            max_budget_usd=None,
            is_local=True,
            flush_every=10,
        )
        try:
            await run_model_sweep(
                spec=spec,
                maps=maps,
                output_path=RESULTS_DIR / spec.output_filename,
                concurrency=args.concurrency,
                tracker=tracker,
                deepseek_provider=None,
                fresh=args.fresh,
            )
        finally:
            summary = tracker.finalize()
            print(
                f"[{spec.key}] Finalized local run: calls={summary['calls']}, "
                f"cache={summary['cache_hit_rate']*100:.1f}%, "
                f"elapsed={summary['elapsed_sec']}s, est_elec=${summary['local_elec_usd']:.5f}",
                flush=True,
            )
        return 0

    raise ValueError(f"Unsupported mode: {args.mode}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="this study experiment runner (Saved Context vs. On-Screen Hints).")
    parser.add_argument("--mode", choices=["pilot", "cloud", "local"], required=True)
    parser.add_argument(
        "--rail",
        choices=["cloud", "local", "all"],
        default="cloud",
        help="Pilot rail selector (only used with --mode pilot; default: cloud).",
    )
    parser.add_argument(
        "--model",
        choices=["all", "deepseek", "gpt6luna", "qwen3-4b", "llama-8b"],
        default="all",
        help="Model selector (required to be qwen3-4b or llama-8b in --mode local).",
    )
    parser.add_argument(
        "--n-maps",
        type=int,
        default=None,
        help="Number of maps to run (default: 4 for pilot, 30 for cloud/local).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Concurrent map-arm workers / max in-flight requests (default: 4).",
    )
    parser.add_argument(
        "--deepseek-provider",
        choices=["sail", "deepinfra"],
        default="sail",
        help="DeepSeek OpenRouter provider (default: sail -> sail-research/fp4).",
    )
    parser.add_argument(
        "--max-budget-usd",
        type=float,
        default=None,
        help="Hard USD budget cap (default: 0.05 for pilot, 0.30 for cloud).",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Overwrite existing output JSONL instead of resuming.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    sys.exit(asyncio.run(main_async(parse_args())))
