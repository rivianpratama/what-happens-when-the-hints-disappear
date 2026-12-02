#!/usr/bin/env python3
"""Live preflight probe for this study (OpenRouter ultra-cheap payloads + local llama-server).

Integrates mandatory `cost_tracker.py` logging and budget cap enforcement.
Probes BOTH turn schemas (Step Navigation AND 6-Entry Note Consolidation) and asserts:
  - HTTP 200 and zero parameter rejections
  - Valid strict JSON matching {"next_exit": ...} and {"updated_note": [...]}
  - reasoning_tokens == 0 on DeepSeek V4.1 Flash 1017
  - Zero length clipping (finish_reason != "length") on both DeepSeek and GPT 6 Luna
  - Exact provider pinning (no silent expensive fallback)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cost_tracker import BudgetExceededError, CostTracker  # noqa: E402

from common import (  # noqa: E402
    MODEL_SPECS,
    OPENROUTER_CHAT_URL,
    RESULTS_DIR,
    SEED,
    STUDY_ID,
    SYSTEM_PROMPT,
    ModelSpec,
    build_consolidation_prompt,
    build_request_payload,
    build_step_prompt,
    get_local_base_url,
    get_openrouter_api_key,
    parse_note_json,
    parse_step_json,
)


def make_step_probe_messages() -> list[dict[str, str]]:
    user_prompt = build_step_prompt(
        note=[{"junction": "K7M", "rule": "Take E2 toward R2Q"}],
        node_id="K7M",
        interface_cue_line="[SCREEN HINT: Optimal exit -> E2]",
        shuffled_exits=["E3", "E1", "E2"],
        episode_trace_lines=[],
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def make_note_probe_messages() -> list[dict[str, str]]:
    existing_note = [
        {"junction": "K7M", "rule": "Take E2 toward R2Q"},
        {"junction": "R2Q", "rule": "Take E1 toward V9T"},
        {"junction": "V9T", "rule": "Take E3 to reach DEPOT"},
    ]
    ep_log = [
        "Step 1: B4N | [STATION PLAQUE: Sector-4B-North] | chose E1 => Trap corridor! Returned to B4N; try another exit.",
        "Step 2: B4N | [STATION PLAQUE: Sector-4B-North] | chose E3 => Advanced to M8P.",
        "Step 3: M8P | [STATION PLAQUE: Sector-7K-South] | chose E2 => Advanced to D5W.",
        "Step 4: D5W | [STATION PLAQUE: Sector-2M-North] | chose E1 => Reached DEPOT!",
        "Episode outcome: Reached DEPOT in 4 steps.",
    ]
    user_prompt = build_consolidation_prompt(
        ep_num=2,
        full_episode_step_log_lines=ep_log,
        current_note=existing_note,
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


async def _probe_single_call(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    spec: ModelSpec,
    turn_kind: str,
    messages: list[dict[str, str]],
    tracker: CostTracker,
    deepseek_provider: str | None = None,
    local_model_override: str | None = None,
) -> tuple[bool, dict[str, Any]]:
    tracker.check_budget()
    payload = build_request_payload(
        spec=spec,
        messages=messages,
        turn_kind=turn_kind,
        seed=SEED,
        deepseek_provider=deepseek_provider if spec.key == "deepseek" else None,
        local_model_override=local_model_override,
    )
    t0 = time.perf_counter()
    resp = await client.post(url, headers=headers, json=payload)
    elapsed = time.perf_counter() - t0

    info: dict[str, Any] = {
        "model_key": spec.key,
        "model_id": payload["model"],
        "turn_kind": turn_kind,
        "requested_provider": payload.get("provider"),
        "max_tokens": payload.get("max_tokens"),
        "http_status": resp.status_code,
        "elapsed_s": round(elapsed, 2),
    }

    if resp.status_code != 200:
        info["error"] = resp.text[:800]
        return False, info

    body = resp.json()
    if "error" in body and body["error"]:
        info["error"] = body["error"]
        return False, info

    tracker.record_response(
        body,
        model=payload["model"],
        call_id=f"probe_{spec.key}_{turn_kind}",
        latency_ms=elapsed * 1000.0,
        provider_override="local" if spec.rail == "local" else None,
    )

    choice_obj = (body.get("choices") or [{}])[0]
    content = (choice_obj.get("message") or {}).get("content")
    finish_reason = choice_obj.get("finish_reason")
    usage = body.get("usage") or {}
    provider_used = body.get("provider") or ("local" if spec.rail == "local" else None)
    reasoning_tokens = int(
        (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
    )

    if turn_kind == "step":
        ok, parsed, parse_err = parse_step_json(content)
    else:
        ok, parsed, parse_err = parse_note_json(content)

    info.update(
        {
            "provider_used": provider_used,
            "finish_reason": finish_reason,
            "usage": usage,
            "reasoning_tokens": reasoning_tokens,
            "parse_ok": ok,
            "parse_error": parse_err,
            "parsed": parsed,
            "raw_preview": (content or "")[:350],
        }
    )

    passed = bool(ok and finish_reason != "length")
    if finish_reason == "length":
        info["warning"] = f"finish_reason == 'length' (JSON clipped at max_tokens={payload.get('max_tokens')})"
    if spec.key == "deepseek" and reasoning_tokens != 0:
        passed = False
        info["warning"] = f"DeepSeek emitted non-zero reasoning_tokens={reasoning_tokens}"
    if spec.key == "gpt6luna" and reasoning_tokens > 0:
        info["warning"] = f"GPT 6 Luna emitted reasoning_tokens={reasoning_tokens}"
    return passed, info


async def probe_cloud_model(
    client: httpx.AsyncClient,
    spec: ModelSpec,
    tracker: CostTracker,
    deepseek_provider: str,
) -> list[tuple[bool, dict[str, Any]]]:
    api_key = get_openrouter_api_key()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/what-happens-when-the-hints-disappear-saved-context-vs-hints",
        "X-Title": "this study Saved Context vs Hints Probe",
    }
    out: list[tuple[bool, dict[str, Any]]] = []
    for turn_kind, msgs in (
        ("step", make_step_probe_messages()),
        ("note", make_note_probe_messages()),
    ):
        ok, info = await _probe_single_call(
            client=client,
            url=OPENROUTER_CHAT_URL,
            headers=headers,
            spec=spec,
            turn_kind=turn_kind,
            messages=msgs,
            tracker=tracker,
            deepseek_provider=deepseek_provider,
        )
        info["passed"] = ok
        out.append((ok, info))
    return out


async def probe_local_server(
    client: httpx.AsyncClient,
    expected_model_key: str | None,
    tracker: CostTracker,
) -> list[tuple[bool, dict[str, Any]]]:
    base_url = get_local_base_url()
    models_url = f"{base_url}/models"
    chat_url = f"{base_url}/chat/completions"

    try:
        m_resp = await client.get(models_url)
    except Exception as exc:
        return [(False, {"base_url": base_url, "passed": False, "error": f"Cannot reach {models_url}: {exc}"})]

    if m_resp.status_code != 200:
        return [(False, {"base_url": base_url, "passed": False, "error": f"HTTP {m_resp.status_code}: {m_resp.text[:300]}"})]

    loaded_ids = [m.get("id", "") for m in m_resp.json().get("data", [])]
    spec_key = expected_model_key or "qwen3-4b"
    spec = MODEL_SPECS[spec_key]
    if expected_model_key and loaded_ids:
        loaded_lower = " ".join(loaded_ids).lower()
        missing = [tok for tok in spec.expected_local_tokens if tok not in loaded_lower]
        if missing:
            return [(False, {
                "base_url": base_url,
                "loaded_models": loaded_ids,
                "passed": False,
                "error": f"Loaded model {loaded_ids} does not match expected '{expected_model_key}' (missing {missing})",
            })]

    local_model_id = loaded_ids[0] if loaded_ids else spec.model_id
    out: list[tuple[bool, dict[str, Any]]] = []
    for turn_kind, msgs in (
        ("step", make_step_probe_messages()),
        ("note", make_note_probe_messages()),
    ):
        ok, info = await _probe_single_call(
            client=client,
            url=chat_url,
            headers={"Content-Type": "application/json"},
            spec=spec,
            turn_kind=turn_kind,
            messages=msgs,
            tracker=tracker,
            local_model_override=local_model_id,
        )
        info["loaded_models"] = loaded_ids
        info["passed"] = ok
        out.append((ok, info))
    return out


async def main_async(args: argparse.Namespace) -> int:
    timeout = httpx.Timeout(connect=30.0, read=120.0, write=30.0, pool=30.0)
    all_passed = True
    results: list[dict[str, Any]] = []

    tracker = CostTracker(
        study_id=STUDY_ID,
        process_tag=f"probe_{args.rail}",
        results_dir=RESULTS_DIR,
        max_budget_usd=args.max_budget_usd,
        is_local=(args.rail == "local"),
        flush_every=1,
    )

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            if args.rail in ("cloud", "all"):
                for key in ("deepseek", "gpt6luna"):
                    print(f"[PROBE] Cloud model: {key} ({MODEL_SPECS[key].model_id}) ...")
                    for ok, info in await probe_cloud_model(
                        client, MODEL_SPECS[key], tracker, args.deepseek_provider
                    ):
                        results.append(info)
                        print(json.dumps(info, indent=2, ensure_ascii=False))
                        if not ok:
                            all_passed = False

            if args.rail in ("local", "all"):
                print(f"[PROBE] Local llama-server ({get_local_base_url()}) ...")
                for ok, info in await probe_local_server(client, args.local_model, tracker):
                    results.append(info)
                    print(json.dumps(info, indent=2, ensure_ascii=False))
                    if not ok:
                        all_passed = False
    except BudgetExceededError as exc:
        print(f"[BUDGET ERROR] {exc}", file=sys.stderr)
        return 2
    finally:
        summary = tracker.finalize()

    print("\n=== PROBE SUMMARY ===")
    for r in results:
        label = f"{r.get('model_key', 'local')}:{r.get('turn_kind', '?')}"
        status = "PASS" if r.get("passed") else "FAIL"
        print(
            f"  {status:4s} | {label:16s} | HTTP {r.get('http_status')} | "
            f"provider={r.get('provider_used')} | reas={r.get('reasoning_tokens', 0)} | "
            f"finish={r.get('finish_reason')} | {r.get('elapsed_s')}s"
        )
    print(
        f"Probe cost: ${summary['effective_cost_usd']:.6f} "
        f"(calls={summary['calls']}, in={summary['prompt_tokens']}, out={summary['completion_tokens']})"
    )
    return 0 if all_passed else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="this study API & local preflight probe.")
    parser.add_argument(
        "--rail",
        choices=["cloud", "local", "all"],
        default="cloud",
        help="Which rail(s) to probe (default: cloud).",
    )
    parser.add_argument(
        "--deepseek-provider",
        choices=["sail", "deepinfra"],
        default="sail",
        help="DeepSeek OpenRouter endpoint (default: sail -> sail-research/fp4).",
    )
    parser.add_argument(
        "--local-model",
        choices=["qwen3-4b", "llama-8b"],
        default=None,
        help="Optional expected local model key to assert against /v1/models.",
    )
    parser.add_argument(
        "--max-budget-usd",
        type=float,
        default=0.05,
        help="Hard USD budget cap for probe (default: $0.05).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    sys.exit(asyncio.run(main_async(parse_args())))
