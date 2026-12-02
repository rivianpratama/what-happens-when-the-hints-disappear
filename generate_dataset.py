#!/usr/bin/env python3
"""Procedural dataset generator + 100.0% Python oracle sufficiency verifier for this study.

Generates `dataset.json` with fixed SEED = 202604 (byte-identical across reruns):
  - 30 randomized maps, each with 6 decision junctions in 3 layers:
      Layer 1: {J1, J2} -> Layer 2: {J3, J4} -> Layer 3: {J5, J6} -> DEPOT
  - 3 corridors per junction (E1, E2, E3): 1 optimal exit advancing toward DEPOT, 2 traps
  - Fresh globally unique 3-character alphanumeric junction codes (zero contamination)
  - Exact length-matched (33-char) neutral station plaques vs. on-screen hints
  - 4 Practice episodes starting from (J1, J2, J1, J2) visiting all 6 junctions twice
  - 4 Forked Test routes starting from (J1, J2, J3, J4) with pre-shuffled exit display orders
  - Automated Python oracle verification proving 100.0% 6-entry note sufficiency on all 30 maps.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from typing import Any

from common import (
    DATASET_PATH,
    MAX_NOTE_ENTRIES,
    MAX_PRACTICE_STEPS,
    NUM_MAPS,
    NUM_PRACTICE_EPISODES,
    NUM_TEST_ROUTES,
    SEED,
    VALID_EXITS,
    format_interface_cue,
    score_oracle_note_coverage,
)

# Unambiguous uppercase letters & digits (excludes I, O, 0, 1 to eliminate OCR/token ambiguity)
CODE_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"
CODE_DIGITS = "23456789"
PLAQUE_DIRS = ("North", "South")

# Fixed 2-branch 3-layer recombinatorial DAG:
#   J1 -> J3 -> J5 -> DEPOT
#   J2 -> J4 -> J6 -> DEPOT
SLOT_SPEC: list[tuple[str, int, str]] = [
    ("J1", 1, "J3"),
    ("J2", 1, "J4"),
    ("J3", 2, "J5"),
    ("J4", 2, "J6"),
    ("J5", 3, "DEPOT"),
    ("J6", 3, "DEPOT"),
]

PRACTICE_START_SLOTS: tuple[str, ...] = ("J1", "J2", "J1", "J2")
TEST_START_SLOTS: tuple[str, ...] = ("J1", "J2", "J3", "J4")


def _sample_unique_code(rng: random.Random, used_codes: set[str]) -> str:
    while True:
        code = (
            rng.choice(CODE_LETTERS)
            + rng.choice(CODE_DIGITS)
            + rng.choice(CODE_LETTERS)
        )
        if code not in used_codes:
            used_codes.add(code)
            return code


def _sample_station_plaque(rng: random.Random, used_plaques: set[str]) -> str:
    while True:
        digit = rng.choice(CODE_DIGITS)
        letter = rng.choice(CODE_LETTERS)
        direction = rng.choice(PLAQUE_DIRS)
        plaque = f"[STATION PLAQUE: Sector-{digit}{letter}-{direction}]"
        assert len(plaque) == 33, f"Plaque length mismatch: {plaque!r} ({len(plaque)})"
        if plaque not in used_plaques:
            used_plaques.add(plaque)
            return plaque


def _shuffled_exits(rng: random.Random) -> list[str]:
    exits = list(VALID_EXITS)
    rng.shuffle(exits)
    return exits


def build_dataset(seed: int = SEED, num_maps: int = NUM_MAPS) -> dict[str, Any]:
    rng = random.Random(seed)
    used_codes: set[str] = set()
    maps: list[dict[str, Any]] = []

    for idx in range(num_maps):
        map_id = f"map_{idx + 1:02d}"
        map_seed = seed + idx * 1009
        used_plaques_in_map: set[str] = set()

        slot_to_code: dict[str, str] = {}
        for slot, _layer, _next_slot in SLOT_SPEC:
            slot_to_code[slot] = _sample_unique_code(rng, used_codes)

        junctions: list[dict[str, Any]] = []
        for slot, layer, next_slot in SLOT_SPEC:
            code = slot_to_code[slot]
            next_code = "DEPOT" if next_slot == "DEPOT" else slot_to_code[next_slot]
            opt_exit = rng.choice(VALID_EXITS)
            trap_exits = [e for e in VALID_EXITS if e != opt_exit]
            plaque = _sample_station_plaque(rng, used_plaques_in_map)

            # Verify exact character-length matching between screen hint and station plaque
            hint_str = f"[SCREEN HINT: Optimal exit -> {opt_exit}]"
            assert len(hint_str) == len(plaque) == 33, (
                f"Length mismatch: hint={len(hint_str)} vs plaque={len(plaque)}"
            )

            junctions.append(
                {
                    "slot": slot,
                    "layer": layer,
                    "code": code,
                    "optimal_exit": opt_exit,
                    "trap_exits": trap_exits,
                    "next_node": next_code,
                    "station_plaque": plaque,
                }
            )

        practice_episodes: list[dict[str, Any]] = []
        for ep_idx, start_slot in enumerate(PRACTICE_START_SLOTS, start=1):
            step_exit_orders = [_shuffled_exits(rng) for _ in range(MAX_PRACTICE_STEPS)]
            practice_episodes.append(
                {
                    "episode_num": ep_idx,
                    "start_slot": start_slot,
                    "start_code": slot_to_code[start_slot],
                    "max_steps": MAX_PRACTICE_STEPS,
                    "step_exit_orders": step_exit_orders,
                }
            )

        test_routes: list[dict[str, Any]] = []
        by_code = {j["code"]: j for j in junctions}
        for r_idx, start_slot in enumerate(TEST_START_SLOTS, start=1):
            start_code = slot_to_code[start_slot]
            # Trace exact optimal path to DEPOT
            path_codes: list[str] = []
            cur = start_code
            while cur != "DEPOT":
                path_codes.append(cur)
                cur = by_code[cur]["next_node"]
            step_exit_orders = [_shuffled_exits(rng) for _ in range(len(path_codes))]
            test_routes.append(
                {
                    "route_num": r_idx,
                    "start_slot": start_slot,
                    "start_layer": by_code[start_code]["layer"],
                    "start_code": start_code,
                    "optimal_hops": len(path_codes),
                    "optimal_path_codes": path_codes,
                    "step_exit_orders": step_exit_orders,
                }
            )

        maps.append(
            {
                "map_idx": idx,
                "map_id": map_id,
                "map_seed": map_seed,
                "junctions": junctions,
                "practice_episodes": practice_episodes,
                "test_routes": test_routes,
            }
        )

    return {
        "study_id": "what-happens-when-the-hints-disappear",
        "seed": seed,
        "num_maps": num_maps,
        "num_junctions_per_map": len(SLOT_SPEC),
        "num_practice_episodes": NUM_PRACTICE_EPISODES,
        "max_practice_steps": MAX_PRACTICE_STEPS,
        "num_test_routes": NUM_TEST_ROUTES,
        "max_note_entries": MAX_NOTE_ENTRIES,
        "analytical_random_walk_3hop": round((1 / 3) ** 3, 6),
        "analytical_random_walk_4route_mean": round((((1 / 3) ** 3) * 2 + ((1 / 3) ** 2) * 2) / 4, 6),
        "maps": maps,
    }


def verify_oracle_sufficiency(dataset: dict[str, Any]) -> dict[str, Any]:
    """Run automated Python oracle assertions proving 100.0% 6-entry note sufficiency."""
    maps = dataset["maps"]
    assert len(maps) == NUM_MAPS, f"Expected {NUM_MAPS} maps, got {len(maps)}"

    exit_counter: Counter[str] = Counter()
    all_codes: set[str] = set()
    total_test_routes = 0
    oracle_test_successes = 0
    neutral_oracle_full_exposure_maps = 0
    hint_oracle_full_exposure_maps = 0

    for m in maps:
        by_code = {j["code"]: j for j in m["junctions"]}
        assert len(by_code) == 6, f"{m['map_id']}: expected 6 unique junctions"
        for j in m["junctions"]:
            assert j["code"] not in all_codes, f"Duplicate code across dataset: {j['code']}"
            all_codes.add(j["code"])
            exit_counter[j["optimal_exit"]] += 1
            assert len(format_interface_cue(j, True)) == len(format_interface_cue(j, False)) == 33

        # 1. Verify Hint-Practice Oracle visits all 6 junctions & learns all 6 optimal exits
        hint_observed: dict[str, str] = {}
        for ep in m["practice_episodes"]:
            cur = ep["start_code"]
            steps = 0
            while cur != "DEPOT" and steps < ep["max_steps"]:
                j = by_code[cur]
                chosen = j["optimal_exit"]
                hint_observed[cur] = chosen
                cur = j["next_node"]
                steps += 1
            assert cur == "DEPOT", f"{m['map_id']} hint oracle failed ep {ep['episode_num']}"
        assert len(hint_observed) == 6, f"{m['map_id']}: hint oracle visited {len(hint_observed)}/6"
        hint_oracle_full_exposure_maps += 1

        # 2. Verify Neutral-Practice Oracle (no-repeat trial-and-error with end-of-episode note consolidation)
        #    also discovers 100% of all 6 optimal exits across the 4 practice episodes!
        neutral_note: dict[str, str] = {}
        for ep in m["practice_episodes"]:
            cur = ep["start_code"]
            steps = 0
            tried_at_node: dict[str, set[str]] = {}
            discovered_in_ep: dict[str, str] = {}
            while cur != "DEPOT" and steps < ep["max_steps"]:
                j = by_code[cur]
                if cur in neutral_note:
                    chosen = neutral_note[cur]
                else:
                    tried = tried_at_node.setdefault(cur, set())
                    candidates = [e for e in ep["step_exit_orders"][steps] if e not in tried]
                    chosen = candidates[0]
                    tried.add(chosen)
                steps += 1
                if chosen == j["optimal_exit"]:
                    discovered_in_ep[cur] = chosen
                    cur = j["next_node"]
            # End-of-episode note consolidation
            neutral_note.update(discovered_in_ep)
        assert len(neutral_note) == 6, (
            f"{m['map_id']}: neutral rational oracle discovered {len(neutral_note)}/6 junctions"
        )
        neutral_oracle_full_exposure_maps += 1

        # 3. Verify 6-entry note achieves 100.0% success on ALL 4 Bare Test Routes (zero bounce-back)
        oracle_note = [
            {"junction": j["code"], "rule": f"Take {j['optimal_exit']} toward {j['next_node']}"}
            for j in m["junctions"]
        ]
        assert len(oracle_note) <= MAX_NOTE_ENTRIES
        cov = score_oracle_note_coverage(oracle_note, m)
        assert cov["coverage_rate"] == 1.0, f"{m['map_id']}: oracle coverage != 1.0: {cov}"

        note_lookup = {entry["junction"]: entry["rule"].split()[1] for entry in oracle_note}
        for route in m["test_routes"]:
            total_test_routes += 1
            cur = route["start_code"]
            for step_idx in range(route["optimal_hops"]):
                j = by_code[cur]
                avail = route["step_exit_orders"][step_idx]
                assert set(avail) == set(VALID_EXITS)
                chosen = note_lookup[cur]
                assert chosen == j["optimal_exit"], (
                    f"{m['map_id']} route {route['route_num']}: oracle picked wrong exit"
                )
                cur = j["next_node"]
            assert cur == "DEPOT", f"{m['map_id']} route {route['route_num']}: did not reach DEPOT"
            oracle_test_successes += 1

    assert oracle_test_successes == total_test_routes == NUM_MAPS * NUM_TEST_ROUTES

    return {
        "num_maps": len(maps),
        "unique_junction_codes": len(all_codes),
        "optimal_exit_distribution": dict(sorted(exit_counter.items())),
        "hint_oracle_full_exposure_maps": hint_oracle_full_exposure_maps,
        "neutral_oracle_full_exposure_maps": neutral_oracle_full_exposure_maps,
        "oracle_test_routes_passed": oracle_test_successes,
        "oracle_test_routes_total": total_test_routes,
        "oracle_test_success_rate": oracle_test_successes / total_test_routes,
    }


def main() -> None:
    dataset = build_dataset(SEED, NUM_MAPS)
    report = verify_oracle_sufficiency(dataset)

    # Verify byte-identical determinism across a second generation pass
    dataset_check = build_dataset(SEED, NUM_MAPS)
    payload_a = json.dumps(dataset, indent=2, ensure_ascii=False) + "\n"
    payload_b = json.dumps(dataset_check, indent=2, ensure_ascii=False) + "\n"
    assert payload_a == payload_b, "Determinism check failed: dataset is not byte-identical!"

    DATASET_PATH.write_text(payload_a, encoding="utf-8")
    digest = hashlib.sha256(payload_a.encode("utf-8")).hexdigest()

    print(f"Wrote {DATASET_PATH}")
    print(f"SHA-256: {digest}")
    print("Oracle Verification Report:")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
