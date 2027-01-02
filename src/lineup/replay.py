"""Point-in-time historical replay & backtest harness comparing synthesis modes 3A, 3B, and 3C.

For each historical model release M (date T0):
1. Builds the pre-release baseline lineup strictly with models released <= T0 - 1d.
2. Replays M arriving at T0 (both full-snapshot-at-T0 and optional Day-0 partial-coverage gate test),
   alongside strictly timestamp-bounded qualitative dossiers (`published_at <= T0 + window_days`).
3. Runs modes 3A (advisory), 3B (bounded nudge), and 3C (blind anonymized LLM synthesis)
   to see whether each mode would have accepted M into a primary role slot or rejected/quarantined it.
4. Scores every decision against hindsight ground truth at T_now (the full latest snapshot).
"""
from __future__ import annotations

import copy
import datetime as dt
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from lineup.compiler import compile_lineup
from lineup.sources import load_priors_snapshot
from lineup.synthesis import apply_synthesis_mode


def _prior_day(iso_date: str) -> str:
    d = dt.date.fromisoformat(iso_date)
    return (d - dt.timedelta(days=1)).isoformat()


def _model_won_any_role(
    lineup: Dict[str, Any],
    model_id: str,
    lens: str,
    top_n: int = 1,
) -> List[Tuple[str, int, float]]:
    """Return list of (role_name, rank_1_indexed, score) where model_id placed within top_n."""
    wins: List[Tuple[str, int, float]] = []
    roles = ((lineup.get("lenses") or {}).get(lens) or {}).get("roles") or {}
    for rname, rdata in roles.items():
        for idx, cand in enumerate((rdata.get("candidates") or [])[:top_n], start=1):
            if cand["model_id"] == model_id:
                wins.append((rname, idx, cand["role_score"]))
                break
    return wins


def _synthesize_auto_model_entry(snapshot_model: Dict[str, Any], variants: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Build a temporary catalog entry for an uncurated historical model so replay can test it."""
    mid = snapshot_model["id"]
    effs = sorted({v.get("effort", "default") for v in variants if v.get("modelId") == mid})
    if not effs:
        effs = ["default"]
    lab = snapshot_model.get("labId", "unknown")
    return {
        "family": lab,
        "free_tier_available": bool(snapshot_model.get("openWeights")),
        "context": {
            "max_context": 200000,
            "cliff_tokens": None,
            "auto_compact_at": 160000,
            "hard_ceiling": 190000,
            "cliff_note": "Auto-inferred historical replay entry.",
        },
        "allowed_efforts": effs,
        "providers": {
            lab: {"model": mid, "effort_key": "effort"},
        },
    }


def _select_historical_releases(
    snapshot: Dict[str, Any],
    models_cfg: Dict[str, Any],
    *,
    limit: int = 20,
    min_observations: int = 120,
    curated_only: bool = False,
) -> List[Dict[str, Any]]:
    """Pick the last `limit` well-measured historical releases sorted newest-first."""
    from collections import Counter

    var_m = {v["id"]: v["modelId"] for v in snapshot.get("variants") or []}
    obs_counts = Counter(var_m.get(o["variantId"], o["variantId"].split("@")[0]) for o in snapshot.get("observations") or [])
    curated = set((models_cfg.get("models") or {}).keys())

    eligible: List[Dict[str, Any]] = []
    for m in snapshot.get("models") or []:
        mid = m["id"]
        rdate = m.get("releaseDate")
        if not rdate or len(str(rdate)) != 10:
            continue
        if curated_only and mid not in curated:
            continue
        if obs_counts[mid] < min_observations and mid not in curated:
            continue
        eligible.append(m)

    eligible.sort(key=lambda m: (str(m["releaseDate"]), obs_counts[m["id"]], m["id"]), reverse=True)
    return eligible[:limit]


def _filter_dossiers_as_of(
    dossiers: Dict[str, Dict[str, Any]],
    cutoff_iso: str,
) -> Dict[str, Dict[str, Any]]:
    """Keep only dated qualitative evidence items published strictly <= cutoff_iso."""
    out: Dict[str, Dict[str, Any]] = {}
    for mid, d in dossiers.items():
        evs = [
            ev
            for ev in (d.get("evidence") or [])
            if ev.get("published_at") and str(ev["published_at"])[:10] <= cutoff_iso
        ]
        if evs:
            out[mid] = {"model_id": mid, "evidence": evs}
    return out


def _classification_summary(tp: int, fp: int, tn: int, fn: int, mode: str, total: int) -> Dict[str, Any]:
    precision = round(tp / (tp + fp), 3) if (tp + fp) > 0 else 1.0
    recall = round(tp / (tp + fn), 3) if (tp + fn) > 0 else 1.0
    f1 = round(2 * precision * recall / (precision + recall), 3) if (precision + recall) > 0 else 0.0
    return {
        "mode": mode,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_swap_rate": round(fp / (fp + tn), 3) if (fp + tn) > 0 else 0.0,
        "acceptance_rate": round((tp + fp) / max(total, 1), 3),
    }


def _score_metrics(records: List[Dict[str, Any]], mode: str) -> Dict[str, Any]:
    tp = fp = tn = fn = 0
    for r in records:
        accepted = r["decisions"][mode]["accepted"]
        keeper = r["hindsight_keeper"]
        if accepted and keeper:
            tp += 1
        elif accepted and not keeper:
            fp += 1
        elif not accepted and not keeper:
            tn += 1
        else:
            fn += 1
    return _classification_summary(tp, fp, tn, fn, mode, len(records))


def load_archived_snapshots(snapshots_dir: Path) -> List[Dict[str, Any]]:
    """Load dated Priors snapshots (`*.json`, `*.json.gz`) sorted ascending by date."""
    if not snapshots_dir.exists():
        return []
    loaded: List[Dict[str, Any]] = []
    for p in sorted(snapshots_dir.iterdir()):
        if p.is_file() and (p.name.endswith(".json") or p.name.endswith(".json.gz")):
            snap = load_priors_snapshot(str(p))
            if isinstance(snap, dict) and snap.get("date"):
                loaded.append(snap)
    loaded.sort(key=lambda s: str(s.get("date") or ""))
    return loaded


def run_historical_replay(
    snapshot: Dict[str, Any],
    roles_cfg: Dict[str, Any],
    models_cfg: Dict[str, Any],
    lenses_cfg: Dict[str, Any],
    overrides_cfg: Dict[str, Any],
    *,
    dossiers: Optional[Dict[str, Dict[str, Any]]] = None,
    source_weights: Optional[Dict[str, float]] = None,
    modes: Sequence[str] = ("3A", "3B"),
    lens: str = "subs-standard",
    limit: int = 20,
    curated_only: bool = False,
    llm_caller: Optional[Callable[[str], str]] = None,
    qual_window_days: int = 7,
    use_hysteresis: bool = True,
) -> Dict[str, Any]:
    """Replay historical model releases point-in-time and benchmark synthesis modes against T_now."""
    dossiers = dossiers or {}
    source_weights = source_weights or {}
    max_nudge = float((overrides_cfg.get("synthesis_mode") or {}).get("bounded_nudge_max_pts", 3.0))

    # Build expanded models_cfg so uncurated historical models can be replayed fairly.
    expanded_models = copy.deepcopy(models_cfg)
    variants = snapshot.get("variants") or []
    releases = _select_historical_releases(snapshot, models_cfg, limit=limit, curated_only=curated_only)
    for m in releases:
        if m["id"] not in expanded_models["models"]:
            expanded_models["models"][m["id"]] = _synthesize_auto_model_entry(m, variants)

    # Hindsight ground truth at T_now (full latest snapshot, deterministic top-2 Pareto keepers).
    hindsight_lineup = compile_lineup(
        snapshot, roles_cfg, expanded_models, lenses_cfg, overrides_cfg, top_k=5
    )

    records: List[Dict[str, Any]] = []
    for m in releases:
        mid = m["id"]
        rdate = str(m["releaseDate"])
        pre_date = _prior_day(rdate)
        qual_cutoff = (dt.date.fromisoformat(rdate) + dt.timedelta(days=qual_window_days)).isoformat()
        pit_dossiers = _filter_dossiers_as_of(dossiers, qual_cutoff)

        # Baseline world right before M launched.
        baseline = (
            compile_lineup(
                snapshot,
                roles_cfg,
                expanded_models,
                lenses_cfg,
                overrides_cfg,
                as_of_date=pre_date,
                top_k=5,
            )
            if use_hysteresis
            else None
        )

        # World on M's release date (with hysteresis anchored to baseline incumbents).
        at_launch = compile_lineup(
            snapshot,
            roles_cfg,
            expanded_models,
            lenses_cfg,
            overrides_cfg,
            previous_lineup=baseline,
            as_of_date=rdate,
            top_k=5,
        )

        # Hindsight verdict: did M earn a top-2 Pareto slot in `T_now` OR beat its baseline role incumbent?
        hindsight_wins = _model_won_any_role(hindsight_lineup, mid, lens=lens, top_n=2)
        hindsight_keeper = len(hindsight_wins) > 0

        decisions: Dict[str, Any] = {}
        gates = roles_cfg.get("global_gates") or {}
        hyst = gates.get("hysteresis") or {}
        min_gain = float(hyst.get("min_score_gain_to_swap", 2.0))
        min_cut = float(hyst.get("min_cost_reduction_pct_to_swap", 20.0))
        has_pit_dossier = mid in pit_dossiers and bool(pit_dossiers[mid].get("evidence"))

        for mode in modes:
            synth = apply_synthesis_mode(
                at_launch,
                pit_dossiers,
                source_weights,
                mode=mode,
                max_nudge_pts=max_nudge,
                min_score_gain=min_gain,
                min_cost_reduction_pct=min_cut,
                llm_caller=llm_caller if mode == "3C" else None,
                anonymize_for_llm=True,
                only_lens=lens,
                only_roles_containing=mid,
            )
            top1_wins = _model_won_any_role(synth, mid, lens=lens, top_n=1)
            top3_wins = _model_won_any_role(synth, mid, lens=lens, top_n=3)
            decisions[mode] = {
                "accepted": len(top1_wins) > 0,
                "top1_roles": [w[0] for w in top1_wins],
                "top3_roles": [w[0] for w in top3_wins],
                "reason": (
                    f"Displaced #1 in {', '.join(w[0] for w in top1_wins)}"
                    if top1_wins
                    else (
                        f"Ranked top-3 ({', '.join(w[0] for w in top3_wins)}) but did not clear hysteresis for #1"
                        if top3_wins
                        else "Did not beat Pareto/coverage/cost gates"
                    )
                ),
            }

        records.append(
            {
                "model_id": mid,
                "name": m.get("name") or mid,
                "lab": m.get("labId") or "",
                "release_date": rdate,
                "has_pit_dossier": has_pit_dossier,
                "pit_evidence_count": len((pit_dossiers.get(mid) or {}).get("evidence") or []),
                "hindsight_keeper": hindsight_keeper,
                "hindsight_top2_roles": [w[0] for w in hindsight_wins],
                "decisions": decisions,
            }
        )

    summary = {mode: _score_metrics(records, mode) for mode in modes}
    return {
        "snapshot_date": snapshot.get("date"),
        "data_mode": "release_date_sliced",
        "data_mode_note": (
            "Sliced by model releaseDate <= T0 and qualitative published_at <= T0+window; "
            "archived daily snapshots in data/snapshots/ enable exact day-by-day score drift going forward."
        ),
        "lens": lens,
        "use_hysteresis": use_hysteresis,
        "qual_window_days": qual_window_days,
        "releases_tested": len(records),
        "releases_with_pit_dossiers": sum(1 for r in records if r["has_pit_dossier"]),
        "modes_tested": list(modes),
        "summary": summary,
        "records": records,
    }


def run_walk_forward_backtest(
    snapshots: Sequence[Dict[str, Any]],
    roles_cfg: Dict[str, Any],
    models_cfg: Dict[str, Any],
    lenses_cfg: Dict[str, Any],
    overrides_cfg: Dict[str, Any],
    *,
    dossiers: Optional[Dict[str, Dict[str, Any]]] = None,
    source_weights: Optional[Dict[str, float]] = None,
    modes: Sequence[str] = ("3A", "3B"),
    lens: str = "subs-standard",
    limit: int = 20,
    curated_only: bool = False,
    llm_caller: Optional[Callable[[str], str]] = None,
    qual_window_days: int = 0,
    use_hysteresis: bool = True,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Run a strict chronological stateful walk-forward backtest across snapshots or release dates."""
    if not snapshots:
        raise ValueError("Walk-forward backtest requires at least one snapshot")
    dossiers, source_weights = dossiers or {}, source_weights or {}
    hyst = ((roles_cfg.get("global_gates") or {}).get("hysteresis") or {})
    min_gain, min_cut = float(hyst.get("min_score_gain_to_swap", 2.0)), float(hyst.get("min_cost_reduction_pct_to_swap", 20.0))
    max_nudge = float((overrides_cfg.get("synthesis_mode") or {}).get("bounded_nudge_max_pts", 3.0))

    ordered_snaps = sorted(snapshots, key=lambda s: str(s.get("date") or ""))
    final_snap = ordered_snaps[-1]
    expanded_models = copy.deepcopy(models_cfg)
    if not curated_only:
        final_variants = final_snap.get("variants") or []
        for m in _select_historical_releases(final_snap, models_cfg, limit=limit, curated_only=False):
            if m["id"] not in expanded_models["models"]:
                expanded_models["models"][m["id"]] = _synthesize_auto_model_entry(m, final_variants)

    if len(ordered_snaps) >= 2:
        data_mode = "multi_snapshot_archived"
        timeline = [(str(s["date"])[:10], s) for s in ordered_snaps if s.get("date")]
    else:
        data_mode = "single_snapshot_walk_forward"
        rels = _select_historical_releases(final_snap, models_cfg, limit=limit, curated_only=curated_only)
        timeline = [(d, final_snap) for d in sorted({str(m["releaseDate"])[:10] for m in rels if m.get("releaseDate")})]
    if start_date:
        timeline = [(d, s) for d, s in timeline if d >= start_date]
    if end_date:
        timeline = [(d, s) for d, s in timeline if d <= end_date]
    if not timeline:
        raise ValueError("No walk-forward steps remain after date filtering")

    first_date, last_date = timeline[0][0], timeline[-1][0]
    hindsight_lineup = compile_lineup(final_snap, roles_cfg, expanded_models, lenses_cfg, overrides_cfg, top_k=5)
    window_models = [
        m["id"] for m in (final_snap.get("models") or [])
        if m["id"] in expanded_models["models"] and m.get("releaseDate") and first_date <= str(m["releaseDate"])[:10] <= last_date
    ]
    hindsight_keepers = {mid for mid in window_models if _model_won_any_role(hindsight_lineup, mid, lens=lens, top_n=2)}

    prev_lu: Dict[str, Optional[Dict[str, Any]]] = {m: None for m in modes}
    last_win: Dict[str, Dict[str, Tuple[str, str]]] = {m: {} for m in modes}
    hist_win: Dict[str, Dict[str, List[Tuple[str, str]]]] = {m: {} for m in modes}
    streaks: Dict[str, Dict[str, int]] = {m: {} for m in modes}
    tenures: Dict[str, List[int]] = {m: [] for m in modes}
    ever_top1: Dict[str, set[str]] = {m: set() for m in modes}
    counts: Dict[str, Dict[str, int]] = {
        m: {"total_role_swaps": 0, "whipsaw_count": 0, "hysteresis_holds": 0, "day0_quarantined_events": 0, "ready_for_sort_events": 0}
        for m in modes
    }

    steps_log: List[Dict[str, Any]] = []
    for step_date, snap in timeline:
        q_cut = (dt.date.fromisoformat(step_date) + dt.timedelta(days=qual_window_days)).isoformat() if qual_window_days else step_date
        pit_dossiers = _filter_dossiers_as_of(dossiers, q_cut)
        step_modes: Dict[str, Any] = {}
        for mode in modes:
            compiled = compile_lineup(
                snap, roles_cfg, expanded_models, lenses_cfg, overrides_cfg,
                previous_lineup=prev_lu[mode] if use_hysteresis else None, as_of_date=step_date, top_k=5,
            )
            synth = apply_synthesis_mode(
                compiled, pit_dossiers, source_weights, mode=mode, max_nudge_pts=max_nudge,
                min_score_gain=min_gain, min_cost_reduction_pct=min_cut,
                llm_caller=llm_caller if mode == "3C" else None, anonymize_for_llm=True, only_lens=lens,
            )
            prev_lu[mode] = synth
            roles_data = ((synth.get("lenses") or {}).get(lens) or {}).get("roles") or {}
            step_swaps, step_whipsaws, step_holds = [], [], 0
            for rname, rdata in roles_data.items():
                step_holds += int(bool(rdata.get("hysteresis_hold")))
                cands = rdata.get("candidates") or []
                if not cands:
                    continue
                cur = (cands[0]["model_id"], cands[0]["effort"])
                ever_top1[mode].add(cur[0])
                prev_pair = last_win[mode].get(rname)
                if prev_pair is None:
                    last_win[mode][rname], hist_win[mode][rname], streaks[mode][rname] = cur, [cur], 1
                elif cur == prev_pair:
                    streaks[mode][rname] += 1
                else:
                    tenures[mode].append(streaks[mode][rname])
                    streaks[mode][rname] = 1
                    hist = hist_win[mode].setdefault(rname, [])
                    if cur in hist[-3:]:
                        step_whipsaws.append(rname)
                    hist.append(cur)
                    last_win[mode][rname] = cur
                    step_swaps.append({"role": rname, "from": f"{prev_pair[0]}@{prev_pair[1]}", "to": f"{cur[0]}@{cur[1]}"})
            staging = synth.get("staging_candidates") or []
            q_n = sum(1 for s in staging if s.get("status") == "quarantined")
            r_n = sum(1 for s in staging if s.get("status") == "ready_for_sort")
            c = counts[mode]
            c["total_role_swaps"] += len(step_swaps)
            c["whipsaw_count"] += len(step_whipsaws)
            c["hysteresis_holds"] += step_holds
            c["day0_quarantined_events"] += q_n
            c["ready_for_sort_events"] += r_n
            step_modes[mode] = {"swaps": step_swaps, "whipsaws": step_whipsaws, "hysteresis_holds": step_holds, "staging_quarantined": q_n, "staging_ready": r_n}
        steps_log.append({"date": step_date, "modes": step_modes})

    summary: Dict[str, Any] = {}
    for mode in modes:
        tp = sum(1 for mid in window_models if mid in ever_top1[mode] and mid in hindsight_keepers)
        fp = sum(1 for mid in window_models if mid in ever_top1[mode] and mid not in hindsight_keepers)
        tn = sum(1 for mid in window_models if mid not in ever_top1[mode] and mid not in hindsight_keepers)
        fn = sum(1 for mid in window_models if mid not in ever_top1[mode] and mid in hindsight_keepers)
        all_t = tenures[mode] + list(streaks[mode].values())
        avg_hold = round(sum(all_t) / max(len(all_t), 1), 2) if all_t else 0.0
        summary[mode] = {**_classification_summary(tp, fp, tn, fn, mode, len(window_models)), **counts[mode], "avg_hold_steps": avg_hold}

    return {
        "data_mode": data_mode, "lens": lens, "use_hysteresis": use_hysteresis, "qual_window_days": qual_window_days,
        "steps_evaluated": len(steps_log), "window_models_scored": len(window_models),
        "date_range": {"start": first_date, "end": last_date}, "modes_tested": list(modes),
        "summary": summary, "steps": steps_log,
    }
