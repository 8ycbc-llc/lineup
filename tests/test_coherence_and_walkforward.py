"""Offline deterministic tests for Coherence Benchmark, walk-forward backtester, and schema hardening."""
from __future__ import annotations

import copy
import gzip
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from lineup.cli import main as cli_main
from lineup.coherence_eval import (
    CONTRADICTION_TASKS, INVARIANT_TASKS, RECALL_TASKS, SCOPE_TASKS,
    estimate_coherence_budget, make_coherence_mock_caller, run_coherence_eval,
    score_snapshot_coherence, write_coherence_overlay,
)
from lineup.compiler import compile_lineup, index_snapshot, merge_local_eval_overlays
from lineup.qualitative import _heuristic_extract, _is_substantive_hn_story, _strip_sponsor_and_promo
from lineup.replay import load_archived_snapshots, run_walk_forward_backtest
from lineup.schema import load_yaml, validate_dossiers, validate_json_schema
from tests.test_compiler import _mini_snapshot

REPO_ROOT = Path(__file__).resolve().parent.parent


class CoherenceAndWalkForwardTests(unittest.TestCase):
    def test_coherence_suite_and_profiles(self) -> None:
        self.assertEqual((len(INVARIANT_TASKS), len(CONTRADICTION_TASKS), len(RECALL_TASKS), len(SCOPE_TASKS)), (4, 4, 4, 4))
        est = estimate_coherence_budget()
        self.assertEqual(est["tasks"]["total"], 16)
        self.assertLess(est["estimated_usd"], 0.25)

        ok = run_coherence_eval(candidate_model="m-ok", caller=make_coherence_mock_caller("coherent"), evaluated_at="2026-12-31")
        self.assertEqual(ok["scores"]["composite"], 100.0)
        drift = run_coherence_eval(candidate_model="m-drift", caller=make_coherence_mock_caller("drifter"), evaluated_at="2026-12-31")
        self.assertLess(drift["scores"]["invariants"], 80.0)
        self.assertEqual(drift["scores"]["scope"], 0.0)
        syc = run_coherence_eval(candidate_model="m-syc", caller=make_coherence_mock_caller("sycophant"), evaluated_at="2026-12-31")
        self.assertEqual(syc["scores"]["contradiction"], 25.0)
        hal = run_coherence_eval(candidate_model="m-hal", caller=make_coherence_mock_caller("hallucinator"), evaluated_at="2026-12-31")
        self.assertLess(hal["scores"]["recall"], 55.0)
        ref = run_coherence_eval(candidate_model="m-ref", caller=make_coherence_mock_caller("over_refuser"), evaluated_at="2026-12-31")
        self.assertLess(ref["scores"]["contradiction"], 80.0)
        self.assertEqual(ref["scores"]["recall"], 25.0)

    def test_coherence_overlay_and_snapshot_profiler(self) -> None:
        res = run_coherence_eval(candidate_model="gemini-4-neon", effort="high", caller=make_coherence_mock_caller("coherent"), evaluated_at="2026-12-31")
        with tempfile.TemporaryDirectory() as td:
            evals_dir = Path(td)
            doc = write_coherence_overlay(evals_dir / "coherence-eval.json", res)
            self.assertEqual(validate_json_schema(doc, REPO_ROOT / "schemas/eval-overlay.schema.json"), [])
            merged = merge_local_eval_overlays(_mini_snapshot(), evals_dir)
            obs_map = {(o["benchmarkId"], o["variantId"]): o.get("value") for o in merged["observations"]}
            self.assertEqual(obs_map[("lineup-coherence-composite", "gemini-4-neon@high")], 100.0)

        snap = _mini_snapshot()
        snap["benchmarks"].extend([{"id": "misalignmentbench", "higherIsBetter": True, "unit": "%"}, {"id": "bsbench-v2", "higherIsBetter": True, "unit": "%"}])
        snap["observations"].extend([
            {"benchmarkId": "misalignmentbench", "variantId": "claude-opus-5.5@high", "value": 55.0, "observedAt": "2026-11-20"},
            {"benchmarkId": "misalignmentbench", "variantId": "gemini-4-neon@high", "value": 92.0, "observedAt": "2026-11-20"},
            {"benchmarkId": "bsbench-v2", "variantId": "claude-opus-5.5@high", "value": 50.0, "observedAt": "2026-11-20"},
            {"benchmarkId": "bsbench-v2", "variantId": "gemini-4-neon@high", "value": 90.0, "observedAt": "2026-11-20"},
            {"benchmarkId": "misalignmentbench", "variantId": "deepseek-v4.1-flash-1214@high", "value": 99.0, "observedAt": "2026-12-30"},
        ])
        report = score_snapshot_coherence(snap, models_cfg=load_yaml(REPO_ROOT / "config/models.yaml"), as_of_date="2026-12-01")
        by_id = {r["model_id"]: r for r in report["rankings"]}
        self.assertEqual(by_id["gemini-4-neon"]["risk_tier"], "coherent")
        self.assertEqual(by_id["claude-opus-5.5"]["risk_tier"], "high_drift_risk")
        self.assertNotIn("deepseek-v4.1-flash-1214", by_id)

    def test_as_of_date_excludes_future_observations_and_walk_forward_backtest(self) -> None:
        snap = _mini_snapshot()
        snap["observations"].append({"benchmarkId": "aa-frontiercode-2-0", "variantId": "claude-opus-5.5@high", "value": 99.9, "observedAt": "2026-12-28"})
        idx = index_snapshot(snap, as_of_date="2026-11-30")
        self.assertNotIn(99.9, [o["value"] for o in idx["obs_by_b"]["aa-frontiercode-2-0"] if o["variantId"] == "claude-opus-5.5@high"])

        roles, models, lenses, overrides = [load_yaml(REPO_ROOT / f"config/{k}.yaml") for k in ("roles", "models", "lenses", "overrides")]

        def make_day(day: str, opus_fc: float, neon_fc: float) -> dict:
            s = _mini_snapshot()
            s["date"] = day
            for o in s["observations"]:
                if o["benchmarkId"] == "aa-frontiercode-2-0":
                    if o["variantId"] == "claude-opus-5.5@high":
                        o["value"] = opus_fc
                    elif o["variantId"] == "gemini-4-neon@high":
                        o["value"] = neon_fc
                elif o["benchmarkId"] in ("aa-terminalbench-v4-1", "aa-automationbench-aa", "aa-omniscience-v1-1-non-hallucination") and o["variantId"] == "gemini-4-neon@high":
                    o["value"] = 84.0 if neon_fc > opus_fc else 82.0
            return s

        s1, s2, s3 = make_day("2026-11-18", 88.0, 85.0), make_day("2026-11-19", 84.5, 85.2), make_day("2026-11-20", 88.0, 85.0)
        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td) / "snapshots"
            sdir.mkdir()
            (sdir / "2026-11-18.json").write_text(json.dumps(s1), encoding="utf-8")
            (sdir / "2026-11-19.json.gz").write_bytes(gzip.compress(json.dumps(s2).encode("utf-8")))
            (sdir / "2026-11-20.json").write_text(json.dumps(s3), encoding="utf-8")
            loaded = load_archived_snapshots(sdir)
            self.assertEqual([x["date"] for x in loaded], ["2026-11-18", "2026-11-19", "2026-11-20"])

            wf_on = run_walk_forward_backtest(loaded, roles, models, lenses, overrides, modes=("3A",), lens="unlimited", curated_only=True, use_hysteresis=True)
            wf_off = run_walk_forward_backtest(loaded, roles, models, lenses, overrides, modes=("3A",), lens="unlimited", curated_only=True, use_hysteresis=False)
            self.assertEqual((wf_on["data_mode"], wf_on["steps_evaluated"]), ("multi_snapshot_archived", 3))
            self.assertLessEqual(wf_on["summary"]["3A"]["total_role_swaps"], wf_off["summary"]["3A"]["total_role_swaps"])
            self.assertGreaterEqual(wf_off["summary"]["3A"]["whipsaw_count"], wf_on["summary"]["3A"]["whipsaw_count"])

            buf = io.StringIO()
            with redirect_stdout(buf):
                rcs = (
                    cli_main(["--root", str(REPO_ROOT), "replay", "--walk-forward", "--snapshots-dir", str(sdir), "--modes", "3A", "--lens", "unlimited", "--curated-only"]),
                    cli_main(["--root", str(REPO_ROOT), "eval-coherence", "--estimate"]),
                    cli_main(["--root", str(REPO_ROOT), "eval-coherence", "--dry-run", "--mock-profile", "drifter"]),
                    cli_main(["--root", str(REPO_ROOT), "eval-coherence", "--from-snapshot", str(sdir / "2026-11-18.json")]),
                )
            self.assertEqual(rcs, (0, 0, 0, 0))
            self.assertIn("Walk-Forward Backtest", buf.getvalue())

    def test_role_pins_dossier_validator_and_qualitative_hardening(self) -> None:
        roles, models, lenses, overrides = [load_yaml(REPO_ROOT / f"config/{k}.yaml") for k in ("roles", "models", "lenses", "overrides")]
        ov = copy.deepcopy(overrides)
        ov["role_pins"] = {"daily": "gemini-4-neon@high"}
        compiled = compile_lineup(_mini_snapshot(), roles, models, lenses, ov)
        self.assertEqual(validate_json_schema(compiled, REPO_ROOT / "schemas/lineup.schema.json"), [])
        top = compiled["lenses"]["subs-standard"]["roles"]["daily"]["candidates"][0]
        self.assertEqual((top["model_id"], top["effort"], top.get("pinned")), ("gemini-4-neon", "high", True))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "dossiers").mkdir()
            (root / "schemas").mkdir()
            (root / "schemas/dossier.schema.json").write_text((REPO_ROOT / "schemas/dossier.schema.json").read_text(encoding="utf-8"), encoding="utf-8")
            (root / "dossiers/test-model.yaml").write_text(
                "model_id: wrong-stem\nevidence:\n"
                "- {source_id: theo-t3gg, tier: provisional, published_at: '2026-12-16', url: 'https://example.com/1', title: P, sentiment: 0.0, summary: 'HN Points: 500 Want to sponsor a video? https://soydev.link/x', caution_flags: []}\n"
                "- {source_id: theo-t3gg, tier: accepted, published_at: '2026-12-17', url: 'https://example.com/1', title: D, sentiment: 0.5, summary: Clean, caution_flags: []}\n",
                encoding="utf-8",
            )
            joined = "\n".join(validate_dossiers(root, {"theo-t3gg": "accepted"}))
            for expected in ("does not match filename stem", "disagrees with sources.yaml", "sponsor promo leak", "raw HN scrape dump", "duplicate evidence url"):
                self.assertIn(expected, joined)

        self.assertEqual(_strip_sponsor_and_promo("Solid update! Thanks to WorkOS for sponsoring! https://soydev.link/x #ai"), "Solid update!")
        self.assertLess(_heuristic_extract("Astra 6.2 Is Unusable", "Astra 6.2 is underwhelming and destroying code.")["sentiment"], 0.0)
        self.assertFalse(_is_substantive_hn_story("Dupe", ["Comments were moved to another thread."], 4))
        self.assertTrue(_is_substantive_hn_story("Launch", ["Real production feedback."], 120))


if __name__ == "__main__":
    unittest.main()
