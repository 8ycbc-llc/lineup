"""Schema and cross-reference validation for Lineup configs and compiled artifacts."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List

import jsonschema
import yaml

from lineup.compiler import EFFORT_RANK
from lineup.design_replay import validate_experiment
from lineup.readme_gen import ROLE_SUBTITLES

VALID_EFFORTS = set(EFFORT_RANK) | {"default"}
VALID_LENS_MODES = {"api_raw", "free_only", "subscription_multipliers", "cost_blind", "speed_first"}
DOSSIER_SLOP_PATTERNS = (
    (re.compile(r"soydev\.link|want to sponsor a video", re.I), "sponsor promo leak in summary"),
    (re.compile(r"\bHN Points:\s*\d+", re.I), "raw HN scrape dump in summary"),
)


def load_yaml(path: Path) -> Dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected YAML mapping")
    return data


def load_json(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected JSON object")
    return data


def validate_json_schema(instance: Dict[str, Any], schema_path: Path) -> List[str]:
    schema = load_json(schema_path)
    validator = jsonschema.Draft202012Validator(schema)
    errors = []
    for err in sorted(validator.iter_errors(instance), key=lambda e: list(e.path)):
        loc = ".".join(str(p) for p in err.path) or "<root>"
        errors.append(f"{schema_path.name} @ {loc}: {err.message}")
    return errors


def _index_sources(sources: Dict[str, Any]) -> tuple[Dict[str, str], List[str]]:
    source_tiers: Dict[str, str] = {}
    errors: List[str] = []
    for tier_name, tier_data in (sources.get("tiers") or {}).items():
        for bucket in ("quantitative", "qualitative"):
            for src in tier_data.get(bucket) or []:
                sid = src.get("id")
                if sid in source_tiers:
                    errors.append(f"config/sources.yaml: duplicate source id {sid!r}")
                elif sid:
                    source_tiers[sid] = tier_name
    return source_tiers, errors


def validate_dossiers(repo_root: Path, source_tiers: Dict[str, str]) -> List[str]:
    """Validate dossiers/*.yaml against dossier.schema.json and source registry invariants."""
    errors: List[str] = []
    ddir, schema_path = repo_root / "dossiers", repo_root / "schemas/dossier.schema.json"
    if not ddir.exists():
        return errors
    for path in sorted(ddir.glob("*.yaml")):
        try:
            doc = load_yaml(path)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{path.name}: {exc}")
            continue
        if schema_path.exists():
            errors.extend(f"dossiers/{path.name}: {e}" for e in validate_json_schema(doc, schema_path))
        if doc.get("model_id") != path.stem:
            errors.append(f"dossiers/{path.name}: model_id {doc.get('model_id')!r} does not match filename stem {path.stem!r}")
        seen_urls: set[str] = set()
        for idx, ev in enumerate(doc.get("evidence") or []):
            if not isinstance(ev, dict):
                continue
            sid, tier, url, summary = ev.get("source_id"), ev.get("tier"), str(ev.get("url") or ""), str(ev.get("summary") or "")
            if sid and source_tiers:
                if sid not in source_tiers:
                    errors.append(f"dossiers/{path.name}[{idx}]: unknown source_id {sid!r}")
                elif tier and source_tiers[sid] != tier:
                    errors.append(f"dossiers/{path.name}[{idx}]: tier {tier!r} disagrees with sources.yaml ({source_tiers[sid]!r}) for {sid!r}")
            if url:
                if url in seen_urls:
                    errors.append(f"dossiers/{path.name}[{idx}]: duplicate evidence url {url!r}")
                seen_urls.add(url)
            if "\u2014" in summary:
                errors.append(f"dossiers/{path.name}[{idx}]: summary contains an em dash")
            for pat, reason in DOSSIER_SLOP_PATTERNS:
                if pat.search(summary):
                    errors.append(f"dossiers/{path.name}[{idx}]: {reason}")
    return errors


def validate_repo_configs(repo_root: Path) -> List[str]:
    errors: List[str] = []
    roles = load_yaml(repo_root / "config/roles.yaml")
    models = load_yaml(repo_root / "config/models.yaml")
    lenses = load_yaml(repo_root / "config/lenses.yaml")
    sources = load_yaml(repo_root / "config/sources.yaml")
    overrides = load_yaml(repo_root / "config/overrides.yaml")

    errors.extend(validate_json_schema(sources, repo_root / "schemas/sources.schema.json"))
    source_tiers, dup_src_errs = _index_sources(sources)
    errors.extend(dup_src_errs)
    try:
        validate_experiment(load_yaml(repo_root / "config/design-replay.yaml"), roles, sources)
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(f"config/design-replay.yaml: {exc}")

    fm_path = repo_root / "config/failure-modes.yaml"
    if fm_path.exists():
        failure_modes = load_yaml(fm_path)
        errors.extend(validate_json_schema(failure_modes, repo_root / "schemas/failure-modes.schema.json"))

    role_map = roles.get("roles") or {}
    if not role_map:
        errors.append("config/roles.yaml: missing roles")
    lens_map = lenses.get("lenses") or {}
    if not lens_map:
        errors.append("config/lenses.yaml: missing lenses")

    for rname, rspec in role_map.items():
        if rspec.get("layer") not in {"A", "B"}:
            errors.append(f"config/roles.yaml: role {rname!r} layer must be 'A' or 'B'")
        if rname not in ROLE_SUBTITLES:
            errors.append(f"config/roles.yaml: role {rname!r} missing short label in ROLE_SUBTITLES")
        weights = rspec.get("weights") or {}
        if not weights or any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or float(v) <= 0 for v in weights.values()):
            errors.append(f"config/roles.yaml: role {rname!r} weights must be non-empty and > 0")
        caps = rspec.get("max_effective_cents_per_turn") or {}
        for lname, lspec in lens_map.items():
            if lspec.get("mode") in ("cost_blind", "speed_first"):
                continue
            if lname not in caps:
                errors.append(f"config/roles.yaml: role {rname!r} missing cap for lens {lname!r}")

    model_map = models.get("models") or {}
    for mid, workflow in roles.get("design_workflows", {}).items():
        if mid not in model_map or (workflow.get("effort") and
                                    workflow["effort"] not in model_map[mid]["allowed_efforts"]):
            errors.append(f"config/roles.yaml: unknown workflow model or effort for {mid}")
    if not model_map:
        errors.append("config/models.yaml: missing models")
    for mid, mspec in model_map.items():
        ctx = mspec.get("context") or {}
        for k in ("max_context", "auto_compact_at", "hard_ceiling"):
            if not isinstance(ctx.get(k), int) or ctx[k] < 1000:
                errors.append(f"config/models.yaml: {mid}.context.{k} must be integer >= 1000")
        if isinstance(ctx.get("auto_compact_at"), int) and isinstance(ctx.get("hard_ceiling"), int):
            if ctx["auto_compact_at"] > ctx["hard_ceiling"]:
                errors.append(f"config/models.yaml: {mid} auto_compact_at > hard_ceiling")
        if isinstance(ctx.get("hard_ceiling"), int) and isinstance(ctx.get("max_context"), int) and ctx["hard_ceiling"] > ctx["max_context"]:
            errors.append(f"config/models.yaml: {mid} hard_ceiling > max_context")
        cliff = ctx.get("cliff_tokens")
        if cliff is not None and (not isinstance(cliff, int) or isinstance(cliff, bool) or cliff < 1000):
            errors.append(f"config/models.yaml: {mid}.context.cliff_tokens must be null or integer >= 1000")
        elif isinstance(cliff, int) and isinstance(ctx.get("auto_compact_at"), int) and ctx["auto_compact_at"] > cliff:
            errors.append(f"config/models.yaml: {mid} auto_compact_at > cliff_tokens")
        allowed = set(mspec.get("allowed_efforts") or [])
        banned = set(mspec.get("banned_efforts") or [])
        if not allowed or (allowed - VALID_EFFORTS) or (banned - VALID_EFFORTS):
            errors.append(f"config/models.yaml: {mid} invalid or empty efforts")
        overlap = sorted(allowed & banned)
        if overlap:
            errors.append(f"config/models.yaml: {mid} efforts in both allowed and banned: {overlap}")
        providers = mspec.get("providers") or {}
        if not providers:
            errors.append(f"config/models.yaml: {mid} must define at least one provider mapping")

    for lname, lspec in lens_map.items():
        if lspec.get("mode") not in VALID_LENS_MODES:
            errors.append(f"config/lenses.yaml: lens {lname!r} invalid mode {lspec.get('mode')!r}")
        if lspec.get("mode") == "subscription_multipliers":
            for mid in (lspec.get("multipliers") or {}):
                if mid not in model_map:
                    errors.append(f"config/lenses.yaml: lens {lname} references unknown model {mid!r}")

    if fm_path.exists():
        seen_fms: set[str] = set()
        for fm in failure_modes.get("failure_modes") or []:
            fid = fm.get("id")
            if fid in seen_fms:
                errors.append(f"config/failure-modes.yaml: duplicate id {fid!r}")
            seen_fms.add(fid)
            tr = fm.get("triggers") or {}
            if not any(tr.get(k) for k in tr):
                errors.append(f"config/failure-modes.yaml: {fid!r} must specify at least one trigger")
            for rname in tr.get("roles") or []:
                if rname not in role_map:
                    errors.append(f"config/failure-modes.yaml: {fid!r} unknown role {rname!r}")
            for mid in tr.get("model_ids") or []:
                if mid not in model_map:
                    errors.append(f"config/failure-modes.yaml: {fid!r} unknown model_id {mid!r}")

    active_mode = (overrides.get("synthesis_mode") or {}).get("active")
    if active_mode not in {"3A", "3B", "3C"}:
        errors.append(f"config/overrides.yaml: synthesis_mode.active must be 3A/3B/3C, got {active_mode!r}")
    for rname, pin in (overrides.get("role_pins") or {}).items():
        if rname not in role_map:
            errors.append(f"config/overrides.yaml: role_pins unknown role {rname!r}")
            continue
        mid, eff = (pin.split("@", 1) if isinstance(pin, str) and "@" in pin else (pin.get("model_id"), pin.get("effort")) if isinstance(pin, dict) else (None, None))
        if mid not in model_map or (eff and eff not in (model_map[mid].get("allowed_efforts") or [])):
            errors.append(f"config/overrides.yaml: role_pins.{rname} invalid target {pin!r}")

    errors.extend(validate_dossiers(repo_root, source_tiers))
    evals_dir, overlay_schema = repo_root / "data/evals", repo_root / "schemas/eval-overlay.schema.json"
    if evals_dir.exists() and overlay_schema.exists():
        for epath in sorted(evals_dir.glob("*.json")):
            errors.extend(f"data/evals/{epath.name}: {e}" for e in validate_json_schema(load_json(epath), overlay_schema))

    compiled_json = repo_root / "profiles/lineup.json"
    if compiled_json.exists():
        compiled = load_json(compiled_json)
        errors.extend(validate_json_schema(compiled, repo_root / "schemas/lineup.schema.json"))
        by_lens_dir = repo_root / "profiles/by-lens"
        if by_lens_dir.exists():
            for lname, ldata in (compiled.get("lenses") or {}).items():
                lpath = by_lens_dir / f"{lname}.json"
                if not lpath.exists():
                    errors.append(f"profiles/by-lens/{lname}.json: missing compiled lens file")
                else:
                    ldoc = load_json(lpath)
                    if ldoc.get("snapshot_date") != compiled.get("snapshot_date") or ldoc.get("roles") != ldata.get("roles"):
                        errors.append(f"profiles/by-lens/{lname}.json: drift vs profiles/lineup.json")

    return errors
