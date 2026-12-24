"""Offline episode scoring and paper-format summary aggregation for VersalScope."""

from __future__ import annotations

from collections import Counter, defaultdict
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import threading
import types
from typing import Any

from versalscope.judges.loader import materialize_judge
from versalscope.suites import (
    EMBODIMENT_LABELS,
    EMBODIMENT_ORDER,
    canonical_embodiment,
    job_split,
    load_benchmark,
)

_JUDGE_CONDITION_CACHE: dict[str, Any] = {}
_JUDGE_LOCK = threading.Lock()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _frozen_condition(pkg_id: str):
    """Load the frozen judge package's exact pure predicate evaluator."""
    judge_dir = materialize_judge(pkg_id)
    key = str(judge_dir)
    with _JUDGE_LOCK:
        if key in _JUDGE_CONDITION_CACHE:
            return _JUDGE_CONDITION_CACHE[key]
        parent = f"_versalscope_judge_{len(_JUDGE_CONDITION_CACHE)}"
        namespace = types.ModuleType(parent)
        namespace.__path__ = []
        sys.modules[parent] = namespace
        name = parent + ".capability"
        spec = importlib.util.spec_from_file_location(
            name,
            str(judge_dir / "__init__.py"),
            submodule_search_locations=[str(judge_dir)],
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load judge package {pkg_id} from {judge_dir}")
        package = importlib.util.module_from_spec(spec)
        sys.modules[name] = package
        spec.loader.exec_module(package)
        if (judge_dir / "extension_runtime.py").is_file():
            importlib.import_module(name + ".extension_runtime").install()
        cond = importlib.import_module(name + ".engine").condition
        _JUDGE_CONDITION_CACHE[key] = cond
        return cond


def score_instruction_following(
    attempt_dir: Path, pkg_id: str, layout: int, seed: int = 0
) -> dict[str, Any] | None:
    """Run the official independent offline Instruction Following (IF) scorer on an episode trace."""
    cap_dir = attempt_dir / "capability"
    audit_path = cap_dir / f"layout_{layout}.json"
    trace_path = cap_dir / f"layout_{layout}_trace.jsonl"
    case_path = cap_dir / "case.json"
    if not (audit_path.is_file() and trace_path.is_file() and case_path.is_file()):
        return None
    try:
        from versalscope.capability.instruction_behavior import needs_cloth_alignment
        from versalscope.capability.instruction_components import analyze
        from versalscope.capability.instruction_geometry import (
            ClothGeometryCompletion,
            GeometryCompletion,
        )

        card = json.loads(case_path.read_text(encoding="utf-8"))
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        cond = _frozen_condition(pkg_id)
        transforms = []
        boxes = (
            ("bottle_0",)
            if card["id"].startswith("scene-dynamic-language-red-to-black-concise")
            else ()
        )
        if card["id"].startswith("r4-gx-t-carry-random-concise"):
            boxes = ("target_t",)
        frames = (
            (("mallet", "functional", "active", "beat"), ("xylophone", "functional", "passive", "hit_0"))
            if card["id"].startswith("r4-bv-strike-leftmost-concise")
            else ()
        )
        try:
            transforms.append(
                GeometryCompletion(
                    cap_dir,
                    card,
                    seed,
                    layout,
                    include_functional_choices=True,
                    extra_boxes=boxes,
                    extra_frames=frames,
                )
            )
            if needs_cloth_alignment(card):
                transforms.append(
                    ClothGeometryCompletion(
                        card, seed, layout, audit["initial_robot_state"]
                    )
                )
        except Exception:
            transforms = []

        def transform(state):
            for fn in transforms:
                state = fn(state)
            return state

        return analyze(card, audit, trace_path, cond, transform if transforms else None)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def collect_results(run_dir: Path | str, *, rescore_instruction: bool = False) -> list[dict[str, Any]]:
    """Load per-job `result.json` records (or `results.jsonl`) from an evaluation run directory."""
    root = Path(run_dir).resolve()
    rows_by_id: dict[str, dict[str, Any]] = {}
    jsonl_path = root / "results.jsonl"
    if jsonl_path.is_file():
        for row in _load_jsonl(jsonl_path):
            if "id" in row:
                rows_by_id[row["id"]] = row
    for res_file in sorted(root.glob("jobs/*/result.json")):
        row = json.loads(res_file.read_text(encoding="utf-8"))
        if "id" in row:
            rows_by_id[row["id"]] = row

    rows = list(rows_by_id.values())
    if rescore_instruction:
        for row in rows:
            verdict_p = row.get("verdict_path")
            attempt = (
                Path(verdict_p).parent.parent
                if verdict_p
                else (Path(row["attempt_dir"]) if row.get("attempt_dir") else None)
            )
            pkg_id = row.get("judge_package")
            layout = row.get("layout")
            if attempt and pkg_id and layout is not None and row.get("status") == "complete":
                inst = score_instruction_following(attempt, pkg_id, int(layout), int(row.get("seed", 0)))
                if isinstance(inst, dict) and inst.get("score") is not None:
                    row["instruction_following_score"] = float(inst["score"])
                    row["instruction_following"] = inst
    return rows


def _bucket_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    completed = [r for r in rows if r.get("status") == "complete"]
    errors = [r for r in rows if r.get("status") not in ("complete", "pending", None)]
    successes = [r for r in completed if r.get("success") is True]
    inst_scores = [
        float(r["instruction_following_score"])
        for r in completed
        if r.get("instruction_following_score") is not None
    ]
    return {
        "total": total,
        "completed": len(completed),
        "errors": len(errors),
        "success": len(successes),
        "sr_pct": (100.0 * len(successes) / len(completed)) if completed else None,
        "if_score": (100.0 * sum(inst_scores) / len(inst_scores)) if inst_scores else None,
        "if_count": len(inst_scores),
    }


def summarize_run(
    run_dir: Path | str,
    *,
    rescore_instruction: bool = False,
) -> dict[str, Any]:
    """Compute VersalScope summary aligned with Paper Table 1 (ARX / Franka / Tianji × IID / OOD / All)."""
    root = Path(run_dir).resolve()
    bench = load_benchmark()
    jobs_by_id = {j["id"]: j for j in bench["jobs"]}

    raw_rows = collect_results(root, rescore_instruction=rescore_instruction)
    enriched: list[dict[str, Any]] = []
    for row in raw_rows:
        job = jobs_by_id.get(row["id"])
        item = dict(row)
        if job:
            item["robot"] = canonical_embodiment(job)
            item["split"] = job_split(job)
            item["task"] = job["task"]
        enriched.append(item)

    by_robot: dict[str, dict[str, dict[str, Any]]] = {}
    for emb in EMBODIMENT_ORDER:
        emb_rows = [r for r in enriched if r.get("robot") == emb]
        by_robot[emb] = {
            "iid": _bucket_stats([r for r in emb_rows if r.get("split") == "iid"]),
            "ood": _bucket_stats([r for r in emb_rows if r.get("split") == "ood"]),
            "all": _bucket_stats(emb_rows),
        }

    return {
        "run_dir": str(root),
        "benchmark": "VersalScope",
        "benchmark_trials": bench["trials"],
        "overall": _bucket_stats(enriched),
        "by_embodiment": by_robot,
        "status_counts": dict(Counter(r.get("status", "unknown") for r in enriched)),
    }


def format_summary_table(summary: dict[str, Any]) -> str:
    """Format a Markdown summary matching Paper Table 1 (Panel A: IF 0-100, Panel B: SR %)."""
    def fmt(val: float | None) -> str:
        return f"{val:.1f}" if val is not None else "—"

    ov = summary["overall"]
    by = summary["by_embodiment"]
    lines = [
        f"VersalScope Summary — {ov['completed']}/{ov['total']} completed (errors={ov['errors']})",
        "",
        "| Metric | ARX X5 IID | ARX X5 OOD | ARX X5 All | Franka IID | Franka OOD | Franka All | Tianji IID | Tianji OOD | Tianji All |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            "| **Panel A: Instruction Following (IF, 0–100)** | "
            + " | ".join(
                fmt(by[emb][sp]["if_score"])
                for emb in EMBODIMENT_ORDER
                for sp in ("iid", "ood", "all")
            )
            + " |"
        ),
        (
            "| **Panel B: Task Success Rate (SR, %)** | "
            + " | ".join(
                fmt(by[emb][sp]["sr_pct"])
                for emb in EMBODIMENT_ORDER
                for sp in ("iid", "ood", "all")
            )
            + " |"
        ),
        "",
        "Completed trials by embodiment: "
        + ", ".join(
            f"{EMBODIMENT_LABELS[emb]}={by[emb]['all']['completed']}/{by[emb]['all']['total']}"
            for emb in EMBODIMENT_ORDER
        ),
    ]
    return "\n".join(lines)
