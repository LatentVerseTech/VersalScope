"""VersalScope benchmark loader (1,800 trials: ARX X5 1,080 + Franka 2F-85 360 + Tianji Marvin 360)."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from versalscope.paths import resolve_suite_file, suites_dir

BENCHMARK_DIRNAME = "versalscope"

# Public embodiment names mapped to internal selection group & simulator env_cfg_type.
EMBODIMENT_ORDER = ("arx", "franka", "tianji")
EMBODIMENT_LABELS = {
    "arx": "ARX X5",
    "franka": "Franka 2F-85",
    "tianji": "Tianji Marvin",
}
GROUP_TO_EMBODIMENT = {
    "pd-gravity": "arx",
    "franka-2f85": "franka",
    "tianji-marvin": "tianji",
    "arx": "arx",
    "franka": "franka",
    "tianji": "tianji",
}
EMBODIMENT_ALIASES = {
    "arx": "arx",
    "arx_x5": "arx",
    "arx-x5": "arx",
    "pd-gravity": "arx",
    "franka": "franka",
    "franka-2f85": "franka",
    "dual_franka_robotiq": "franka",
    "tianji": "tianji",
    "tianji-marvin": "tianji",
    "dual_tianji_marvin": "tianji",
}


def benchmark_dir() -> Path:
    return (suites_dir() / BENCHMARK_DIRNAME).resolve()


def canonical_embodiment(job: dict[str, Any]) -> str:
    """Return canonical public embodiment key: 'arx', 'franka', or 'tianji'."""
    if job.get("embodiment") in EMBODIMENT_ORDER:
        return job["embodiment"]
    return GROUP_TO_EMBODIMENT.get(job.get("group", ""), "arx")


def job_split(job: dict[str, Any]) -> str:
    """Return 'iid' or 'ood' for a job."""
    status = str(job.get("case", {}).get("exposure_status") or "").lower()
    return "iid" if status == "iid" else "ood"


def job_env_cfg_type(job: dict[str, Any]) -> str:
    """Return simulator `env_cfg_type` string for a job."""
    return (
        job.get("case", {})
        .get("evaluation_condition", {})
        .get("env_cfg_type", "arx_x5_codex")
    )


# Backwards-compatible alias
job_embodiment = job_env_cfg_type


def load_benchmark(
    *,
    embodiment: str | None = None,
    split: str | None = None,
    task: str | None = None,
    job_ids: str | list[str] | None = None,
    shared120_only: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Load the 1,800-trial VersalScope benchmark with optional filters."""
    b_dir = benchmark_dir()
    raw = json.loads((b_dir / "selection.json").read_text(encoding="utf-8"))
    matched_ids = set(raw.get("matched_case_ids") or [])
    jobs = list(raw["jobs"])

    if embodiment and embodiment.strip().lower() != "all":
        wanted = set()
        for token in embodiment.split(","):
            t = token.strip().lower()
            if not t:
                continue
            if t not in EMBODIMENT_ALIASES:
                raise ValueError(
                    f"Unknown embodiment {token!r}. Choose from: all, arx, franka, tianji"
                )
            wanted.add(EMBODIMENT_ALIASES[t])
        jobs = [j for j in jobs if canonical_embodiment(j) in wanted]

    if split and split.strip().lower() != "all":
        s = split.strip().lower()
        if s in ("instruction_ood", "ood"):
            s = "ood"
        elif s != "iid":
            raise ValueError(f"Unknown split {split!r}. Choose from: all, iid, ood")
        jobs = [j for j in jobs if job_split(j) == s]

    if shared120_only:
        jobs = [j for j in jobs if j.get("source_case_id") in matched_ids]

    if task:
        wanted_tasks = {t.strip() for t in task.split(",") if t.strip()}
        jobs = [j for j in jobs if j["task"] in wanted_tasks]

    if job_ids:
        wanted_ids = (
            {x.strip() for x in job_ids.split(",") if x.strip()}
            if isinstance(job_ids, str)
            else {str(x) for x in job_ids}
        )
        jobs = [j for j in jobs if j["id"] in wanted_ids]

    jobs.sort(
        key=lambda j: (
            j.get("source_case_id") not in matched_ids,
            j.get("layout_index", 0),
            j.get("selection_index", 0),
            EMBODIMENT_ORDER.index(canonical_embodiment(j)),
        )
    )
    if limit is not None:
        jobs = jobs[: max(0, int(limit))]

    counts_by_emb = {
        emb: sum(1 for j in jobs if canonical_embodiment(j) == emb)
        for emb in EMBODIMENT_ORDER
    }
    return {
        "name": "VersalScope",
        "benchmark_dir": str(b_dir),
        "execute_steps": raw.get("execute_steps", 16),
        "seed": raw.get("seed", 0),
        "instruction_track": raw.get("instruction_track", "concise"),
        "matched_case_ids": sorted(matched_ids),
        "embodiments": counts_by_emb,
        "splits": dict(Counter(job_split(j) for j in jobs)),
        "trials": len(jobs),
        "jobs": jobs,
    }


def resolve_job_case(job: dict[str, Any], suite_dir: Path | str) -> dict[str, Any]:
    """Return a deep copy of `job['case']` with relative paths resolved to absolute paths."""
    s_dir = Path(suite_dir).resolve()
    card = deepcopy(job["case"])
    init = card.get("initialization")
    if isinstance(init, dict) and isinstance(init.get("by_identity"), dict):
        resolved_by_id = {}
        for ident, value in init["by_identity"].items():
            if isinstance(value, str):
                resolved_by_id[ident] = str(resolve_suite_file(value, s_dir))
            elif isinstance(value, dict) and value.get("path"):
                entry = dict(value)
                entry["path"] = str(resolve_suite_file(value["path"], s_dir))
                resolved_by_id[ident] = entry
            else:
                resolved_by_id[ident] = value
        init["by_identity"] = resolved_by_id
    repair = card.get("collision_asset_repair")
    if isinstance(repair, dict) and repair.get("receipt"):
        repair["receipt"] = str(resolve_suite_file(repair["receipt"], s_dir))
    return card


def resolve_controller_profile(job: dict[str, Any], suite_dir: Path | str) -> Path | None:
    """Return resolved controller profile JSON path for a job, or None for default drive."""
    cp = job.get("controller_profile")
    if not cp:
        return None
    return resolve_suite_file(cp, Path(suite_dir).resolve())
