"""Standalone VersalScope evaluation runner for Isaac Sim + WebSocket policy servers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import urlparse
import yaml

from versalscope.assets import resolve_job_simulator_env
from versalscope.judges.loader import materialize_judge
from versalscope.metrics import score_instruction_following, summarize_run
from versalscope.paths import assets_dir, cache_dir, repo_root
from versalscope.suites import (
    canonical_embodiment,
    job_env_cfg_type,
    job_split,
    load_benchmark,
    resolve_controller_profile,
    resolve_job_case,
)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".pending")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def build_job_invocation(
    job: dict[str, Any],
    *,
    suite_dir: Path,
    attempt_dir: Path,
    policy_url: str,
    policy_name: str,
    gpu_id: int,
    sim_python: str | None = None,
    request_timeout_s: float = 300.0,
    materialize_overlays: bool = True,
) -> tuple[list[str], dict[str, str], dict[str, Any]]:
    """Prepare files, CLI args, and environment variables for a single evaluation trial."""
    env_cfg_type = job_env_cfg_type(job)
    robot_key = canonical_embodiment(job)
    layout = int(job["layouts"][0])
    seed = int(job["seed"])
    root = repo_root()
    parsed = urlparse(policy_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8765

    attempt_dir.mkdir(parents=True, exist_ok=True)
    case_dict = resolve_job_case(job, suite_dir)
    case_path = attempt_dir / "case.json"
    _atomic_write_json(case_path, case_dict)

    policy_cfg = {
        "policy_name": policy_name,
        "protocol": "ws",
        "host": host,
        "port": port,
        "policy_server_url": policy_url,
        "bench_name": "RoboDojo",
        "env_cfg_type": env_cfg_type,
        "action_type": "ee",
        "seed": seed,
        "eval_batch": False,
        "request_timeout_s": float(request_timeout_s),
    }
    policy_cfg_path = attempt_dir / "policy.yml"
    policy_cfg_path.write_text(yaml.safe_dump(policy_cfg, sort_keys=False), encoding="utf-8")

    judge_dir = materialize_judge(job["judge_package"])
    controller_profile = resolve_controller_profile(job, suite_dir)
    sim_asset_env = resolve_job_simulator_env(
        suite_dir,
        job["id"],
        env_cfg_type,
        materialize_overlays=materialize_overlays,
    )

    run_id = f"{job['id']}--{attempt_dir.name}"[:180]
    py = sim_python or sys.executable
    cmd = [
        py,
        "-u",
        str(root / "src" / "eval_client" / "main.py"),
        "--task_name",
        str(job["task"]),
        "--num_envs",
        "1",
        "--env_cfg_type",
        env_cfg_type,
        "--device_id",
        "0",
        "--policy_name",
        policy_name,
        "--host",
        host,
        "--port",
        str(port),
        "--protocol",
        "ws",
        "--policy_server_url",
        policy_url,
        "--additional_info",
        f"versalscope_{robot_key}_s{seed}_l{layout}",
        "--seed",
        str(seed),
        "--headless",
    ]

    env = os.environ.copy()
    local_tmp = cache_dir() / "tmp"
    local_tmp.mkdir(parents=True, exist_ok=True)
    pythonpath_parts = [str(root), str(root / "XPolicyLab")]
    if env.get("PYTHONPATH"):
        pythonpath_parts.append(env["PYTHONPATH"])
    env.update(
        {
            "PYTHONPATH": os.pathsep.join(pythonpath_parts),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "TMPDIR": str(local_tmp),
            "CUDA_VISIBLE_DEVICES": str(gpu_id),
            "EVAL_NUM": "1",
            "VERSALSCOPE_ROOT": str(root),
            "VERSALSCOPE_SUITE_DIR": str(suite_dir),
            "VERSALSCOPE_ASSETS_DIR": str(assets_dir()),
            "VERSALSCOPE_CAPABILITY_SOURCE": str(judge_dir),
            "ROBODOJO_CAPABILITY_SOURCE": str(judge_dir),
            "ROBODOJO_CAPABILITY_CASE_PATH": str(case_path),
            "ROBODOJO_POLICY_CONFIG_PATH": str(policy_cfg_path),
            "ROBODOJO_LAYOUT_IDS": str(layout),
            "ROBODOJO_RUN_ID": run_id,
            "ROBODOJO_EVAL_RESULT_ROOT": str(attempt_dir / "eval_result"),
            "ROBODOJO_EPISODE_ATTEMPT_LIMIT": "1",
        }
    )
    if controller_profile is not None:
        env["ROBODOJO_CONTROLLER_PROFILE"] = str(controller_profile)
    else:
        env.pop("ROBODOJO_CONTROLLER_PROFILE", None)
    env.update(sim_asset_env)

    plan_info = {
        "id": job["id"],
        "robot": robot_key,
        "split": job_split(job),
        "task": job["task"],
        "env_cfg_type": env_cfg_type,
        "seed": seed,
        "layout": layout,
        "judge_package": job["judge_package"],
        "judge_dir": str(judge_dir),
        "controller_profile": str(controller_profile) if controller_profile else None,
        "case_path": str(case_path),
        "attempt_dir": str(attempt_dir),
        "gpu_id": gpu_id,
        "command": cmd,
    }
    return cmd, env, plan_info


def _find_capability_verdict(attempt_dir: Path, layout: int) -> Path | None:
    direct = attempt_dir / "capability" / f"layout_{layout}.json"
    if direct.is_file():
        return direct
    matches = sorted((attempt_dir / "eval_result").rglob(f"capability/layout_{layout}.json"))
    return matches[-1] if matches else None


def run_benchmark(
    *,
    embodiment: str = "all",
    split: str = "all",
    task: str | None = None,
    job_ids: str | list[str] | None = None,
    shared120_only: bool = False,
    limit: int | None = None,
    policy_url: str = "ws://127.0.0.1:8765",
    policy_name: str = "versalscope_policy",
    output_dir: Path | str = "./runs/versalscope_eval",
    gpus: list[int] | None = None,
    resume: bool = True,
    dry_run: bool = False,
    sim_python: str | None = None,
    timeout_s: float = 900.0,
    score_instruction: bool = True,
) -> dict[str, Any]:
    """Run (or dry-run) VersalScope against a WebSocket policy server."""
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    bench = load_benchmark(
        embodiment=embodiment,
        split=split,
        task=task,
        job_ids=job_ids,
        shared120_only=shared120_only,
        limit=limit,
    )
    b_dir = Path(bench["benchmark_dir"])
    gpu_list = gpus if gpus else [0]

    _atomic_write_json(
        out_root / "run_meta.json",
        {
            "benchmark": "VersalScope",
            "embodiment": embodiment,
            "split": split,
            "policy_url": policy_url,
            "policy_name": policy_name,
            "gpus": gpu_list,
            "task": task,
            "trials": len(bench["jobs"]),
            "dry_run": dry_run,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )

    if dry_run:
        plans = []
        for idx, job in enumerate(bench["jobs"]):
            gpu = gpu_list[idx % len(gpu_list)]
            attempt_dir = out_root / "jobs" / job["id"] / "attempt-dryrun"
            _, _, plan_info = build_job_invocation(
                job,
                suite_dir=b_dir,
                attempt_dir=attempt_dir,
                policy_url=policy_url,
                policy_name=policy_name,
                gpu_id=gpu,
                sim_python=sim_python,
                materialize_overlays=False,
            )
            plans.append(plan_info)
        _atomic_write_json(out_root / "dry_run_plan.json", plans)
        return {"dry_run": True, "trials_planned": len(plans), "plan_path": str(out_root / "dry_run_plan.json")}

    lock = threading.Lock()
    jsonl_path = out_root / "results.jsonl"

    def _run_one(idx: int, job: dict[str, Any]) -> dict[str, Any]:
        job_dir = out_root / "jobs" / job["id"]
        result_file = job_dir / "result.json"
        if resume and result_file.is_file():
            existing = json.loads(result_file.read_text(encoding="utf-8"))
            if existing.get("status") == "complete":
                return existing

        existing_attempts = sorted(job_dir.glob("attempt-[0-9][0-9][0-9]"))
        attempt_idx = len(existing_attempts) + 1
        attempt_dir = job_dir / f"attempt-{attempt_idx:03d}"
        gpu = gpu_list[idx % len(gpu_list)]
        cmd, env, plan_info = build_job_invocation(
            job,
            suite_dir=b_dir,
            attempt_dir=attempt_dir,
            policy_url=policy_url,
            policy_name=policy_name,
            gpu_id=gpu,
            sim_python=sim_python,
        )

        log_path = attempt_dir / "client.log"
        t0 = time.monotonic()
        rc = -1
        error_msg = None
        try:
            with log_path.open("w", encoding="utf-8") as log_fh:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(repo_root()),
                    env=env,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    rc = proc.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    error_msg = f"timeout after {timeout_s:.0f}s"
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                        proc.wait(timeout=10)
                    except Exception:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except OSError:
                            pass
                        proc.wait()
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
        elapsed_s = time.monotonic() - t0

        layout = int(job["layouts"][0])
        verdict_path = _find_capability_verdict(attempt_dir, layout)
        row: dict[str, Any] = {
            "id": job["id"],
            "robot": plan_info["robot"],
            "split": plan_info["split"],
            "task": job["task"],
            "env_cfg_type": plan_info["env_cfg_type"],
            "seed": int(job["seed"]),
            "layout": layout,
            "judge_package": job["judge_package"],
            "attempt_dir": str(attempt_dir),
            "log_path": str(log_path),
            "returncode": rc,
            "elapsed_s": round(elapsed_s, 2),
        }
        if verdict_path is not None:
            verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
            row["verdict_path"] = str(verdict_path)
            row["verdict_status"] = verdict.get("status")
            row["control_steps"] = verdict.get("control_steps")
            if verdict.get("status") in ("complete", "finished", "success", "fail") and verdict.get("success") is not None:
                row["status"] = "complete"
                row["success"] = bool(verdict["success"])
            else:
                row["status"] = "runtime_error"
                row["success"] = None
                row["error"] = verdict.get("reason") or f"verdict status={verdict.get('status')}"
            if score_instruction and row["status"] == "complete":
                inst = score_instruction_following(
                    verdict_path.parent.parent, job["judge_package"], layout, int(job["seed"])
                )
                if isinstance(inst, dict) and inst.get("score") is not None:
                    row["instruction_following_score"] = float(inst["score"])
                if isinstance(inst, dict):
                    row["instruction_following_status"] = inst.get("status")
        else:
            row["status"] = "runtime_error"
            row["success"] = None
            row["error"] = error_msg or f"client exited with rc={rc} without capability verdict"

        _atomic_write_json(result_file, row)
        with lock:
            with jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    with ThreadPoolExecutor(max_workers=len(gpu_list)) as pool:
        futures = [pool.submit(_run_one, idx, job) for idx, job in enumerate(bench["jobs"])]
        for fut in as_completed(futures):
            fut.result()

    summary = summarize_run(out_root)
    _atomic_write_json(out_root / "summary.json", summary)
    return summary
