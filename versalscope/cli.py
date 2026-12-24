"""Command-line interface for VersalScope."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import sys

from versalscope.assets import check_external_assets
from versalscope.metrics import format_summary_table, summarize_run
from versalscope.policy import HoldCurrentPolicy, ZeroPolicy, serve_policy
from versalscope.runner import run_benchmark
from versalscope.suites import (
    EMBODIMENT_LABELS,
    EMBODIMENT_ORDER,
    canonical_embodiment,
    job_split,
    load_benchmark,
)


def _cmd_info(args: argparse.Namespace) -> int:
    bench = load_benchmark(
        embodiment=args.embodiment,
        split=args.split,
        task=args.task,
        shared120_only=args.shared120,
        limit=args.limit,
    )
    jobs = bench["jobs"]
    breakdown = {}
    for emb in EMBODIMENT_ORDER:
        emb_jobs = [j for j in jobs if canonical_embodiment(j) == emb]
        breakdown[emb] = {
            "label": EMBODIMENT_LABELS[emb],
            "trials": len(emb_jobs),
            "subtasks": len({j["source_case_id"] for j in emb_jobs}),
            "iid": sum(1 for j in emb_jobs if job_split(j) == "iid"),
            "ood": sum(1 for j in emb_jobs if job_split(j) == "ood"),
        }

    if args.json:
        print(
            json.dumps(
                {
                    "benchmark": "VersalScope",
                    "trials": len(jobs),
                    "unique_tasks": len({j["task"] for j in jobs}),
                    "embodiments": breakdown,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    print(f"VersalScope — {len(jobs)} trials ({len({j['task'] for j in jobs})} native task variants)")
    for emb in EMBODIMENT_ORDER:
        b = breakdown[emb]
        if b["trials"]:
            print(
                f"  {b['label']:14s} ({emb:6s}): {b['trials']:4d} trials "
                f"({b['subtasks']:3d} subtasks × 3 layouts | IID={b['iid']}, OOD={b['ood']})"
            )
    if jobs and args.samples > 0:
        print(f"\nSample trials (first {min(args.samples, len(jobs))}):")
        for job in jobs[: args.samples]:
            caption = job["case"].get("caption") or job.get("title") or ""
            print(
                f"  - {job['id']} | {EMBODIMENT_LABELS[canonical_embodiment(job)]} "
                f"| {job_split(job).upper()} | {job['task']} (layout {job['layouts'][0]}) | {caption}"
            )
    return 0


def _cmd_verify_assets(args: argparse.Namespace) -> int:
    status = check_external_assets()
    if args.json:
        print(json.dumps(status, indent=2))
    else:
        print("VersalScope asset status:\n")
        for name, info in status.items():
            mark = "OK" if info["present"] else "MISSING"
            print(f"  [{mark:7s}] {name:22s} -> {info['path']}  (override: {info['env_var']})")
    return 0 if all(v["present"] for v in status.values()) else 1


def _cmd_serve_demo(args: argparse.Namespace) -> int:
    policy = (
        HoldCurrentPolicy(chunk_size=args.chunk_size)
        if args.mode == "hold"
        else ZeroPolicy(chunk_size=args.chunk_size)
    )
    print(f"[VersalScope] Serving {type(policy).__name__} on ws://{args.host}:{args.port} (chunk={args.chunk_size})")
    serve_policy(policy, host=args.host, port=args.port)
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    gpus = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    result = run_benchmark(
        embodiment=args.embodiment,
        split=args.split,
        task=args.task,
        job_ids=args.job_ids,
        shared120_only=args.shared120,
        limit=args.limit,
        policy_url=args.policy_url,
        policy_name=args.policy_name,
        output_dir=args.output,
        gpus=gpus,
        resume=not args.no_resume,
        dry_run=args.dry_run,
        sim_python=args.sim_python,
        timeout_s=args.timeout_s,
        score_instruction=not args.no_instruction_score,
    )
    if args.dry_run:
        print(json.dumps(result, indent=2))
    else:
        print(format_summary_table(result))
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    summary = summarize_run(
        args.input,
        rescore_instruction=args.rescore_instruction,
    )
    if args.format == "json":
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(format_summary_table(summary))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="versalscope",
        description="VersalScope: 360-subtask diagnostic simulation benchmark (1,800 trials across ARX X5, Franka 2F-85, and Tianji Marvin).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show VersalScope benchmark breakdown and sample trials.")
    p_info.add_argument("--embodiment", default="all", help="all, arx, franka, tianji (comma-separated).")
    p_info.add_argument("--split", default="all", choices=("all", "iid", "ood"))
    p_info.add_argument("--task", default=None, help="Comma-separated native task filter.")
    p_info.add_argument("--shared120", action="store_true", help="Restrict to the shared 120-subtask cross-embodiment subset.")
    p_info.add_argument("--limit", type=int, default=None)
    p_info.add_argument("--samples", type=int, default=5)
    p_info.add_argument("--json", action="store_true")
    p_info.set_defaults(func=_cmd_info)

    p_verify = sub.add_parser("verify-assets", help="Verify bundled robot assets and RoboDojo base Assets/.")
    p_verify.add_argument("--json", action="store_true")
    p_verify.set_defaults(func=_cmd_verify_assets)

    p_serve = sub.add_parser("serve-demo", help="Start a reference WebSocket policy server.")
    p_serve.add_argument("--mode", choices=("hold", "zero"), default="hold")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--chunk-size", type=int, default=16)
    p_serve.set_defaults(func=_cmd_serve_demo)

    p_eval = sub.add_parser("eval", help="Evaluate a WebSocket policy server on VersalScope.")
    p_eval.add_argument("--embodiment", default="all", help="all (1,800), arx (1,080), franka (360), tianji (360), or comma-separated.")
    p_eval.add_argument("--split", default="all", choices=("all", "iid", "ood"))
    p_eval.add_argument("--task", default=None)
    p_eval.add_argument("--job-ids", default=None, help="Comma-separated exact trial IDs.")
    p_eval.add_argument("--shared120", action="store_true", help="Restrict to the shared 120-subtask cross-embodiment subset.")
    p_eval.add_argument("--limit", type=int, default=None)
    p_eval.add_argument("--policy-url", default="ws://127.0.0.1:8765")
    p_eval.add_argument("--policy-name", default="versalscope_policy")
    p_eval.add_argument("--output", required=True)
    p_eval.add_argument("--gpus", default="0", help="Comma-separated GPU IDs (one worker per GPU).")
    p_eval.add_argument("--sim-python", default=None, help="Python executable for the Isaac Sim environment.")
    p_eval.add_argument("--timeout-s", type=float, default=900.0)
    p_eval.add_argument("--no-resume", action="store_true")
    p_eval.add_argument("--no-instruction-score", action="store_true")
    p_eval.add_argument("--dry-run", action="store_true")
    p_eval.set_defaults(func=_cmd_eval)

    p_score = sub.add_parser("score", help="Aggregate and print IF / SR summary table for a run.")
    p_score.add_argument("--input", required=True)
    p_score.add_argument("--rescore-instruction", action="store_true")
    p_score.add_argument("--format", choices=("table", "json"), default="table")
    p_score.set_defaults(func=_cmd_score)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
