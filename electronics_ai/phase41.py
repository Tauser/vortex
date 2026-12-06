"""Run the Phase 4.1 diagnostic and calibration on the local GPU."""

import argparse
import fcntl
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

from .benchmark_data import file_sha
from .factory.quality import canonical_hash
from .hardware import gpus
from .phase4 import ROOT, read, resources
from .phase4_train import atomic_json, run

OUTPUT = Path("runs/phase41")
VARIANTS = {"A": (5e-5, 8, 16), "B": (2e-5, 8, 16), "C": (5e-5, 16, 32)}
MIDPOINT = 125


def independent_structural(questions):
    from .factory.forge_audit import read as forge_rows

    prepared = ROOT / "prepared"
    validation_ids = set(read(prepared / "subsets.json")["development_ids"])
    structural_ids = {case["id"] for case in questions}
    groups = {row["id"]: row["origin_group"] for row in forge_rows(Path(read(prepared / "audit.json")["release"]))
              if row["id"] in validation_ids | structural_ids}
    validation_groups = {groups[identifier] for identifier in validation_ids}
    return [case for case in questions if groups[case["id"]] not in validation_groups]


def evaluate(suite, output, adapter, expanded=True):
    from . import agent_benchmark, benchmark_data, benchmark_report, benchmark_run, phase4_structural, vision

    config = tomllib.loads(Path("configs/electrobench.toml").read_text())
    checkpoint = config["models"]["post"]
    generation = config["generation"]
    if expanded:
        generation = {**generation, "max_new_tokens": 256, "objective_max_new_tokens": 256,
                      "record_termination": True}
    if suite == "vision":
        if output.exists():
            report_path = output / "report.json"
            if report_path.exists() and read(report_path)["status"] == "passed":
                return
            output.rename(output.with_name(f"{output.name}-interrupted-{output.stat().st_mtime_ns}"))
        vision.run(vision.DEFAULT, checkpoint, output, adapter, "cuda", checkpoint,
                   max_new_tokens=64 if expanded else 16)
    elif suite.startswith("agent-"):
        settings = {**agent_benchmark.GENERATION, "max_new_tokens": 256, "context_limit": 2304}
        agent_benchmark.run(agent_benchmark.ROOT, "post", output, adapter,
                            split=suite.removeprefix("agent-"), generation=settings)
    else:
        if suite.startswith("structural"):
            questions, digest = phase4_structural.verified_questions(ROOT / "prepared/audit.json")
            if suite == "structural-independent":
                questions = independent_structural(questions)
                digest = canonical_hash({"full_suite": digest, "independent_ids": [q["id"] for q in questions]})
            split = "development"
            context = 1280 if expanded else 1024
        else:
            all_questions, digest = benchmark_data.verified(benchmark_data.DEFAULT)
            split = suite.removeprefix("text-")
            questions = [case for case in all_questions if case["split"] == split]
            context = 768 if expanded else generation["context"]
        args = SimpleNamespace(output=output, split=split, adapter=adapter)
        answers = benchmark_run.run(args, questions, digest, checkpoint, {**generation, "context": context})
        benchmark_report.summarize(output, questions, answers)


def invoke(*args):
    subprocess.run([sys.executable, "-m", "electronics_ai.phase41", *map(str, args)], check=True, env=resources())


def diagnostic():
    suites = ("text-development", "text-evaluation", "structural", "agent-development", "agent-evaluation", "vision")
    for model, adapter in (("E0", None), ("E1", ROOT / "E1/adapter")):
        for suite in suites:
            output = OUTPUT / "diagnostic" / model / suite
            invoke("evaluate", suite, output, str(adapter) if adapter else "-")
    atomic_json(OUTPUT / "diagnostic/completed.json", {"suites": suites, "models": ["E0", "E1"]})


def train_variant(variant, output, probe=False):
    config = tomllib.loads((ROOT / "E1/config.toml").read_text())
    lr, rank, alpha = VARIANTS[variant]
    config["training"].update(learning_rate=lr, rank=rank, alpha=alpha)
    config["phase41"] = {"variant": variant, "source": "E0"}
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "config.json", config)
    if probe:
        report = run(ROOT / "prepared", output, config, smoke=True, stop_after=3)
        if report["measured"]["steps"] != 3:
            raise RuntimeError("Expected three completed probe steps")
        peak = report["resources"]["global_peak_mib"]
        capacity = gpus()[0]["total_mib"]
        atomic_json(output / "result.json", {"steps": 3, "peak_mib": peak, "capacity_mib": capacity,
                    "remaining_mib": capacity - peak if peak is not None and capacity is not None else None})
        return
    if variant == "C":
        proof = read(output / "probe/result.json")
        if proof["remaining_mib"] is None or proof["remaining_mib"] < 512:
            raise RuntimeError("Rank 16 requires at least 512 MiB of measured VRAM headroom")
    midpoint = output / f"step-{MIDPOINT}"
    state = midpoint / "state.pt"
    if not state.exists():
        run(ROOT / "prepared", output, config, stop_after=MIDPOINT)
        if read(output / "progress.json")["step"] != MIDPOINT:
            raise RuntimeError("Midpoint checkpoint was not written")
        midpoint.mkdir(exist_ok=True)
        os.link(output / "state.pt", state)
    if not (output / "result.json").exists():
        run(ROOT / "prepared", output, config)
    report = read(sorted(output.glob("report-*.json"))[-1])
    original = read(ROOT / "E1/report.json")["train"]
    for field in ("train_order_sha256", "prepared_sha256", "packages"):
        if report["identity"][field] != original["identity"][field]:
            raise ValueError(f"Training provenance differs from E1: {field}")
    for field in ("steps", "tokens", "supervised_tokens"):
        if report["measured"][field] != original["measured"][field]:
            raise ValueError(f"Training budget differs from E1: {field}")
    export_midpoint(midpoint, output)


def export_midpoint(midpoint, output):
    import torch
    from safetensors.torch import save_file

    adapter = midpoint / "adapter"
    adapter.mkdir(exist_ok=True)
    weights = adapter / "adapter_model.safetensors"
    state = torch.load(midpoint / "state.pt", map_location="cpu", weights_only=True)
    if state["step"] != MIDPOINT:
        raise ValueError("Invalid midpoint cursor")
    pending = weights.with_suffix(".tmp")
    save_file({k: v.contiguous() for k, v in state["adapter"].items()}, pending, metadata={"format": "pt"})
    pending.replace(weights)
    shutil.copyfile(output / "adapter/adapter_config.json", adapter / "adapter_config.json")
    result = read(output / "result.json")
    atomic_json(midpoint / "result.json", {**result, "optimized_steps": MIDPOINT, "adapter_sha256": file_sha(weights)})


def calibrate(variants):
    if not (OUTPUT / "diagnostic/completed.json").exists():
        raise RuntimeError("Complete the paired diagnosis before training")
    for variant in variants:
        if variant == "C" and not all((OUTPUT / f"E1.1-{prior}/completed.json").exists() for prior in ("A", "B")):
            raise RuntimeError("Complete A and B before starting the conditional rank-16 variant")
        output = OUTPUT / f"E1.1-{variant}"
        invoke("train", variant, "--probe")
        invoke("train", variant)
        for folder, suites in (
            (output / f"step-{MIDPOINT}", ("text-development", "structural-independent")),
            (output, ("text-development", "structural-independent", "agent-development", "vision")),
        ):
            for suite in suites:
                destination = folder / "bench" / suite
                args = ("--original-budget",) if suite == "vision" else ()
                invoke("evaluate", suite, destination, folder / "adapter", *args)
        atomic_json(output / "completed.json", {"variant": variant, "midpoint": MIDPOINT})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("diagnostic")
    calibration = actions.add_parser("calibrate")
    calibration.add_argument("variants", nargs="+", choices=tuple(VARIANTS))
    training = actions.add_parser("train")
    training.add_argument("variant", choices=tuple(VARIANTS))
    training.add_argument("--probe", action="store_true")
    evaluation = actions.add_parser("evaluate")
    evaluation.add_argument("suite", choices=("text-development", "text-evaluation", "structural", "structural-independent",
                                               "agent-development", "agent-evaluation", "vision"))
    evaluation.add_argument("output", type=Path)
    evaluation.add_argument("adapter")
    evaluation.add_argument("--original-budget", action="store_true")
    args = parser.parse_args()
    if args.action == "evaluate":
        evaluate(args.suite, args.output, None if args.adapter == "-" else Path(args.adapter), not args.original_budget)
    elif args.action == "train":
        output = OUTPUT / f"E1.1-{args.variant}"
        train_variant(args.variant, output / "probe" if args.probe else output, args.probe)
    else:
        OUTPUT.mkdir(exist_ok=True, parents=True)
        with (OUTPUT / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.action == "diagnostic":
                diagnostic()
            else:
                calibrate(args.variants)


if __name__ == "__main__":
    main()
