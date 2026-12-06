"""Local Phase 4 orchestration. Only E1 can be launched by this protocol."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import tomllib
from statistics import median
from pathlib import Path

from .benchmark_data import file_sha
from .phase4_train import atomic_json, equal_state, run

CONFIG = Path("configs/phase4-training.toml")
ROOT = Path("runs/phase4-forge-v21")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def status(output):
    path = output / "status.json"
    report = read(path) if path.exists() else {"stage": "not_started"}
    handle = output / ".lock"
    active = False
    if handle.exists():
        with handle.open() as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                active = True
    report["active"] = active
    if not active and report["stage"] in ("starting", "training", "evaluating", "resuming"):
        report["stage"] = "interrupted"
    progress = output / "progress.json"
    if progress.exists():
        report["checkpoint"] = str(output / "state.pt")
        report["progress"] = read(progress)
    return report


def resources():
    return {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
            "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1",
            "OPENBLAS_NUM_THREADS": "2", "RAYON_NUM_THREADS": "2"}


def evaluate(root, output):
    from .benchmark_report import compare
    from .vision import regression

    def invoke(module, *args):
        subprocess.run([sys.executable, "-m", f"electronics_ai.{module}", *map(str, args)],
                       check=True, env=resources())

    reports = {}
    for label, folder in (("E0", root / "E0"), ("E1", output / "bench")):
        adapter = [] if label == "E0" else ["--adapter", output / "adapter"]
        for split in ("development", "evaluation"):
            invoke("benchmark", "run", "post", folder / f"text-{split}", "--split", split, *adapter)
        invoke("agent_benchmark", "run", "post", folder / "agent", *adapter)
        invoke("phase4_structural", root / "prepared/audit.json", folder / "structural", *adapter)
        visual = folder / "vision"
        # Vision runs are short and non-resumable per case. Preserve any interrupted attempt.
        if visual.exists() and (not (visual / "report.json").exists() or read(visual / "report.json")["status"] != "passed"):
            visual.rename(folder / f"vision-interrupted-{time.time_ns()}")
        if not visual.exists():
            invoke("vision", "run", "post", visual, "--encoder-device", "cuda", *adapter)
        report = {split: read(folder / f"text-{split}" / "report.json")
                  for split in ("development", "evaluation")}
        for split, item in report.items():
            item["technically_incorrect_rate_among_scored"] = (
                item["overall"]["incorrect"] / item["overall"]["scored"] if item["overall"]["scored"] else None
            )
        agent = read(folder / "agent/report.json")
        sight = read(visual / "report.json")
        structural = read(folder / "structural/report.json")
        reports[label] = {"text": {split: {k: item[k] for k in (
            "overall", "by_domain", "by_evaluator", "by_difficulty", "technically_incorrect_rate_among_scored",
        )} for split, item in report.items()}, "agent": {k: agent[k] for k in ("by_split", "by_category")},
            "structural": {k: structural[k] for k in ("overall", "by_domain", "by_evaluator", "by_language")},
            "vision": {k: sight[k] for k in ("correct", "total", "visual_sha256")}}
    for split in ("development", "evaluation"):
        reports[f"text_comparison_{split}"] = compare(
            root / f"E0/text-{split}/report.json", output / f"bench/text-{split}/report.json",
            output / f"comparison/text-{split}")
    reports["structural_comparison"] = compare(root / "E0/structural/report.json",
        output / "bench/structural/report.json", output / "comparison/structural")
    agents = [{r["id"]: r for r in map(json.loads, (folder / "agent/answers.jsonl").read_text().splitlines())}
              for folder in (root / "E0", output / "bench")]
    if not agents[0] or agents[0].keys() != agents[1].keys():
        raise ValueError("Agentic comparison requires identical case coverage")
    reports["agent_comparison"] = {
        name: sorted(key for key in agents[0] if good[key]["correct"] and not bad[key]["correct"])
        for name, good, bad in (("lost_cases", *agents), ("gained_cases", *agents[::-1]))
    }
    reports["vision_regression"] = regression(read(root / "E0/vision/report.json"),
                                               read(output / "bench/vision/report.json"))
    return reports


def probe(root, config, retry=False):
    env = resources()
    args = [sys.executable, "-m", "electronics_ai.phase4", "--root", str(root)]
    config_snapshot = root / "probe-config.toml"
    if config_snapshot.exists():
        if not retry:
            raise FileExistsError(f"{config_snapshot} exists. Use probe --retry to preserve and replace the previous attempt.")
        archive = root / f"probe-attempt-{time.time_ns()}"
        archive.mkdir()
        for name in ("probe-config.toml", "probe-reference", "probe-resume", "probe-result.json"):
            source = root / name
            if source.exists():
                source.rename(archive / name)
    config_snapshot.write_bytes(CONFIG.read_bytes())
    for target, stop in (("probe-reference", 3), ("probe-resume", 2), ("probe-resume", 3)):
        subprocess.run([*args, "probe-step", target, str(stop)], env=env, check=True)

    return summarize_probe(root, config)


def summarize_probe(root, config):
    import torch

    config_snapshot = root / "probe-config.toml"
    reference = torch.load(root / "probe-reference/state.pt", weights_only=True)
    resumed = torch.load(root / "probe-resume/state.pt", weights_only=True)
    exact = {key: equal_state(torch, reference[key], resumed[key])
             for key in ("identity", "step", "adapter", "optimizer", "scheduler", "rng")}
    exact["loss_and_schedule"] = [
        {k: v for k, v in row.items() if k != "seconds"} for row in reference["history"]
    ] == [{k: v for k, v in row.items() if k != "seconds"} for row in resumed["history"]]
    updated = any(torch.count_nonzero(value).item() for key, value in reference["adapter"].items()
                  if key.endswith(".lora_B.weight"))
    finite = all(torch.isfinite(value).all().item() for value in reference["adapter"].values())
    path = sorted((root / "probe-reference").glob("report-*.json"))[-1]
    report = read(path)
    attempts = [read(p) for folder in ("probe-reference", "probe-resume") for p in sorted((root / folder).glob("report-*.json"))]
    audit = read(root / "prepared/audit.json")
    steady = report["steps"][1:]  # CUDA compilation during step 1 is a separate one-time cost.
    rate = sum(row["tokens"] for row in steady) / sum(row["seconds"] for row in steady)
    estimates = {}
    accumulation = config["training"]["accumulation"]
    steady_median = median(row["seconds"] for row in steady)
    for key, row in audit["experiments"].items():
        steps = (row["examples"] + accumulation - 1) // accumulation
        estimates[key] = {"seconds_by_tokens": row["tokens"] / rate, "seconds_by_steps": steps * steady_median,
                          "steps": steps, "tokens": row["tokens"], "supervised_tokens": row["supervised_tokens"]}
    perf = {"passed": all(exact.values()) and updated and finite and attempts[-1]["resumed_from"] == 2,
            "updated_finite_adapter": updated and finite,
            "exact_resume": exact, "resumed_from": attempts[-1]["resumed_from"], "measured": report["measured"],
            "resources": {key: (min if key == "min_ram_available_bytes" else max)(values)
                          for key in report["resources"]
                          if (values := [a["resources"][key] for a in attempts if a["resources"][key] is not None])},
            "steady_tokens_per_second": rate, "steady_median_step_seconds": steady_median,
            "steady_supervised_tokens_per_second": sum(row["supervised_tokens"] for row in steady) / sum(row["seconds"] for row in steady),
            "cold_step_seconds": report["steps"][0]["seconds"],
            "training_only_projections": estimates, "config_sha256": file_sha(config_snapshot),
            "audit_sha256": file_sha(root / "prepared/audit.json"), "identity": report["identity"]}
    atomic_json(root / "probe-result.json", perf)
    if not perf["passed"]:
        raise RuntimeError("The fresh-process resume did not exactly match the uninterrupted run")
    return perf


def launch(root):
    output = root / "E1"
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = status(output)
        if result["stage"] == "completed":
            return result
        proof = read(root / "probe-result.json")
        tracked_code = (Path(__file__).with_name("phase4_train.py"),
                        Path(__file__).parent / "factory/industrial_probe.py")
        if (not proof["passed"] or proof["config_sha256"] != file_sha(CONFIG)
                or proof["audit_sha256"] != file_sha(root / "prepared/audit.json")
                or any(proof["identity"]["code_sha256"][path.name] != file_sha(path) for path in tracked_code)):
            raise ValueError("E1 requires the passing probe for this configuration and audited dataset")
        frozen = output / "config.toml"
        if frozen.exists() and file_sha(frozen) != file_sha(CONFIG):
            raise ValueError("Resumption requires the same experiment TOML")
        if not frozen.exists():
            frozen.write_bytes(CONFIG.read_bytes())
        with (output / "process.log").open("ab", buffering=0) as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "electronics_ai.phase4", "--root", str(root), "worker", str(lock.fileno())],
                cwd=Path.cwd(), stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=resources(),
                start_new_session=True, pass_fds=(lock.fileno(),),
            )
        return {"pid": process.pid, "output": str(output), "log": str(output / "process.log")}


def worker(root, descriptor):
    output = root / "E1"
    os.fstat(descriptor)  # Hold the lock inherited from launch for the whole job.
    pid = os.getpid()

    def progress(stage, **fields):
        atomic_json(output / "status.json", {"pid": pid, "stage": stage, **fields})

    try:
        progress("training")
        with (output / "config.toml").open("rb") as stream:
            config = tomllib.load(stream)
        if not (output / "result.json").exists():
            report = run(root / "prepared", output, config)
            if report["status"] != "completed":
                progress("paused")
                return
        result = read(output / "result.json")
        if file_sha(output / "adapter/adapter_model.safetensors") != result["adapter_sha256"]:
            raise ValueError("The saved E1 adapter differs from its result manifest")
        progress("evaluating")
        reports = evaluate(root, output)
        training = read(sorted(output.glob("report-*.json"))[-1])
        atomic_json(output / "report.json", {"experiment": "E1", "checkpoint": str(output / "state.pt"),
                   "train": {k: training[k] for k in ("identity", "development", "measured", "resources")},
                   "evaluation": reports, "private_evaluation": "reserved"})
        progress("completed", report=str(output / "report.json"), vision_passed=reports["vision_regression"]["passed"])
    except BaseException as error:
        progress("failed", error=f"{type(error).__name__}: {error}")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("release", type=Path)
    commands.add_parser("probe").add_argument("--retry", action="store_true")
    for cmd in ("summarize-probe", "start", "resume", "status"):
        commands.add_parser(cmd)
    sub = commands.add_parser("probe-step")
    sub.add_argument("directory", choices=("probe-reference", "probe-resume"))
    sub.add_argument("limit", type=int)
    commands.add_parser("worker").add_argument("descriptor", type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command in ("start", "resume"):
        result = launch(root)
    elif args.command == "status":
        result = status(root / "E1")
    elif args.command == "worker":
        worker(root, args.descriptor)
        return
    else:
        cfg = root / "probe-config.toml" if args.command in ("probe-step", "summarize-probe") else CONFIG
        with cfg.open("rb") as stream:
            config = tomllib.load(stream)
        if args.command == "prepare":
            from .phase4_data import prepare
            prepare(args.release, root / "prepared", config)
            result = {"audit": str(root / "prepared/audit.json")}
        elif args.command == "probe":
            result = probe(root, config, args.retry)
        elif args.command == "summarize-probe":
            result = summarize_probe(root, config)
        else:
            run(root / "prepared", root / args.directory, config, smoke=True, stop_after=args.limit)
            return
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
