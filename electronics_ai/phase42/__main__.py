"""Phase 4.2 command line.

    python -m electronics_ai.phase42 hf E0 think text-development
    python -m electronics_ai.phase42 llama qwen4-iq4xs think text-development
    python -m electronics_ai.phase42 probe qwen4-iq4xs --contexts 4096 8192
    python -m electronics_ai.phase42 report
"""

import argparse
import fcntl
import signal
import sys
import tomllib
from pathlib import Path

from .protocol import mode
from .suites import SUITES, evaluate

OUTPUT = Path("runs/phase42")
ADAPTERS = {"E0": None, "E1.1-B": Path("runs/phase41/E1.1-B/adapter"), "L1": Path("runs/phase43/L1/adapter"), "T1": Path("runs/phase43/T1/adapter"), "T2": Path("runs/phase43/T2/adapter"), "T3": Path("runs/phase43/T3/adapter")}


def log(message):
    print(message, flush=True)


def stop(signum, _frame):
    # Turn SIGTERM into an exception so context managers stop the llama-server they own.
    raise SystemExit(128 + signum)


def main():
    signal.signal(signal.SIGTERM, stop)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_subparsers(dest="action", required=True)
    hf = actions.add_parser("hf", help="Qwen3.5-4B BF16 (transformers)")
    hf.add_argument("model", choices=tuple(ADAPTERS))
    hf.add_argument("mode", choices=("off", "think"))
    hf.add_argument("suites", nargs="+", choices=SUITES)
    llama = actions.add_parser("llama", help="Qwen4 GGUF through a local llama-server")
    llama.add_argument("profile")
    llama.add_argument("mode", choices=("off", "think"))
    llama.add_argument("suites", nargs="+", choices=(*SUITES, "vision", "assisted-structural"))
    for sub in (hf, llama):
        sub.add_argument("--thinking-budget", type=int, default=4096)
        sub.add_argument("--answer-budget", type=int, default=256)
        sub.add_argument("--tag", default="")
    probe = actions.add_parser("probe", help="llama-server capacity probe")
    probe.add_argument("profile")
    probe.add_argument("--contexts", type=int, nargs="+", default=[4096])
    assisted = actions.add_parser("assisted", help="tool-assisted resolution with Python and ngspice tools")
    assisted.add_argument("backend", choices=("hf", "llama"))
    assisted.add_argument("model")
    assisted.add_argument("mode", choices=("off", "think"))
    assisted.add_argument("--thinking-budget", type=int, default=4096)
    teacher = actions.add_parser("teacher", help="Qwen4 teacher pilot with ngspice validation")
    teacher.add_argument("profile")
    teacher.add_argument("mode", choices=("off", "think"))
    teacher.add_argument("--count", type=int, default=40)
    teacher.add_argument("--answer-budget", type=int, default=512)
    actions.add_parser("oracle", help="deterministic ngspice/Python reference without a model")
    actions.add_parser("report", help="consolidate the Phase 4.2 matrix")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.action == "report":
        from .report import consolidate

        consolidate(OUTPUT)
        return
    if args.action == "oracle":
        from .assisted import oracle

        oracle(OUTPUT / "oracle")
        return
    # One GPU job at a time.
    with (OUTPUT / ".gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "probe":
            from .llama_backend import capacity_probe

            capacity_probe(args.profile, args.contexts, OUTPUT / "capacity" / args.profile, log)
            return
        if args.action == "teacher":
            from .llama_backend import serving
            from .teacher import run_teacher

            settings = mode(args.mode, "qwen4", 4096, args.answer_budget)
            suffix = "" if args.answer_budget == 512 else f"-a{args.answer_budget}"
            with serving(args.profile, OUTPUT / "servers", log) as backend:
                run_teacher(backend, settings, OUTPUT / args.profile / f"teacher-{args.mode}{suffix}",
                            {"model": args.profile, "backend": backend.describe()}, log, args.count)
            return
        if args.action == "assisted":
            from .assisted import run_assisted

            run_assisted(args, OUTPUT, log)
            return
        family = "qwen3.5" if args.action == "hf" else "qwen4"
        settings = mode(args.mode, family, args.thinking_budget, args.answer_budget)
        label = args.model if args.action == "hf" else args.profile
        folder = OUTPUT / label / (args.mode + (f"-{args.tag}" if args.tag else ""))
        if args.action == "hf":
            from .hf_backend import HFBackend

            checkpoint = tomllib.loads(Path("configs/electrobench.toml").read_text())["models"]["post"]
            adapter = ADAPTERS[args.model]
            backend = HFBackend(checkpoint, adapter, context=1024 + args.thinking_budget + args.answer_budget + 1024)
            identity = {"model": label, "checkpoint": checkpoint, "adapter": str(adapter) if adapter else None,
                        "backend": backend.describe()}
            for suite in args.suites:
                evaluate(backend, suite, settings, folder / suite, identity, log)
            return
        from .llama_backend import serving

        with serving(args.profile, OUTPUT / "servers", log, vision="vision" in args.suites) as backend:
            identity = {"model": label, "backend": backend.describe()}
            for suite in args.suites:
                if suite == "vision":
                    from .vision_llama import run_vision

                    run_vision(backend, settings, folder / suite, identity, log)
                else:
                    evaluate(backend, suite, settings, folder / suite, identity, log)


if __name__ == "__main__":
    sys.exit(main())
