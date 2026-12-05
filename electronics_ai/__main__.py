"""CLI para diagnóstico, modelo local e ensaio de treinamento."""

import argparse
import json
import os
import time
from contextlib import suppress
from pathlib import Path

from .config import load_config
from .hardware import Monitor, diagnose


def main():
    parser = argparse.ArgumentParser(prog="python -m electronics_ai")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("diagnose", help="Inventário do ambiente e teste BF16")
    commands.add_parser("download", help="Baixar a revisão exata do modelo")
    monitor = commands.add_parser("monitor", help="Amostrar RAM, VRAM e temperatura")
    monitor.add_argument("output", type=Path)
    monitor.add_argument("--duration", type=float, default=10)
    smoke = commands.add_parser("smoke", help="Testar inferência, SFT e recuperação LoRA")
    smoke.add_argument("output", type=Path)
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    if args.command == "diagnose":
        result = diagnose()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["cuda"].get("bf16_matmul") else 1
    if args.command == "monitor":
        if not 0 < args.duration <= 3600:
            parser.error("A duração deve ser maior que zero e de até 3.600 segundos.")
        with Monitor(args.output), suppress(KeyboardInterrupt):
            time.sleep(args.duration)
        return 0
    experiment = load_config(args.config)
    if args.command == "download":
        from huggingface_hub import snapshot_download

        print(snapshot_download(experiment.model.id, revision=experiment.model.revision, token=False))
        return 0

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    from .training import run

    run(experiment, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
