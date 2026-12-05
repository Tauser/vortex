"""Ensaios de capacidade de treino com sequências sintéticas de tamanho exato."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .config import load_config
from .hardware import gpus
from .training import training_rows

PROMPT = "Repita a palavra de teste para verificar o comprimento do lote sintético."


def prepare(tokenizer, length):
    for words in range(length, 0, -1):
        row = {"prompt": PROMPT, "answer": "teste" + " teste" * (words - 1)}
        ids, _ = training_rows(tokenizer, [row], length + 64)[0]
        if len(ids) == length:
            return row
    raise ValueError(f"Não consegui produzir exatamente {length} tokens.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from transformers import AutoTokenizer

    source = Path("configs/smoke.toml")
    model = load_config(source).model
    tokenizer = AutoTokenizer.from_pretrained(model.id, revision=model.revision, local_files_only=True)
    records = []
    for length in (128, 256, 512, 1024):
        record = {"requested_tokens": length}
        if length == 1024 and (
            records[-1]["status"] != "passed" or records[-1]["global_headroom_mib"] < 768
            or (gpus()[0]["free_mib"] or 0) < 9000
        ):
            record.update(status="skipped", reason="Margem de VRAM abaixo do limiar de 768 MiB no ensaio de 512 ou GPU indisponível.")
        else:
            row = prepare(tokenizer, length)
            data = args.output / f"{length}.jsonl"
            data.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
            config = args.output / f"{length}.toml"
            config.write_text(
                source.read_text().replace("context = 512", f"context = {length}").replace(
                    "../datasets/smoke/train.jsonl", data.name
                ), encoding="utf-8",
            )
            run = args.output / str(length)
            command = [sys.executable, "-u", "-m", "electronics_ai", "--config", str(config), "smoke", str(run)]
            with (args.output / f"{length}.log").open("w", encoding="utf-8") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
            report_file = run / "result.json"
            report = json.loads(report_file.read_text(encoding="utf-8")) if report_file.exists() else {}
            record.update(
                status=report.get("status", "failed"), exit_code=result.returncode,
                actual_tokens=report.get("max_example_tokens"),
                global_peak_mib=report.get("gpu_peak_used_mib", {}).get("0"),
                torch_allocated_bytes=report.get("torch_peak_allocated_bytes"),
                torch_reserved_bytes=report.get("torch_peak_reserved_bytes"),
                peak_temp_c=report.get("gpu_peak_temp_c", {}).get("0"), error=report.get("error"),
            )
            if record["global_peak_mib"] is not None:
                record["global_headroom_mib"] = gpus()[0]["total_mib"] - record["global_peak_mib"]
            if record["status"] == "passed" and record["actual_tokens"] != length:
                record.update(status="failed", error="Tamanho efetivo divergente do solicitado.")
        records.append(record)
        (args.output / "summary.json").write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(record, ensure_ascii=False), flush=True)
    return int(any(record["status"] == "failed" for record in records))


if __name__ == "__main__":
    raise SystemExit(main())
