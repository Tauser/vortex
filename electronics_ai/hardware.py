"""Inventário WSL, verificação CUDA e amostragem de recursos."""

import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from threading import Event, Thread


def memory() -> dict[str, int]:
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}:
            values[key] = int(value.split()[0]) * 1024
    return values


def gpus() -> list[dict]:
    fields = ("index", "name", "driver_version", "memory.total", "memory.used",
              "memory.free", "temperature.gpu", "utilization.gpu")
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=4,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"nvidia-smi indisponível: {error}") from error

    def number(value):
        return int(value) if value.isdecimal() else None

    return [
        dict(index=number(index), name=name, driver=driver, total_mib=number(total),
             used_mib=number(used), free_mib=number(free), temp_c=number(temp), utilization_pct=number(util))
        for index, name, driver, total, used, free, temp, util
        in csv.reader(result.stdout.splitlines(), skipinitialspace=True)
    ]


def diagnose() -> dict:
    packages = {}
    for package in ("torch", "unsloth", "unsloth-zoo", "transformers", "peft", "bitsandbytes", "trl"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None

    import torch

    cuda = {"available": torch.cuda.is_available(), "runtime": torch.version.cuda}
    if cuda["available"]:
        cuda["device"] = torch.cuda.get_device_name()
        cuda["capability"] = torch.cuda.get_device_capability()
        cuda["bf16"] = torch.cuda.is_bf16_supported(including_emulation=False)
        if cuda["bf16"]:
            x = torch.ones((512, 512), device="cuda", dtype=torch.bfloat16)
            cuda["bf16_matmul"] = bool(((x @ x) == 512).all().item())
    try:
        gpu_info = {"gpus": gpus()}
    except RuntimeError as error:
        gpu_info = {"gpu_error": str(error)}
    return {
        "kernel": platform.release(), "distro": os.environ.get("WSL_DISTRO_NAME"),
        "cwd": str(Path.cwd().resolve()), "python": platform.python_version(),
        "python_executable": sys.executable, "venv": sys.prefix if sys.prefix != sys.base_prefix else None,
        "cpus": len(os.sched_getaffinity(0)), "ram": memory(),
        "disk_free_bytes": shutil.disk_usage(".").free, "packages": packages,
        "cuda": cuda, **gpu_info,
    }


class Monitor:
    def __init__(self, output: Path, interval: float = 1):
        self.output = output
        self.interval = interval
        self.stop = Event()
        self.worker = Thread(target=self._record)
        self.peak_used_mib = {}
        self.peak_temp_c = {}
        self.min_ram_available = None
        self.error = None

    def __enter__(self):
        self.file = self.output.open("x", encoding="utf-8", buffering=1)
        try:
            self.worker.start()
        except BaseException:
            self.file.close()
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop.set()
        self.worker.join()
        self.file.close()
        if exc_type is None and self.error is not None:
            raise RuntimeError("O monitoramento de recursos falhou.") from self.error

    def _record(self):
        try:
            while True:
                available = memory()["MemAvailable"]
                if self.min_ram_available is None or available < self.min_ram_available:
                    self.min_ram_available = available
                sample = {"unix_s": time.time(), "ram_available_bytes": available}
                try:
                    sample["gpus"] = gpus()
                    for gpu in sample["gpus"]:
                        for field, maxima in (("used_mib", self.peak_used_mib), ("temp_c", self.peak_temp_c)):
                            if gpu[field] is not None:
                                index = gpu["index"]
                                maxima[index] = max(maxima.get(index, 0), gpu[field])
                except RuntimeError as error:
                    sample["gpu_error"] = str(error)
                self.file.write(json.dumps(sample) + "\n")
                if self.stop.wait(self.interval):
                    break
        except Exception as error:
            self.error = error
