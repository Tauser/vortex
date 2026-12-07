"""Local llama-server backend for Qwen4 GGUF and the capacity probe.

The server runs from an isolated build (``QWEN4_HOME``) and listens on 127.0.0.1 only.
Prompts are rendered by the server's own embedded chat template (``/apply-template``)
and generated through raw ``/completion`` calls, so the thinking budget, forced closing
and tool-call parsing are identical to the transformers backend.
"""

import hashlib
import json
import os
import random
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from urllib import error, request

from ..benchmark_data import write_json
from ..hardware import Monitor, gpus

HOME = Path(os.environ.get("QWEN4_HOME", "/home/tauser/vortex-qwen4"))
SERVER = HOME / "src/llama.cpp/build/bin/llama-server"
GGUF = HOME / "models/unsloth-Qwen4-35B-A3B-GGUF-85a5118"
REPOSITORY = {"id": "unsloth/Qwen4-35B-A3B-GGUF", "revision": "85a51187d937d87d799be9a10fa30732ee31432c",
              "base": "Qwen/Qwen4-35B-A3B", "base_revision": "849378c8db0d4537b7c6731738147378729d8920",
              "llama_cpp": "b13041 (56354d960f6da37d0de1d52f3cc5254b24298423)"}
def _profile(quant, **overrides):
    folder = GGUF / quant
    return {"model": folder / f"Qwen4-35B-A3B-{quant}-00001-of-00002.gguf", "mmproj": GGUF / "mmproj-BF16.gguf",
            "quant": quant, "context": 16384, "n_cpu_moe": 22, "threads": 10, "extra": [], **overrides}


# Engram (per-layer n-gram table) on the CPU side and read lazily from the SSD through mmap.
# The routed experts of the first ``n_cpu_moe`` layers stay in system RAM. llama.cpp --fit
# refuses to run together with -ot, so the split was measured: at 16k context, 22 CPU layers
# gave the best decode speed on the RTX 4070 (runs/phase42/sweep). Fewer CPU layers fill the
# 12 GiB and WDDM starts paging VRAM to system memory, which is slower. The vision projector
# needs about 0.9 GB more, so vision servers move three more layers to the CPU.
PROFILES = {
    "qwen4-iq4xs": _profile("UD-IQ4_XS"),
    "qwen4-iq4xs-moecache": _profile("UD-IQ4_XS", n_cpu_moe=26, extra=["--moe-cache-mib", "1536"]),
    "qwen4-iq4xs-resident": _profile("UD-IQ4_XS", extra=["--lazy-mode", "off"]),
    "qwen4-iq4xs-mtp": _profile("UD-IQ4_XS", extra=["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]),
}
if "QWEN4_N_CPU_MOE" in os.environ:  # pin the expert split for a probe instead of --fit
    for _spec in PROFILES.values():
        _spec["n_cpu_moe"] = int(os.environ["QWEN4_N_CPU_MOE"])


def call(port, route, payload=None, timeout=1800):
    opener = request.build_opener(request.ProxyHandler({}))
    data = json.dumps(payload).encode() if payload is not None else None
    req = request.Request(f"http://127.0.0.1:{port}{route}", data=data, headers={"Content-Type": "application/json"})
    with opener.open(req, timeout=timeout if payload is not None else 5) as response:
        return json.load(response)


def command(profile, port, context=None, vision=False, extra=()):
    spec = PROFILES[profile]
    args = [str(SERVER), "-m", str(spec["model"]), "--host", "127.0.0.1", "--port", str(port),
            "-c", str(context or spec["context"]), "--load-mode", "mmap", "--lazy-mode", "on",
            "-ot", "per_layer_token_embd=CPU", "-fa", "on", "--jinja", "--parallel", "1",
            "--threads", str(spec["threads"]), "--threads-batch", str(spec["threads"]), "--no-webui",
            "--metrics", "--seed", "3407"]
    if not vision:  # raw /completion text: keep control tokens such as <tool_call>, as the HF backend does
        args.append("--special")
    if spec["n_cpu_moe"] is not None:  # explicit split: llama.cpp --fit cannot run together with -ot
        args += ["-ngl", "999", "--n-cpu-moe", str(spec["n_cpu_moe"] + (3 if vision else 0))]
    if vision:
        args += ["--mmproj", str(spec["mmproj"])]
    # Later flags win in llama.cpp's parser, so profile extras can override the defaults above.
    return [*args, *spec["extra"], *extra]


def process_io(pid):
    values = {}
    try:
        for line in Path(f"/proc/{pid}/io").read_text().splitlines():
            key, value = line.split(":")
            values[key] = int(value)
        status = Path(f"/proc/{pid}/status").read_text()
        for key in ("VmRSS", "VmHWM", "RssAnon", "RssFile"):
            values[key] = int(next(l for l in status.splitlines() if l.startswith(key)).split()[1]) * 1024
    except (FileNotFoundError, StopIteration, ProcessLookupError):
        pass
    return values


def disk_read_bytes():
    total = 0
    for line in Path("/proc/diskstats").read_text().splitlines():
        parts = line.split()
        if parts[2].startswith("sd") and not parts[2][-1].isdigit():
            total += int(parts[5]) * 512
    return total


class LlamaBackend:
    family = "qwen4"
    name = "llama-server"

    def __init__(self, port, profile, process, log_path, vision=False):
        self.port, self.profile, self.process, self.log_path = port, profile, process, log_path
        self.vision = vision
        self.mmproj_path = PROFILES[profile]["mmproj"] if vision else None
        props = call(port, "/props")
        template = props.get("chat_template", "")
        self.template_sha256 = hashlib.sha256(template.encode()).hexdigest()
        self.context = props.get("default_generation_settings", {}).get("n_ctx")

    def render(self, messages, tools, thinking):
        # llama-server passes enable_thinking=true by default; the Qwen4 template rejects it together
        # with reasoning_effort=off, so "off" is requested through enable_thinking=false (equivalent).
        kwargs = {"enable_thinking": True, "reasoning_effort": "high"} if thinking else {"enable_thinking": False}
        payload = {"messages": messages, "chat_template_kwargs": kwargs}
        if tools:
            payload["tools"] = tools
        return call(self.port, "/apply-template", payload)["prompt"]

    @staticmethod
    def opens_thinking(prompt):
        return prompt.rstrip().endswith("<think>")

    def complete(self, prompt, max_tokens, sampling, seed, stop=None, cache=True):
        payload = {"prompt": prompt, "n_predict": max_tokens, "seed": seed, "cache_prompt": cache,
                   "temperature": sampling.get("temperature", 0.0), "top_p": sampling.get("top_p", 1.0),
                   "top_k": sampling.get("top_k", 0) if sampling.get("temperature", 0) > 0 else 1,
                   "min_p": sampling.get("min_p", 0.0), "presence_penalty": sampling.get("presence_penalty", 0.0),
                   "repeat_penalty": 1.0, "stream": False, "return_tokens": True}
        if stop:
            payload["stop"] = [stop]
        started = time.perf_counter()
        reply = call(self.port, "/completion", payload)
        timings = reply["timings"]
        finish = {"eos": "eos", "word": "stop", "limit": "length"}.get(reply.get("stop_type"), reply.get("stop_type"))
        text = reply["content"]
        if finish == "eos":  # with --special the end-of-generation piece is printed; HF drops it
            for piece in EOG_PIECES:
                text = text.removesuffix(piece)
        return {"text": text, "tokens": timings["predicted_n"], "finish": finish,
                "prompt_tokens": reply.get("tokens_evaluated", timings["prompt_n"]),
                "ttft_s": timings["prompt_ms"] / 1000, "decode_s": timings["predicted_ms"] / 1000,
                "prompt_n": timings["prompt_n"], "prompt_per_second": timings.get("prompt_per_second"),
                "predicted_per_second": timings.get("predicted_per_second"), "wall_s": time.perf_counter() - started}

    def describe(self):
        spec = PROFILES[self.profile]
        return {"backend": self.name, **REPOSITORY, "profile": self.profile, "quant": spec["quant"],
                "n_cpu_moe": spec["n_cpu_moe"], "context": self.context, "template_sha256": self.template_sha256}


EOG_PIECES = ("<|im_end|>", "<|endoftext|>")


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def launched(profile, folder, context=None, vision=False, extra=(), timeout=900):
    folder.mkdir(parents=True, exist_ok=True)
    port = free_port()
    log_path = folder / f"server-{time.time_ns()}.log"
    argv = command(profile, port, context, vision, extra)
    env = dict(os.environ)
    with log_path.open("x") as log:
        log.write(json.dumps(argv) + "\n")
        log.flush()
        started = time.perf_counter()
        process = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            deadline = time.monotonic() + timeout
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"llama-server exited with {process.returncode}; see {log_path}")
                try:
                    if call(port, "/health").get("status") == "ok":
                        break
                except (error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError):
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError("llama-server did not become ready")
                time.sleep(1)
            yield port, process, log_path, time.perf_counter() - started
        finally:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@contextmanager
def serving(profile, folder, log, context=None, vision=False):
    with launched(profile, folder, context, vision) as (port, process, log_path, load_s):
        log(f"llama-server ready in {load_s:.1f}s on port {port} ({log_path})")
        yield LlamaBackend(port, profile, process, log_path, vision)


FILLER_WORDS = ("resistor", "capacitor", "inductor", "node", "ground", "supply", "divider", "op-amp", "gain",
                "filter", "ripple", "MOSFET", "gate", "drain", "source", "trace", "via", "copper", "thermal", "relay")


def haystack(tokens_wanted, seed=3407):
    """Deterministic engineering-notes filler with a needle near the start."""
    rng = random.Random(seed)
    needle = f"Bench note 0: the calibration resistor RCAL{rng.randrange(100, 999)} measures {rng.randrange(1000, 9999)} ohms."
    lines, words = [needle], 12
    index = 1
    while words < tokens_wanted * 0.68:  # about 1.4 tokens per word for this vocabulary
        parts = [rng.choice(FILLER_WORDS) for _ in range(14)]
        lines.append(f"Bench note {index}: R{index} = {rng.randrange(1, 999)} ohm; " + " ".join(parts) + ".")
        words += 20
        index += 1
    return "\n".join(lines), needle


def capacity_probe(profile, contexts, output, log):
    """Load the model at increasing context sizes and measure speed, memory and stability."""
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for context in contexts:
        folder = output / f"ctx-{context}"
        folder.mkdir(parents=True, exist_ok=True)
        disk_before = disk_read_bytes()
        monitor = Monitor(folder / "resources.jsonl")
        record = {"context": context, "profile": profile, **REPOSITORY, "n_cpu_moe": PROFILES[profile]["n_cpu_moe"]}
        try:
            with monitor, launched(profile, folder, context) as (port, process, log_path, load_s):
                record.update(load_s=load_s, after_load=process_io(process.pid), argv=command(profile, port, context),
                              gpu_after_load=gpus(), disk_read_during_load=disk_read_bytes() - disk_before)
                backend = LlamaBackend(port, profile, process, log_path)
                runs = []
                for fraction in (0.25, 0.5, 0.9):
                    target = int(context * fraction) - 96
                    words = target
                    while True:  # size the filler by real token count, leaving room for 64 new tokens
                        text, needle = haystack(words)
                        messages = [{"role": "user", "content": text + "\n\nWhat value does the calibration resistor "
                                     "in bench note 0 measure? Answer with the number of ohms only."}]
                        prompt = backend.render(messages, None, False)
                        count = len(call(port, "/tokenize", {"content": prompt, "add_special": False,
                                                             "parse_special": True})["tokens"])
                        if count <= target:
                            break
                        words = int(words * target / count * 0.98)
                    io_before, disk_mid = process_io(process.pid), disk_read_bytes()
                    try:
                        reply = backend.complete(prompt, 64, {"temperature": 0.0}, 3407, cache=False)
                    except Exception as failure:  # keep measuring the other fills
                        runs.append({"fraction": fraction, "prompt_tokens": count, "status": "failed",
                                     "error": f"{type(failure).__name__}: {failure}"})
                        log(f"ctx={context} fill={fraction} failed: {failure}")
                        continue
                    expected = needle.split("measures ")[1].split(" ")[0]
                    runs.append({"fraction": fraction, "status": "ok", "prompt_tokens": reply["prompt_n"],
                                 "prompt_per_second": reply["prompt_per_second"],
                                 "predicted_per_second": reply["predicted_per_second"], "ttft_s": reply["ttft_s"],
                                 "generated": reply["tokens"], "needle_found": expected in reply["text"],
                                 "answer": reply["text"][:120], "wall_s": reply["wall_s"],
                                 "process_read_bytes": process_io(process.pid).get("read_bytes", 0) - io_before.get("read_bytes", 0),
                                 "disk_read_bytes": disk_read_bytes() - disk_mid})
                    log(f"ctx={context} fill={fraction} pp={reply['prompt_per_second']:.1f} t/s "
                        f"tg={reply['predicted_per_second']:.1f} t/s ttft={reply['ttft_s']:.2f}s needle={runs[-1]['needle_found']}")
                # Stability: three short generations back to back on a warm cache.
                short = backend.render([{"role": "user", "content": "Explain in two sentences what a decoupling capacitor does."}], None, False)
                repeats = [backend.complete(short, 128, {"temperature": 0.0}, 3407, cache=False) for _ in range(3)]
                record.update(runs=runs, short_decode_tokens_per_s=[r["predicted_per_second"] for r in repeats],
                              short_ttft_s=[r["ttft_s"] for r in repeats],
                              deterministic=len({r["text"] for r in repeats}) == 1, alive=process.poll() is None,
                              after_runs=process_io(process.pid),
                              status="ok" if all(r["status"] == "ok" for r in runs) else "partial")
        except Exception as failure:  # record the limit and continue with the report
            record.update(status="failed", error=f"{type(failure).__name__}: {failure}")
            log(f"ctx={context} failed: {failure}")
        record["resources"] = {"global_peak_mib": monitor.peak_used_mib.get(0), "peak_temp_c": monitor.peak_temp_c.get(0),
                               "min_ram_available_bytes": monitor.min_ram_available}
        record["disk_read_total"] = disk_read_bytes() - disk_before
        write_json(folder / "result.json", record)
        results.append(record)
        if record["status"] == "failed":
            break
    write_json(output / f"summary-ncmoe{PROFILES[profile]['n_cpu_moe']}.json", {"profile": profile, "results": results})
    return results
