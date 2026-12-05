"""Local-only llama-server process with explicit lifecycle and HTTP JSON."""

import json
import socket
import subprocess
import time
from contextlib import contextmanager
from urllib import error, request


def call(port, route, payload=None):
    opener = request.build_opener(request.ProxyHandler({}))
    data = json.dumps(payload).encode() if payload is not None else None
    req = request.Request(f"http://127.0.0.1:{port}{route}", data=data,
                          headers={"Content-Type": "application/json"})
    with opener.open(req, timeout=90 if payload else 2) as response:
        return json.load(response)


def wait_server(process, port):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("llama-server exited before becoming ready")
        try:
            if call(port, "/health")["status"] == "ok":
                return
        except (error.URLError, TimeoutError):
            pass
        time.sleep(0.5)
    raise TimeoutError("llama-server did not become ready")


@contextmanager
def serve(executable, model, log_path, context, gpu_layers, projector=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [
        str(executable.resolve()), "-m", str(model.resolve()), "--host", "127.0.0.1", "--port", str(port),
        "--alias", "local-export", "--ctx-size", str(context), "--n-gpu-layers", str(gpu_layers),
        "--parallel", "1", "--threads", "8", "--threads-batch", "8", "--no-warmup",
        "--chat-template-kwargs", '{"enable_thinking":false}',
    ]
    if projector:
        command.extend(("--mmproj", str(projector.resolve())))
        if not gpu_layers:
            command.append("--no-mmproj-offload")
    with log_path.open("x", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_server(process, port)
            yield port
        finally:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
