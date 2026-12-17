"""Local model connections and hardware measurements for the Windows benchmark."""
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path


PROFILES = {
    "qwen9": {"name": "Qwen 3.5 9B, current setting", "model": "qwen3.5:9b", "backend": "Ollama"},
    "jais-high": {"name": "Jais 3 7B Q4_K_M, capped high effort", "model": "jais3:7b-q4_k_m",
                  "backend": "llama.cpp", "effort": "high"},
    "jais-low": {"name": "Jais 3 7B Q4_K_M, low effort", "model": "jais3:7b-q4_k_m",
                 "backend": "llama.cpp", "effort": "low"},
    "qwen4-off": {"name": "Qwen 3.5 4B, thinking off", "model": "qwen3.5:4b", "backend": "Ollama", "think": False},
    "qwen3-instruct": {"name": "Qwen 3 4B Instruct 2507, no reasoning", "model": "qwen3:4b-instruct-2507-q4_K_M", "backend": "Ollama", "think": False},
    "qwen4": {"name": "Qwen 3.5 4B, thinking on", "model": "qwen3.5:4b",
              "backend": "Ollama", "think": True, "extra_tokens": 256},
    "gemma12": {"name": "Gemma 4 12B IT QAT, thinking off", "model": "gemma4:12b-it-qat",
                "backend": "Ollama", "think": False},
}
JAIS_REPO = "IFM/Jais-3-7B-GGUF:Q4_K_M"
JAIS_SHA256 = "a8caa7fecf38d064f216f66d3d59641c1fbefdca9756af0703f4a872ab852eeb"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def command(args, timeout=10):
    try:
        result = subprocess.run(args, check=True, capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=timeout,
                                creationflags=NO_WINDOW)
        return result.stdout.strip() or result.stderr.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def nvidia_snapshot():
    exe = shutil.which("nvidia-smi")
    if not exe and os.name == "nt":
        for directory in (Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32",
                          Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA Corporation" / "NVSMI"):
            if (directory / "nvidia-smi.exe").is_file():
                exe = str(directory / "nvidia-smi.exe")
                break
    if not exe:
        return []
    fields = ("name", "driver_version", "memory.total", "memory.used", "utilization.gpu")
    for query in (fields + ("temperature.gpu", "clocks.current.sm", "power.draw"), fields):
        out = command([exe, "--query-gpu=" + ",".join(query), "--format=csv,noheader,nounits"], 5)
        if out:
            return [dict(zip(query, (c.strip() for c in line.split(",")))) for line in out.splitlines()]
    return []


def on_ac():
    """Do not infer whether an unreported machine is plugged in."""
    if os.name == "nt":
        import ctypes
        status = (ctypes.c_ubyte * 12)()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)) and status[0] in (0,1):
            return bool(status[0])
    return None


def hardware():
    details = {"on_ac": on_ac(), "os": platform.platform(), "python": platform.python_version(),
               "logical_cores": os.cpu_count(), "cpu": platform.processor(),
               "nvidia": nvidia_snapshot()}
    if os.name == "nt":
        script = (
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8;"
            "$cpu = Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors;"
            "$gpu = Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion,VideoProcessor;"
            "$ram = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory;"
            "[pscustomobject]@{cpu=@($cpu);adapters=@($gpu);memory_bytes=$ram} | ConvertTo-Json -Depth 4 -Compress"
        )
        raw = command(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script], 20)
        try:
            details["windows"] = json.loads(raw)
        except ValueError:
            details["windows"] = {"status": "Adapter inventory unavailable"}
    env = ("OLLAMA_VULKAN", "GGML_VK_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "OLLAMA_NUM_PARALLEL")
    details["device_settings_of_launcher"] = {k: os.environ[k] for k in env if k in os.environ}
    return details


def local_request(port, endpoint, payload=None, timeout=8):
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{port}{endpoint}", body,
                                 {"Content-Type": "application/json"})
    with HTTP.open(req, timeout=timeout) as response:
        return json.loads(response.read(16 * 1024 * 1024))


def ollama_residency(port):
    try:
        info = local_request(port, "/api/ps", timeout=4)
    except (OSError, ValueError):
        return None
    fields = ("name", "model", "digest", "size", "size_vram", "context_length")
    return [{field: row.get(field) for field in fields if field in row} for row in info.get("models", [])]


def release_ollama_models(port, models):
    """Clear benchmark weights left in memory before another model starts."""
    resident = ollama_residency(port)
    if resident is None:
        # The normal Studio launcher can start Ollama during the first trial.
        return {"state": "ollama_unavailable"}
    names = {row.get("name") or row.get("model") for row in resident}
    targets = sorted(names & models)
    result = {"state": "clear", "released": [], "other_models_loaded": len(names - models)}
    if not targets:
        return result

    try:
        for model in targets:
            local_request(port, "/api/generate", {"model": model, "keep_alive": 0, "stream": False})
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            resident = ollama_residency(port)
            if resident is not None and not any((row.get("name") or row.get("model")) in models for row in resident):
                return {**result, "released": targets}
            time.sleep(.25)
    except (OSError, ValueError):
        pass

    return {**result, "state": "blocked", "requested": targets,
            "error": (f"Ollama still has benchmark model memory in use or did not confirm the release ({', '.join(targets)}). "
                      "Let other Ollama jobs finish, stop the loaded models and use Resume a run.")}


def ollama_prepare(port, profile, pull, prepare):
    model = profile["model"]
    request = lambda endpoint, data=None, timeout=8: local_request(port, endpoint, data, timeout)
    if port == 11434:
        prepare(progress=lambda message, _: print(message, flush=True), request=request)
    models = request("/api/tags").get("models", [])
    row = next((row for row in models if row.get("name") == model or row.get("model") == model), None)
    if row is None and pull:
        print(f"Downloading {model} through Ollama. This can take a while.", flush=True)
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/pull",
                                     json.dumps({"model": model, "stream": True}).encode(),
                                     {"Content-Type": "application/json"})
        previous_status = None
        with HTTP.open(req, timeout=180) as reply:
            for line in reply:
                update = json.loads(line)
                if update.get("error"):
                    raise RuntimeError(update["error"])
                status = update.get("status")
                if status != previous_status:
                    print(status, flush=True)
                    previous_status = status
        models = request("/api/tags").get("models", [])
        row = next((row for row in models if row.get("name") == model or row.get("model") == model), None)
    if row is None:
        raise RuntimeError(f"Install {model} in Ollama, or allow the tester to download missing models.")
    return {"model_digest": row.get("digest"), "installed_bytes": row.get("size"),
            "version": request("/api/version").get("version"), "resident_before": ollama_residency(port)}


@contextmanager
def llama_server(plan, folder):
    exe = plan.get("llama_server") or shutil.which("llama-server")
    if not exe:
        raise RuntimeError("Choose llama-server.exe to run Jais. See Read me.md.")
    gguf = plan.get("jais_gguf")
    if not gguf and not plan.get("download"):
        raise RuntimeError("Choose the Jais Q4_K_M GGUF or allow model downloads.")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    weights = ["-m", gguf] if gguf else ["-hf", JAIS_REPO]
    args = [exe, *weights, "--host", "127.0.0.1", "--port", str(port), "--ctx-size", "8192",
            "--parallel", "1", "--n-gpu-layers", "auto", "--jinja", "--no-ui"]
    start = time.monotonic()
    print("Loading Jais. A first download can take a while.", flush=True)
    with (folder / "llama-server.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
        try:
            deadline = start + (3600 if not gguf else 240)
            while True:
                if process.poll() is not None:
                    raise RuntimeError("Jais server stopped during startup. See llama-server.log.")
                try:
                    if local_request(port, "/health", timeout=2).get("status") == "ok":
                        break
                except (OSError, ValueError):
                    pass
                if time.monotonic() >= deadline:
                    raise RuntimeError("Jais server startup timed out. See llama-server.log.")
                time.sleep(.5)
            yield port, {"version": command([exe, "--version"], 5),
                         "weights": Path(gguf).name if gguf else JAIS_REPO,
                         "local_weights_sha256": plan.get("jais_sha256"),
                         "startup_seconds": round(time.monotonic() - start, 3),
                         "requested_context": 8192, "gpu_layers": "auto"}
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def llama_request(port, profile, budget, body, timeout):
    options = body["options"]
    thought = budget if profile["effort"] == "high" else 0
    payload = {"model": body["model"], "messages": [{"role": "system", "content": body["system"]},
                                                    {"role": "user", "content": body["prompt"]}],
               "response_format": {"type": "json_schema", "json_schema": {
                   "name": "clip_decision", "schema": body["format"], "strict": True}},
               "chat_template_kwargs": {"reasoning_effort": profile["effort"]},
               "max_tokens": options["num_predict"] + thought, "temperature": .7,
               "top_p": .95, "top_k": 20, "min_p": 0, "repeat_penalty": 1,
               "seed": 42, "cache_prompt": True, "stream": False}
    if profile["effort"] == "high":
        payload["reasoning_budget_tokens"] = thought
    reply = local_request(port, "/v1/chat/completions", payload, timeout)
    choice = reply["choices"][0]
    message = choice["message"]
    return {"response": message.get("content") or "", "done": True,
            "done_reason": choice.get("finish_reason"), "thinking": message.get("reasoning_content") or "",
            "usage": reply.get("usage", {}), "timings": reply.get("timings", {})}


def wrap_requests(selection, profile, port, budget, file):
    upstream = selection.request_ollama
    llama = profile["backend"] == "llama.cpp"
    observed = {"count": 0, "thinking": False}

    def run(endpoint, data=None, timeout=8):
        if endpoint != "/api/generate" or not data or "prompt" not in data:
            if llama and endpoint == "/api/generate":
                return {"done": True}
            return upstream(endpoint, data, timeout)
        body = {**data, "options": dict(data["options"])}
        original = body["options"]["num_predict"]
        room = body["options"]["num_ctx"] - int(selection._estimate_tokens(
            body["prompt"] + body.get("system", ""))) - selection.CONTEXT_RESERVE
        if "think" in profile:
            body["think"] = profile["think"]
            body["options"]["num_predict"] = max(original, min(room, original + profile.get("extra_tokens", 0)))
        stage = re.search(r"^STAGE: ([^\r\n]+)", body["prompt"], re.MULTILINE)
        stage_name = stage[1] if stage else "other"
        cap = min(32, budget) if stage_name == "BENCHMARK PREFLIGHT" else budget
        thought_cap = max(0, min(cap, room-original)) if profile.get("effort") == "high" else 0
        stats = {"stage": stage_name, "context": body["options"]["num_ctx"],
                 "output_limit": body["options"]["num_predict"],
                 "think": profile.get("effort", body.get("think"))}
        if llama:
            stats["thought_limit"] = thought_cap
        started = time.perf_counter()
        try:
            response = (llama_request(port, profile, thought_cap, body, timeout) if llama else
                        upstream(endpoint, body, timeout))
            think_text = response.get("thinking") or ""
            observed["thinking"] |= bool(think_text.strip())
            observed["count"] += 1
            for key in ("total_duration", "load_duration", "prompt_eval_count", "prompt_eval_cached_count",
                        "prompt_eval_duration", "eval_count", "eval_duration", "done_reason", "usage", "timings"):
                if key in response:
                    stats[key] = response[key]
            stats["thinking_chars"] = len(think_text)
            stats["response_chars"] = len(response.get("response") or "")
            return response
        except Exception as exc:
            stats["error"] = type(exc).__name__
            if llama and isinstance(getattr(exc, "reason", exc), ConnectionError):
                raise selection.LocalAIError("The local Jais server stopped responding. See llama-server.log.") from exc
            if llama and isinstance(exc, (KeyError, IndexError, TypeError, urllib.error.HTTPError)):
                raise selection.LocalAIError(f"Jais returned an invalid local server reply: {exc}") from exc
            raise
        finally:
            stats["seconds"] = round(time.perf_counter() - started, 3)
            with file.open("a", encoding="utf-8") as out:
                out.write(json.dumps(stats, ensure_ascii=False) + "\n")
    selection.request_ollama = run
    return observed


def warmup(selection, profile, observed):
    schema = {"type": "object", "properties": {"ready": {"type": "boolean"}},
              "required": ["ready"], "additionalProperties": False}
    result = selection._generate(profile["model"],
                                 'STAGE: BENCHMARK PREFLIGHT\nReturn {"ready":true} as JSON.', schema, 64)
    if result != {"ready": True}:
        raise RuntimeError("The model failed the small structured reply check.")
    if (profile.get("effort") == "high" or profile.get("think") is True) and not observed["thinking"]:
        print("The warm-up produced no visible thinking. The results record whether it appears during selection.", flush=True)
    observed.update(count=0, thinking=False)
