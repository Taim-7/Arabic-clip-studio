"""Run the same Studio worker on the same recordings for each local model."""
import argparse
import math
import os
import signal
import subprocess
import sys
import time
import uuid
import webbrowser
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from bench_backend import JAIS_SHA256, PROFILES, hardware, ollama_residency, release_ollama_models
from bench_report import build, folders, load, save

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "Results"


def path(value, *, folder=False):
    candidate = Path(value).expanduser().resolve()
    if not (candidate.is_dir() if folder else candidate.is_file()):
        raise ValueError(f"Choose an existing {'folder' if folder else 'file'}. {candidate}")
    return str(candidate)


def normalise(raw):
    studio = path(raw.get("studio", ""), folder=True)
    if not all((Path(studio) / name).is_file() for name in ("worker.py", "selection.py", "common.py")):
        raise ValueError("Choose the Arabic Clip Studio folder that contains worker.py.")
    recordings = raw.get("recordings", [])
    if not 1 <= len(recordings) <= 2:
        raise ValueError("Choose one or two recordings and their matching transcripts.")
    pairs = [{"media": path(item["media"]), "transcript": path(item["transcript"])} for item in recordings]
    if len({item["media"] for item in pairs}) != len(pairs):
        raise ValueError("Choose two different recordings.")
    ids = list(dict.fromkeys(raw.get("profiles", list(PROFILES))))
    if not ids or any(key not in PROFILES for key in ids):
        raise ValueError("Choose at least one available model setting.")
    # Keep the baseline in a direct comparison.
    if "qwen9" not in ids:
        ids.insert(0, "qwen9")
    mode = raw.get("mode", "quick")
    if mode not in ("quick", "full"):
        raise ValueError("Choose a short sample or the full recordings.")
    minutes = float(raw.get("sample_minutes") or 6)
    limit = float(raw.get("limit_minutes") or 0)
    max_clip = float(raw.get("max_clip_seconds") or 0)
    effort = int(raw.get("jais_thought_tokens") or 192)
    port = int(raw.get("ollama_port", 11434))
    if not (2 <= minutes <= 30 and math.isfinite(limit) and 0 <= limit <= 1440 and
            (max_clip == 0 or 5 <= max_clip <= 900) and 32 <= effort <= 2048 and 1024 <= port <= 65535):
        raise ValueError("Check the sample length, time limit, clip length and thinking allowance.")
    exe = raw.get("llama_server") or ""
    gguf = raw.get("jais_gguf") or ""
    if exe:
        exe = path(exe)
    if gguf:
        gguf = path(gguf)
        if Path(gguf).suffix.lower() != ".gguf":
            raise ValueError("Choose the Jais .gguf model file.")
    return {"studio": studio, "recordings": pairs, "profiles": ids, "mode": mode,
            "sample_minutes": minutes, "limit_minutes": limit, "max_clip_seconds": max_clip,
            "ollama_port": port, "llama_server": exe, "jais_gguf": gguf, "jais_thought_tokens": effort,
            "download": raw.get("download") is True}


def interpreter(studio):
    directory = Path(studio) / ".venv"
    candidates = (directory / "Scripts" / "python.exe", directory / "bin" / "python")
    return next((str(candidate) for candidate in candidates if candidate.is_file()), sys.executable)


@contextmanager
def exclusive_run():
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / ".run.lock").open("a+b") as file:
        try:
            if os.name == "nt":
                import msvcrt
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("A benchmark in this folder is already running.") from exc
        yield


def state(folder):
    if not (folder / "job-ref.json").is_file():
        return {}
    try:
        pointer = load(folder / "job-ref.json")
        return load(folder / "data" / "jobs" / (pointer["job"] + ".json"))
    except (OSError, ValueError, KeyError):
        return {}


def stop(process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        if process.poll() is None:
            process.kill()
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def run_engine(run, plan, operation, folder=None, args=()):
    logfile = folder / "worker.log" if folder else run / ("evidence.log" if operation == "edges" else "preparation.log")
    child_args = [interpreter(plan["studio"]), "-u", str(HERE / "bench_engine.py"), operation, str(run), *args]
    process_options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    previous = None
    read_until = 0
    started = None
    with logfile.open("ab") as out, logfile.open("rb") as lines:
        process = subprocess.Popen(child_args, cwd=HERE, stdout=out, stderr=subprocess.STDOUT,
                                   env={**os.environ, "PYTHONUTF8": "1"}, **process_options)
        try:
            while process.poll() is None:
                lines.seek(read_until)
                for raw in lines:
                    line = raw.decode("utf-8", "replace").strip()
                    if not folder or line.startswith(("Loading Jais", "Downloading ", "Checking ", "The warm-up",
                                                      "Starting installed", "pulling ", "success")):
                        print(line, flush=True)
                read_until = lines.tell()
                if folder:
                    progress = state(folder)
                    current = (progress.get("progress"), progress.get("message"))
                    if current != previous and current[1]:
                        print(f"  {current[0]:>3}%  {current[1]}", flush=True)
                        previous = current
                    metadata = folder / "timing.json"
                    if started is None and metadata.is_file():
                        started = load(metadata)["selection_started"]
                    if started and plan["limit_minutes"] and time.time() - started >= plan["limit_minutes"] * 60:
                        stop(process)
                        return "time_limit", round(time.time() - started, 3)
                time.sleep(.75)
        except KeyboardInterrupt:
            stop(process)
            raise
        finally:
            if process.poll() is None:
                stop(process)
    if logfile.stat().st_size and (process.returncode or not folder):
        with logfile.open("rb") as log:
            log.seek(max(0, logfile.stat().st_size - 1000))
            print(log.read().decode("utf-8", "replace").strip(), flush=True)
    return ("done" if process.returncode == 0 else "failed"), None


def write_stop(folder, info, why, seconds=None, message=None):
    if message is None:
        message = ("The selection time limit was reached." if why == "time_limit" else
                   "The run stopped. See worker.log.")
    save(folder / "result.json", {**info, "state": why, "selection_seconds": seconds, "clips": [],
                                  "message": message})


def run_plan(run, plan, open_report=True):
    with exclusive_run():
        state_name, _ = run_engine(run, plan, "prepare")
        if state_name != "done":
            raise RuntimeError(f"Input preparation failed. See {run / 'preparation.log'}.")
        (run / "trials").mkdir(exist_ok=True)
        for old in folders(run):
            if not (old / "trial.json").is_file():
                continue
            if not (old / "result.json").is_file():
                write_stop(old, load(old / "trial.json"), "interrupted")
        complete = set()
        for old in folders(run):
            file = old / "result.json"
            if file.is_file():
                outcome = load(file)
                if outcome["state"] == "done":
                    complete.add((outcome["recording_id"], outcome["profile"]))
        ollama_models = {PROFILES[key]["model"] for key in plan["profiles"] if PROFILES[key]["backend"] == "Ollama"}
        print(f"\nSaving this benchmark in {run}\n", flush=True)
        try:
            for index, _ in enumerate(plan["recordings"]):
                recording_id = str(index + 1)
                ordered = plan["profiles"] if index == 0 else reversed(plan["profiles"])
                for key in ordered:
                    if (recording_id, key) in complete:
                        continue
                    prefix = f"{key}-{recording_id}-"
                    attempt = 1 + max((int(p.name.removeprefix(prefix)) for p in folders(run)
                                       if p.name.startswith(prefix)), default=0)
                    folder = run / "trials" / f"{prefix}{attempt:02d}"
                    folder.mkdir()
                    info = {"profile": key, "recording_id": recording_id, "attempt": attempt}
                    save(folder / "trial.json", info)
                    print(f"Recording {recording_id} · {PROFILES[key]['name']}", flush=True)
                    try:
                        handover = release_ollama_models(plan["ollama_port"], ollama_models)
                        save(folder / "ollama-handover.json", handover)
                        if handover.get("error"):
                            write_stop(folder, info, "failed", message=handover["error"])
                        else:
                            outcome, seconds = run_engine(run, plan, "trial", folder, (recording_id, key, str(folder)))
                            if outcome != "done" or not (folder / "result.json").is_file():
                                write_stop(folder, info, outcome if outcome != "done" else "failed", seconds)
                    except KeyboardInterrupt:
                        write_stop(folder, info, "interrupted")
                        raise
                    row = load(folder / "result.json")
                    print(f"  {row['state'].capitalize()}. {row['message']}\n", flush=True)
        except KeyboardInterrupt:
            print("\nStopped the current test. Completed runs are saved.", flush=True)
        target = build(run)
        print(f"Review clips in {run / 'Review.html'}")
        print(f"Private review bundle (includes transcript data): {target}")
        if open_report:
            webbrowser.open((run / "Review.html").as_uri())


def initialise(raw, output):
    import hashlib
    plan = normalise(raw)
    if plan["jais_gguf"]:
        with Path(plan["jais_gguf"]).open("rb") as file:
            plan["jais_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
        if plan["jais_sha256"] != JAIS_SHA256:
            print("The selected Jais weights differ from the earlier Q4_K_M file. The results record the SHA-256.", flush=True)
    token = uuid.uuid4().hex[:8]
    run = output / (datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{plan['mode']}-{token}")
    run.mkdir(parents=True)
    plan["id"] = run.name
    save(run / "plan.json", plan)
    return run, plan


def pack_results(run, ratings):
    with exclusive_run():
        target = build(run, ratings)
        if (run / "ratings.json").is_file() and (run / "prepared.json").is_file():
            print("Adding short audio around the marked cuts.", flush=True)
            status, _ = run_engine(run, load(run / "plan.json"), "edges")
            if status == "done":
                target = build(run)
            else:
                print("Audio extraction stopped. The results ZIP is available. See evidence.log.", flush=True)
        return target


def choose_work():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("Arabic Clip Studio Benchmark")
    root.minsize(730, 535)
    content = ttk.Frame(root, padding=18)
    content.grid(sticky="nsew")
    root.columnconfigure(0, weight=1)
    content.columnconfigure(1, weight=1)
    choice = {}
    row = 0

    def field(label, kind="file"):
        nonlocal row
        value = tk.StringVar()
        ttk.Label(content, text=label).grid(row=row, column=0, sticky="w", pady=3, padx=(0, 8))
        ttk.Entry(content, textvariable=value).grid(row=row, column=1, sticky="ew")
        def browse():
            selected = (filedialog.askdirectory(parent=root) if kind == "directory" else
                        filedialog.askopenfilename(parent=root, filetypes=kind if isinstance(kind, list) else [("All files", "*")]))
            if selected:
                value.set(selected)
        ttk.Button(content, text="Browse", command=browse).grid(row=row, column=2, padx=(8, 0))
        row += 1
        return value

    studio = field("Studio folder", "directory")
    media_types = [("Recordings", "*.mp4 *.mkv *.mov *.webm *.mp3 *.wav *.m4a *.flac *.ogg"),
                   ("All files", "*")]
    transcripts = [("Diagnostics, transcript or SRT", "*.zip *.json *.srt"), ("All files", "*")]
    sources = [(field(f"Recording {index}", media_types), field(f"Transcript {index}", transcripts)) for index in (1, 2)]
    ttk.Label(content, text="Use each recording’s Studio diagnostics ZIP to keep its saved word timings.",
              wraplength=680).grid(row=row, columnspan=3, sticky="w", pady=(3, 10))
    row += 1
    mode = tk.StringVar(value="quick")
    ttk.Label(content, text="Test length").grid(row=row, column=0, sticky="w")
    modes = ttk.Frame(content)
    modes.grid(row=row, column=1, columnspan=2, sticky="w")
    ttk.Radiobutton(modes, text="6 minute sample per recording", variable=mode, value="quick").pack(side="left")
    ttk.Radiobutton(modes, text="Full recordings", variable=mode, value="full").pack(side="left", padx=10)
    row += 1
    variables = {}
    for key, profile in PROFILES.items():
        state = tk.BooleanVar(value=key in {"qwen9", "qwen4-off"})
        variables[key] = state
        check = ttk.Checkbutton(content, text=profile["name"], variable=state)
        check.grid(row=row, column=1, columnspan=2, sticky="w")
        if key == "qwen9":
            check.state(["disabled"])
            ttk.Label(content, text="Models").grid(row=row, column=0, sticky="w")
        row += 1
    exe = field("Jais server (llama-server.exe)")
    gguf = field("Jais model (.gguf)", [("GGUF model", "*.gguf"), ("All files", "*")])
    download = tk.BooleanVar()
    ttk.Checkbutton(content, text="Download missing models (multiple GB)", variable=download).grid(
        row=row, column=1, columnspan=2, sticky="w")
    row += 1
    max_minutes = tk.StringVar()
    ttk.Label(content, text="Stop each test after (min)").grid(row=row, column=0, sticky="w")
    ttk.Entry(content, textvariable=max_minutes, width=9).grid(row=row, column=1, sticky="w")
    row += 1
    ttk.Label(content, text="Leave blank to let each run finish. Full runs can take hours.").grid(
        row=row, column=1, columnspan=2, sticky="w")
    row += 1

    def start():
        raw = {"studio": studio.get(), "recordings": [{"media": m.get(), "transcript": t.get()}
               for m, t in sources if m.get() or t.get()], "mode": mode.get(),
               "profiles": [key for key, value in variables.items() if value.get()],
               "llama_server": exe.get(), "jais_gguf": gguf.get(), "download": download.get(),
               "limit_minutes": max_minutes.get()}
        try:
            choice["config"] = normalise(raw)
        except (ValueError, OSError) as exc:
            messagebox.showerror("Check the inputs", str(exc), parent=root)
            return
        root.destroy()

    def select_existing(pack):
        selected = filedialog.askopenfilename(parent=root, title="Choose plan.json from a benchmark Results folder",
                                             filetypes=[("Benchmark plan", "plan.json")])
        if not selected:
            return
        choice["run"] = Path(selected).parent
        if pack:
            name = filedialog.askopenfilename(parent=root, title="Choose the saved clip ratings",
                                             filetypes=[("Ratings", "*.json")])
            if not name:
                choice.pop("run")
                return
            choice["ratings"] = Path(name)
        root.destroy()

    actions = ttk.Frame(content)
    actions.grid(row=row, columnspan=3, sticky="ew", pady=(16, 0))
    ttk.Button(actions, text="Run benchmark", command=start).pack(side="left")
    ttk.Button(actions, text="Resume a run", command=lambda: select_existing(False)).pack(side="left", padx=8)
    ttk.Button(actions, text="Pack results with ratings", command=lambda: select_existing(True)).pack(side="left")
    root.mainloop()
    return choice


def main():
    if sys.version_info < (3, 11):
        raise RuntimeError("Use Python 3.11 or newer, as used by Arabic Clip Studio.")
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--config", type=Path)
    actions.add_argument("--resume", type=Path)
    actions.add_argument("--pack", type=Path)
    actions.add_argument("--hardware", action="store_true")
    parser.add_argument("--ratings", type=Path)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if args.hardware:
        args.output.mkdir(parents=True, exist_ok=True)
        target = args.output / "GPU_Information.json"
        save(target, {**hardware(), "running_ollama_models": ollama_residency(11434)})
        print(target)
        return
    choice = {}
    if args.config:
        choice["config"] = load(args.config)
    elif args.resume or args.pack:
        choice["run"] = (args.resume or args.pack).resolve()
        if args.pack:
            print(pack_results(choice["run"], args.ratings))
            return
    else:
        choice = choose_work()
    if "ratings" in choice:
        print(pack_results(choice["run"], choice["ratings"]))
    elif "config" in choice:
        run, plan = initialise(choice["config"], args.output.resolve())
        run_plan(run, plan, not args.no_browser)
    elif "run" in choice:
        run_plan(choice["run"], load(choice["run"] / "plan.json"), not args.no_browser)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        print(f"Benchmark stopped. {exc}", file=sys.stderr)
        sys.exit(1)
