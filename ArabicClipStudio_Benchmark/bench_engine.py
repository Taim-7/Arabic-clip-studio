"""A fresh process invokes the installed Arabic Clip Studio selection worker."""
import hashlib
import json
import math
import os
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

from bench_backend import (PROFILES, hardware, llama_server, nvidia_snapshot, on_ac, ollama_prepare,
                           ollama_residency, warmup, wrap_requests)


MAX_TRANSCRIPT_BYTES = 32 * 1024 * 1024
PROOF = ("context_reviewed", "single_point_reviewed", "cut_audited",
         "boundary_reviewed", "audio_edges_checked")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    from common import atomic_json
    atomic_json(path, value)


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def studio_code(studio):
    identity = hashlib.sha256()
    for path in sorted(Path(studio).glob("*.py")):
        identity.update(path.name.encode("utf-8"))
        identity.update(bytes.fromhex(digest(path)))
    return identity.hexdigest()


def load_transcript(file, duration):
    from media import parse_srt
    saved = {}
    with file.open("rb") as source:
        if file.suffix.lower() == ".zip":
            with zipfile.ZipFile(source) as archive:
                for name in ("project.json", "transcript.json"):
                    if archive.getinfo(name).file_size > MAX_TRANSCRIPT_BYTES:
                        raise ValueError(f"{name} is too large.")
                saved = json.loads(archive.read("project.json"))
                rows = json.loads(archive.read("transcript.json"))
        else:
            raw = source.read(MAX_TRANSCRIPT_BYTES + 1)
            if len(raw) > MAX_TRANSCRIPT_BYTES:
                raise ValueError("The transcript is too large.")
            raw = raw.decode("utf-8-sig")
            if file.suffix.lower() == ".srt":
                rows = parse_srt(raw, duration)
                saved["imported"] = True
            else:
                data = json.loads(raw)
                saved = data if isinstance(data, dict) else {}
                rows = saved.get("segments", data)
    expected = (saved.get("meta") or {}).get("duration")
    if expected is not None and abs(float(expected) - duration) > .5:
        raise ValueError("This diagnostics ZIP or project belongs to a recording of a different length.")
    if not isinstance(rows, list) or not rows:
        raise ValueError("The input has no transcript cues.")
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            raise ValueError("A transcript cue has invalid text.")
        if not valid_clock(row, duration):
            raise ValueError("A transcript cue does not fit the recording's timeline.")
        words = row.get("words", [])
        if not isinstance(words, list) or any(not isinstance(w, dict) or
                not isinstance(w.get("text"), str) or not valid_clock(w, duration, word=True) for w in words):
            raise ValueError("A transcript word clock is invalid.")
    return rows, saved


def valid_clock(row, duration, word=False):
    a, b = row.get("start"), row.get("end")
    return (type(a) in (int, float) and type(b) in (int, float) and math.isfinite(a) and math.isfinite(b)
            and 0 <= a <= b <= duration + .1 and (word or a < b))


def slice_inputs(rows, duration, index, minutes):
    length = minutes * 60
    if duration <= length + 2:
        return 0, duration, rows
    # Different parts of the two recordings, with the same choices for every model.
    start = min(duration - length - 1, max(1, duration * (.24 if index == 0 else .55) - length / 2))
    end = start + length
    chosen = [row for row in rows if row["start"] >= start + 1 and row["end"] <= end - 1]
    if not chosen:
        raise ValueError("The automatic sample has no complete cues. Use the full recording.")
    moved = deepcopy(chosen)
    for row in moved:
        for entry in [row, *row.get("words", [])]:
            if entry["start"] < start or entry["end"] > end:
                raise ValueError("A saved word clock crosses the sample edge. Use the full recording.")
            entry["start"] = round(entry["start"] - start, 6)
            entry["end"] = round(entry["end"] - start, 6)
    return start, end, moved


def cut_sample(source, destination, meta, start, end):
    from common import tool
    origin = meta["timeline_origin"] + start
    args = [tool("ffmpeg"), "-v", "error", "-nostdin", "-y", "-copyts", "-ss", str(start),
            "-i", str(source), "-map", f"0:{meta['audio_index']}", "-vn", "-t", str(end - start),
            "-af", f"asetpts=PTS-({origin})/TB,aresample=async=1:first_pts=0",
            "-c:a", "flac", str(destination)]
    result = subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=300)
    if result.returncode:
        raise ValueError("The test audio could not be read. " + result.stderr[-350:])


def prepare(plan, run):
    from common import APP_VERSION, settings, source_file
    from media import probe
    from passages import transcript_key
    expected = {"studio_version": APP_VERSION, "studio_code_sha256": studio_code(plan["studio"])}
    prepared_path = run / "prepared.json"
    if prepared_path.is_file():
        old = read_json(prepared_path)
        if any(old.get(k) != v for k, v in expected.items()):
            raise ValueError("Studio code changed after this run started. Start a new benchmark.")
        for item in old["recordings"]:
            original = Path(item["original"])
            if probe(original)["source_stamp"] != item["original_stamp"]:
                raise ValueError(f"{item['recording']} changed. Start a new benchmark with the current recording.")
        return
    (run / "inputs").mkdir(exist_ok=True)
    recordings = []
    for index, pair in enumerate(plan["recordings"]):
        label = f"Recording {index + 1}"
        name = str(index + 1)
        source = source_file(pair["media"])
        transcript = Path(pair["transcript"])
        meta = probe(source)
        sha256 = digest(source)
        rows, saved = load_transcript(transcript, meta["duration"])
        start, end, shared = (slice_inputs(rows, meta["duration"], index, plan["sample_minutes"])
                              if plan["mode"] == "quick" else (0, meta["duration"], rows))
        used = source
        if start or end != meta["duration"]:
            used = run / "inputs" / f"sample-{name}.flac"
            cut_sample(source, used, meta, start, end)
        frozen_meta = probe(used) if used != source else meta
        if any(row["end"] > frozen_meta["duration"] + .1 for row in shared):
            raise ValueError(f"{label} audio ends before its last sample cue.")
        options = {**(saved.get("settings") or {})}
        if plan.get("max_clip_seconds"):
            options["automatic_limit"] = plan["max_clip_seconds"]
        options = settings(options)
        caution = (saved.get("meta") or {}).get("bytes")
        if type(caution) is int and caution != meta["bytes"]:
            print(f"{label} has the saved duration but a different file size. Check it is the same edit.", flush=True)
        recording = {"id": name, "recording": label, "offset": start, "end": end,
                     "duration": frozen_meta["duration"], "original_duration": meta["duration"],
                     "original_bytes": meta["bytes"], "source_sha256": sha256,
                     "transcript_key": transcript_key(shared, frozen_meta["duration"]),
                     "word_timed_cues": sum(bool(row.get("words")) for row in shared),
                     "input_kind": transcript.suffix.lower(), "settings": options}
        write_json(run / "inputs" / f"{name}.json", {**recording, "segments": shared})
        recordings.append({**recording, "source": str(used), "meta": frozen_meta, "original": str(source),
                           "original_stamp": meta["source_stamp"], "imported": bool(saved.get("imported"))})
        print(f"{label} ready. {len(shared)} cues, {frozen_meta['duration']:.1f} seconds.", flush=True)
    write_json(prepared_path, {**expected, "recordings": recordings})
    write_json(run / "hardware.json", hardware())


def caches(run, studio):
    """Borrow cached speech files read-only and share benchmark alignment downloads."""
    from common import storage_config
    import alignment
    import speech_edges
    source = Path(studio) / "data"
    # A Studio storage redirect can also point to its existing model cache.
    try:
        pointer = storage_config(studio)
        if pointer and pointer.is_file():
            source = Path(read_json(pointer)["data_folder"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    speech_edges.DATA = source
    existing = source / "models" / "arabic-alignment" / alignment.MODEL_REVISION
    own = run / "cache" / "arabic-alignment" / alignment.MODEL_REVISION
    original = alignment.model_files
    setup = {"seconds": 0.0}

    def files(progress=None, directory=None):
        if directory:
            return original(progress, directory)
        if all(alignment._verified(existing / name, size, sha) for name, (size, sha) in alignment.MODEL_FILES.items()):
            return existing
        missing = not all((own / name).is_file() and (own / name).stat().st_size == size
                          for name, (size, _) in alignment.MODEL_FILES.items())
        started = time.perf_counter()
        try:
            return original(progress, own)
        finally:
            if missing:
                setup["seconds"] += time.perf_counter() - started
    alignment.model_files = files
    return setup


def sample_hardware(stop, folder, port):
    with (folder / "device-samples.jsonl").open("w", encoding="utf-8") as out:
        started = time.monotonic()
        while not stop.is_set():
            item = {"seconds": round(time.monotonic() - started, 2), "nvidia": nvidia_snapshot(), "on_ac": on_ac()}
            if port:
                item["ollama_models"] = ollama_residency(port)
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
            out.flush()
            stop.wait(15)


def public_clip(clip, segments, duration):
    from diagnostic_bundle import edge_context
    values = {k: clip[k] for k in ("start", "end", "selection_text", "title", "audio_edge_methods", "needs_context") if k in clip}
    values["studio_approved"] = all(clip.get(key) is True for key in PROOF) and not clip.get("needs_context")
    for name, point in (("opening", clip["start"]), ("ending", clip["end"])):
        around = edge_context(segments, point, duration)
        values[name] = around
    return values


def trial(plan, run, recording_id, profile_id, folder):
    import selection
    import worker
    from common import DATA, initialise, load_project, save_project
    from diagnostic_bundle import Redactor

    worker.configure_logging()
    initialise()
    profile = PROFILES[profile_id]
    prepared = read_json(run / "prepared.json")
    item = next(row for row in prepared["recordings"] if row["id"] == recording_id)
    input_rows = read_json(run / "inputs" / f"{recording_id}.json")
    segments = input_rows["segments"]
    from passages import transcript_key
    if transcript_key(segments, item["duration"]) != item["transcript_key"]:
        raise ValueError("The saved benchmark transcript changed. Start a new benchmark.")
    options = {**item["settings"], "ollama": profile["model"]}
    pid, jobid = uuid.uuid4().hex, uuid.uuid4().hex
    now = time.time()
    project = {"id": pid, "name": item["recording"], "source": item["source"], "meta": item["meta"],
               "segments": segments, "settings": options, "state": "ready", "clips": [], "exports": [],
               "imported": item["imported"], "audio_timeline_version": 1, "media_revision": 0}
    redactor = Redactor(project)
    redactor.paths.extend([(str(run), "[benchmark]"), (item["original"], "[recording]")])
    redactor.paths.sort(key=lambda pair: len(pair[0]), reverse=True)
    save_project(project)
    job = {"id": jobid, "project_id": pid, "kind": "select", "state": "queued",
           "message": "Preparing the local model", "progress": 0, "created": now, "updated": now,
           "options": options, "rebuild": True}
    job_path = DATA / "jobs" / (jobid + ".json")
    write_json(job_path, job)
    write_json(folder / "job-ref.json", {"project": pid, "job": jobid})
    result = {"recording_id": recording_id, "profile": profile_id, "state": "failed",
              "selection_seconds": None, "clips": [], "message": ""}
    stop = threading.Event()
    monitor = None
    started = None
    setup = time.perf_counter()
    port = plan["ollama_port"]
    is_llama = profile["backend"] == "llama.cpp"
    selection.OLLAMA = f"http://127.0.0.1:{port}"
    shared_audio = caches(run, plan["studio"])
    backend = llama_server(plan, folder) if is_llama else nullcontext((port, None))
    try:
        with backend as (active_port, runtime):
            if not is_llama:
                runtime = ollama_prepare(active_port, profile, plan["download"], worker.prepare_ollama)
            result["runtime"] = runtime
            worker.prepare_ollama = lambda *args, **kwargs: None
            metrics_file = folder / "requests.jsonl"
            observed = wrap_requests(selection, profile, active_port, plan["jais_thought_tokens"], metrics_file)
            print("Checking the model can return a structured reply.", flush=True)
            warmup(selection, profile, observed)
            result["setup_seconds"] = round(time.perf_counter() - setup, 3)
            result["runtime"]["resident_after_warmup"] = None if is_llama else ollama_residency(port)
            write_json(folder / "timing.json", {"setup_seconds": result["setup_seconds"], "selection_started": time.time()})
            monitor = threading.Thread(target=sample_hardware, args=(stop, folder, None if is_llama else port),
                                       daemon=True)
            monitor.start()
            started = time.perf_counter()
            worker.run(jobid)
            elapsed = time.perf_counter() - started
            result["selection_wall_seconds"] = round(elapsed, 3)
            result["shared_audio_setup_seconds"] = round(shared_audio["seconds"], 3)
            result["selection_seconds"] = round(max(0, elapsed-shared_audio["seconds"]), 3)
            result.update(model_replies=observed["count"], thinking_seen=observed["thinking"])
            result["runtime"]["thought_allowance"] = (plan["jais_thought_tokens"] if profile.get("effort") == "high"
                                                     else profile.get("extra_tokens"))
            current_job = read_json(job_path)
            project = load_project(pid)
            report = project.get("selection_report") or {}
            result["message"] = current_job["message"]
            if current_job["state"] == "done":
                unavailable = not result["model_replies"]
                unfinished = (report.get("followup_checks_interrupted") or report.get("incomplete", 0) or
                              report.get("complete_passage_survey_unread", 0))
                expected_thinking = profile.get("think", profile.get("effort") == "high")
                mode_mismatch = observed["thinking"] != expected_thinking
                result["state"] = "partial" if unavailable or unfinished or mode_mismatch else "done"
                if mode_mismatch:
                    result["message"] += " The runtime did not confirm the chosen thinking mode."
                result["clips"] = [public_clip(clip, segments, item["duration"]) for clip in project.get("clips", [])]
            result["report"] = report
            result["studio_warnings"] = project.get("selection_warnings", [])
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as exc:
        result["message"] = str(exc)
        if started is not None and result["selection_seconds"] is None:
            result["selection_seconds"] = round(time.perf_counter() - started, 3)
    finally:
        stop.set()
        if monitor:
            monitor.join(timeout=10)
        write_json(folder / "result.json", redactor.value(result))
    print(f"{result['state'].capitalize()}. {result['message']}", flush=True)


def edge_audio(run):
    from diagnostic_bundle import _audio
    from media import probe

    summary = read_json(run / "summary.json")
    ratings = summary.get("ratings", {})
    clips = {clip["id"]: clip for clip in summary["clips"]}
    recordings = {row["id"]: row for row in read_json(run / "prepared.json")["recordings"]}
    chosen = [key for key, row in ratings.items() if row["verdict"] in {"edit", "unusable"}]
    for model in summary["profiles"]:
        for trial in model["runs"]:
            good = next((key for key in trial["clips"] if ratings.get(key, {}).get("verdict") == "correct"), None)
            if good:
                chosen.append(good)
    chosen = list(dict.fromkeys(chosen))
    folder = run / "edge-audio"
    folder.mkdir(exist_ok=True)
    index = {"requested": len(chosen), "clips": {}, "omitted": max(0, len(chosen)-40)}
    metas = {}
    for key in chosen[:40]:
        clip = clips[key]
        item = recordings[clip["recording_id"]]
        recording_id = item["id"]
        if recording_id not in metas:
            try:
                meta = probe(item["original"])
                metas[recording_id] = meta if meta["source_stamp"] == item["original_stamp"] else None
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
                metas[recording_id] = None
        meta = metas[recording_id]
        if meta is None:
            continue
        for label, boundary in (("opening", "start"), ("ending", "end")):
            point = item["offset"] + clip[boundary]
            file = folder / f"{key}-{label}.flac"
            try:
                if not file.is_file():
                    _audio(item["original"], file, max(0, point-4), min(meta["duration"], point+4), meta)
                index["clips"].setdefault(key, {})[label] = f"edge-audio/{file.name}"
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
                file.unlink(missing_ok=True)
    write_json(folder / "index.json", index)
    print(f"Audio evidence saved for {len(index['clips'])} marked clips.", flush=True)


def main():
    action, run_name, *args = sys.argv[1:]
    run = Path(run_name).resolve()
    plan = read_json(run / "plan.json")
    os.environ["ACS_DATA_DIR"] = str(Path(args[2]) / "data" if action == "trial" else run / "scratch-data")
    sys.path.insert(0, plan["studio"])
    if action == "prepare":
        prepare(plan, run)
    elif action == "trial":
        trial(plan, run, args[0], args[1], Path(args[2]))
    elif action == "edges":
        edge_audio(run)
    else:
        raise ValueError("Unknown benchmark engine action.")


if __name__ == "__main__":
    main()
