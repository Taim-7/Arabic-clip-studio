"""Build an offline clip review and a compact, shareable run archive."""
import hashlib
import json
import os
import random
import re
import tempfile
import zipfile
from pathlib import Path

from bench_backend import PROFILES

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        try:
            json.dump(value, temp, ensure_ascii=False, indent=2, allow_nan=False)
            temp.close()
            os.replace(temp.name, path)
        finally:
            Path(temp.name).unlink(missing_ok=True)


def folders(run):
    directory = run / "trials"
    return sorted(p for p in directory.glob("*") if p.is_dir())


def power_summary(folder):
    path = folder / "device-samples.jsonl"
    if not path.is_file():
        return "unknown"
    try:
        with path.open(encoding="utf-8") as stream:
            readings = [json.loads(line).get("on_ac") for line in stream if line.strip()]
    except (OSError, ValueError, AttributeError):
        return "unknown"
    if any(x is False for x in readings):
        return "battery"
    return "ac" if readings and all(x is True for x in readings) else "unknown"


def results(run, plan):
    prepared = run / "prepared.json"
    inputs = load(prepared)["recordings"] if prepared.is_file() else []
    cases = [{k: row[k] for k in ("id", "recording", "offset", "end", "duration", "original_duration",
                                 "original_bytes", "source_sha256", "transcript_key", "word_timed_cues")}
             for row in inputs]
    trials = {}
    for folder in folders(run):
        if not (folder / "trial.json").is_file():
            continue
        info = load(folder / "trial.json")
        file = folder / "result.json"
        row = load(file) if file.is_file() else {**info, "state": "interrupted", "selection_seconds": None,
                                                "message": "The run did not finish.", "clips": []}
        row["power"] = power_summary(folder)
        group = (row["profile"], row["recording_id"])
        if group not in trials or trials[group]["state"] != "done":
            trials[group] = row
    pool = {}
    comparisons = []
    for key in plan["profiles"]:
        runs = []
        runtime_versions = set()
        model_revisions = set()
        for case in cases:
            result = trials.get((key, case["id"]))
            if result is None:
                continue
            runtime = result.get("runtime") or {}
            if runtime.get("version"):
                runtime_versions.add(runtime["version"])
            revision = runtime.get("model_digest") or runtime.get("local_weights_sha256")
            if revision:
                model_revisions.add(revision)
            refs = []
            for clip in result["clips"]:
                canonical = [case["id"], clip["start"], clip["end"], clip.get("selection_text", "")]
                item_id = hashlib.sha256(json.dumps(canonical, ensure_ascii=False).encode()).hexdigest()[:24]
                pool.setdefault(item_id, {**clip, "id": item_id, "recording_id": case["id"]})
                if item_id not in refs:
                    refs.append(item_id)
            runs.append({"recording_id": case["id"], "state": result["state"],
                         "seconds": result["selection_seconds"], "clips": refs, "power": result["power"],
                         "message": result["message"]})
        changed = len(runtime_versions) > 1 or len(model_revisions) > 1
        comparisons.append({"profile": key, "name": PROFILES[key]["name"], "runs": runs,
                            "runtime_changed": changed})
    cards = list(pool.values())
    random.Random(plan["id"]).shuffle(cards)
    return {"id": plan["id"], "mode": plan["mode"], "recordings": cases,
            "profiles": comparisons, "clips": cards}


def clean_text(text, run, plan):
    mapping = [(str(run), "[benchmark]"), (plan["studio"], "[app]"), (str(Path.home()), "[home]")]
    if plan.get("llama_server"):
        mapping.append((plan["llama_server"], "[llama-server]"))
    if plan.get("jais_gguf"):
        mapping.append((plan["jais_gguf"], "[model]"))
    for row in plan["recordings"]:
        mapping.extend([(row["media"], "[recording]"), (row["transcript"], "[transcript]")])
    for original, substitute in sorted(mapping, key=lambda row: len(row[0]), reverse=True):
        if len(original) > 2:
            for spelling in {original, original.replace("\\", "/"), original.replace("\\", "\\\\")}:
                text = re.sub(re.escape(spelling), lambda _: substitute, text, flags=re.IGNORECASE)
    text = re.sub(r"(?i)(authorization|x-studio-token)([\s\"']*[:=][\s\"']*)(?:Bearer\s+)?[^\s,\"'}]+",
                  r"\1\2[redacted]", text)
    return text


def build(run, ratings_file=None):
    plan = load(run / "plan.json")
    data = json.loads(clean_text(json.dumps(results(run, plan), ensure_ascii=False), run, plan))
    if ratings_file:
        ratings = load(ratings_file)
        if ratings.get("benchmark_id") != data["id"] or not isinstance(ratings.get("ratings"), dict):
            raise ValueError("Those ratings belong to a different benchmark.")
        allowed = {clip["id"] for clip in data["clips"]}
        entries = {key: row for key, row in ratings["ratings"].items() if key in allowed}
        missed = ratings.get("missed_notes", "")
        if not isinstance(missed, str) or len(missed) > 4000:
            raise ValueError("The missed-clip notes are invalid.")
        if any(key not in allowed or not isinstance(row, dict) or row.get("verdict") not in
               {"correct", "edit", "unusable"} or not isinstance(row.get("note", ""), str) or
               len(row.get("note", "")) > 1000 for key, row in entries.items()):
            raise ValueError("The ratings file contains invalid clip ratings.")
        data["ratings"] = json.loads(clean_text(json.dumps(entries, ensure_ascii=False), run, plan))
        data["missed_notes"] = clean_text(missed, run, plan)
    elif (run / "ratings.json").is_file():
        return build(run, run / "ratings.json")
    audio_index = run / "edge-audio" / "index.json"
    evidence = load(audio_index) if audio_index.is_file() else {"clips": {}}
    data["audio_evidence"] = evidence["clips"]
    page = (HERE / "review.html").read_text(encoding="utf-8")
    # A transcript with HTML-like words is data, including inside this script tag.
    serialized = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    (run / "Review.html").write_text(page.replace("__BENCHMARK_DATA__", serialized), encoding="utf-8")
    if ratings_file:
        save(run / "ratings.json", {"benchmark_id": data["id"], "ratings": data["ratings"],
                                   "missed_notes": data["missed_notes"]})
    save(run / "summary.json", data)
    preparation = run / "prepared.json"
    prepared = load(preparation) if preparation.is_file() else {}
    comparison = {"format": "arabic-clip-benchmark-v1", "id": plan["id"], "mode": plan["mode"],
                  "profiles": {key: PROFILES[key] for key in plan["profiles"]},
                  "studio_version": prepared.get("studio_version"),
                  "studio_code_sha256": prepared.get("studio_code_sha256"),
                  "sample_minutes": plan["sample_minutes"], "max_clip_seconds": plan.get("max_clip_seconds"),
                  "jais_thought_tokens": plan["jais_thought_tokens"], "limit_minutes": plan["limit_minutes"]}
    target = run / "ArabicClipStudio_Results.zip"
    temp = target.with_suffix(".tmp")
    try:
        with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
            archive.writestr("benchmark.json", json.dumps(comparison, ensure_ascii=False, indent=2))
            for name in ("Review.html", "summary.json", "ratings.json", "hardware.json", "preparation.log", "evidence.log"):
                file = run / name
                if file.is_file():
                    archive.writestr(name, clean_text(file.read_text(encoding="utf-8", errors="replace"), run, plan))
            for file in sorted((run / "inputs").glob("*.json")):
                archive.write(file, f"inputs/{file.name}")
            if audio_index.is_file():
                archive.write(audio_index, "edge-audio/index.json")
                for clips in evidence["clips"].values():
                    for name in clips.values():
                        if re.fullmatch(r"edge-audio/[a-f0-9]{24}-(opening|ending)\.flac", name) and (run / name).is_file():
                            archive.write(run / name, name, compress_type=zipfile.ZIP_STORED)
            for folder in folders(run):
                paths = [folder / name for name in ("trial.json", "result.json", "requests.jsonl", "timing.json",
                                                    "device-samples.jsonl", "ollama-handover.json", "worker.log",
                                                    "llama-server.log")]
                paths += sorted((folder / "data" / "selection-traces").glob("*.json"))
                for file in paths:
                    if file.is_file():
                        name = "selection-trace.json" if file.parent.name == "selection-traces" else file.name
                        archive.writestr(f"trials/{folder.name}/{name}",
                                         clean_text(file.read_text(encoding="utf-8", errors="replace"), run, plan))
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)
    return target
