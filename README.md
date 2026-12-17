# Arabic Clip Studio 3.27

Turn long Arabic recordings into shorter clips with captions. The editor opens in your browser and runs on your Windows PC. It does not post your clips online.

Built with help from AI. The app can also use a local model to suggest clips.

## Start on Windows

1. Extract both folders somewhere writable. Use standard 64-bit Python 3.11, 3.12 or 3.13 with the Python launcher. Open **ArabicClipStudio → Open Arabic Clip Studio.bat**. The first run sets up an isolated Python environment and FFmpeg. Keep the terminal open.
2. For AI-assisted clip selection, install [Ollama](https://ollama.com/download/windows). **Setup Local AI.bat** pulls [Qwen 3.5 9B](https://ollama.com/library/qwen3.5:9b) if needed. Or select another installed model. For a lighter comparison try [Qwen 3.5 4B](https://ollama.com/library/qwen3.5:4b) with thinking off. The app refuses known cloud tags and advertised remote aliases; configure [Ollama local-only mode](https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features) as well if running the service yourself.
3. Choose a file, a local path or a supported individual YouTube video or Short you have permission to download. Local paths reference your original file. This is not a general URL downloader. **Use existing subtitles** accepts a matching SRT; otherwise faster-whisper transcribes locally. Setup, model downloads and YouTube import need internet. Models must already be cached to work fully offline.
4. Pick a length and choose **Create project**. **Full answers** allows short exchanges and longer explanations up to 15 minutes. The [Shorts](https://support.google.com/youtube/answer/15424877?hl=en) target is up to three minutes; export vertical or square footage. One minute is a TikTok editing target, not an upload restriction. Custom ceilings apply to new suggestions, not manual edits or existing exports.
5. Review **All clips** first. **Short posts** is the stricter view for verified automatic cuts, normally 20–180 seconds. If the model field is empty, suggestions rely on pauses and sentence endings; check their meaning manually. Listen to the start and end, including the speech outside each cut. Check names, quotations and captions against the recording. Export one clip or selected visible clips as MP4 with SRT and ASS sidecars.

**Upgrading:** stop the app and back up the existing folder, especially its data directory and any external recordings. Copy the contents of the new ArabicClipStudio folder over the previous app folder at the same location. Do not delete data, a repaired storage location, originals or exports. A separate extracted copy has its own workspace by default. Launch again so the dependency check can run.

## What changed

- Additional Arabic continuity checks catch split clarifications, corrections, missing comparisons, new callers and session chatter. On empty or disputed windows a second reader can suggest the setup, response and conclusion. These are row references, never invented timestamps. Proposals still need independent context and audio checks. An uncertain answer can stay unselected. Silence alone is not proof that a point ended.
- A fresh **Find clips automatically** reconsiders the saved transcript. Manual cuts and intentional trims are retained. A complete rebuild can replace earlier automatic cuts; interrupted, partial or empty searches protect saved work. Existing exports are snapshots.
- Visible model and length settings, keyboard focus, right-to-left text handling, ordered passage review and clearer no-model behaviour. The app remains a local desktop workflow, not a hosted service.
- The Windows launcher checks for [PyAV 18.1.1](https://github.com/PyAV-Org/PyAV/releases/tag/v18.1.1) rather than the [withdrawn 18.1.0 build](https://pypi.org/project/av/18.1.0/).
- The separate benchmark now records power state, GPU temperature, clock and power where available. Clip quality determines the order; an unplugged laptop cannot win or lose on speed. Partial, unrated and mixed-runtime runs do not receive a rank.

## Comparing local models

Launch **ArabicClipStudio_Benchmark → Open Arabic Clip Benchmark.bat**, point it to the Studio folder, then pair each original recording with its diagnostics, transcript or SRT. Use the same inputs and settings for each profile. Start with the short sample. Keep the machine plugged in, close other GPU workloads and avoid changing model versions during a comparison. Test complete recordings and at least one unrelated talk before changing your default. Optional Jais profiles need a compatible llama.cpp server and local GGUF.

In the offline review, listen to both joins, check what was said immediately before and after, then rate each clip before revealing the models. Count distinct usable passages rather than raw output. Record missing answers, merged topics and lost qualifications separately. An SRT-only proposal is not an approved audio cut. The extra 4B discovery prompt showed mixed results in small tests, so it supplements the existing reader rather than replacing it. No universal model winner is claimed.

**Privacy:** project data, recordings, model files, results and diagnostics are not part of this repository. Local diagnostic bundles can contain transcript text, model responses, logs and audio samples. Review their contents before sharing.

## Development checks

From the repository root:

    cd ArabicClipStudio
    python -B -m unittest discover -s tests
    node --check studio.js
    cd ../ArabicClipStudio_Benchmark
    python -B -m unittest discover

The repository includes original synthetic regression examples only. Private recordings, saved inference traces and user-specific fixtures are deliberately excluded. A Windows dependency resolution check is not a native Windows launch or GPU benchmark.
