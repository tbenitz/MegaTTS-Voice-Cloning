# Resonance Live

[Open the live converter](https://tbenitz.github.io/MegaTTS-Voice-Cloning/)

Convert speech in Chrome using your own recordings or two English voices from the VCTK corpus, p226 and p231. Microphone audio, test files and recordings stay in the browser. Public model downloads are checked against SHA-256 digests and cached in IndexedDB.

## Start speaking

1. Use headphones. Confirm you have permission to use the audio and voices.
2. Select **Male · VCTK p226** or **Female · VCTK p231**. Leave **Fast live · MeanVC2** and **Auto** selected.
3. Press **Start live conversion**. Allow microphone access when Chrome prompts. The first run downloads about 74 MB of models plus the app runtime. All Fast live profiles share the same conversion models. No Python installation, API key, manual model download or ONNX conversion is needed.
4. Speak when the monitor starts listening. Look for a signal on both meters. **Hear my converted voice** controls playback. **Record output** also works with playback muted. Saved takes appear in **File converter**.
5. Stop to change voices or devices. If an older installation still shows the old two-second test, reopen or reload the page after the app update finishes. Model caches and recordings are separate from the service worker cache.

## Create a Fast live voice

1. In **Live converter**, check the permission box and choose **+ Add my voice**. Select one to five WAV, MP3 or other browser-readable recordings of one speaker. For best results, start with 5–10 seconds of clear, natural speech without background music. You can also choose **Use for Fast live** on a recording in **Dataset manager**.
2. Enter a name and choose **Create & use voice**. The first profile needs an additional 387 MB download for the speaker encoder. If the connection fails, expand the download help below the form and choose the linked ONNX file manually. It must match the original model exactly.
3. Wait for **Ready**, then press **Start live conversion** or try a short clip in **Quick voice test**. The result approximates the reference voice. Expect differences in pronunciation, pitch and expression.
4. To use it again, select the saved name under **My voices**. **Voice library** lets you rename, delete, export and restore profiles. Keep backups private and export before clearing site data. A Fast live backup is a small `.fast.json` file. RVC adaptations use a separate format.

The recording picker processes audio on your device and saves just the profile. Recordings explicitly added to Dataset manager remain there until deleted. The browser can create another profile offline once it has cached the speaker model. Existing profiles only require the shared live models. Neither RVC training nor conversion to ONNX is required.

## Acceleration

Leave **Acceleration** on **Auto** for a speed and audio check during warmup. When a hardware WebGPU adapter is available, the app compares the same synthesis work on WebGPU and WASM SIMD. It shows the measured times and the selected engine. **Prefer WebGPU** lets you try the GPU even if the CPU tests faster. A failed check, excessive delay or device loss switches synthesis to the CPU. **CPU only** skips GPU setup. These settings apply to built-in and custom Fast live voices.

## Picking a mode

| Mode | Use | Model data on first run |
| --- | --- | --- |
| Fast live | 16 kHz streaming conversion in 160 ms input blocks with optional WebGPU synthesis | 74 MB shared by all profiles |
| RVC | 40 kHz English generator, adjustable pitch and optional retrieval. Choose WebGPU, hybrid or CPU | About 300 MB, then about 111 MB per additional voice |

**Block load** estimates processing demand against the incoming audio interval. At sustained loads above 100%, the device cannot keep up. Close other busy tabs, try **Fastest**, or use **Quick voice test** or **File converter** for a complete recording. For occasional playback gaps, choose **Smooth** to add a little more buffering. Choose **Short** for less delay on faster devices. Playback starts after the model has enough context and the output queue fills. The block size and processing time are both shorter than full microphone-to-headphone latency.

If an input meter is quiet, check Chrome's microphone permission and the selected device. If the output meter moves but you hear nothing, enable monitoring and check Chrome's playback device and tab mute. The browser can play and record audio in this tab. It cannot create a system-wide virtual microphone for other apps.

**Quick voice test** supports microphone and file comparisons. Short clips work. The historical 512-frame RVC graph computed 5.12 seconds at a time even with a short padded input. Both current English RVC exports accept variable lengths. The deployment checks them on 240, 400 and 800 ms speech fixtures.

## Custom RVC models

Open **Model manager** to load a compatible ONNX generator or try the experimental local converter for a pitch-enabled RVC v2 inference PTH. Use **Load converted voice** for its in-memory result. Use **Load ONNX for voice test** to reopen a saved generator. The built-in RVC choices use separately verified exports. The app never silently substitutes a locally converted checkpoint for them.

The training studio is an experimental WebGPU final-convolution adaptation of RVC. It does not implement full adversarial training or adapt the Fast live model. Saved adaptations require their matching base graph and encoder. Back up important recordings before clearing browser data.

## Development and sources

Run `npm ci`, `npm test` and `npm run build`. For the complete streaming package, run `node tools/stream-pack.mjs` and `node --test tests/*.integration.mjs`. Serve the generated directory with `python3 -m http.server 8080 --directory dist` and open localhost. The Pages workflow additionally generates the two large RVC ONNX files under Python 3.12. It stops publication if either export fails verification.

- [Streaming implementation and tests](docs/streaming.md)
- [English preset sources, licenses and reproduction](docs/presets.md)
- [RVC and training architecture](docs/architecture.md) and [splitter instructions](tools/README.md)
- [MeanVC2 ONNX graphs](https://huggingface.co/kiarina/MeanVC2-ONNX/tree/2db97430c6e315a819daa30e255e14615205a3d1) from ASLP@NPU, exported by kiarina. The conversion graphs use Apache 2.0. The build includes their notice and license files.
- [Nekochu English RVC checkpoints](https://huggingface.co/Nekochu/RVC-VCTK_Voice-sample) under Apache 2.0, with [Ampixa ContentVec](https://huggingface.co/ampixa/rvc-browser-runtime) under GPL-3.0.
