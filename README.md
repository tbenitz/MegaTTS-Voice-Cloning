# Resonance Live

[Open the live converter](https://tbenitz.github.io/MegaTTS-Voice-Cloning/)

Convert speech in Chrome using your own recordings or 197 English voice profiles. The [voice sources and credits](docs/presets.md) cover 108 VCTK speakers, 80 LibriSpeech readers and 9 special presets. Microphone audio, test files and recordings stay in the browser. Public model downloads are checked against SHA-256 digests and cached in IndexedDB.

## Start speaking

1. Use headphones. Confirm you have permission to use the audio and voices.
2. Open **Browse & hear 197 English voices**. Filter by voice type and accent or collection, then press **Hear sample** to compare voices on the same phrase. You can also pick any voice directly. Begin with **Fast live**, **Compact**, **Auto** and **Smooth**.
3. Press **Start live conversion**. Allow microphone access when Chrome prompts. The first run downloads about 74 MB of models plus the app runtime. All Fast live profiles share the same conversion models. No Python installation, API key, manual model download or ONNX conversion is needed.
4. Speak when the monitor starts listening. Look for a signal on both meters. **Hear my converted voice** controls playback. **Record output** also works with playback muted. Saved takes appear in **Convert audio files** under Live converter.
5. Press **Stop** to end microphone capture and hear the remaining speech. **Stop now** cancels the remaining audio. Reopen the page after an app update if the new controls are missing. Model caches and recordings are separate from the service worker cache.

## Train a Fast live voice

1. Open **Voice library** and select 5–10 minutes of clean speech by one speaker. Include a range of pitches and speaking speeds. The trainer uses up to the first 10 minutes across the selected files. It needs at least 30 usable seconds.
2. Choose a starting speaker or leave **New voice** selected. Name the new copy and press **Train with WebGPU**. Start with 32 updates. A longer run checks more candidate weights. The app uses a 387 MB speaker model during setup and the Compact engine to collect training features. Keep the tab open.
3. The trainer fits 41,040 parameters on WebGPU and tests them on separate passages. It only saves weights that lower validation error. This measures spectral reconstruction within the recordings. It cannot predict how closely another person's speech will resemble the target.
4. The trainer compares five strengths on one synthetic test phrase using the local speaker encoder. At 0%, the original profile scored closest. Raise **Training strength** to hear the learned correction. At 100%, the full correction is active. Your setting is saved with the custom voice. Try intermediate settings on your own speech. The saved weights work with Compact or Studio. Export a private backup from **My Fast live voices**.

Training creates a new copy. Selecting a starting speaker anchors the speaker profile. Each run fits a fresh output adjustment using the current recordings. The base generator stays frozen, and no ONNX export or GPU is needed to use the finished voice. A separate RVC training tool is available under advanced tools.

## Create a quick profile

1. In **Live converter**, check the permission box and choose **+ Add my voice**, then **Quick profile**. Select one to five WAV, MP3 or other browser-readable recordings of one speaker. Start with 20–45 seconds of natural speech, including quick and slow sentences. Record in a quiet room, without music or overlapping voices. You can also choose **Use for Fast live** on a recording in **Manage saved recordings and segments**.
2. Choose **Detailed** or **Thorough**, enter a name and press **Create & use voice**. The first profile needs an additional 387 MB download for the speaker encoder. If the connection fails, expand the download help below the form and choose the linked ONNX file manually. It must match the original model exactly.
3. Wait for **Ready**, then press **Start live conversion** or try a short clip in **Quick voice test**. The result approximates the reference voice. Expect differences in pronunciation, pitch and expression.
4. To use it again, select the saved name under **My voices**. **Voice library** lets you rename, delete, export and restore profiles. Keep backups private and export before clearing site data. A Fast live backup is a small `.fast.json` file. RVC adaptations use a separate format.

**Quick** takes up to eight seconds across your recordings. **Detailed** checks up to three separate passages and **Thorough** checks up to six, with a maximum of 48 seconds. The analysis favors matching passages and rejects inconsistent examples. More analysis takes longer once, with the same live conversion cost. Choose **Refine profile** in Voice library to combine an existing profile with new recordings. The original stays available for comparison. These controls adjust the speaker vector. They do not retrain the conversion model.

The quick profile picker saves only the profile. Recordings explicitly added to the dataset remain there until deleted. The browser can create another profile offline once it has cached the speaker model. Existing profiles only require the shared live models. Neither RVC training nor conversion to ONNX is required.

## Acceleration

Leave **Acceleration** on **Auto** for a speed and audio check during warmup. When a hardware WebGPU adapter is available, the app compares the same synthesis work on WebGPU and WASM SIMD. It shows the measured times and the selected engine. **Prefer WebGPU** lets you try the GPU even if the CPU tests faster. A failed check, excessive delay or device loss switches synthesis to the CPU. **CPU only** skips GPU setup. These settings apply to built-in and custom Fast live voices.

## Picking a mode

| Mode | Use | Model data on first run |
| --- | --- | --- |
| Fast live · Compact | 16 kHz, 160 ms input blocks with quantized models and optional WebGPU synthesis | 74 MB shared by all profiles |
| Fast live · Studio | 16 kHz with full-precision speech encoder, flow model and vocoder | 184 MB total, about 166 MB more if Compact is cached |
| RVC | 40 kHz English generator, adjustable pitch and optional retrieval. Choose WebGPU, hybrid or CPU | About 245 MB, then about 56 MB per additional voice |

**Live quality limit** controls the number of flow steps. Auto starts at one step and can rise to three. Quality allows three and Ultra allows four. Limits of six and eight start at four and increase as the device shows headroom. Fast live can lower steps while busy to keep words in order. For demanding settings, use **Studio** with **6 steps** or **8 steps** in Convert audio files. It can take longer than the duration of the recording. Full precision and extra steps may sound different across voices.

**Block load** estimates processing demand against the incoming audio interval. At sustained loads above 100%, the device cannot keep up. Close other busy tabs, try **Fastest**, or use **Quick voice test** or **Convert audio files** under Live converter for a complete recording. For occasional playback gaps, choose **Smooth** to add a little more buffering. Choose **Short** for less delay on faster devices. Playback starts after the model has enough context and the output queue fills. The block size and processing time are both shorter than full microphone-to-headphone latency.

With headphones, try **Raw mic** if the browser cuts off quiet syllables. It requests capture without automatic gain, echo cancellation or noise suppression. A gap on the output device can interrupt monitoring. Fast live takes are saved directly from the converted samples, independently of speaker playback. If incoming audio builds up to about four seconds, the app stops capture to finish queued speech. The model can still mispronounce rapid or unclear speech.

If an input meter is quiet, check Chrome's microphone permission and the selected device. If the output meter moves but you hear nothing, enable monitoring and check Chrome's playback device and tab mute. The browser can play and record audio in this tab. It cannot create a system-wide virtual microphone for other apps.

**Quick voice test** supports microphone and file comparisons. Short clips work. The historical 512-frame RVC graph computed 5.12 seconds at a time even with a short padded input. All ten English RVC exports accept variable lengths. The deployment checks them on 240, 400 and 800 ms speech fixtures.

## Custom RVC models

Open **Import RVC or ONNX models** in Voice library to load a compatible ONNX generator or try the experimental local converter for a pitch-enabled RVC v2 inference PTH. Use **Load converted voice** for its in-memory result. Use **Load ONNX for voice test** to reopen a saved generator. The built-in RVC choices use separately verified exports. The app never silently substitutes a locally converted checkpoint for them.

The RVC fine-tuning panel adapts the final RVC convolution on WebGPU. Fast live has its own trainer above. Both techniques leave the rest of the network frozen. Saved adaptations require their matching base graph and encoder. Back up important recordings before clearing browser data.

## Development and sources

Run `npm ci`, `npm test` and `npm run build`. For the complete streaming package, run `node tools/stream-pack.mjs` and `node --test tests/*.integration.mjs`. Serve the generated directory with `python3 -m http.server 8080 --directory dist` and open localhost. The Pages workflow additionally generates ten RVC ONNX files under Python 3.12. It stops publication if any export fails verification.

- [Streaming implementation and tests](docs/streaming.md)
- [English preset sources, licenses and reproduction](docs/presets.md)
- [RVC and training architecture](docs/architecture.md) and [splitter instructions](tools/README.md)
- [MeanVC2 ONNX graphs](https://huggingface.co/kiarina/MeanVC2-ONNX/tree/2db97430c6e315a819daa30e255e14615205a3d1) from ASLP@NPU, exported by kiarina. The conversion graphs use Apache 2.0. The build includes their notice and license files.
- [Nekochu English RVC checkpoints](https://huggingface.co/Nekochu/RVC-VCTK_Voice-sample) under Apache 2.0, with [Ampixa ContentVec](https://huggingface.co/ampixa/rvc-browser-runtime) under GPL-3.0.
