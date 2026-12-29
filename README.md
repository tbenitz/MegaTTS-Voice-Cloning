# RESONANCE LIVE
Experimental private browser RVC studio, replacing the previous MegaTTS3 research project in this repository. It is **not a completed custom-voice training release**: the GPU final-layer fitting kernel has passed a numerical test, but real pretrained RVC end-to-end training, voice fidelity, latency and 8 GB Chromebook suitability remain unverified.

## Run
- Published target: https://tbenitz.github.io/MegaTTS-Voice-Cloning/
- Build locally for development: `npm ci && npm test && npm run build`, then serve the `dist/` directory over HTTPS or localhost.
- No backend, external inference API or personal-audio transfer. Runtime dependencies are bundled into the Pages build.
- Open Live converter, confirm authorization and click **Load pretrained voice**. Choose the included Ampixa M01 or F01 voice; the app downloads the pinned ContentVec encoder and chosen generator (248 MB for the first voice, 58 MB for the other), checks SHA-256, caches in IndexedDB, and initializes a local session. Test by recording two seconds or choosing a short file. WebGPU is preferred; WASM CPU preview is an explicit fallback for short conversions. Actual voice quality and end-to-end GPU training remain unverified. On Model Manager, prepare the selected starter for experimental last-layer training, or import your own compatible models.

## Implemented
Local audio decoding, quality statistics, originals/segments in IndexedDB, guided microphone recording, ONNX ContentVec and RVC graph import, waveform-F0 RMVPE option, non-neural autocorrelation alternative, worker inference, GPU final-convolution fitting, per-step persisted weights/Adam moments, held-out evaluation, retrieval index, custom adaptation export/import, file conversion, bounded microphone streaming and output recording, device test, app caching. The real M01 pretrained model passed a local WASM synthetic-signal forward test, producing a finite 48 kHz waveform. Actual speech fidelity, WebGPU inference and training are still **unverified**.

## Model contract
See [architecture and verification](docs/architecture.md) and [splitter instructions](tools/README.md). Conventional RVC checkpoints must be exported to a compatible ONNX graph first. For experimental training, use the browser splitter or prepare `body.onnx` and `tail.json` using the development-time splitter. This is genuine last-layer adaptation only, not standard full RVC GAN training. The exported adaptation requires the exact frozen generator and encoder (not a standalone compatible PTH).

## Safety and privacy
Use only your own or authorized voice recordings. No remotely served inference, impersonation/authentication features, or telemetry. The browser cannot create a system virtual microphone.

## Pretrained model attribution
- [Ampixa browser runtime](https://huggingface.co/ampixa/rvc-browser-runtime) — ContentVec, GPL-3.0.
- [Ampixa Nepali RVC voices v1](https://huggingface.co/ampixa/nepali-rvc-voices-v1) — M01/F01, CC BY 4.0; anonymous IndicVoices-R dataset-derived voices.
- Model URLs, exact sizes and SHA-256 fingerprints are pinned in src/model-assets.js. On devices without shader-f16 the stored FP16 values are promoted locally to FP32, increasing memory and storage. Pitch defaults to local DSP autocorrelation, so no separate neural pitch model is needed for the starter.

## v0.4 dynamic models and on-device converter
English voices p226/p231 use the VCTK checkpoints from https://huggingface.co/Nekochu/RVC-VCTK_Voice-sample (Apache-2.0) with SHA-256 verification and locally bundled MIT rvc-onnx-web 1.0.0. The converter runs in a dedicated worker, emits dynamic ONNX, and reads the native sample rate from the checkpoint. The Model Manager also accepts authorized local PTH inference files and exports ONNX. Build prerequisites: after npm ci, run npm install --no-save --package-lock=false rvc-onnx-web@1.0.0 fflate@0.8.2 before npm run build (CI does this). Nepali M01/F01 use publisher dynamic mixed-weight exports; FP32 promotion is retained for numerical stability. Hybrid backend now selectable; actual stage timings displayed. No actual English conversion, dynamic graph inference or Chromebook latency benchmark has been completed in this development session; these changes require validation. Some exported graphs may not support split training; ordinary inference is separate. No guarantee of real-time performance.
## v0.5 recovery and imports
Model changes stop active live capture; in-flight live inference is canceled by terminating the worker and rejecting pending requests. Stop / reset processing releases inference sessions; cached files and checkpoints are retained. Model Manager accepts exported ONNX directly, reuses ContentVec, inspects generator dimensions and sample-rate metadata, and can split converter graphs with auxiliary sr outputs and terminal Identity wrappers for experimental final-layer training. Quick test and live diagnostics report measured signal RMS; a near-zero output for a voiced input is an error rather than success. These are code-level fixes; English speech quality and real-time speed still require validation on actual models and hardware.

## v0.5.1 English export validation
Pages build optionally exports only the two pinned public VCTK checkpoints through the official RVC PyTorch architecture at a pinned upstream revision. A development-only native ONNX Runtime test uses synthetic English speech and real ContentVec features at two input lengths; a model is published in the generated English manifest only after finite, non-silent waveform and duration checks pass. No user data enters CI. If export is unavailable, the app labels the local converter as experimental. Native validation is not a listening test or browser GPU benchmark. See tools/export_english.py and deployment logs. Cached user recordings remain untouched.
