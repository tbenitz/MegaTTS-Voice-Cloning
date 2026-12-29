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
