# RESONANCE LIVE
Experimental private browser RVC studio, replacing the previous MegaTTS3 research project in this repository. It is **not a completed custom-voice training release**: the GPU final-layer fitting kernel has passed a numerical test, but real pretrained RVC end-to-end training, voice fidelity, latency and 8 GB Chromebook suitability remain unverified.

## Run
- Published target: https://tbenitz.github.io/MegaTTS-Voice-Cloning/
- Build locally for development: `npm ci && npm test && npm run build`, then serve the `dist/` directory over HTTPS or localhost.
- No backend, external inference API or personal-audio transfer. Runtime dependencies are bundled into the Pages build.
- Download the optional pinned, open-license Ampixa starter model in Model Manager (248 MB static download; no inference service) or import your own authorized compatible RVC components. The app can split compatible terminal Conv/Tanh graphs locally. Actual RVC voice quality and end-to-end GPU training remain unverified.

## Implemented
Local audio decoding, quality statistics, originals/segments in IndexedDB, guided microphone recording, ONNX ContentVec and RVC graph import, waveform-F0 RMVPE option, non-neural autocorrelation alternative, worker inference, GPU final-convolution fitting, per-step persisted weights/Adam moments, held-out evaluation, retrieval index, custom adaptation export/import, file conversion, bounded microphone streaming and output recording, device test, app caching. Inference/training with actual pretrained components remains **unverified**.

## Model contract
See [architecture and verification](docs/architecture.md) and [splitter instructions](tools/README.md). Conventional RVC checkpoints must be exported to a compatible ONNX graph first. For experimental training, use the browser splitter or prepare `body.onnx` and `tail.json` using the development-time splitter. This is genuine last-layer adaptation only, not standard full RVC GAN training. The exported adaptation requires the exact frozen generator and encoder (not a standalone compatible PTH).

## Safety and privacy
Use only your own or authorized voice recordings. No remotely served inference, impersonation/authentication features, or telemetry. The browser cannot create a system virtual microphone.
