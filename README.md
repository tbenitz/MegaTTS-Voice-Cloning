# MegaTTS3 Local Voice Studio

**Research-stage port, not a functioning voice cloning or TTS application yet.** No remote inference or browser speech synthesis. The first milestone is to export and validate the actual WavVAE graphs, then run those graphs in the browser. Reference audio must be authorized.

- [Architecture and blockers](docs/architecture.md)
- [Conversion procedure](tools/README.md)
- Browser lab: run npm install and npm run dev for development; GitHub Pages build uses npm run build.
- Model checkpoint inventory: models/source-manifest.json.
- A local WAV preparation and real WebGPU compute diagnostic are provided; the ONNX graph tester accepts locally imported model files. These are experimental component tests, not voice cloning.
- No model downloads are initiated automatically. No voices, text, recordings or diagnostics are sent to remote inference services.

## Acceptance gate

Do not enable speech generation until all model components, reference alignment, G2P, duration state, diffusion scheduler and decoder work together with measured browser output parity, actual WebGPU execution, memory checks and an offline reload test. No quantization variant is currently verified. See docs/architecture.md.
