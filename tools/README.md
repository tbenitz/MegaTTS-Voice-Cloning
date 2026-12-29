# Preparing RVC models (development-time only)

The app includes an on-device browser splitter for compatible FP32/FP16 terminal Conv/Tanh graphs and an optional pinned model download. The following older Python method is an alternative for developers.

1. Obtain licensed, authorized RVC v1/v2 F0 inference model and matching ContentVec. Use upstream trusted export tooling to convert a verified source checkpoint on a development machine, **not** the user's Chromebook. Do not execute arbitrary PTH pickles. For browser use, ensure ONNX input names and shapes match docs/architecture.md.
2. For experimental final-convolution adaptation install Python 3.11+, numpy and onnx in the development environment.
3. Run:

    python tools/split_rvc.py authorized-rvc.onnx --version v2 --rate 40000 --out prepared

This only accepts a terminal Tanh directly connected to an ordinary FP32 Conv1d with a constant kernel initializer. Unsupported graphs fail. The output is the frozen `body.onnx` and `tail.json` with pretrained convolution parameters, graph SHA-256, hidden output name, and actual model configuration. Compare the original generator output to frozen body followed by GPU convolution before using a real voice: exact samples should agree to a justified numerical tolerance given deterministic input. No original checkpoint weights are auto-downloaded.

In Model Manager import matching ContentVec, body.onnx and tail.json. Select model native sample rate and version, optionally import a compatible direct waveform-to-F0 RMVPE graph. The browser app stores files locally. Select standard generator without tail for existing-model inference only. WebGPU operator support varies.

No conventional PTH model export is offered. Adaptation JSON is bound to the pretrained base, contains actual weights and optimizer states, and only works with this specific split architecture.
