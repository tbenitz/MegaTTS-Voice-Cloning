# Development-only model conversion

This is an experimental export harness; it has not been run with the checkpoint. End users must not need Python. The development machine needs RAM/disk sufficient for checkpoint plus PyTorch and ONNX export. Use a reviewed, pinned checkout of the Hugging Face reference Space (tts/ source, not app.py) and corresponding checkpoint revision. Install its reviewed Python requirements plus torch, onnx, onnxruntime, numpy and PyYAML. Do not run an unknown checkpoint with unrestricted pickle deserialization. Inspect source and provenance first.

Run:
```
python tools/export_wavvae.py --source /path/to/reviewed/space --weights /path/to/checkpoints --out build/wavvae
```

The script loads the actual WavVAE checkpoint using restricted torch.load and strict state matching; failure is a blocker, not permission to use random weights. It exports posterior mean/std and waveform decoder graphs, validates both with ONNX Runtime CPU against PyTorch at two lengths, and emits SHA-256, parameters, operator counts and tensor metadata. Synthetic signals test numerical parity only, not voice quality. Import each resulting ONNX file into the browser lab to test runtime compatibility. Exported graphs are not included in Git, and are not a complete synthesis pipeline. The converter is deliberately fail-closed on missing/incompatible checkpoints.

No release graph should be published before provenance, parity, operator placement and real-device memory are verified.
