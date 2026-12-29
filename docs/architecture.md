# RVC implementation and verification

The [Fast live engine](streaming.md) is the default for English microphone conversion. This document covers the separate, larger RVC pipeline.

## Sources and architecture
- Official RVC: https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI
- Official ONNX export contract: https://github.com/RVC-Project/Retrieval-based-Voice-Conversion/blob/develop/rvc/modules/onnx/export.py
- w-okada real-time converter: https://github.com/w-okada/voice-changer
- ORT Web: https://github.com/microsoft/onnxruntime
- Community browser RVC: https://github.com/moyue23/rvc-web-runtime (docs report WebGPU support for ContentVec/RMVPE but generator kernel failures; its WASM generator is not proof of an all-GPU pipeline)
- Example browser encoder/pitch assets: https://huggingface.co/ampixa/rvc-browser-runtime (GPL-3.0; check applicable rights; RMVPE graph signature must be inspected before using here)
- TF.js: https://github.com/tensorflow/tfjs and Transformers.js: https://github.com/huggingface/transformers.js. Neither is assumed to perform RVC backpropagation. ORT Web here is inference-only.

RVC v1/v2 use 256/768 content feature dimensions respectively, F0 coarse and continuous conditioning, speaker conditioning and a VITS-style generator with neural source-filter vocoder. Conventional training includes posterior/flow/acoustic generator and discriminator losses. The selected low-memory experiment instead freezes all but the final convolution. The splitter accepts a strict terminal FP32 Conv1d followed by tanh, and records the exact body hash. It does not convert arbitrary PTH, non-F0, alternative-generator, or incompatible exports.

## Real inference contract
- ContentVec: single float32 input `source`, shape [1,1,samples] at 16 kHz, first output [1,768,T] or [1,T,768] (256 for v1). Twofold nearest-frame expansion to 100 Hz. The Ampixa export instead uses `audio` [1,samples] with named `units9` (v1) or `unit12` (v2) outputs.
- Optional RMVPE: specifically waveform float input `waveform` [1,samples] and direct Hz output [1,T]. Mel/salience exports are deliberately rejected. Otherwise normalized autocorrelation estimates F0 on CPU (not a neural pitch model).
- RVC graph: `phone` [1,T,D], `phone_lengths` [1] if present, `pitch` [1,T], `pitchf` [1,T], `ds` [1], `rnd` [1,192,T]. Int64 for discrete inputs. Audio [1,1,samples] for ordinary graph or activation [1,C,samples] for split graph. Rate and speaker index must match actual source model configuration. Manual import and optional pinned starter download are supported. See the starter model section below.
- WebGPU requested for encoder and generator, optional explicit WASM generator for existing-model conversion only. ORT may internally place unsupported nodes on CPU; provider request is not an independently verified placement report. No claim of full neural WebGPU execution yet.
- Bounded RVC capture uses AudioWorklet, a worker, 80 ms of prior context when the model allows, a short fade and one waiting block. Sustained overload can drop audio. This is a chunked experimental streaming pipeline, not verified 100–250 ms real-time performance. Offline file conversion uses overlapping context and trims/fades blocks; not guaranteed seamless. Waveform duration may differ slightly from original. No browser-wide virtual microphone.

## Actual mathematical training
Only real weights from the imported generator's terminal convolution are used, plus a bias initialized from the original (zero if absent). Trainable parameters: C*K+1. The frozen graph emits hidden activations, final kernel performs zero-padded stride-1 convolution plus tanh. For each 10 ms window compute mean squared samples E, then squared difference of log(E+eps) to target window log-energy. The exact derivative through tanh and convolution is implemented in WGSL. Weights and first/second moments are updated by Adam on GPU with clipped gradients. Readbacks are used for numerical checks and checkpoint storage. Each segment is limited to three seconds; frozen-body activations move through CPU memory before being uploaded to the tail. Frozen graph itself can still exceed the Chromebook's available GPU memory.

This objective avoids raw waveform phase sensitivity but only directly matches amplitude envelopes; it is NOT equivalent to original multi-resolution mel, adversarial, KL, feature-matching or speaker-similarity objectives. Target speaker identity improvement must be evaluated by listening and speaker similarity. Consequently the application cannot currently be called a verified genuine custom RVC voice creator. No full model training or neural speaker embedding optimization is claimed.

Checkpoint metadata includes actual weights and Adam moments, completed steps, epoch/batch, LR, data IDs and model hashes. Training splits by recording when multiple sources are available, otherwise held-out segments from one source (weak validation). Features cached by base hash. Retrieval is a sampled brute-force 1-NN index, not standard FAISS; it is exported only as a proprietary application attachment.

## Earlier RVC training experiments
- Node tests: 5/5 passed (statistics, segmentation, pitch/resampling, WAV header, manifest rejection).
- Production build: npm dependency install and static runtime bundling succeeded.
- Headless Chromium with **SwiftShader software WebGPU**, not a physical GPU: app starts, diagnostic passes, ORT web 1.23.2 imports.
- Synthetic two-channel, three-tap convolution fixture: max forward difference vs CPU reference 8.20e-8; max finite-difference gradient error 8.96e-4; objective 8.360686 -> 7.777125 after one Adam update; weights changed; checkpoint reloaded and resumed at step 2. These are kernel validation data, not voice training results or speed benchmarks.
- Development splitter tested with a synthetic Conv/Tanh ONNX fixture; parity max absolute difference 9.50e-9. Actual starter generator browser split passed ONNX checker; 32 channels by 7 taps plus bias = 225 trainable parameters. FP16-to-FP32 promoted encoder, original generator and split body passed ONNX checker. Pretrained graph numerical output parity and inference remain unverified.
- Browser offline reload verified: all 18 initial application assets cached, synthetic 3-second test recording and two prepared segments persisted across offline reload. Neural model offline execution not verified.
- Real RVC weights were downloaded and structurally verified. No authorized speech training dataset, target physical GPU or extended microphone session was used in these tests.

## Current English RVC exports

The release workflow exports ten pitch-enabled English VCTK checkpoints through the pinned RVC architecture. The exporter preserves symbolic attention dimensions and compares its helpers against upstream before tracing. It verifies model sizes, SHA-256 checksums and finite non-silent 40 kHz results for all ten voices before publication. A deployment failure leaves the preceding Pages build in place.

The two generators accept variable frame counts. Legacy fixed-size imports still pad internally and trim output. The earlier Nepali starter used 512 frames at 100 Hz and spent 5.12 seconds of model work per call. It imposed no corresponding minimum on microphone speech.

Headless Chromium with WASM CPU and the promoted ContentVec model ran the original two English voices at 240, 400 and 800 ms, producing 9,600, 16,000 and 32,000 finite samples respectively. The CPU RVC path was much slower than real time. Physical GPU speed, speech fidelity and final-layer adaptation still need evaluation on target devices.
