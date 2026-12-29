# Fast live implementation

## Signal path

The microphone feeds a mono AudioWorklet. It gathers 160 ms of samples at the hardware rate. A cached windowed-sinc filter converts the block to 2,560 samples at 16 kHz. ONNX Runtime Web 1.23.2 loads the five pinned MeanVC2 graphs. An optional WebGPU implementation can take over the Vocos stage. The runtime uses a single WASM thread per worker and works without cross-origin isolation.

1. Each preset or custom profile supplies one 256-value vector. GTM turns it into the target timbre memory once per voice change. Trained voices additionally supply a small speaker-specific output projection.
2. The filter bank uses 400-sample frames every 160 samples and carries the remaining samples into the next block. The encoder consumes 19 feature frames with a 16-frame stride. Initial left padding supplies context. The encoder retains its attention and convolution caches and interpolates four new content vectors to 16 time steps.
3. The flow model generates 12 frames at a time with four frames of lookahead. It carries over the attention keys, values and overlapping latent noise. Vocos reuses two mel frames and blends the 10 ms waveform overlap. Every third steady-state block releases two audio hops. A short playback buffer absorbs this variation.
4. On browsers reporting at least four hardware threads and sufficient memory, an additional worker can prepare one block ahead of synthesis. It owns live encoder state. The original worker retains the serial path for file conversion and fallback. Errors in the extra worker reset the dependent stream state before returning to serial conversion.
5. The Fast live queue retains blocks in order. At two waiting blocks, synthesis falls to one step. On sustained overload at 24 waiting blocks, capture stops and the queue drains. After twelve consecutive blocks with headroom and an empty queue, the engine can add a step, up to the selected ceiling. Auto allows up to three steps. File conversion can use a fixed four steps with Studio FP32.
6. Fast live playback retains bursts of converted audio. Following a gap, it adds up to 80 ms of extra prebuffer at a time, capped at 600 ms. Smooth starts at 450 ms. Capturing ends immediately on Stop. The worklet pads the final partial block, requests lookahead, and drains the remaining speech even below the normal playback threshold. Stop now cancels the drain. A 20-second timeout prevents a stalled session from blocking the controls.
7. Recording markers use the microphone frame count. Converted samples are collected before device resampling and playback. The take uses a 720-sample offset at 16 kHz to compensate for startup padding. The final WAV preserves the selected input span without depending on playback timing. RVC retains its prior recording path.

The display reports time spent preparing and synthesizing the last block. Block load averages the last twelve blocks, counting the slower of overlapping processing stages. It excludes device and playback delay. Buffer depth and gap counts help diagnose stalls that a processing average misses. Sustained overload can still break up speech.

## Fast live training

The trainer decodes recordings sequentially at 16 kHz up to 600 seconds in total, splits them into passages of up to eight seconds, removes DC and adjusts level. It skips quiet or heavily clipped passages. With at least four passages and 30 seconds of usable audio, every sixth passage starting at index three is reserved for validation. The speaker encoder sees up to four training passages. Training and validation passages start with separate recurrent state.

The Compact ONNX generator exposes the 512-channel activation feeding its final projection. A worker runs one flow step on the CPU, sampling active frames at 40 ms intervals. The target is the measured 80-band log-mel spectrum minus the prediction, aligned by five frames and centered to remove level differences. Analysis uses a 640-sample Hann window, 1,024-point FFT and Slaney mel filters. For each speaker the adjustable part is a 512 × 80 matrix plus 80 biases.

WGSL computes normalized cross-products of the standardized features and residual targets in tiles. The second kernel uses those statistics to compute the full-batch gradient with L2 regularization and update the matrix and bias with Adam. Validation evaluates the same silence gate and bounded correction used in playback. The trainer retains the best tested weights only if they lower held-out mean squared error by more than 0.1% relative to the unadjusted profile. This is a model selection metric on recordings from the same speaker. It does not establish speaker identity, intelligibility or accuracy on other speakers.

At inference the standardization is folded into the weights. The first flow step supplies the hidden state. After the last step the adapter shifts each band by at most 0.14 in normalized units, scaled by the strength control and attenuated near silence. It adds no model pass. A result measured during Compact one-step training can sound different on Studio or with more steps. Profiles and adapters remain local and the optional backup includes the weights.

### Starting strength

A separate post-training check compares 0%, 25%, 50%, 75% and 100% strength. It uses the built-in Flite sample with the same noise sequence at each setting, on Compact at one step. The speaker encoder measures cosine similarity between the converted samples and the target vector. The highest scoring setting becomes the initial value. Ties go to the lower setting. A result of zero keeps the profile in use until you move the slider. The adapter stays available in the saved voice.

This is a single-phrase heuristic. It may favor a different setting than a human listener, especially on a different source voice or model precision. During development, full strength reduced spectral error but often scored lower than the plain profile on independent speech. Uncalibrated adapters start at 50%. Changing the slider stores a separate preference with the personal voice. The training check uses a separate speaker worker after the training worker exits. If the reference model was unavailable for reuse or the optional comparison fails, the validated projection is still saved.

## Quick profiles



Reference audio goes through a mono 16 kHz decode on the device. The app examines the first minute per file, checks 20 ms frames for energy after DC removal and rejects severe clipping, silence and less than two seconds of active frames in total. This is a level check. It cannot tell speech from music or verify that recordings contain the same speaker.

Quick shares an eight-second budget across the files. Detailed and Thorough divide the references into non-overlapping passages of up to eight seconds. They favor distinct recordings and active speech. A dedicated worker runs the [speaker encoder](presets.md) sequentially on up to three or six passages. Cosine similarity to a representative vector or an existing profile screens out inconsistent inputs. The mean of accepted unit vectors is rescaled to the average input norm. This heuristic can reject noisy recordings or accept poor examples. Refine saves a separate profile. The pinned asset is checked against its size and SHA-256 before being cached. The worker exits after extraction or cancellation, releasing the large WASM session before the live engine opens. No audio or embedding is sent to a service.

Profiles use `fast-profile:` keys in IndexedDB settings. Each contains 256 raw floating-point values, a format marker, name, creation time and ID. Imports get a new local ID and never supply storage keys. Clearing cached models keeps profiles. Clearing all browser site data removes both.

## Vocos on WebGPU

The fast worker benchmarks the pinned ONNX vocoder against a WGSL implementation of its 12- and 14-frame forward passes. The shader path takes Studio float32 weights directly or unpacks Compact per-channel int8 weights into float32 once and keeps the intermediate buffers on the device. It uses float activations, a bounded tanh GELU approximation and one readback per hop. The inverse STFT overlap-add runs directly on 640-sample windows. No additional model download is involved.

The first GPU call warms the shaders. Each probe checks energy and normalized waveform correlation against the WASM reference. The median of the remaining calls includes transfer and readback. Auto skips software adapters and requires at least a 5% timing advantage. Even Prefer WebGPU requires a successful audio check and less than 120 ms per hop. If a dispatch fails or stalls, the worker renders the same mel frames with WASM before crossfading. Changing voices reuses the current sessions and benchmark. The content encoder, flow model and one-time reference analysis run on WASM.

## Validation

- A Chromium test with SwiftShader software WebGPU used 300 seconds of English speech from LibriSpeech test-clean 1089. The full browser flow extracted a new speaker vector and trained on 4,972 frames with 920 held out. Spectral validation MSE decreased from 0.01746 to 0.01254 after 32 updates. The trained voice was saved, used with a virtual microphone, exported and restored. This tests the code path. Physical Chromebook speed and perceptual similarity remain device and speaker dependent.

- The Pages build fetches only pinned static model assets. The packager verifies lengths and hashes and includes model credits. The integration test exercises the two original voices and a Studio profile using the packaged WASM runtime, checks finite nonzero waveforms, the streaming cadence, cache bounds, short-file flushing and silence handling.
- Browser checks used headless Chromium with synthesized English speech provided through a virtual microphone, two voice profiles, monitoring enabled and muted, recording, a six-second file and offline reload. A separate speech recognition check recovered most of the test sentence after conversion with either voice. This is a smoke test, with no claim of speaker similarity or a particular error rate.
- Additional Chromium checks created a profile from two English VCTK clips with the real downloaded encoder, recorded a virtual microphone conversion and verified offline reload and backup restoration. Software WebGPU (SwiftShader) produced comparable waveforms for both frame counts. The speed check selected WASM on this device.
- In a separate Chromium model-only check on a development CPU, 4.8 seconds of input took 4.25 seconds for p226 and 3.63 seconds for p231, including early calls at two synthesis steps. These are throughput observations for that run. Other trials under heavy CPU contention exceeded the real-time budget. No physical Chromebook, physical microphone or hardware WebGPU performance was tested.

## References

The JavaScript implementation follows the [ASLP-lab MeanVC2 streaming design](https://github.com/ASLP-lab/MeanVC2) and [kiarina’s ONNX host loop](https://github.com/kiarina/meanvc2_onnx/blob/main/tool/onnx_stream.py). Changes include browser workers, first-window padding, adaptive step choice, bounded playback and bounded sampling queues. The graph revision, byte counts and hashes are in [stream-assets.js](../src/stream-assets.js). See [preset attribution](presets.md).
