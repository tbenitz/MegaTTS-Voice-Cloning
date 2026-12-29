# Fast live implementation

## Signal path

The microphone feeds a mono AudioWorklet. It gathers 160 ms of samples at the hardware rate. A cached windowed-sinc filter converts the block to 2,560 samples at 16 kHz. The five pinned MeanVC2 ONNX graphs run in the browser through ONNX Runtime Web 1.23.2. The runtime uses a single WASM thread per worker and works without cross-origin isolation.

1. Each English profile supplies one 256-value vector. GTM turns it into the target timbre memory once per voice change. Neither the 387 MB speaker encoder nor the original references are downloaded during a session.
2. The filter bank uses 400-sample frames every 160 samples and carries the remaining samples into the next block. The encoder consumes 19 feature frames with a 16-frame stride. Initial left padding supplies context. The encoder retains its attention and convolution caches and interpolates four new content vectors to 16 time steps.
3. The flow model generates 12 frames at a time with four frames of lookahead. It carries over the attention keys, values and overlapping latent noise. Vocos reuses two mel frames and blends the 10 ms waveform overlap. Every third steady-state block releases two audio hops. A short playback buffer absorbs this variation.
4. On browsers reporting at least four hardware threads and sufficient memory, an additional worker can prepare one block ahead of synthesis. It owns live encoder state. The original worker retains the serial path for file conversion and fallback. Errors in the extra worker reset the dependent stream state before returning to serial conversion.
5. A bounded queue absorbs brief stalls. On overflow it discards the oldest waiting block and resets neural context at the discontinuity. Counters report drops and playback gaps. Startup buffering does not count as a gap. Auto starts at one synthesis step, can try two after twelve blocks with headroom, and drops back to one if the load rises. Forced 1, 2 and 3 step controls are available.

The display reports time spent preparing and synthesizing the last block. Block load averages the last twelve blocks, counting the slower of overlapping processing stages. It excludes device and playback delay. Buffer depth and gap counts help diagnose stalls that a processing average misses. Sustained overload can still break up speech.

## Validation

- The Pages build fetches only pinned static model assets. The packager verifies lengths and hashes and includes model credits. The integration test exercises both English voices using the packaged WASM runtime, checks finite nonzero waveforms, the streaming cadence, cache bounds, short-file flushing and silence handling.
- Browser checks used headless Chromium with synthesized English speech provided through a virtual microphone, two voice profiles, monitoring enabled and muted, recording, a six-second file and offline reload. A separate speech recognition check recovered most of the test sentence after conversion with either voice. This is a smoke test, with no claim of speaker similarity or a particular error rate.
- In a separate Chromium model-only check on a development CPU, 4.8 seconds of input took 4.25 seconds for p226 and 3.63 seconds for p231, including early calls at two synthesis steps. These are throughput observations for that run. Other trials under heavy CPU contention exceeded the real-time budget. No physical Chromebook, physical microphone or hardware WebGPU performance was tested.

## References

The JavaScript implementation follows the [ASLP-lab MeanVC2 streaming design](https://github.com/ASLP-lab/MeanVC2) and [kiarina’s ONNX host loop](https://github.com/kiarina/meanvc2_onnx/blob/main/tool/onnx_stream.py). Changes include browser workers, first-window padding, adaptive step choice, bounded playback and bounded sampling queues. The graph revision, byte counts and hashes are in [stream-assets.js](../src/stream-assets.js). See [preset attribution](presets.md).
