# Architecture audit

Sources: https://github.com/bytedance/MegaTTS3 ; https://huggingface.co/spaces/mrfakename/MegaTTS3-Voice-Cloning/blob/main/tts/infer_cli.py ; https://huggingface.co/spaces/mrfakename/MegaTTS3-Voice-Cloning/blob/main/tts/frontend_function.py ; https://huggingface.co/mrfakename/MegaTTS3-VoiceCloning/tree/main . The third-party model card credits ACoderPassBy/MegaTTS-SFT and declares Apache-2.0; independently check provenance and usage rights before redistribution. Official checkpoints intentionally omit the encoder.

## Actual execution stages

1. Decode mono 24 kHz waveform; reference inference pads to the model window boundary and appends 12,000 zeros. The original also computes BS.1770 loudness.
2. Reference alignment uses 16 kHz Whisper log-mel features, custom Whisper encoder plus autoregressive logits until token 799 (start 798, up to 768 iterations). Convert alignment tokens into phoneme/tone and frame mappings, trim to multiples of 8.
3. WavVAE encoder (SEANet-style downsampling 6×5×4×4×2) projects to 64 posterior parameters. The Gaussian posterior provides 32-dimensional latent samples at nominal 25 Hz. Crop to alignment length divided by 4. Export mean/std rather than embedding uncontrolled random draws inside graph.
4. AR duration model creates context duration codes and incremental state from reference alignment; duration prediction must reuse equivalent state per text segment.
5. Chinese/English normalization, language detection, segmentation and Qwen2 G2P (24 layers, hidden 896, vocabulary 168896) produce phone/tone tokens. The reference uses greedy top-k=1 with special reserved tokens, not ordinary Qwen chat prompts.
6. Prepare aligned phone, tone, latent, mask and position inputs. Diffusion Transformer (official backbone 450M parameters) uses configurable timesteps and two sequence guidance weights. Export a single denoising step and implement the exact upstream scheduler after auditing it.
7. Restore prompt latents before WavVAE decoder. Decoder projects 32→320 then upsamples to generate audio; remove prompt samples at latent frames × 4 × 240, normalize loudness and combine segments.
8. Persist reusable alignment tensors and duration context together with latents, not latent alone. Cache version/revision and settings.

## Conversion gates

| Component | Source size (rounded) | Status |
|---|---:|---|
| WavVAE combined checkpoint | 1.02 GB | FP32 export harness authored; not run |
| Aligner | 218 MB | Architecture identified; export pending |
| Duration LM | 268 MB | Architecture identified; state export pending |
| G2P | 1.04 GB folder | Qwen2 config verified; tokenizer/ONNX generation port pending |
| DiT | 1.84 GB | Architecture identified; denoising step/scheduler port pending |

Total source repo 4.39 GB. These are file sizes, not measured inference memory. Raw uniform 8-bit compression of FP32 checkpoints is not a trustworthy size prediction because G2P is BF16 and other assets are mixed. FP32 first for parity; FP16 only after adapter feature test; INT4/INT8 weight-only only for compatible operators after validation. Convolution, transpose-convolution, attention, dynamic masking, stateful loops and random sampling require separate review. No tested browser model variant or speed claims. G2P, aligner and duration autoregression must not be silently moved to CPU.

## Release criteria

Run export parity across multiple input lengths (CPU ONNX vs PyTorch). Check exported graph operator inventory. Browser GPU smoke test is not neural GPU execution proof: inspect ONNX Runtime profiling/provider placement; verify no neural CPU fallback, memory peaks, GPU loss recovery, authorized voice comparisons and offline generation. Test on an actual 8 GB Chromebook. Measure initialization, reference encoding, generation and real-time factor. Verify that no audio, text or latents leave device. Only then enable generation and implement long-form queues and full studio UX. No conversion or browser neural test has yet been executed.
