

# 1. Primary objective

Act as a senior machine learning researcher, neural audio engineer, WebGPU compute specialist, digital signal processing engineer and professional audio application developer.

Create a fully functional browser-based neural voice conversion and voice training studio called RESONANCE LIVE.

The application must enable users to:

- Upload their own voice recordings.
- Record training samples using their microphone.
- Prepare custom voice datasets.
- Train custom RVC voice models.
- Fine-tune existing compatible voice models.
- Generate retrieval indexes.
- Convert their microphone voice in real time.
- Convert existing audio files.
- Save trained voice models.
- Export reusable voice models.
- Continue previously interrupted training.
- Compare model quality and performance.

All training, voice conversion, audio processing and inference must run entirely on the user's device.

The target device is an 8 GB x86-64 Chromebook.

WebGPU acceleration is mandatory for the neural training and inference components.

# 2. GitHub-only development

Develop the entire application directly within the designated Github repository.

Suggested repository name:

RVC-Live-Voice-Studio

Deploy through GitHub Pages.

The GitHub repository must be the single source of truth.

Maintain separate, organized files for:

- Application source code.
- Model architecture implementations.
- WebGPU training kernels.
- Model inference modules.
- AudioWorklet processors.
- Dataset preparation.
- Training algorithms.
- Optimizers.
- Model conversion scripts.
- Audio processing.
- Model manifests.
- Storage systems.
- Interface components.

Do not create separate downloadable HTML editions, ZIP archives or duplicate offline application builds.

Concentrate development resources on genuine local training, voice conversion, optimization and functionality.

# 3. Reference projects

Extensively investigate the following projects.

Official RVC implementation:

https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI

Real-time voice conversion:

https://github.com/w-okada/voice-changer

ONNX Runtime:

https://github.com/microsoft/onnxruntime

Transformers.js:

https://github.com/huggingface/transformers.js

TensorFlow.js:

https://github.com/tensorflow/tfjs

Investigate the complete RVC training and inference architecture rather than simply integrating an existing remote demonstration.

Study the actual implementation of:

- Dataset preprocessing.
- Content-feature extraction.
- Pitch extraction.
- Generator training.
- Discriminator training.
- Loss functions.
- Optimizers.
- Backpropagation.
- Pretrained checkpoints.
- Feature retrieval.
- Model serialization.
- Audio reconstruction.
- Real-time streaming inference.

# 4. Mandatory fully local processing

The application must not depend on any remote training or inference service.

Do not use:

- Hugging Face inference APIs.
- Gradio remote APIs.
- Google Colab.
- Remote GPU servers.
- Cloud model training.
- Remote audio conversion.
- External text-to-speech services.
- External voice-cloning services.
- Python servers running on the user's device.
- Native desktop software as a required runtime dependency.

Downloading pretrained model weights, application assets and supporting neural components is permitted.

Development-time conversion of pretrained models is permitted.

However, all processing of the user's recordings and all custom model training must occur on the user's Chromebook.

After the initial required downloads, the complete workflow should operate offline.

# 5. Mandatory custom RVC voice training

Custom voice training is a core requirement.

Do not treat it as an optional future feature.

The user must be able to upload previously unseen voice recordings, start a training project and produce a reusable custom voice model whose trainable parameters have actually been updated from those recordings.

The complete workflow must include:

1. Import reference voice recordings.
2. Analyze recording quality.
3. Prepare a training dataset.
4. Segment speech.
5. Resample audio.
6. Extract pitch information.
7. Extract speech-content features.
8. Initialize pretrained RVC components.
9. Update trainable neural network parameters.
10. Evaluate validation performance.
11. Generate retrieval information where supported.
12. Save the resulting custom voice model.
13. Load the trained voice into the real-time converter.
14. Demonstrate conversion using the newly trained voice.

Do not substitute reference-audio playback, pitch shifting, a voice embedding alone or prerecorded model outputs for genuine RVC training.

# 6. Browser-native training architecture

Investigate and implement a complete browser-compatible neural training system.

Evaluate suitable approaches including:

- Custom WebGPU compute shaders.
- WGSL neural network kernels.
- TensorFlow.js with verified WebGPU training compatibility.
- Browser-compatible automatic differentiation.
- ONNX training artifacts where actually supported by the deployed runtime.
- Custom graph-based differentiation.
- Memory-efficient backward passes.
- GPU-based optimizer implementations.

Do not assume that an inference-only runtime provides automatic access to training or backpropagation.

Implement the actual training operations required by the selected architecture.

These include:

- Forward propagation.
- Loss calculation.
- Backpropagation.
- Gradient calculation.
- Gradient accumulation.
- Optimizer updates.
- Parameter initialization.
- Checkpoint serialization.
- Validation inference.

GPU acceleration must apply to the computationally intensive neural training operations.

CPU and WASM may handle lightweight orchestration, audio decoding and file management.

# 7. RVC architecture compatibility

Investigate the requirements of:

- RVC V1.
- RVC V2.
- Other compatible RVC architectures where demonstrated.

Determine:

- Content encoder requirements.
- Pitch-conditioning requirements.
- Generator architecture.
- Discriminator architecture.
- Supported sample rates.
- Model tensor shapes.
- Speaker-conditioning requirements.
- Feature dimensions.
- Retrieval-index formats.
- Checkpoint formats.

The application must accurately identify the architecture used by each model.

Do not assume that every RVC checkpoint is interchangeable.

# 8. Pretrained-model training strategies

Prioritize transfer learning from compatible pretrained RVC models.

Investigate three training approaches.

## Lightweight fine-tuning

Freeze suitable pretrained model components and update only selected trainable layers or specifically implemented trainable adapters.

Designed for the lowest practical memory usage.

## Standard fine-tuning

Train a larger portion of the compatible RVC architecture.

Designed to improve target voice fidelity while remaining suitable for limited-memory devices.

## Full RVC training

Implement the standard generator and discriminator training workflow where it can fit within the device's computational resources.

This mode may require longer training sessions and substantially more memory.

Only expose modes that are genuinely implemented.

Lightweight adaptation must be labeled honestly. Do not describe adapter-only training as full conventional RVC training.

At minimum, one genuine WebGPU-based custom RVC training approach must be operational before the application is considered complete.

# 9. Custom voice dataset import

Allow users to import:

- Individual audio files.
- Multiple audio files.
- Entire folders.
- Saved microphone sessions.
- Previously prepared voice datasets.

Support browser-compatible decoding of:

- WAV.
- MP3.
- FLAC.
- M4A.
- OGG.
- WebM.

Allow datasets containing minutes or hours of recordings, subject to local storage capacity.

Do not load the entire dataset into memory simultaneously.

Maintain an indexed collection of audio files.

# 10. Guided voice recording studio

Create a dedicated microphone-recording interface.

Allow users to record their own training samples directly inside the application.

Provide a collection of at least 100 original sample passages covering:

- Ordinary conversation.
- Questions.
- Statements.
- Short sentences.
- Long sentences.
- Numbers.
- Different pronunciation patterns.
- Whispered delivery.
- Excited delivery.
- Calm delivery.
- Different speaking speeds.
- Different pitch ranges.
- Laughter and natural expressions.

Allow users to read custom text or speak freely.

Display:

- Real-time waveform.
- Microphone level.
- Recording duration.
- Clipping detection.
- Background-noise estimates.
- Completed recording count.
- Total usable speech duration.

Save recordings incrementally.

Allow users to pause and continue recording another day.

# 11. Dataset analysis

Analyze the uploaded recordings using genuine local signal processing.

Display:

- Total recording duration.
- Estimated usable speech duration.
- Silence percentage.
- Sample rates.
- Channel counts.
- Average amplitude.
- Clipping percentage.
- Estimated background noise.
- Pitch distribution.
- Dynamic range.
- Duplicate recordings.
- Detected corrupt files.

Provide actionable quality recommendations.

Identify recordings containing excessive noise, distortion, silence or other voices.

Do not invent a dataset quality score unless its calculation is explicitly defined and based on measurable characteristics.

# 12. Automatic dataset preprocessing

Implement a complete preprocessing pipeline.

Include:

- Audio decoding.
- Mono conversion where appropriate.
- Resampling.
- Silence detection.
- Speech segmentation.
- Volume normalization.
- Peak limiting.
- DC-offset removal.
- Optional noise reduction.
- Duplicate detection.
- Invalid-sample rejection.
- Outlier detection.

Allow the user to review and modify preprocessing settings.

Preserve original recordings.

Never permanently overwrite the source audio during dataset preparation.

# 13. Automatic audio segmentation

Divide long recordings into usable training segments.

Support configurable:

- Minimum segment length.
- Maximum segment length.
- Silence threshold.
- Minimum silence duration.
- Segment overlap.
- Padding.
- Fade duration.

Avoid cutting speech in the middle of words where practical.

Display the generated segments in an editable dataset timeline.

Allow users to:

- Preview segments.
- Remove undesirable segments.
- Merge adjacent segments.
- Split segments.
- Rename segments.
- Restore original recordings.

Save prepared segments in OPFS or IndexedDB.

# 14. Dataset size recommendations

Provide practical starting recommendations.

| Recording duration | Suggested purpose |
|---|---|
| 1–3 minutes | Experimental feasibility testing |
| 5–10 minutes | Initial lightweight training experiments |
| 10–30 minutes | More substantial custom voice dataset |
| 30–60 minutes | Broader vocal coverage |
| 60+ minutes | Extended professional-style datasets |

These are guidance ranges rather than guaranteed quality thresholds.

Training quality depends on the model architecture, recording quality, vocal consistency, content coverage and training method.

Do not imply that a short recording guarantees accurate conventional RVC training.

# 15. Content-feature extraction

Implement compatible speech-content extraction using the appropriate pretrained neural encoder.

Investigate:

- HuBERT.
- ContentVec.
- Compatible lightweight content encoders.
- Quantized encoder variations.

Extract and persist the content features required by the selected RVC architecture.

Use WebGPU for neural feature extraction.

Process recordings in manageable chunks.

Display actual:

- Number of processed segments.
- Feature extraction progress.
- Processing time.
- Remaining segments.
- Feature cache size.

Allow previously extracted features to be reused when preparing another training experiment.

Invalidate cached features when incompatible encoder settings change.

# 16. Pitch extraction

Implement compatible pitch estimation.

Investigate:

- RMVPE.
- AstraF0.
- CREPE.
- Other verified browser-compatible pitch extraction methods.

Provide:

- Fundamental-frequency estimates.
- Voiced and unvoiced detection.
- Pitch contour visualization.
- Pitch smoothing.
- Detection of octave errors.
- Configurable extraction settings.

Use WebGPU for supported neural pitch models.

Persist extracted pitch data to avoid recalculating it for every training run.

# 17. Spectrogram and acoustic preparation

Implement the actual acoustic feature preparation required by the selected RVC architecture.

Investigate:

- Short-time Fourier transforms.
- Mel spectrograms.
- Window functions.
- Frequency representations.
- Pitch-conditioned features.
- Normalization.
- Temporal alignment.

Where possible, accelerate repeated tensor operations through WebGPU.

Make sure training features correspond correctly to their source audio segments.

# 18. Training settings

Create a professional training configuration interface.

Expose supported settings including:

- Model architecture.
- Pretrained checkpoint.
- Sample rate.
- Number of epochs.
- Batch size.
- Microbatch size.
- Learning rate.
- Learning-rate schedule.
- Gradient accumulation.
- Gradient clipping.
- Optimizer.
- Precision.
- Random seed.
- Validation split.
- Checkpoint frequency.
- Maximum training duration.
- Trainable layers.
- Frozen layers.
- Early stopping.

Only display settings that the implemented training system actually uses.

Provide advanced explanations for experienced users.

# 19. Training presets

Provide several configurable training presets.

**Quick Experiment**

A short training run designed to verify that the pipeline updates model parameters successfully.

**Chromebook Balanced**

Memory-aware training using conservative batch sizes and suitable model settings.

**Low Memory**

Training with minimal active GPU allocations, appropriate gradient accumulation and aggressive resource reuse.

**High Quality**

More extensive training and greater computational requirements.

**Custom**

Complete control over supported parameters.

Derive recommended configurations from actual compatibility checks and benchmark results.

Do not invent optimal presets without evaluating them.

# 20. WebGPU backward-pass implementation

Implement the mathematical operations necessary for the selected neural architecture's training.

These may include:

- Matrix multiplication.
- Convolution.
- Transposed convolution.
- Attention.
- Activation functions.
- Normalization.
- Residual connections.
- Loss calculations.
- Gradient propagation.
- Optimizer updates.

Use compatible WebGPU kernels.

Where operations are unsupported, implement mathematically correct alternatives.

Validate forward outputs and gradients against trusted development-time reference implementations.

Do not replace unsupported training operations with simulated numerical updates.

# 21. Memory-efficient training

Optimize specifically for an 8 GB Chromebook.

Investigate:

- Microbatching.
- Gradient accumulation.
- Mixed-precision training.
- Activation checkpointing.
- Frozen encoder components.
- Parameter-efficient fine-tuning.
- Reusable GPU buffers.
- Sequential component execution.
- Tensor disposal.
- Chunked dataset loading.
- CPU-side storage of inactive data.
- Memory-efficient optimizer states.
- Reduced sequence lengths where appropriate.

Remember that training requires memory for more than inference weights.

Account for:

- Neural network parameters.
- Gradients.
- Optimizer states.
- Intermediate activations.
- Generator and discriminator parameters where applicable.
- Audio features.
- GPU buffers.
- Browser memory.
- Operating-system overhead.

Prevent uncontrolled memory growth.

# 22. Live training dashboard

Create an interactive training dashboard showing actual activity.

Display:

- Current epoch.
- Training step.
- Total training steps.
- Batch progress.
- Loss values.
- Validation loss where applicable.
- Learning rate.
- Training speed.
- Elapsed time.
- Estimated remaining time.
- Checkpoint count.
- Current training backend.
- Tracked GPU allocations.
- Memory warnings.

Provide interactive graphs.

Include:

- Loss history.
- Validation performance.
- Pitch-related metrics where applicable.
- Learning-rate history.
- Processing-speed history.

Never generate fake graphs or invented training statistics.

# 23. Training checkpoint system

Save training checkpoints automatically.

Depending on the architecture, include:

- Trainable network weights.
- Generator weights.
- Discriminator weights.
- Optimizer states.
- Learning-rate scheduler state.
- Epoch number.
- Current training step.
- Random-number-generator state where needed.
- Dataset configuration.
- Model architecture.
- Validation history.

Allow users to select a checkpoint interval.

Support:

- Pause.
- Resume.
- Stop.
- Continue from checkpoint.
- Restore previous checkpoint.
- Compare checkpoints.
- Delete unwanted checkpoints.

The user must be able to close the browser and continue training later.

Use persistent storage rather than temporary browser memory.

# 24. Long-running training sessions

Support model-training sessions that may take substantial time.

Do not impose arbitrary short training limits.

Provide:

- Adjustable maximum epochs.
- Adjustable time budgets.
- Automatic checkpointing.
- Graceful cancellation.
- Recovery from interrupted sessions.
- Optional screen wake lock where supported.
- Device and memory warnings.
- Training-history persistence.

Do not promise uninterrupted training while the Chromebook is suspended, the browser is closed or Chrome throttles the page.

Instead, ensure training can resume reliably afterward.

# 25. Training evaluation

Create a genuine model validation system.

Reserve a portion of the dataset for validation rather than training.

Compare checkpoints using:

- Relevant validation loss.
- Pitch consistency.
- Audio artifacts.
- Speech intelligibility estimates where supported.
- Speaker-similarity estimates using a compatible local model where validated.
- Listening tests.
- Inference speed.

Do not assume that the lowest training loss always produces the best voice.

Always allow the user to listen to checkpoint outputs and decide which voice sounds best.

# 26. Training comparison studio

Allow the user to compare the target recordings with generated voice-conversion samples.

Provide:

- Original target voice.
- Original source speech.
- Converted speech using checkpoint A.
- Converted speech using checkpoint B.
- Converted speech using checkpoint C.

Allow synchronized playback and A/B switching.

Show:

- Training epoch.
- Training duration.
- Model size.
- Conversion time.
- Relevant measured metrics.
- User notes.

Allow the user to select the best-performing checkpoint as their final voice model.

# 27. Retrieval-index generation

Implement RVC-compatible retrieval processing.

Investigate:

- Feature-vector storage.
- Nearest-neighbor search.
- Browser-compatible FAISS alternatives.
- WebAssembly vector search.
- GPU-accelerated similarity search.
- Approximate nearest-neighbor indexing.
- Index compression.

Build retrieval data from the user's actual training features.

Save the resulting index alongside the custom voice.

Provide adjustable retrieval strength during conversion.

If the browser uses a different index representation, document its compatibility and export limitations.

# 28. Voice-model export

Allow users to export trained voices.

Each exported voice package should contain the actual data necessary to reproduce that voice on compatible implementations.

Include:

- Trained weights.
- Model architecture.
- Configuration.
- Sample rate.
- Compatible encoder information.
- Pitch-conditioning information.
- Retrieval data where available.
- Preferred inference settings.
- Model version.
- Training metadata.

Support appropriate browser-compatible model formats.

Investigate export to standard RVC-compatible formats wherever serialization and architectural compatibility permit.

Do not label a custom format as a conventional RVC checkpoint unless compatibility has been verified.

# 29. Existing RVC model imports

Allow users to import compatible pretrained voice models.

Support:

- Browser-ready ONNX models.
- Supported safetensors models.
- Model configuration files.
- Compatible retrieval indexes.
- Previously exported RESONANCE LIVE voices.

Investigate safe conversion workflows for conventional RVC PTH checkpoints.

Do not execute arbitrary untrusted Python pickle files in the browser.

Clearly distinguish:

- Immediately usable models.
- Models requiring conversion.
- Unsupported models.

# 30. Real-time voice conversion engine

Implement continuous voice conversion directly from microphone input.

The user must be able to:

1. Select a trained voice.
2. Activate their microphone.
3. Begin speaking.
4. Hear their transformed voice continuously.

Preserve the source speaker's:

- Words.
- Timing.
- Rhythm.
- Emotion.
- Pronunciation.
- Speaking pace.
- Laughter.
- Pauses.

Convert the voice's acoustic characteristics using the actual neural network.

Do not substitute ordinary pitch shifting for neural voice conversion.

# 31. Streaming audio architecture

Use:

- Web Audio API.
- AudioWorklet.
- Dedicated Web Workers.
- Streaming resampling.
- Ring buffers.
- Overlapping inference windows.
- Crossfades.
- Jitter buffers.
- GPU inference.
- Continuous audio playback.

Keep inference processing separate from the main interface.

Keep the timing-sensitive audio callback independent from operations that can block unpredictably.

Implement underrun recovery.

Prevent large audio queues from accumulating indefinitely.

# 32. Real-time latency optimization

Target approximately 100–250 milliseconds of total latency where achievable.

Treat this as an aspirational performance target, not a guaranteed result.

Provide adjustable:

- Input block size.
- Inference chunk length.
- Overlap.
- Look-ahead.
- Crossfade duration.
- Output buffer size.
- Retrieval strength.
- Pitch-estimation algorithm.
- Precision.

Create three operating modes.

| Mode | Primary objective |
|---|---|
| Ultra Low Latency | Conversational responsiveness |
| Balanced | Stable real-time conversion |
| Studio Quality | Higher quality with additional buffering |

Measure the true performance of each configuration.

If inference cannot consistently process incoming audio quickly enough, clearly report that real-time performance is unavailable at those settings.

# 33. Automatic latency optimization

Implement an optional performance tuner.

Test compatible combinations of:

- Chunk size.
- Buffer size.
- Model precision.
- Pitch extractor.
- Retrieval settings.
- Crossfade duration.

Find a configuration that provides stable continuous playback.

Measure:

- Processing time.
- End-to-end latency where measurable.
- Dropped blocks.
- Buffer underruns.
- Sustained processing rate.

Save successful device-specific configurations.

Do not unpredictably change the voice or introduce severe audio discontinuities during active conversions.

# 34. Live voice controls

Expose meaningful conversion parameters.

Include where supported:

- Pitch shift.
- Retrieval index rate.
- RMS envelope mixing.
- Pitch filtering.
- Consonant protection.
- Input gain.
- Output gain.
- Noise gate.
- Crossfade.
- Processing-window size.
- Output sample rate.

Provide configurable voice presets.

Allow changes during live conversion when technically safe.

Every setting must affect the actual processing pipeline.

# 35. Voice library

Create a premium visual library containing:

- Custom trained voices.
- Imported RVC voices.
- Favorite voices.
- Experimental models.
- Previous training checkpoints.

Each profile should display:

- Voice name.
- Optional profile image.
- Creation date.
- Training duration.
- Dataset size.
- Model architecture.
- Model precision.
- Model size.
- Preview audio.
- Preferred conversion settings.
- Training history.
- Compatibility information.

Allow:

- Rename.
- Duplicate.
- Search.
- Filter.
- Organize.
- Delete.
- Export.
- Import.
- Continue training.
- Set as active voice.

# 36. Professional application interface

Create an original premium audio studio interface.

Include the following sections:

1. Live Voice Converter.
2. Voice Training Studio.
3. Dataset Manager.
4. Voice Library.
5. Audio File Converter.
6. Recording History.
7. Performance Laboratory.
8. Model Manager.
9. Settings.
10. How It Works.

Use:

- Dark and light themes.
- Animated glass-style panels.
- Responsive layouts.
- Professional typography.
- Interactive waveforms.
- Beautiful audio meters.
- Smooth transitions.
- Collapsible advanced controls.

Avoid unnecessary interface complexity.

# 37. Live Voice Converter screen

The main live screen should contain:

- Selected target voice.
- Microphone selector.
- Original voice waveform.
- Converted voice waveform.
- Input level meter.
- Output level meter.
- Pitch control.
- Current latency.
- Actual WebGPU status.
- Start conversion.
- Stop conversion.
- Record original voice.
- Record converted voice.
- Monitoring controls.
- Performance preset.

The interface should remain responsive during continuous neural inference.

# 38. Real-time audio visualization

Display genuine audio analysis.

Include:

- Microphone waveform.
- Converted waveform.
- Frequency spectrum.
- Spectrogram.
- Pitch contour.
- Input amplitude.
- Output amplitude.
- Processing latency over time.

Calculate visualizations from actual audio samples.

Allow expensive visualizers to be disabled on lower-performance devices.

# 39. Additional audio effects

Include optional local effects:

- Equalizer.
- Compressor.
- Limiter.
- Noise gate.
- De-esser.
- Reverb.
- Delay.
- High-pass filter.
- Low-pass filter.
- Formant adjustment where implemented.

Clearly distinguish digital audio effects from neural voice conversion.

Allow individual effects to be bypassed.

# 40. Recording and monitoring

Allow simultaneous recording of:

- Original microphone speech.
- Converted speech.
- Both audio streams.

Include:

- Start recording.
- Stop recording.
- Pause.
- Resume.
- Playback.
- Audio trimming.
- Gain adjustment.
- File export.

Store long recordings incrementally.

Provide monitoring modes for original audio, converted audio and A/B comparison.

Recommend headphones to reduce feedback.

# 41. Offline audio conversion

Allow users to upload existing audio recordings and convert them using any loaded compatible voice.

Support:

- Individual audio files.
- Multiple files.
- Long recordings.
- Batch conversion.
- Higher-quality offline processing.
- Adjustable pitch settings.
- Retrieval settings.
- Segment-level processing.
- Output preview.
- WAV export.

Offline conversion may use different settings from the live pipeline.

All processing must remain on-device.

# 42. Streaming and application integration

Investigate browser-compatible methods for delivering converted audio to other authorized applications.

Support where available:

- Local audio-device selection.
- Web Audio MediaStream output.
- WebRTC audio streams.
- Browser-based recording workflows.
- Browser-based live streaming integration.

Do not claim that an ordinary webpage can automatically create a system-wide virtual microphone on ChromeOS.

Document any operating-system audio-routing limitations.

Do not make unsupported virtual microphone functionality a fake interface control.

# 43. Model download and cache manager

Create a professional model manager.

Display:

- Available model components.
- Download sizes.
- Download progress.
- Download speed.
- Cached models.
- Missing components.
- Model versions.
- Integrity status.
- Storage usage.

Support:

- Retry.
- Cancel.
- Resume where available.
- Selective download.
- Cache repair.
- Model deletion.
- Manual model import.

Store large files in OPFS or IndexedDB.

Do not depend on localStorage.

# 44. GPU and device detection

Inspect actual browser capabilities.

Detect:

- WebGPU availability.
- Supported shader features.
- FP16 support.
- Buffer-size limits.
- Storage-buffer limits.
- Hardware concurrency.
- Browser version.
- IndexedDB support.
- OPFS support.
- Storage quota.

Recommend appropriate training and inference settings based on the results.

Do not invent available VRAM figures when the browser does not expose them.

# 45. Training and inference benchmark laboratory

Create an extensive performance laboratory.

For training, measure:

- Feature-extraction time.
- Training-step duration.
- Steps per second.
- Epoch duration.
- Checkpoint size.
- Tracked GPU allocations.
- Validation performance.

For inference, measure:

- Model-loading time.
- Content-encoder inference time.
- Pitch-extraction time.
- Synthesis time.
- Processing time per audio block.
- Sustained real-time factor.
- End-to-end latency where measurable.
- Dropped blocks.
- Audio buffer underruns.

Compare verified model configurations.

Avoid invented hardware benchmarks.

# 46. Automatic training optimization

Investigate an automated training configuration optimizer.

Test a bounded set of compatible:

- Microbatch sizes.
- Learning rates.
- Mixed-precision settings.
- Gradient accumulation.
- Trainable-layer configurations.
- Audio segment lengths.

Evaluate actual memory stability, training speed and validation results.

Recommend settings that balance quality, training duration and memory use.

Do not claim universal optimality.

Allow the user to stop optimization and begin training with their preferred configuration.

# 47. Error recovery and diagnostics

Handle:

- WebGPU device loss.
- GPU memory exhaustion.
- Buffer allocation failures.
- Unsupported operators.
- Numerical instability.
- NaN gradients.
- Failed optimizer steps.
- Invalid tensor shapes.
- Audio corruption.
- Storage quota exhaustion.
- Interrupted training.
- Incompatible model files.
- Microphone disconnection.
- Streaming buffer underruns.

Provide detailed diagnostic logs.

Automatically save recoverable training state where possible.

Allow users to resume from the last valid checkpoint.

Do not restart an entire training project unnecessarily.

# 48. Persistent storage

Use IndexedDB and OPFS to store:

- Original recordings.
- Prepared audio segments.
- Extracted content features.
- Pitch features.
- Training projects.
- Neural model weights.
- Optimizer states.
- Checkpoints.
- Retrieval indexes.
- Voice profiles.
- Converted recordings.
- Benchmark results.
- User presets.
- Application settings.

Provide actual storage-usage information.

Allow users to remove individual datasets, checkpoints and cached models.

Request persistent browser storage when supported.

# 49. Privacy

All personal recordings and trained voice models must remain local unless the user deliberately exports them.

Do not include:

- Hidden uploads.
- Remote inference.
- Cloud training.
- Remote analytics containing audio.
- Automatic cloud synchronization.
- Unnecessary telemetry.

Support original voices, the user's own voice and authorized voice recordings.

Keep trained models under the user's control.

Do not implement voice-authentication bypass or deceptive impersonation features.

# 50. Offline functionality

Implement appropriate application and model caching for GitHub Pages.

After the required pretrained model components have been downloaded, the following must remain available offline:

- Dataset import.
- Dataset preprocessing.
- Feature extraction.
- Pitch extraction.
- Model training.
- Checkpoint saving.
- Training evaluation.
- Retrieval-index generation.
- Real-time voice conversion.
- Audio-file conversion.
- Audio recording.
- Audio export.

Provide an offline-readiness indicator derived from actual cached files.

# 51. How It Works

Create an interactive educational section.

Explain RVC training visually:

1. Recording collection.
2. Dataset preparation.
3. Audio segmentation.
4. Pitch extraction.
5. Content extraction.
6. Pretrained model initialization.
7. Forward propagation.
8. Loss calculation.
9. Backpropagation.
10. Parameter updates.
11. Validation.
12. Retrieval-index generation.
13. Final voice export.

Also explain real-time inference.

Clearly distinguish genuine live training data from conceptual educational diagrams.

# 52. Mandatory training verification

Before claiming that custom voice training is complete, demonstrate the following:

1. Import a completely new authorized voice dataset.
2. Prepare its recordings locally.
3. Extract the necessary features using local inference.
4. Initialize the selected pretrained model.
5. Perform actual WebGPU-accelerated training steps.
6. Record changing trainable model parameters.
7. Save a real checkpoint.
8. Reload the checkpoint.
9. Continue training.
10. Produce a trained custom voice.
11. Convert previously unseen source speech.
12. Compare the converted speech with the target recordings.
13. Save the voice into the library.
14. Export the trained model.
15. Reload the exported model.
16. Run real-time voice conversion using that model.
17. Repeat the workflow without remote inference.

Training completion must be verified through actual parameter updates and working inference.

A successful frontend demonstration alone is insufficient.

# 53. Mandatory real-time verification

Demonstrate sustained local voice conversion.

Verify:

- Continuous microphone processing.
- Actual WebGPU inference.
- Successful target voice conversion.
- Stable output playback.
- Measurable latency.
- No unbounded audio-buffer growth.
- Correct recording.
- Successful audio export.
- Recovery from interrupted sessions.

Test an extended microphone session rather than only a short audio sample.

# 54. Honest implementation requirements

Do not provide:

- Fake training.
- Randomly generated loss values.
- Simulated model-weight updates.
- Fake trained voice files.
- Pitch shifting disguised as RVC.
- Remote training disguised as local training.
- Remote conversion disguised as local inference.
- Invented latency figures.
- Fake WebGPU indicators.
- Nonfunctional controls.

If full conventional RVC training cannot fit the device, implement and validate a genuine memory-efficient RVC-compatible fine-tuning approach.

If no valid local training approach can be made to work, document the exact blockers and continue investigating.

Do not consider the mandatory training requirement fulfilled merely because an existing RVC model can be imported.

# 55. Development priorities

Complete development in this order:

1. Analyze RVC architecture and training requirements.
2. Establish browser-compatible pretrained models.
3. Implement WebGPU training operations.
4. Demonstrate actual custom parameter updates.
5. Optimize training for limited memory.
6. Implement dataset preparation.
7. Implement speech-content and pitch extraction.
8. Implement checkpoint persistence.
9. Train a new custom voice.
10. Verify converted audio quality.
11. Implement browser-compatible model export.
12. Implement offline file conversion.
13. Implement continuous microphone conversion.
14. Optimize real-time latency.
15. Implement voice library.
16. Build the premium graphical interface.
17. Add audio recording and editing.
18. Implement benchmarking.
19. Verify offline operation.
20. Deploy through GitHub Pages.

Local voice training and real-time voice conversion are the principal technical objectives.

Do not prioritize cosmetic interface features over these two mandatory systems.

# 56. Final deliverables

Deliver directly within the designated GitHub repository:

- Complete browser-based RVC voice studio.
- Actual WebGPU neural training.
- Custom voice dataset preparation.
- Genuine trainable RVC-compatible models.
- Local voice-feature extraction.
- Local pitch extraction.
- Model checkpointing.
- Training pause and resume.
- Retrieval-index generation.
- Custom voice-model export.
- Existing compatible model imports.
- Real-time microphone conversion.
- Offline audio-file conversion.
- Batch conversion.
- Voice library.
- Audio recording and export.
- Performance benchmarking.
- Detailed diagnostics.
- IndexedDB and OPFS persistence.
- Offline capability.
- GitHub Pages deployment.

Do not create redundant standalone HTML downloads or duplicate application packages.

The final objective is a complete private neural voice creation and real-time conversion studio capable of training and using custom voices directly on an 8 GB Chromebook.

