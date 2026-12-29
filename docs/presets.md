# English presets for MeanVC2

The live engine uses a 256-number speaker embedding for each English voice. The app sends this vector to the timbre model once per selected voice. It can skip downloading the 387 MB speaker encoder and the reference clips. The reference duration imposes no minimum on live microphone input.

| Preset | CSTR VCTK speaker | English reference |
| --- | --- | --- |
| `en_m` | p226, male | [p226_011_pad.wav](https://huggingface.co/datasets/yfyeung/vctk/blob/e5deca7f6958fff75836228e9005e6bb703a6bc7/audio/p226_011_pad.wav) |
| `en_f` | p231, female | [p231_023_pad.wav](https://huggingface.co/datasets/yfyeung/vctk/blob/e5deca7f6958fff75836228e9005e6bb703a6bc7/audio/p231_023_pad.wav) |

## Credits and changes

- Junichi Yamagishi, Christophe Veaux and Kirsten MacDonald, 2019. [CSTR VCTK Corpus, version 0.92](https://doi.org/10.7488/ds/2645). Centre for Speech Technology Research, University of Edinburgh. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) as specified in the [Edinburgh DataShare rights record](https://datashare.ed.ac.uk/items/30e7453c-9ea8-48b4-8e18-f96d0dc62928/full). The [yfyeung/vctk subset](https://huggingface.co/datasets/yfyeung/vctk/tree/e5deca7f6958fff75836228e9005e6bb703a6bc7) supplies the padded, 16 kHz mono versions of these recordings.
- We converted each ten-second clip from PCM16 to floating point and extracted an embedding with [kiarina’s quantized ONNX export](https://huggingface.co/kiarina/MeanVC2-ONNX/tree/2db97430c6e315a819daa30e255e14615205a3d1/speaker) of the Microsoft UniSpeech WavLM-Large + ECAPA-TDNN speaker verification model. The encoder is [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Only the resulting embeddings are in the preset module. See the [exporter’s NOTICE](https://huggingface.co/kiarina/MeanVC2-ONNX/blob/2db97430c6e315a819daa30e255e14615205a3d1/NOTICE).
- The separate conversion graphs come from [MeanVC2](https://github.com/ASLP-lab/MeanVC2) by Guobin Ma and colleagues, ASLP@NPU, [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). See the [research paper](https://arxiv.org/abs/2606.09050).
- These are synthetic conversions. Do not represent them as recordings or endorsements by the speakers. Use only authorized audio.

## Regenerate the module

This optional development step uses Python 3.11 or newer. Run from the repository root in a virtual environment.

```sh
python -m pip install numpy==1.26.4 onnxruntime==1.23.2
python tools/make_presets.py
```

The script verifies the pinned encoder and both recordings against SHA-256 digests. It checks each output for shape, finite values and nonzero signal before writing `src/english-presets.js`. To keep inputs for a later run, pass `--cache` with a directory outside the repository. To compare results, pass `--out` with a different filename. Floating-point results can vary slightly across CPUs and runtime versions.

## Additional English profiles in 0.8

The 0.8 Fast live selector offered **188 English speaker profiles**. The original p226 and p231 remain available for RVC too. Each new entry provides a reference vector for the shared MeanVC2 engine. The app includes no original reference audio. The preview converts an original test sentence synthesized with FFmpeg's Flite filter and the SLT voice. Reference accent labels describe the source speakers, and conversion can preserve the user's own pronunciation.

- The other 106 VCTK vectors come from the same [pinned ten-second list](https://huggingface.co/datasets/yfyeung/vctk/blob/e5deca7f6958fff75836228e9005e6bb703a6bc7/VCTK_10s.tsv) as the original pair. VCTK attribution and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) appear above. Gender and accent categories follow the [VCTK speaker table](https://huggingface.co/NeuML/vctk-vits-onnx). Missing accent categories are labeled unspecified. The [p376 entry](https://github.com/CODEJIN/HierSpeech/blob/master/Pattern_Generator.py) is listed as male.
- The 80 LibriSpeech profiles use one English reading per speaker from the dev-clean and test-clean splits, trimmed to at most eight seconds. Credits to Vassil Panayotov, Guoguo Chen, Daniel Povey, Sanjeev Khudanpur and the LibriVox readers. [LibriSpeech ASR corpus, OpenSLR 12](https://www.openslr.org/12/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Speaker codes correspond to the corpus reader IDs. The gender labels come from SPEAKERS.TXT. No accent has been inferred.
- [The source manifest](../tools/english-sources.json) records the file, SHA-256, start sample and sample count for each additional vector. The [library module](../src/english-library.js) stores those vectors as base64 little-endian float32. Keep these credits with redistributions. Use synthetic voices responsibly and never imply the readers endorsed the app or said the generated words.

To rebuild the additional profiles, install the dependencies above plus SoundFile. Extract the two clean splits linked above into the cache folder, leaving the LibriSpeech directory structure intact. Run `python tools/make_library.py /path/to/cache`. The script downloads missing VCTK references and the pinned encoder. Neither this process nor the audio datasets are required on the user's device.

## Version 0.9 collections

The picker has 197 Fast live choices including the 188 original profiles. The nine additions below are synthetic interpretations. Always identify generated audio as synthetic. They carry no endorsement and should never be represented as authentic recordings. No source audio is packaged.

| Synthetic voice | Reference on Wikimedia Commons | 7-second passage starts in seconds | Training interval in seconds |
| --- | --- | --- | --- |
| Dwight Eisenhower | [Farewell address](https://commons.wikimedia.org/wiki/File:Eisenhower_farewell_address.ogg) | 45, 105, 175, 215 | 0–120 |
| Ronald Reagan | [1989 farewell address](https://commons.wikimedia.org/wiki/File:Ronald_Reagan_Farewell_Address_January_11_1989.ogv) | 55, 95, 145, 190 | 40–160 |
| John F. Kennedy | [Inaugural address](https://commons.wikimedia.org/wiki/File:JFK_inaugural_address.ogg) | 56, 111, 183, 242 | 70–190 |
| Franklin D. Roosevelt | [Infamy speech](https://commons.wikimedia.org/wiki/File:Roosevelt_Infamy.ogg) | 0, 8, 16 using 8-second passages | Profile only |
| Stuart Queen | [The Big Picture, program introduction](https://commons.wikimedia.org/wiki/File:The_Big_Picture_Number_1.ogv) from the US Army Audiovisual Center | 38, 53, 71, 88 | 37–101 |

The sources above are archival US government broadcasts. The vectors use the same encoder as the original library. Each passage was decoded as mono at 16 kHz, centered and leveled toward RMS 0.08 with a peak limit of 0.95. Unit vectors were averaged and rescaled to their mean norm. The four longer sources also used the [Fast live trainer](streaming.md) for 32 WebGPU updates. For distribution the 40,960 matrix entries are rounded to signed 8-bit values with a per-model scale. The 80 biases retain full precision. Each adapter module includes validation results before and after packing. The slider controls how strongly to apply it.

The four kid-style characters are original synthetic effects using resampled adult reference speech from the credited VCTK set. Pip uses p225_011 at 1.25×, Scout uses p228_003 at 1.32×, Dex uses p227_011 at 1.40× and Pebble uses p233_003 at 1.36×. The first seven seconds after resampling provide the speaker reference. The model still follows the user's rhythm and can retain aspects of the user's pitch.

## Trained RVC choices

The separate 40 kHz RVC engine has ten pitch-enabled VCTK generators from [Nekochu's RVC-VCTK collection](https://huggingface.co/Nekochu/RVC-VCTK_Voice-sample/tree/005c2f948ee9dafd7e3aa7f261b4c3a24beebeef) under Apache 2.0. The list is p226, p231, p238, p249, p262, p280, p323, p340, p274 and p311. Each is an independent v2 checkpoint marked 250 epochs. The [exporter](../tools/export_english.py) pins each original hash, exports ONNX with dynamic time and packs large generator weights as FP16 constants with FP32 computation. The workflow checks speech at 24, 40 and 80 frames for each export. Selecting the same speaker with Fast live uses their VCTK profile on MeanVC2.
