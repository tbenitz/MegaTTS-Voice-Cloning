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
