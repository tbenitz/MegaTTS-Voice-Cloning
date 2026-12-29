"""Rebuild the checked-in English MeanVC2 references. See docs/presets.md."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import urllib.request
import wave

import numpy as np
import onnxruntime as ort

MODEL = "https://huggingface.co/kiarina/MeanVC2-ONNX/resolve/2db97430c6e315a819daa30e255e14615205a3d1/speaker/speaker.int8.onnx"
MODEL_SHA = "ccd31b45eb2162937b94921d6e64fdd2cf5bf77193ad6f738e85f06a914a95ca"
AUDIO = "https://huggingface.co/datasets/yfyeung/vctk/resolve/e5deca7f6958fff75836228e9005e6bb703a6bc7/audio/"
VOICES = {
    "en_m": ("English male — VCTK p226", "p226_011_pad.wav",
             "46fe8bcba03a08a8bd2e087d7016964bebcea190255703d51de1cccfc161fc7c"),
    "en_f": ("English female — VCTK p231", "p231_023_pad.wav",
             "b3d5af1e9f5ad5cf4bbc7749a8cb492841083e46101068d50e754e10421e0b8f"),
}


def asset(directory, url, expected_hash):
    path = directory / url.rsplit("/", 1)[-1]
    if not path.exists():
        with urllib.request.urlopen(url, timeout=180) as src, path.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    with path.open("rb") as data:
        if hashlib.file_digest(data, "sha256").hexdigest() != expected_hash:
            raise ValueError(f"SHA-256 mismatch for {path}")
    return path


def encode(session, path):
    with wave.open(str(path), "rb") as f:
        if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (1, 16000, 2):
            raise ValueError(f"Expected mono 16 kHz PCM16 in {path}")
        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32) / 32768
    vector, = session.run(["embedding"], {"wav": pcm[None]})
    if vector.shape != (1, 256) or not np.isfinite(vector).all() or not np.any(vector):
        raise ValueError(f"Invalid speaker embedding from {path}")
    return vector[0]


def generate(directory):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    model = asset(directory, MODEL, MODEL_SHA)
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    lines = [
        "// Generated with tools/make_presets.py using CSTR VCTK (CC BY 4.0). See docs/presets.md.",
        "export const presets = {",
    ]
    vectors = []
    for key, (name, filename, digest) in VOICES.items():
        v = encode(session, asset(directory, AUDIO + filename, digest))
        vectors.append(v)
        lines.append(f"  {key}: {{ name: {json.dumps(name, ensure_ascii=False)}, embedding: [")
        for i in range(0, len(v), 8):
            lines.append("    " + ", ".join(format(x, ".9g") for x in v[i:i+8]) + ",")
        lines.append("  ] },")
    if np.allclose(*vectors):
        raise ValueError("The speaker embeddings are identical")
    return "\n".join(lines + ["};", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Optional directory for verified inputs")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "src/english-presets.js")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        cache = args.cache or Path(temp)
        cache.mkdir(parents=True, exist_ok=True)
        args.out.write_text(generate(cache), encoding="utf-8")
