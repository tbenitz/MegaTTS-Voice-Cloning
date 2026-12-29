"""Experimental export of the actual MegaTTS3 WavVAE; no random-weight fallback."""
import argparse
import collections
import hashlib
import json
import pathlib
import sys
import numpy as np
import torch
import onnx
import onnxruntime as ort
import yaml

class Encoder(torch.nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.vae = vae
    def forward(self, waveform):
        p = self.vae.encode(waveform)
        return p.mean.transpose(1, 2), p.std.transpose(1, 2)

class Decoder(torch.nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.vae = vae
    def forward(self, latent):
        return self.vae.decode(latent)

def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def export(module, path, examples, input_name, output_names, dynamic_axes):
    module.eval()
    with torch.no_grad():
        torch.onnx.export(module, (examples[0],), str(path), input_names=[input_name],
                          output_names=output_names, dynamic_axes=dynamic_axes,
                          opset_version=17, dynamo=False, do_constant_folding=True)
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    checks = []
    for x in examples:
        with torch.no_grad():
            expected = module(x)
        if not isinstance(expected, tuple):
            expected = (expected,)
        actual = sess.run(output_names, {input_name: x.numpy()})
        errors = []
        for a, e in zip(actual, expected):
            e = e.detach().numpy()
            if a.shape != e.shape or not np.isfinite(a).all():
                raise RuntimeError("Shape mismatch or non-finite graph output")
            np.testing.assert_allclose(a, e, rtol=2e-3, atol=2e-4)
            errors.append(float(np.max(np.abs(a-e))))
        checks.append({"input": list(x.shape), "outputs": [list(a.shape) for a in actual],
                       "max_abs_errors": errors})
    return {"file": path.name, "sha256": sha256(path), "bytes": path.stat().st_size,
            "inputs": [{"name": i.name, "shape": i.shape, "type": i.type} for i in sess.get_inputs()],
            "outputs": [{"name": i.name, "shape": i.shape, "type": i.type} for i in sess.get_outputs()],
            "operators": dict(collections.Counter(n.op_type for n in graph.graph.node)),
            "cpu_parity": checks}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=pathlib.Path, required=True)
    ap.add_argument("--weights", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(a.source.resolve()))
    from tts.modules.wavvae.decoder.wavvae_v3 import WavVAE_V3
    config = yaml.safe_load((a.weights / "wavvae/config.yaml").read_text())
    ckpt = a.weights / "wavvae/model_only_last.ckpt"
    if not ckpt.is_file():
        raise FileNotFoundError("Full authorized WavVAE checkpoint required")
    raw = torch.load(ckpt, map_location="cpu", weights_only=True)
    state = raw.get("state_dict", raw)
    if "model_gen" in state and isinstance(state["model_gen"], dict):
        state = state["model_gen"]
    elif any(k.startswith("model_gen.") for k in state):
        state = {k[len("model_gen."):]: v for k,v in state.items() if k.startswith("model_gen.")}
    vae = WavVAE_V3(hparams=config).float().eval()
    vae.load_state_dict(state, strict=True)
    del state, raw
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    audio = [(.15*torch.sin(torch.arange(n)*2*torch.pi*180/24000))[None] for n in (24000, 48000)]
    enc = Encoder(vae)
    with torch.no_grad():
        latents = [enc(x)[0] for x in audio]
    reports = [
        export(enc, a.out/"encoder.onnx", audio, "waveform", ["mean","std"],
               {"waveform":{1:"samples"},"mean":{1:"frames"},"std":{1:"frames"}}),
        export(Decoder(vae), a.out/"decoder.onnx", latents, "latent", ["waveform"],
               {"latent":{1:"frames"},"waveform":{2:"samples"}})
    ]
    report = {"status":"CPU parity only", "checkpoint_sha256":sha256(ckpt),
              "source":str(a.source.resolve()), "parameters":sum(p.numel() for p in vae.parameters()),
              "graphs":reports, "torch":torch.__version__, "ort":ort.__version__}
    (a.out/"report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
