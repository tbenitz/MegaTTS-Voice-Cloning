"""Development-only export of publicly licensed English RVC weights.
Never accepts or processes user recordings. A local synthetic speech fixture
checks finite, non-silent, variable-length neural output before publication.
"""
import hashlib, json, pathlib, sys, tempfile, urllib.request, subprocess, gc
import os, time
from http.client import IncompleteRead
from types import MethodType
import numpy as np
import scipy.io.wavfile
from scipy.signal import resample_poly
import onnx
from onnx import numpy_helper
import onnxruntime as ort
import torch
from torch.nn.functional import pad
from rvc.lib.infer_pack.models_onnx import SynthesizerTrnMsNSFsidM

VOICE_SOURCES = {
    "en_m": ("M/p226/Mp226.pth", "3c4c2e8ea977d7c08793126aace4baa47028b4c1bf7cd46ae5a9c359b0216693"),
    "en_f": ("F/p231/Fp231.pth", "26d3c122a6429a0a1925cb12098408b9d41967089e08098b95a7b4f593e2e372"),
    "p238": ("F/p238/Fp238.pth", "4f058f4e4703f66ab37d0f728b5fcc2c035b8a7744189d062e86dddbc2f79b30"),
    "p249": ("F/p249/Fp249.pth", "869430e76789738cb637a4b0c91327e11414c29a6359d0c251d72ec976e45a1f"),
    "p262": ("F/p262/Fp262.pth", "8cc9b233e12e632321b53d77e4c2a15c0dacd0992d58f30bac7e2dea67599f9b"),
    "p280": ("F/p280/Fp280.pth", "bbbb0b7ae3e22d7f951ca67eec31a18bcceaba7a38578423b27fe152bba33956"),
    "p323": ("F/p323/Fp323.pth", "5edc1ae904788127fdb9da9c29611582e701a64c3011e51ab476df487eee51e9"),
    "p340": ("F/p340/Fp340.pth", "45fcf915660ad3c549682ef2a24368f28ebdb0bea1278760862cf84f8bf76291"),
    "p274": ("M/p274/Mp274.pth", "bcba880bf4d0a51598b69fe68b8c128ab95a9aae4c6d39add61dd4f847275c66"),
    "p311": ("M/p311/Mp311.pth", "5c6421bcc518ddd6028247d2c4616d2e183ff9d043b8657b7e5fc0afc1a872c3"),
}
BASE = "https://huggingface.co/Nekochu/RVC-VCTK_Voice-sample/resolve/005c2f948ee9dafd7e3aa7f261b4c3a24beebeef/"
ENCODER = "https://huggingface.co/ampixa/rvc-browser-runtime/resolve/ed5bd2abe148838c211d6339d2594272e97f8234/contentvec.fp16.onnx"
ENCODER_SHA = "205d92e4dea32ba9f309608e05209c01f0f8e35ed927c6d80ac98464e91cca83"

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def fetch(url, path, expected):
    """Reuse only hash-verified inputs. Set RVC_SOURCE_CACHE for local reruns."""
    if os.environ.get("RVC_SOURCE_CACHE"):
        path = pathlib.Path(os.environ["RVC_SOURCE_CACHE"]) / path.name
        path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and sha(path) == expected:
        return path
    request = urllib.request.Request(url, headers={"User-Agent": "Resonance-build/1.0"})
    partial = path.with_suffix(path.suffix + ".part")
    try:
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=120) as src, partial.open("wb") as dst:
                    while chunk := src.read(2**20):
                        dst.write(chunk)
                if sha(partial) != expected:
                    raise ValueError("Hash mismatch: " + url)
                partial.replace(path)
                return path
            except (OSError, IncompleteRead, ValueError):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
    finally:
        partial.unlink(missing_ok=True)

def promote(graph):
    def tensor(t):
        if t.data_type==onnx.TensorProto.FLOAT16:
            name=t.name
            t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float32),name))
    for t in graph.initializer:
        tensor(t)
    for v in [*graph.input,*graph.output,*graph.value_info]:
        if v.type.tensor_type.elem_type==onnx.TensorProto.FLOAT16:
            v.type.tensor_type.elem_type=onnx.TensorProto.FLOAT
    for n in graph.node:
        for a in n.attribute:
            if n.op_type=="Cast" and a.name=="to" and a.i==onnx.TensorProto.FLOAT16:
                a.i=onnx.TensorProto.FLOAT
            if a.HasField("t"):
                tensor(a.t)
            for t in a.tensors:
                tensor(t)
            if a.HasField("g"):
                promote(a.g)
            for g in a.graphs:
                promote(g)

def session(path):
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    opts.inter_op_num_threads=1
    return ort.InferenceSession(str(path),sess_options=opts,providers=["CPUExecutionProvider"])

def make_features(tmp):
    original=fetch(ENCODER,tmp/"contentvec.onnx",ENCODER_SHA)
    graph=onnx.load(original)
    promote(graph.graph)
    fp32=tmp/"contentvec-fp32.onnx"
    onnx.save(graph,fp32)
    del graph
    gc.collect()
    speech=tmp/"speech.wav"
    subprocess.run(["espeak-ng","-v","en-us","-s","140","-w",str(speech),"This is a local neural voice conversion test."],check=True)
    rate,x=scipy.io.wavfile.read(speech)
    x=resample_poly(x.astype(np.float32)/32768,16000,rate).astype(np.float32)
    x=x[:16000]
    x=np.pad(x,(0,((len(x)+400+319)//320)*320-len(x)))
    enc=session(fp32)
    key=enc.get_inputs()[0].name
    f=enc.run(["unit12"],{key:x.reshape(1,-1) if key=="audio" else x.reshape(1,1,-1)})[0]
    if f.shape[1]==768:
        f=f.transpose(0,2,1)
    if f.ndim!=3 or f.shape[-1]!=768 or not np.isfinite(f).all():
        raise ValueError("Invalid ContentVec output")
    features=np.repeat(f,2,axis=1)[:,:100,:].astype(np.float32)
    f0=np.zeros(100,np.float32)
    for i in range(100):
        segment=x[max(0,i*160-240):i*160+400]
        if len(segment)<256 or np.sqrt(np.mean(segment**2))<0.002:
            continue
        scores=[]
        for lag in range(16,247):
            aa,bb=segment[:-lag],segment[lag:]
            scores.append(float(np.dot(aa,bb)/(np.sqrt(np.dot(aa,aa)*np.dot(bb,bb))+1e-12)))
        j=int(np.argmax(scores))
        if scores[j]>0.60:
            f0[i]=16000/(j+16)
    return features, f0

def inputs(features,f0,n):
    p=f0[:n].reshape(1,n)
    low,high=1127*np.log1p(50/700),1127*np.log1p(1100/700)
    coarse=np.rint(np.clip((1127*np.log1p(p/700)-low)*254/(high-low)+1,1,255)).astype(np.int64)
    return {"phone":features[:,:n,:],"phone_lengths":np.array([n],np.int64),"pitch":coarse,"pitchf":p,"ds":np.array([0],np.int64),"rnd":np.random.default_rng(17).normal(0,.666,(1,192,n)).astype(np.float32)}

def dynamic_attention(model):
    """Keep all frame counts symbolic when tracing RVC's relative attention.

    The pinned upstream helpers cast lengths to Python int, freezing the ONNX
    padding/reshape at the example duration even when the inputs are dynamic.
    Use equivalent tensor shapes and check parity before exporting each layer.
    """
    def embeddings(self, table, length):
        # Negative padding crops the centered table for windows shorter than 11.
        margin = length - self.window_size - 1
        return pad(table, (0, 0, margin, margin))

    def relative_to_absolute(self, x):
        batch, heads, frames, _ = x.shape
        flat = pad(x, (0, 1)).flatten(2)
        aligned = pad(flat, (0, frames - 1)).reshape(batch, heads, frames + 1, 2 * frames - 1)
        return aligned[:, :, :frames, frames - 1:]

    def absolute_to_relative(self, x):
        batch, heads, frames, _ = x.shape
        flat = pad(x, (0, frames - 1)).flatten(2)
        aligned = pad(flat, (frames, 0)).reshape(batch, heads, frames, 2 * frames)
        return aligned[:, :, :, 1:]

    for layer in model.enc_p.encoder.attn_layers:
        for n in (9, 24, 80):
            rel = torch.randn(1, layer.n_heads, n, 2 * n - 1)
            attn = torch.randn(1, layer.n_heads, n, n)
            torch.testing.assert_close(embeddings(layer, layer.emb_rel_k, n),
                                       layer._get_relative_embeddings(layer.emb_rel_k, n))
            torch.testing.assert_close(relative_to_absolute(layer, rel),
                                       layer._relative_position_to_absolute_position(rel))
            torch.testing.assert_close(absolute_to_relative(layer, attn),
                                       layer._absolute_position_to_relative_position(attn))
        layer._get_relative_embeddings = MethodType(embeddings, layer)
        layer._relative_position_to_absolute_position = MethodType(relative_to_absolute, layer)
        layer._absolute_position_to_relative_position = MethodType(absolute_to_relative, layer)

def pack_weights(graph):
    """Store large generator weights in half precision, with FP32 math.
    Casts are constant and can be folded at session load. Leave the small
    final convolution unchanged for the optional split trainer.
    """
    casts = []
    for tensor in graph.initializer:
        if tensor.data_type != onnx.TensorProto.FLOAT or len(tensor.dims) < 2:
            continue
        weights = numpy_helper.to_array(tensor)
        if weights.size < 512 or "conv_post" in tensor.name:
            continue
        name = tensor.name
        packed = weights.astype(np.float16)
        if not np.isfinite(packed).all():
            raise ValueError("Invalid packed weights in " + name)
        tensor.CopyFrom(numpy_helper.from_array(packed, name + "_compact"))
        casts.append(onnx.helper.make_node("Cast", [tensor.name], [name], to=onnx.TensorProto.FLOAT))
    original = list(graph.node)
    del graph.node[:]
    graph.node.extend(casts + original)


def export_one(key,source,expected,features,f0,tmp,out):
    checkpoint=fetch(BASE+source,tmp/(key+".pth"),expected)
    c=torch.load(checkpoint,map_location="cpu",weights_only=True)
    if c.get("version")!="v2" or not c.get("f0",1):
        raise ValueError("Expected pitch-enabled RVC v2")
    cfg=list(c["config"])
    cfg[-3]=c["weight"]["emb_g.weight"].shape[0]
    sr=int(str(cfg[-1]).replace("k","000"))
    if sr not in (32000,40000,48000):
        raise ValueError("Unexpected native sample rate")
    model=SynthesizerTrnMsNSFsidM(*cfg,is_half=False,version="v2").eval()
    result=model.load_state_dict(c["weight"],strict=False)
    missing=[k for k in result.missing_keys if not k.startswith("enc_q.")]
    if missing:
        raise ValueError("Missing inference weights: "+str(missing[:12]))
    del c
    path=tmp/(key+".onnx")
    feed=inputs(features,f0,80)
    with torch.no_grad():
        model.remove_weight_norm()
        dynamic_attention(model)
        torch.onnx.export(model,tuple(torch.from_numpy(v.copy()) for v in feed.values()),str(path),input_names=list(feed),output_names=["audio"],dynamic_axes={"phone":{1:"frames"},"pitch":{1:"frames"},"pitchf":{1:"frames"},"rnd":{2:"frames"},"audio":{2:"samples"}},opset_version=13,do_constant_folding=True,dynamo=False)
    del model
    gc.collect()
    graph=onnx.load(path)
    pack_weights(graph.graph)
    onnx.helper.set_model_props(graph,{"sample_rate":str(sr),"source_checkpoint_sha256":expected,"source_checkpoint":BASE+source,"license":"Apache-2.0"})
    onnx.checker.check_model(graph)
    onnx.save(graph,path)
    del graph
    gc.collect()
    s=session(path)
    metrics=[]
    for n in (24,40,80):
        feed=inputs(features,f0,n)
        y=s.run(["audio"],{k:v for k,v in feed.items() if k in {i.name for i in s.get_inputs()}})[0]
        if y.shape!=(1,1,n*sr//100) or not np.isfinite(y).all():
            raise ValueError("Invalid dynamic waveform shape "+str(y.shape))
        rms=float(np.sqrt(np.mean(y*y)))
        peak=float(np.max(np.abs(y)))
        if rms<0.0001 or peak<0.001:
            raise ValueError("Near-silent speech fixture output")
        metrics.append({"frames":n,"rms":rms,"peak":peak,"samples":int(y.size)})
    del s
    final=out/(key+".onnx")
    path.replace(final)
    return {"file":final.name,"bytes":final.stat().st_size,"sha256":sha(final),"sampleRate":sr,"fixedFrames":0,"tests":metrics,"source":BASE+source}

def main():
    out=pathlib.Path(sys.argv[1]).resolve()
    out.mkdir(parents=True,exist_ok=True)
    (out/"manifest.json").unlink(missing_ok=True)
    torch.set_num_threads(2)
    manifest={}
    with tempfile.TemporaryDirectory(dir=out) as d:
        tmp=pathlib.Path(d)
        features,f0=make_features(tmp)
        for key,(source,expected) in VOICE_SOURCES.items():
            manifest[key]=export_one(key,source,expected,features,f0,tmp,out)
            print(key,json.dumps(manifest[key]),flush=True)
        (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
if __name__=="__main__":
    main()
