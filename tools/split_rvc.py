"""Development-time splitter for official, authorized FP32 RVC inference ONNX.
Does not deserialize pickle. Only supports terminal Tanh(Conv1d(hidden,w,b)).
"""
import argparse, hashlib, json, pathlib, tempfile
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    a=argparse.ArgumentParser()
    a.add_argument('model',type=pathlib.Path)
    a.add_argument('--rate',type=int,required=True,choices=[32000,40000,48000])
    a.add_argument('--version',choices=['v1','v2'],required=True)
    a.add_argument('--out',type=pathlib.Path,required=True)
    args=a.parse_args()
    model=onnx.load(args.model)
    onnx.checker.check_model(model)
    g=model.graph
    nodes={output:n for n in g.node for output in n.output}
    inits={i.name:numpy_helper.to_array(i) for i in g.initializer}
    if len(g.output)!=1: raise ValueError('Expected one audio output')
    tanh=nodes[g.output[0].name]
    if tanh.op_type!='Tanh': raise ValueError('Output must be terminal Tanh')
    conv=nodes[tanh.input[0]]
    if conv.op_type!='Conv' or len(conv.input) not in (2,3): raise ValueError('Expected final Conv')
    w=inits[conv.input[1]]
    b=inits[conv.input[2]] if len(conv.input)==3 else np.zeros(1,np.float32)
    if w.ndim!=3 or w.shape[0]!=1 or w.dtype!=np.float32 or b.shape!=(1,): raise ValueError('Expected FP32 mono Conv1d')
    _,c,k=w.shape
    attrs={a.name:helper.get_attribute_value(a) for a in conv.attribute}
    if k%2!=1 or attrs.get('group',1)!=1 or attrs.get('strides',[1])!=[1] or attrs.get('dilations',[1])!=[1] or attrs.get('pads',[0,0])!=[k//2,k//2]: raise ValueError('Unsupported final convolution geometry')
    hidden=conv.input[0]
    g.output.clear()
    g.output.extend([helper.make_tensor_value_info(hidden, TensorProto.FLOAT,[1,c,'samples'])])
    # Remove unused final nodes/initializers using graph extraction.
    args.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        temp=pathlib.Path(d)/'intermediate.onnx'
        onnx.save(model,temp)
        body=args.out/'body.onnx'
        onnx.utils.extract_model(str(temp),str(body),[i.name for i in g.input],[hidden],check_model=True,infer_shapes=False)
    manifest={'format':'resonance-rvc-tail-v1','rvcVersion':args.version,'sampleRate':args.rate,'channels':int(c),'kernel':int(k),'weights':np.concatenate([w.flatten(),b]).tolist(),'bodySHA256':sha(body),'originalSHA256':sha(args.model),'hiddenOutput':hidden}
    (args.out/'tail.json').write_text(json.dumps(manifest,indent=2))
    print('Split graph written. Numerical parity and real voice validation still required.')
if __name__=='__main__': main()
