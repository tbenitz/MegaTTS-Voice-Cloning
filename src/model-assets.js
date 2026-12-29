// Optional static model downloads. No audio, text, or trained weights are transmitted.
import {hash} from './dsp.js';
export const MODEL_PACK={
 contentvec:{url:'https://huggingface.co/ampixa/rvc-browser-runtime/resolve/ed5bd2abe148838c211d6339d2594272e97f8234/contentvec.fp16.onnx',bytes:189437475,sha256:'205d92e4dea32ba9f309608e05209c01f0f8e35ed927c6d80ac98464e91cca83',license:'GPL-3.0'},
 generator:{url:'https://huggingface.co/ampixa/nepali-rvc-voices-v1/resolve/45908909e0e1b01ae45c8254ef939045d221b510/browser/ne_rvc_m01.512.fp16.onnx',bytes:58180914,sha256:'992fdea367d17036db7cf9b7a9250b2ed4d51454600523869e8fd49be069c222',license:'CC-BY-4.0'},
 female:{url:'https://huggingface.co/ampixa/nepali-rvc-voices-v1/resolve/45908909e0e1b01ae45c8254ef939045d221b510/browser/ne_rvc_f01.512.fp16.onnx',bytes:58180914,sha256:'130037d43ef75cea3a241df43b1113b477fb8d9fad6310fb3bde95e99c749ad0',license:'CC-BY-4.0'},
 config:{version:'v2',sampleRate:48000,speaker:0,fixedFrames:512}
};
export const EXTRA_VOICES={
 en_m:{source:'VCTK p226 — English male',format:'pth',url:'https://huggingface.co/Nekochu/RVC-VCTK_Voice-sample/resolve/main/M/p226/Mp226.pth',sha256:'3c4c2e8ea977d7c08793126aace4baa47028b4c1bf7cd46ae5a9c359b0216693',maxBytes:64000000,license:'Apache-2.0'},
 en_f:{source:'VCTK p231 — English female',format:'pth',url:'https://huggingface.co/Nekochu/RVC-VCTK_Voice-sample/resolve/main/F/p231/Fp231.pth',sha256:'26d3c122a6429a0a1925cb12098408b9d41967089e08098b95a7b4f593e2e372',maxBytes:64000000,license:'Apache-2.0'},
 male:{source:'Ampixa Nepali M01 dynamic',format:'onnx',url:'https://huggingface.co/ampixa/nepali-rvc-voices-v1/resolve/f9b5822/browser-dynamic-v1/models/ne_rvc_m01.dynamic.mixed.onnx',sha256:'87cea3cee314e0e62b1538394f3ce7e21f73fbd61e8464065abd83fc1dd77755',maxBytes:65000000,license:'CC-BY-4.0'},
 female:{source:'Ampixa Nepali F01 dynamic',format:'onnx',url:'https://huggingface.co/ampixa/nepali-rvc-voices-v1/resolve/f9b5822/browser-dynamic-v1/models/ne_rvc_f01.dynamic.mixed.onnx',sha256:'00390aeed46c63ce9929c6cb2b01a379fd5cf27c65940e7e612c2e8c40e6c98f',maxBytes:65000000,license:'CC-BY-4.0'}
};
export async function downloadAsset(asset,signal,onProgress){
 const r=await fetch(asset.url,{signal,credentials:'omit',referrerPolicy:'no-referrer'});if(!r.ok)throw Error('Model download failed: HTTP '+r.status);
 const reader=r.body.getReader(),chunks=[],total=asset.bytes||Number(r.headers.get('content-length'))||0;let received=0;const start=performance.now();
 try{while(true){const {done,value}=await reader.read();if(done)break;received+=value.length;if(received>(asset.bytes||asset.maxBytes))throw Error('Model exceeded expected size limit');chunks.push(value);onProgress?.(received,total,received/Math.max(.001,(performance.now()-start)/1000));}}finally{reader.releaseLock();}
 const b=new Blob(chunks,{type:'application/octet-stream'});if((asset.bytes&&b.size!==asset.bytes)||await hash(b)!==asset.sha256)throw Error('Model integrity verification failed');return b;
}
function half(n){const sign=n&0x8000?-1:1,e=(n>>10)&31,f=n&1023;return e===0?sign*2**-14*(f/1024):e===31?(f?NaN:sign*Infinity):sign*2**(e-15)*(1+f/1024);}
function floats(t){const n=t.dims.map(Number).reduce((a,b)=>a*b,1);const data=t.rawData;
 if(t.dataType===1){if(data?.length===4*n){const d=new DataView(data.buffer,data.byteOffset,data.byteLength);return Array.from({length:n},(_,i)=>d.getFloat32(i*4,true));}if(t.floatData?.length===n)return Array.from(t.floatData);}
 if(t.dataType===10){if(data?.length===2*n){const d=new DataView(data.buffer,data.byteOffset,data.byteLength);return Array.from({length:n},(_,i)=>half(d.getUint16(i*2,true)));}if(t.int32Data?.length===n)return Array.from(t.int32Data,half);}
 throw Error('Unsupported final layer tensor representation');
}
export async function splitOnnx(blob,config){
 const {onnx}=await import('../runtime/onnx-proto.mjs');const model=onnx.ModelProto.decode(new Uint8Array(await blob.arrayBuffer())),g=model.graph;
 if(!g||!g.output.length||g.initializer.some(t=>t.dataLocation===1))throw Error('Expected a self-contained RVC ONNX graph');
 const nodes=new Map(g.node.flatMap(n=>n.output.map(o=>[o,n]))),init=new Map(g.initializer.map(t=>[t.name,t]));
 const audioOut=g.output.find(o=>o.name==='audio')??(g.output.length===1?g.output[0]:null);if(!audioOut)throw Error('Cannot identify audio output');
 let tanh=nodes.get(audioOut.name);const wrappers=[];while(tanh&&(tanh.opType==='Identity'||(tanh.opType==='Cast'&&Number(tanh.attribute.find(a=>a.name==='to')?.i)===1))){wrappers.push(tanh);tanh=nodes.get(tanh.input[0]);}
 if(tanh?.opType!=='Tanh')throw Error('Expected terminal Tanh (optional FP32 Cast)');
 const conv=nodes.get(tanh.input[0]);if(conv?.opType!=='Conv'||![2,3].includes(conv.input.length))throw Error('Expected final Conv1d');
 const weights=init.get(conv.input[1]);if(!weights||weights.dims.length!==3)throw Error('Final convolution initializer missing');
 const [out,c,k]=weights.dims.map(Number),attr=Object.fromEntries(conv.attribute.map(a=>[a.name,a.ints?.length?a.ints.map(Number):Number(a.i)]));
 if(out!==1||c<1||c>256||k<1||k>15||k%2!==1||(attr.group??1)!==1||JSON.stringify(attr.strides??[1])!=='[1]'||JSON.stringify(attr.dilations??[1])!=='[1]'||JSON.stringify(attr.pads??[0,0])!==JSON.stringify([k>>1,k>>1]))throw Error('Unsupported final convolution geometry');
 const w=floats(weights),bias=conv.input.length===3?floats(init.get(conv.input[2])):[0];if(bias.length!==1||![...w,...bias].every(Number.isFinite))throw Error('Unsupported/nonfinite final parameters');
 const hidden=conv.input[0],removed=new Set([conv,tanh,...wrappers]);g.node=g.node.filter(n=>!removed.has(n));
 const output='resonance_hidden_fp32';if(nodes.has(output))throw Error('Output name collision');
 g.node.push(onnx.NodeProto.create({opType:'Cast',name:'ResonanceHiddenToFP32',input:[hidden],output:[output],attribute:[{name:'to',type:2,i:1}]}));
 // Preserve initializers captured by nested subgraphs; ORT prunes unused values.
 g.output=[onnx.ValueInfoProto.create({name:output,type:{tensorType:{elemType:1,shape:{dim:[{dimValue:1},{dimValue:c},{dimParam:'samples'}]}}}})];
 // Old value_info is advisory, remove stale intermediate declarations on extracted output.
 g.valueInfo=g.valueInfo.filter(v=>!removed.has(nodes.get(v.name)));
 const body=new Blob([onnx.ModelProto.encode(model).finish()],{type:'application/octet-stream'});
 const tail={format:'resonance-rvc-tail-v1',rvcVersion:config.version,sampleRate:config.sampleRate,channels:c,kernel:k,weights:[...w,bias[0]],bodySHA256:await hash(body),originalSHA256:await hash(blob),hiddenOutput:output,sourcePrecision:weights.dataType===10?'fp16':'fp32'};
 return {body,tail};
}

// Promote floating-point half tensors and Cast targets to FP32 when the adapter
// cannot execute shader-f16. This preserves stored quantized weight values but
// changes intermediate arithmetic precision; not bit-identical to the FP16 graph.
export async function promoteFp16(blob){
 const {onnx}=await import('../runtime/onnx-proto.mjs'),model=onnx.ModelProto.decode(new Uint8Array(await blob.arrayBuffer()));
 function tensor(t){if(t?.dataType!==10)return;const n=t.dims.map(Number).reduce((a,b)=>a*b,1),buf=new Uint8Array(n*4),d=new DataView(buf.buffer);if(t.rawData?.length===n*2){const src=new DataView(t.rawData.buffer,t.rawData.byteOffset,t.rawData.byteLength);for(let i=0;i<n;i++)d.setFloat32(i*4,half(src.getUint16(i*2,true)),true);}else{const a=floats(t);for(let i=0;i<n;i++)d.setFloat32(i*4,a[i],true);}t.rawData=buf;t.int32Data=[];t.floatData=[];t.dataType=1;}
 function type(t){if(!t)return;if(t.tensorType?.elemType===10)t.tensorType.elemType=1;if(t.sequenceType)type(t.sequenceType.elemType);if(t.optionalType)type(t.optionalType.elemType);}
 function graph(g){for(const t of g.initializer??[])tensor(t);for(const v of [...g.input,...g.output,...g.valueInfo])type(v.type);for(const n of g.node){for(const a of n.attribute){if(n.opType==='Cast'&&a.name==='to'&&Number(a.i)===10)a.i=1;if(a.t)tensor(a.t);for(const t of a.tensors??[])tensor(t);if(a.g)graph(a.g);for(const g of a.graphs??[])graph(g);}}}
 graph(model.graph);return new Blob([onnx.ModelProto.encode(model).finish()],{type:'application/octet-stream'});
}

// Inspect locally exported models, including the converter's auxiliary sample-rate output.
export async function inspectGenerator(blob,fallbackRate=40000){
 const {onnx}=await import('../runtime/onnx-proto.mjs');const m=onnx.ModelProto.decode(new Uint8Array(await blob.arrayBuffer())),g=m.graph;
 if(!g||g.initializer.some(t=>t.dataLocation===1))throw Error('Only self-contained ONNX graphs are supported');
 const phone=g.input.find(v=>v.name==='phone'),dims=phone?.type?.tensorType?.shape?.dim;
 if(!dims||dims.length!==3)throw Error('Not a recognized RVC generator (missing [1,T,D] phone input)');
 const width=Number(dims[2].dimValue),frames=Number(dims[1].dimValue)||0;
 if(![256,768].includes(width)||frames>1024)throw Error('Unsupported RVC input dimensions');
 const output=g.output.find(v=>v.name==='audio')??(g.output.length===1?g.output[0]:null);
 if(!output)throw Error('Could not identify RVC audio output');
 const srOutput=g.output.find(v=>v.name==='sr');let sr=0;
 if(srOutput){const byOut=new Map(g.node.flatMap(n=>n.output.map(o=>[o,n])));let name=srOutput.name;const visited=new Set();while(byOut.get(name)?.opType==='Identity'&&!visited.has(name)){visited.add(name);name=byOut.get(name).input[0];}
 const t=g.initializer.find(t=>t.name===name)??byOut.get(name)?.attribute?.find(a=>a.name==='value')?.t;if(t){if(t.int64Data?.length)sr=Number(t.int64Data[0]);else if(t.int32Data?.length)sr=Number(t.int32Data[0]);else if(t.rawData?.length>=8&&t.dataType===7)sr=Number(new DataView(t.rawData.buffer,t.rawData.byteOffset,t.rawData.byteLength).getBigInt64(0,true));}}
 if(!sr){const meta=m.metadataProps?.find(p=>p.key==='sample_rate');if(meta)sr=Number(meta.value)||0;}const sampleRate=sr||Number(fallbackRate);if(![32000,40000,48000].includes(sampleRate))throw Error('Select the original checkpoint sample rate (32/40/48 kHz)');
 return {version:width===768?'v2':'v1',sampleRate,speaker:0,fixedFrames:frames,rateDetected:!!sr};
}

// These files exist only if the development-time official export passed speech checks.
export async function getVerifiedEnglish(selection,signal){
 if(!['en_m','en_f'].includes(selection))return null;
 try{const root=new URL('../models/english/',import.meta.url);const r=await fetch(new URL('manifest.json',root),{signal,cache:'no-cache'});if(!r.ok)return null;const entry=(await r.json())[selection];
 if(!entry||entry.file!==selection+'.onnx'||!Number.isInteger(entry.bytes)||entry.bytes<1||entry.bytes>200000000||!/^([a-f0-9]{64})$/.test(entry.sha256)||![32000,40000,48000].includes(entry.sampleRate)||entry.fixedFrames!==0||!Array.isArray(entry.tests)||entry.tests.length<2)return null;
 return {...entry,url:new URL(entry.file,root).href,format:'onnx',source:EXTRA_VOICES[selection].source+' (official export)'};
 }catch(e){if(signal?.aborted)throw e;return null;}
}
