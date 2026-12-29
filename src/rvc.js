import {pitch,coarsePitch,resample} from './dsp.js';
import {validateTail,createTail} from './gpu-tail.js';
let ort;
async function runtime(){if(!ort){ort=await import('../runtime/ort.webgpu.min.mjs');ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=new URL('../runtime/',import.meta.url).href;ort.env.logLevel='warning';}return ort;}
export function finite(x,stage='Neural output'){let invalid=0;for(const v of x)if(!Number.isFinite(v))invalid++;if(invalid)throw Error(`${stage}: ${invalid}/${x.length} non-finite values. Try FP32 or local WASM preview.`);return x;}
export function signalStats(x){let peak=0,sum=0;for(const v of x){if(!Number.isFinite(v))throw Error('Invalid audio sample');peak=Math.max(peak,Math.abs(v));sum+=v*v;}return {peak,rms:Math.sqrt(sum/Math.max(1,x.length))};}
export class RVC {
 async init({encoder,model,rmvpe,config,tail,checkpoint,backend='webgpu'}){
  if(backend!=='cpu'&&!navigator.gpu)throw Error('WebGPU unavailable; select WASM preview');if(backend==='cpu'&&tail)throw Error('WASM preview requires an unsplit generator');this.cfg=config;this.ort=await runtime();this.backend=backend;
  if(!['v1','v2'].includes(config.version)||![32000,40000,48000].includes(config.sampleRate))throw Error('Unsupported RVC configuration');
  if(!['webgpu','wasm','cpu'].includes(backend))throw Error('Unsupported backend');
  const create=async(blob,provider)=>this.ort.InferenceSession.create(new Uint8Array(await blob.arrayBuffer()),{executionProviders:[provider],logSeverityLevel:2,enableProfiling:false});
  const start=performance.now(),encoderProvider=backend==='cpu'?'wasm':'webgpu',generatorProvider=backend==='cpu'?'wasm':backend;
  try{
   this.encoder=await create(encoder,encoderProvider);
   if(rmvpe)this.rmvpe=await create(rmvpe,encoderProvider);
   this.model=await create(model,generatorProvider);
   if(tail){validateTail(tail);if(tail.sampleRate!==config.sampleRate||tail.rvcVersion!==config.version)throw Error('Tail and configuration mismatch');this.tail=await createTail(tail,checkpoint);this.tailMeta=tail;}
   const inputs=this.model.inputNames;
   this.alias={pitchf:inputs.includes('nsff0')?'nsff0':'pitchf',ds:inputs.includes('sid')?'sid':'ds',rnd:inputs.includes('noise')?'noise':'rnd'};
   for(const key of ['phone','pitch',this.alias.pitchf,this.alias.ds])if(!inputs.includes(key))throw Error('Unsupported generator input: missing '+key);
   if(inputs.some(k=>!['phone','phone_lengths','pitch',this.alias.pitchf,this.alias.ds,this.alias.rnd].includes(k)))throw Error('Unexpected generator inputs: '+inputs.join(', '));
   if(!['source','audio'].includes(this.encoder.inputNames.join(',')))throw Error('Requires a recognized single-input ContentVec graph');
   if(this.rmvpe&&this.rmvpe.inputNames.join(',')!=='waveform')throw Error('RMVPE import requires a waveform-to-F0 graph, not a mel graph');
   return {initMs:performance.now()-start,encoderInputs:this.encoder.inputNames,generatorInputs:inputs,requestedEncoderProvider:encoderProvider,requestedGeneratorProvider:generatorProvider,placement:'Provider request only; operator placement not independently verified'};
  }catch(e){await this.dispose();throw e;}
 }
 async features(audio,shift=0){
  const start=performance.now(),T=this.ort.Tensor;let enc,rt,et,pt;
  finite(audio,'Input PCM');const original=audio.length, padded=new Float32Array(Math.max(3200,Math.ceil((original+400)/320)*320));for(let i=0;i<original;i++)padded[i]=Math.max(-1,Math.min(1,audio[i]));
  try{
   const key=this.encoder.inputNames[0];et=new T('float32',padded,key==='audio'?[1,padded.length]:[1,1,padded.length]);const outputName=key==='audio'?(this.cfg.version==='v2'?'unit12':'units9'):this.encoder.outputNames[0];enc=await this.encoder.run({[key]:et},[outputName]);
   const o=enc[outputName],dim=this.cfg.version==='v2'?768:256;if(!o)throw Error('Expected ContentVec feature output absent');
   if(o.dims.length!==3||o.dims[0]!==1)throw Error('Unexpected ContentVec shape '+o.dims);
   const cf=o.dims[1]===dim;if(!cf&&o.dims[2]!==dim)throw Error('Content encoder not compatible with '+this.cfg.version);
   const frames=cf?o.dims[2]:o.dims[1],n=Math.min(Math.floor(original/160),frames*2),data=finite(o.data,'ContentVec '+outputName+' ('+this.backend+')'),features=new Float32Array(n*dim);if(n<1)throw Error('Audio too short');
   for(let t=0;t<n;t++){const j=Math.min(frames-1,Math.floor(t/2));for(let d=0;d<dim;d++)features[t*dim+d]=cf?data[d*frames+j]:data[j*dim+d];}
   const encoderMs=performance.now()-start,p0=performance.now();let f;
   if(this.rmvpe){pt=new T('float32',padded,[1,padded.length]);rt=await this.rmvpe.run({waveform:pt});const v=rt[this.rmvpe.outputNames[0]];if(v.dims.length!==2||v.dims[0]!==1)throw Error('Expected direct [1,T] F0 output');f=Float32Array.from(v.data.subarray(0,n));}
   else f=pitch(audio);
   const f0=new Float32Array(n);for(let i=0;i<n;i++){const hz=(f[i]||0)*2**(shift/12);f0[i]=hz>=50&&hz<=1100?hz:0;}
   return {features,f0,n,dim,encoderMs,pitchMs:performance.now()-p0};
  }finally{et?.dispose();pt?.dispose();for(const x of Object.values(enc??{}))x.dispose();for(const x of Object.values(rt??{}))x.dispose();}
 }
 async hidden(feat,index=null,rate=0){
  const T=this.ort.Tensor,{n:valid,dim,features,f0:sourceF0}=feat,n=this.cfg.fixedFrames||valid; if(valid>n)throw Error('Too many frames for fixed-size generator');
  const phone=new Float32Array(n*dim),f0=new Float32Array(n);phone.set(rate&&index?retrieve(features,valid,dim,index,rate):features);f0.set(sourceF0);
  // Fixed deterministic latent noise, to make comparisons and resume reproducible.
  let seed=123456789;const rand=()=>{seed=(1664525*seed+1013904223)>>>0;return (seed+.5)/4294967296;};
  const rnd=new Float32Array(this.model.inputNames.includes(this.alias.rnd)?192*n:0);for(let i=0;i<rnd.length;i+=2){const amp=(this.cfg.noiseScale??1)*Math.sqrt(-2*Math.log(rand())),a=2*Math.PI*rand();rnd[i]=amp*Math.cos(a);if(i+1<rnd.length)rnd[i+1]=amp*Math.sin(a);}
  const values={phone:new T('float32',phone,[1,n,dim]),phone_lengths:new T('int64',BigInt64Array.of(BigInt(valid)),[1]),pitch:new T('int64',coarsePitch(f0),[1,n]),[this.alias.pitchf]:new T('float32',f0,[1,n]),[this.alias.ds]:new T('int64',BigInt64Array.of(BigInt(this.cfg.speaker||0)),[1])};if(rnd.length)values[this.alias.rnd]=new T('float32',rnd,[1,192,n]);
  let result;try{const feeds=Object.fromEntries(this.model.inputNames.map(k=>[k,values[k]]));const output=this.tailMeta?.hiddenOutput??(this.model.outputNames.includes('audio')?'audio':this.model.outputNames[0]);result=await this.model.run(feeds,[output]);const o=result[this.tailMeta?.hiddenOutput??(this.model.outputNames.includes('audio')?'audio':this.model.outputNames[0])];if(!o)throw Error('Expected output missing');let data=finite(Float32Array.from(o.data),'RVC generator ('+this.backend+')'),dims=Array.from(o.dims);if(dims.length!==3||dims[0]!==1)throw Error('Expected [1,C,T] generator output');if(this.cfg.fixedFrames){const frames=Math.min(dims[2],Math.floor(valid*this.cfg.sampleRate/100)),crop=new Float32Array(dims[1]*frames);for(let i=0;i<dims[1];i++)crop.set(data.subarray(i*dims[2],i*dims[2]+frames),i*frames);data=crop;dims[2]=frames;}return {data,dims};}finally{Object.values(values).forEach(t=>t.dispose());Object.values(result??{}).forEach(t=>t.dispose());}
 }
 async convert(audio,{shift=0,index=null,retrieval=0}={}){
  const started=performance.now();finite(audio,'Input PCM');const inputStats=signalStats(audio);if(audio.length&&inputStats.peak<0.0005)return {pcm:new Float32Array(Math.round(audio.length*this.cfg.sampleRate/16000)),rate:this.cfg.sampleRate,encoderMs:0,pitchMs:0,synthesisMs:0,ms:performance.now()-started,silence:true,inputStats,outputStats:{peak:0,rms:0}};const f=await this.features(audio,shift),s=performance.now(),h=await this.hidden(f,index,retrieval);let pcm=h.data;
  if(this.tail){if(h.dims.length!==3||h.dims[0]!==1||h.dims[1]!==this.tailMeta.channels)throw Error('Frozen generator hidden tensor does not match tail');pcm=(await this.tail.run(h.data,h.dims[2],null,0,true)).audio;}
  else if(h.dims.length!==3||h.dims[0]!==1||h.dims[1]!==1)throw Error('Expected mono RVC output [1,1,T]');
  const outputStats=signalStats(pcm);if(!pcm.length)throw Error('Generator produced no samples');if(inputStats.rms>0.001&&outputStats.peak<0.00001)throw Error('Generator produced a near-silent waveform (input RMS '+inputStats.rms.toExponential(2)+', output peak '+outputStats.peak.toExponential(2)+'). Try the WASM preview or another voice.');return {pcm,inputStats,outputStats,rate:this.cfg.sampleRate,encoderMs:f.encoderMs,pitchMs:f.pitchMs,synthesisMs:performance.now()-s,ms:performance.now()-started};
 }
 async train(pcm,lr,feature=null){
  if(!this.tail)throw Error('Split generator and tail required for training');
  const f=feature??await this.features(pcm),h=await this.hidden(f),n=h.dims[2];
  if(h.dims.length!==3||h.dims[1]!==this.tailMeta.channels||h.dims[0]!==1)throw Error('Unexpected hidden shape');
  const target=resample(pcm,16000,this.cfg.sampleRate);if(Math.abs(target.length-n)>this.cfg.sampleRate*.12)throw Error('Training sample/frame alignment exceeds 120 ms');
  const aligned=new Float32Array(n);aligned.set(target.subarray(0,n));return this.tail.run(h.data,n,aligned,lr,false);
 }
 async dispose(){this.tail?.dispose();for(const s of [this.model,this.encoder,this.rmvpe])if(s){try{await s.release();}catch{}}}
}
export function retrieve(features,n,dim,index,rate){
 if(index.dim!==dim||index.data.length%dim||!index.data.length)throw Error('Incompatible retrieval index');
 const out=features.slice(),rows=index.data.length/dim;
 for(let t=0;t<n;t++){let best=Infinity,who=0;for(let r=0;r<rows;r++){let dist=0;for(let d=0;d<dim;d++){const v=features[t*dim+d]-index.data[r*dim+d];dist+=v*v;}if(dist<best){best=dist;who=r;}}for(let d=0;d<dim;d++)out[t*dim+d]=features[t*dim+d]*(1-rate)+index.data[who*dim+d]*rate;}
 return out;
}
