// MeanVC2 120+40 ms streaming inference. JS implementation of the graph contract
// documented by ASLP-lab and kiarina/meanvc2_onnx. See docs/streaming.md.
import {exposeProjection,HIDDEN,correctMel,validateAdapter} from './projection.js';
import {deadline,selectVocoder} from './acceleration.js';
import {concat} from './dsp.js';
import {signalStats} from './rvc.js';

export const BLOCK = 2560; // 160 ms at 16 kHz
export const START_PAD = 720; // 19 x 10 ms steps + 15 ms analysis overlap - 160 ms
const WIDTH = 256;
const keys = Array.from({length:8},(_,i)=>(i%2?'v':'k')+'_cache'+(i>>1));
const zeros = n=>new Float32Array(n);

export function interpolate(bn, last) {
  const result = zeros(16*WIDTH);
  // Four ASR frames per call, once primed include the previous endpoint.
  const data = last ? concat([last,bn]) : bn;
  for(let i=0;i<16;i++){
    const position=(i+1)*(data.length/WIDTH-1)/16;
    const left=Math.min(data.length/WIDTH-2,Math.floor(position)), w=position-left;
    for(let j=0;j<WIDTH;j++){
      const k=left*WIDTH+j;
      result[i*WIDTH+j]=data[k]*(1-w)+data[k+WIDTH]*w;
    }
  }
  return result;
}

export function joinWave(wave, tail) {
  const out=wave.slice(0,-160);
  if(tail)for(let i=0;i<160;i++)out[i]=tail[i]+(out[i]-tail[i])*i/159;
  return {out,tail:wave.slice(-160)};
}

export class StreamModel {
  async init({graphs,embedding,encoderOnly=false,adapter=null,trainingOnly=false}) {
    const ort=await import('../runtime/ort.wasm.min.mjs');
    ort.env.wasm.numThreads=1;
    ort.env.wasm.wasmPaths=new URL('../runtime/',import.meta.url).href;
    this.float=(data,dims)=>new ort.Tensor('float32',data,dims);
    this.integer=n=>new ort.Tensor('int64',BigInt64Array.of(BigInt(n)),[]);
    this.sessions={};
    const started=performance.now();
    try{
      for(const name of encoderOnly?['fbank','asr']:['gtm','fbank','asr','dit','vocos']){
        if(trainingOnly&&name==='vocos')continue;
        let data=new Uint8Array(await graphs[name].arrayBuffer());
        if(name==='dit')data=await exposeProjection(data);
        this.sessions[name]=await ort.InferenceSession.create(data,{executionProviders:['wasm']});
      }
      if(encoderOnly)this.reset();else await this.setVoice(embedding,adapter);
      return {initMs:performance.now()-started,engine:'MeanVC2',provider:'WASM SIMD',rate:16000};
    }catch(e){await this.dispose();throw e;}
  }
  async warmup(blob,mode='auto'){
    if(mode===this.mode)return this.status;
    this.gpu?.close();
    this.gpu=null;
    this.mode=mode;
    this.status={provider:'WASM SIMD',acceleration:'CPU only · WASM SIMD.'};
    const warm=Float32Array.from({length:BLOCK},(_,i)=>.08*Math.sin(i*.07));
    const probes=this.probes=[];
    try{
      for(let i=0;i<4;i++)await this.convert(warm,{stream:true,steps:1});
    }finally{
      this.probes=null;
      this.reset();
    }
    if(mode==='cpu')return this.status;
    try{
      if(!globalThis.navigator?.gpu)throw Error('WebGPU unavailable');
      const {GpuVocos}=await import('./gpu-vocos.js');
      const {gpu,...status}=await selectVocoder(new GpuVocos(),blob,probes,mode);
      this.gpu=gpu;
      this.status=status;
    }catch(e){
      this.status.acceleration='Using CPU · '+String(e.message).split('\n')[0].slice(0,120)+'.';
    }
    return this.status;
  }
  async render(mel,count){
    if(this.gpu){
      try{
        return await deadline(this.gpu.render(mel,count),350);
      }catch{
        // The content and flow models have already advanced. Reuse this exact
        // mel tensor on CPU so that a failed device cannot skip an audio hop.
        this.gpu.close();this.gpu=null;
        const acceleration='WebGPU interrupted. Continuing on CPU.';
        this.status={provider:'WASM SIMD',acceleration};
        this.onFallback?.(acceleration);
      }
    }
    const start=performance.now();
    const {wav}=await this.run('vocos',{mel:this.float(mel,[1,80,count])});
    this.probes?.push({mel,count,wav,ms:performance.now()-start});
    return wav;
  }
  async setVoice(embedding,adapter=null){
    this.weights=adapter?Float32Array.from(validateAdapter(adapter).weights):null;
    if(embedding.length!==256||!embedding.every(Number.isFinite))throw Error('Invalid speaker profile');
    this.spk=Float32Array.from(embedding);
    this.memory=await this.run('gtm',{spks:this.float(this.spk,[1,256])});
    this.reset();
  }
  async run(name,inputs){
    let results;
    try{
      results=await this.sessions[name].run(inputs);
      // WASM returns CPU typed arrays. Keep only the arrays needed by the next call.
      const data={};
      for(const [key,t] of Object.entries(results))data[key]=t.data;
      return data;
    }finally{
      for(const t of Object.values(inputs))t.dispose();
      if(results)for(const t of Object.values(results))t.dispose();
    }
  }
  reset(){
    this.samples=zeros(START_PAD);
    this.fbank=zeros(0);
    this.att=zeros(6*4*8*128);
    this.cnn=zeros(6*256*8);
    this.asrOffset=8;
    this.lastBN=null;
    this.buffer=zeros(0);
    this.resetKV();
    this.noiseTail=this.lastMel=this.tail=null;
    this.quiet=0;
  }
  resetKV(){
    this.kv=keys.map(()=>zeros(0));
    this.position=0;
  }
  async encode(samples){
    const x=concat([this.samples,samples]);
    const n=1+Math.floor((x.length-400)/160);
    const frames=zeros(n*400);
    for(let i=0;i<n;i++)for(let j=0;j<400;j++)frames[i*400+j]=x[i*160+j]*32768;
    this.samples=x.slice(n*160);
    const bank=await this.run('fbank',{frames:this.float(frames,[n,400])});
    const window=concat([this.fbank,bank.fbank]);
    if(window.length!==19*80)throw Error('Unexpected feature frame count');
    this.fbank=window.slice(16*80);
    if(this.asrOffset>=4000)this.asrOffset=8;
    const {bn,new_att_cache,new_cnn_cache}=await this.run('asr',{
      xs:this.float(window,[1,19,80]),offset:this.integer(this.asrOffset),
      required_cache_size:this.integer(8),
      att_cache:this.float(this.att,[6,4,8,128]),cnn_cache:this.float(this.cnn,[6,1,256,8])
    });
    this.asrOffset+=4;this.att=new_att_cache;this.cnn=new_cnn_cache;
    const cond=interpolate(bn,this.lastBN);
    this.lastBN=bn.slice(-WIDTH);
    return cond;
  }
  async synthesize(cond,steps){
    if(this.position>=4000)this.resetKV();
    const x=zeros(16*80),random=this.random??Math.random;
    for(let i=0;i<x.length;i+=2){
      const r=Math.sqrt(-2*Math.log(1-random())), a=2*Math.PI*random();
      x[i]=r*Math.cos(a);x[i+1]=r*Math.sin(a);
    }
    if(this.noiseTail)x.set(this.noiseTail);
    this.noiseTail=x.slice(-4*80);
    let hidden;
    for(let step=0;step<steps;step++){
      const inputs={
        cond:this.float(cond,[1,16,256]),spks:this.float(this.spk,[1,256]),
        k_mem:this.float(this.memory.k_mem,[1,32,256]),v_mem:this.float(this.memory.v_mem,[1,32,256]),
        x:this.float(x,[1,16,80]),offset:this.integer(this.position),
        t:this.float(Float32Array.of(1-step/steps),[1]),r:this.float(Float32Array.of(1-(step+1)/steps),[1])
      };
      keys.forEach((key,i)=>{inputs[key]=this.float(this.kv[i],[1,2,this.kv[i].length/128,64]);});
      const out=await this.run('dit',inputs);
      if(step===0)hidden=out[HIDDEN];
      for(let i=0;i<x.length;i++)x[i]-=out.u[i]/steps;
      if(step===steps-1)this.kv=keys.map(key=>out['new_'+key]);
    }
    this.position+=12;
    if(this.collect){
      this.collect(x,hidden);
      return zeros(0);
    }
    correctMel(x,hidden,this.weights,this.strength);
    // Reuse the last two mel frames, then blend the 10 ms waveform overlap.
    const count=this.lastMel?14:12;
    const mel=zeros(count*80);
    for(let c=0;c<80;c++){
      const base=c*count;
      if(this.lastMel){
        mel[base]=this.lastMel[10*80+c];mel[base+1]=this.lastMel[11*80+c];
      }
      for(let i=0;i<12;i++)mel[base+count-12+i]=x[i*80+c];
    }
    this.lastMel=x;
    for(let j=0;j<mel.length;j++)mel[j]=(mel[j]+1)*.5;
    const wav=await this.render(mel,count);
    const {out,tail}=joinWave(wav,this.tail);
    this.tail=tail;
    return out;
  }
  async step(input,steps,encoded){
    const t=performance.now(),cond=encoded??await this.encode(input);
    const encoderMs=performance.now()-t;
    this.buffer=concat([this.buffer,cond]);
    const parts=[];
    while(this.buffer.length>=16*WIDTH){
      parts.push(await this.synthesize(this.buffer.subarray(0,16*WIDTH),steps));
      this.buffer=this.buffer.slice(12*WIDTH);
    }
    return {pcm:parts.length===1?parts[0]:concat(parts),encoderMs};
  }
  async convert(audio,{stream=false,reset=false,steps=2,encoded=null,strength=1}={}){
    const start=performance.now();
    if(!stream||reset)this.reset();
    this.strength=Math.min(1,Math.max(0,strength));
    if(stream&&audio.length!==BLOCK)throw Error('Expected a 160 ms live block');
    if(!Number.isInteger(steps)||steps<1||steps>8)throw Error('Invalid flow step count');
    const inputStats=signalStats(audio);
    const silence=inputStats.peak<0.0005;
    let encoderMs=0,pcm;
    if(stream){
      const result=await this.step(audio,steps,encoded);
      pcm=result.pcm;encoderMs=result.encoderMs;
      this.quiet=silence?this.quiet+1:0;
      if(this.quiet>=3)pcm.fill(0);
    }else if(silence){
      pcm=zeros(audio.length);
    }else{
      const parts=[];
      // Flush the analysis window, lookahead and the final crossfade.
      for(let p=0;p<audio.length+BLOCK*2;p+=BLOCK){
        const block=zeros(BLOCK);
        block.set(audio.subarray(p,p+BLOCK));
        const result=await this.step(block,steps);
        parts.push(result.pcm);encoderMs+=result.encoderMs;
      }
      pcm=concat(parts).slice(START_PAD,START_PAD+audio.length);
    }
    // Smooth just the loudest peaks before WAV quantization or playback.
    for(let i=0;i<pcm.length;i++){
      const magnitude=Math.abs(pcm[i]);
      if(magnitude>.90&&Number.isFinite(magnitude))
        pcm[i]=Math.sign(pcm[i])*(.90+.09*Math.tanh((magnitude-.90)/.09));
    }
    const outputStats=signalStats(pcm);
    if(!pcm.length||(!stream&&inputStats.rms>.001&&outputStats.peak<1e-5))
      throw Error('No audible converted signal. Check microphone level and try another voice.');
    const ms=performance.now()-start;
    return {pcm,rate:16000,ms,encoderMs,synthesisMs:ms-encoderMs,pitchMs:0,inputStats,outputStats,silence};
  }
  async dispose(){
    this.gpu?.close();this.gpu=null;this.mode=null;
    for(const s of Object.values(this.sessions??{}))await s.release().catch(()=>{});
    this.sessions={};
  }
}
