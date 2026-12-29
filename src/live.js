import {resample,concat} from './dsp.js';
import {BLOCK} from './stream-model.js';

// Keep speech in order across workers. Queue brief stalls and skip stale
// blocks only on sustained overload. Signal every discontinuity to the model.
export class LiveQueue {
  constructor(capacity=2){
    this.capacity=capacity;
    this.pending=[];
    this.dropped=0;
    this.reset=true;
  }
  push(pcm){
    if(this.pending.length>=this.capacity){
      this.pending.shift();
      this.dropped++;
      this.reset=true;
    }
    this.pending.push(pcm);
  }
  next(){
    if(!this.pending.length)return null;
    const reset=this.reset;
    this.reset=false;
    return {pcm:this.pending.shift(),reset};
  }
}

export function liveConfig(model,seconds){
  if(model.backend==='stream')return {seconds:BLOCK/16000,bufferSeconds:.23,context:0};
  const frames=model.config.fixedFrames;
  const hop=frames?Math.min(Math.round(seconds*100),frames):Math.round(seconds*100);
  if(hop<1)throw Error('Invalid generator window');
  const context=frames?Math.min(8,frames-hop):8;
  return {seconds:hop/100,bufferSeconds:0,context:context*160};
}

export class LivePipeline {
  constructor(model,rate,seconds,quality,run){
    this.fast=model.backend==='stream';
    this.config=liveConfig(model,seconds);
    this.rate=rate;this.run=run;this.auto=quality==='auto';
    this.steps=this.auto?1:Number(quality);
    this.history=[];
    this.context=new Float32Array(this.config.context);
    this.blocks=0;this.inputBlocks=0;this.silentOut=0;
  }
  // Prepare the next accepted block concurrently with synthesis of the previous one.
  // Only the split live engine gets called here. The fallback stays serial.
  async prepare({pcm,reset},encoder){
    const started=performance.now();
    const block=resample(pcm,this.rate,16000);
    const audio=new Float32Array(BLOCK);
    audio.set(block.subarray(0,BLOCK));
    const encoded=await encoder.encode(audio,reset);
    return {pcm:audio,reset,encoded,encoderMs:performance.now()-started};
  }
  async process({pcm,reset,encoded,encoderMs=0}){
    const start=performance.now();
    const current=encoded?pcm:resample(pcm,this.rate,16000);
    const expected=Math.round(this.config.seconds*16000);
    let block=current;
    if(current.length!==expected){
      block=new Float32Array(expected);
      block.set(current.subarray(0,expected));
    }
    if(reset)this.context.fill(0);
    const prefix=this.context.length;
    const audio=prefix?concat([this.context,block]):block;
    if(prefix)this.context.set(audio.subarray(audio.length-prefix));
    const r=await this.run(audio,{stream:true,reset,steps:this.steps,encoded});
    const trim=Math.round(prefix*r.rate/16000);
    const span=this.fast?r.pcm:r.pcm.subarray(trim,trim+Math.round(this.config.seconds*r.rate));
    if(!span.length)throw Error('No voice samples returned. Reload the voice.');
    const output=resample(span,r.rate,this.rate);
    if(!this.fast){
      const fade=Math.min(Math.round(this.rate*.002),output.length>>1);
      for(let i=0;i<fade;i++){output[i]*=i/fade;output[output.length-i-1]*=i/fade;}
    }
    const elapsed=performance.now()-start;
    // In a pipeline, sustainable throughput follows the slower stage.
    this.history.push(Math.max(encoderMs,elapsed));
    if(this.history.length>12)this.history.shift();
    const rtf=this.history.reduce((sum,n)=>sum+n,0)/(1000*this.config.seconds*this.history.length);
    this.blocks++;
    if(this.fast&&this.auto){
      // Start cheaply. Raise quality once only on devices with headroom, so
      // background load cannot cause oscillation between the two modes.
      if(this.blocks===12&&rtf<.48&&!reset)this.steps=2;
      if(this.steps===2&&rtf>.82)this.steps=1;
    }
    if(r.inputStats.rms>.001)this.inputBlocks++;
    if(r.outputStats.peak>.0001){this.inputBlocks=0;this.silentOut=0;}
    else if(this.inputBlocks)this.silentOut++;
    if(this.silentOut>12&&this.inputBlocks>6)throw Error('Speech detected but the converted signal is silent. Stop and reload the voice.');
    return {output,elapsed:elapsed+encoderMs,rtf,steps:this.steps,blocks:this.blocks,encoderMs:r.encoderMs+encoderMs,
      synthesisMs:r.synthesisMs,input:r.inputStats.rms,outputRms:r.outputStats.rms,silence:r.silence};
  }
}
