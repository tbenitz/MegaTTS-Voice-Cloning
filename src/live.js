import {resample,concat} from './dsp.js';
import {BLOCK,START_PAD} from './stream-model.js';

// Fast live keeps speech in order and stops intake at a bounded high-water
// mark. Legacy RVC can opt into discarding stale blocks on overload.
export class LiveQueue {
  constructor(capacity=2,preserve=false){
    this.preserve=preserve;
    this.capacity=capacity;
    this.pending=[];
    this.dropped=0;
    this.reset=true;
  }
  push(pcm){
    if(!this.preserve&&this.pending.length>=this.capacity){
      this.pending.shift();
      this.dropped++;
      this.reset=true;
    }
    this.pending.push(pcm);
    return this.pending.length>=this.capacity;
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
    this.ceiling=this.auto?3:Number(quality);
    this.steps=this.auto?1:Math.min(4,this.ceiling);
    this.headroom=0;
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
  async process({pcm,reset,encoded,encoderMs=0},waiting=0){
    // Shed compute first, including on a manually selected quality ceiling.
    if(this.fast&&waiting>=2){this.steps=1;this.headroom=0;}
    const used=this.steps;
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
    if(this.fast){
      if(rtf>.86||waiting>=2){
        this.steps=Math.max(1,this.steps-1);
        this.headroom=0;
      }else if(!reset&&waiting===0&&rtf<.57&&this.steps<this.ceiling){
        if(++this.headroom>=12){this.steps++;this.headroom=0;}
      }else this.headroom=0;
    }
    if(r.inputStats.rms>.001)this.inputBlocks++;
    if(r.outputStats.peak>.0001){this.inputBlocks=0;this.silentOut=0;}
    else if(this.inputBlocks)this.silentOut++;
    if(this.silentOut>12&&this.inputBlocks>6)throw Error('Speech detected but the converted signal is silent. Stop and reload the voice.');
    return {output,converted:span,elapsed:elapsed+encoderMs,rtf,steps:used,blocks:this.blocks,encoderMs:r.encoderMs+encoderMs,
      synthesisMs:r.synthesisMs,input:r.inputStats.rms,outputRms:r.outputStats.rms,silence:r.silence};
  }
}

// Recording boundaries use the microphone clock. Store converted PCM before
// playback, so a speaker underrun never becomes a hole in the saved take.
export const outputSample=(frame,rate)=>START_PAD+Math.round(frame*16000/rate);
export class LiveTake {
  constructor(start,rate){
    this.rate=rate;
    this.start=this.at(start);
    this.end=Infinity;
    this.parts=[];
  }
  at(frame){return outputSample(frame,this.rate);}
  stop(frame){this.end=Math.min(this.end,this.at(frame));}
  append(pcm,offset){
    const lo=Math.max(0,this.start-offset);
    const hi=Math.min(pcm.length,this.end-offset);
    if(hi>lo)this.parts.push(pcm.slice(lo,hi));
    return offset+pcm.length>=this.end;
  }
  finish(){
    const all=concat(this.parts);
    return all.subarray(0,Math.max(0,this.end-this.start));
  }
}
