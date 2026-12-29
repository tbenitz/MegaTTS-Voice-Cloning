import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {runInNewContext} from 'node:vm';
import {interpolate,joinWave,BLOCK} from '../src/stream-model.js';
import {LiveQueue,LivePipeline,liveConfig} from '../src/live.js';
import {presets} from '../src/english-presets.js';

test('English profiles are distinct, valid 256-dimensional reference vectors',()=>{
  assert.deepEqual(Object.keys(presets).sort(),['en_f','en_m']);
  for(const v of Object.values(presets)){
    assert.equal(v.embedding.length,256);
    assert.ok(v.embedding.every(Number.isFinite));
  }
  assert.notDeepEqual(presets.en_f.embedding,presets.en_m.embedding);
});
test('input queue buffers transient overruns and signals discontinuities',()=>{
  const q=new LiveQueue(2);
  q.push('first');assert.equal(q.next().reset,true);
  q.push('a');q.push('b');assert.equal(q.dropped,0);q.push('c');
  assert.deepEqual(q.next(),{pcm:'b',reset:true});
  assert.deepEqual(q.next(),{pcm:'c',reset:false});
  assert.equal(q.next(),null);assert.equal(q.dropped,1);
});
test('variable RVC windows retain context and fixed generators stay within their contract',()=>{
  assert.deepEqual(liveConfig({backend:'stream'},2),{seconds:.16,context:0,bufferSeconds:.23});
  assert.equal(liveConfig({config:{fixedFrames:512}},.4).context,1280);
  assert.deepEqual(liveConfig({config:{fixedFrames:24}},.8),{seconds:.24,context:0,bufferSeconds:0});
});
test('live input aligns to 160 ms at common hardware rates and output keeps its own duration',async()=>{
  for(const rate of [44100,48000]){
    const pipe=new LivePipeline({backend:'stream'},rate,1,'auto',async (pcm,opts)=>{
      assert.equal(pcm.length,BLOCK);assert.equal(opts.steps,1);
      return {pcm:new Float32Array(1920),rate:16000,inputStats:{rms:0},outputStats:{rms:0,peak:0}};
    });
    const result=await pipe.process({pcm:new Float32Array(rate*.16),reset:true});
    assert.equal(result.output.length,rate*.12);
  }
});
test('ASR interpolation uses the previous endpoint and the vocoder blends the overlap',()=>{
  const input=Float32Array.from({length:4*256},(_,i)=>(i>>8)+1);
  const out=interpolate(input,new Float32Array(256));
  assert.equal(out.length,4096);assert.equal(out[0],.25);assert.equal(out.at(-1),4);
  const joined=joinWave(new Float32Array(2080).fill(1),new Float32Array(160).fill(-1));
  assert.equal(joined.out[0],-1);assert.equal(joined.out[159],1);
  assert.equal(joined.out.length,1920);assert.equal(joined.tail.length,160);
});
function worklet(){
  let processor;
  class Base{constructor(){this.port={postMessage(){}};}}
  runInNewContext(readFileSync(new URL('../src/audio-worklet.js',import.meta.url),'utf8'),{
    sampleRate:48000,AudioWorkletProcessor:Base,registerProcessor:(_,p)=>{processor=p;}
  });
  const w=new processor(),send=data=>w.port.onmessage({data});
  const tick=()=>{
    const out=new Float32Array(128);
    w.process([[new Float32Array(128).fill(.25)]],[[out]]);
    return out;
  };
  return {w,send,tick};
}
test('worklet starts clean, buffers jitter, counts one event per gap and captures exact blocks',()=>{
  const {w,send,tick}=worklet();
  const input=[];
  w.port.postMessage=m=>{if(m.type==='chunk')input.push(m.pcm);};
  send({type:'config',seconds:.16,bufferSeconds:.23});
  for(let i=0;i<120;i++)tick();
  assert.equal(input.length,2);assert.equal(input[0].length,7680);
  assert.equal(input[0][7679],.25);assert.equal(w.gaps,0);
  send({type:'audio',pcm:new Float32Array(4800).fill(.5)});
  assert.equal(tick()[0],0);
  send({type:'audio',pcm:new Float32Array(7680).fill(.7)});
  assert.equal(tick()[0],.5);
  for(let i=0;i<120;i++)tick();
  assert.equal(w.gaps,1);
});
test('a full two-second RVC output no longer blocks the next packet',()=>{
  const {send,w}=worklet();send({type:'config',seconds:2,bufferSeconds:0});
  for(let i=0;i<2;i++)send({type:'audio',pcm:new Float32Array(96000)});
  assert.equal(w.dropped,0);assert.equal(w.queued,192000);
});
test('the parallel front end resamples once and carries the discontinuity and features through synthesis',async()=>{
  const features=new Float32Array(16*256).fill(.2);
  const pipe=new LivePipeline({backend:'stream'},48000,.4,'1',async(pcm,options)=>{
    assert.equal(pcm.length,BLOCK);assert.equal(options.reset,true);assert.equal(options.encoded,features);
    assert.ok(Math.abs(pcm[300]-.4)<1e-5);
    return {pcm:new Float32Array(3840).fill(.3),rate:16000,inputStats:{rms:.4},outputStats:{rms:.3,peak:.3},encoderMs:0};
  });
  const item=await pipe.prepare({pcm:new Float32Array(7680).fill(.4),reset:true},{
    async encode(pcm,reset){assert.equal(reset,true);assert.equal(pcm.length,BLOCK);return features;}
  });
  const result=await pipe.process(item);
  assert.equal(result.output.length,11520);assert.ok(Math.abs(result.output[300]-.3)<1e-5);
});

test('speech-preserving queue reports sustained overload without discarding any word',()=>{
  const q=new LiveQueue(24,true);
  for(let i=0;i<27;i++)assert.equal(q.push(i),i>=23);
  for(let i=0;i<27;i++)assert.deepEqual(q.next(),{pcm:i,reset:i===0});
  assert.equal(q.dropped,0);
});

test('worklet preserves a burst, pads the last consonant and drains below prebuffer',()=>{
  const {w,send,tick}=worklet(),events=[];
  w.port.postMessage=m=>events.push(m);
  send({type:'config',seconds:.16,bufferSeconds:.45,preserve:true});
  for(let i=0;i<61;i++)tick();
  send({type:'finish'});
  const chunks=events.filter(e=>e.type==='chunk');
  assert.equal(chunks.length,4);
  assert.equal(chunks[1].pcm[127],.25);
  assert.equal(chunks[1].pcm[128],0);
  assert.equal(events.find(e=>e.type==='mark').frame,61*128);
  assert.ok(chunks.slice(-2).every(({pcm})=>pcm.every(x=>x===0)));
  assert.equal(events.at(-1).type,'captureEnd');
  for(let i=1;i<=10;i++)send({type:'audio',pcm:new Float32Array(4800).fill(i)});
  assert.equal(w.dropped,0);assert.equal(w.queued,48000);
  assert.equal(tick()[0],1);
  for(let i=0;i<374;i++)tick();
  send({type:'audio',pcm:new Float32Array(128).fill(.375)});
  send({type:'flush'});
  assert.equal(tick()[0],.375);
  assert.equal(events.at(-1).type,'drained');
  assert.equal(w.gaps,0);
});

test('recording uses microphone frame boundaries and retains late neural output',async()=>{
  const {LiveTake}=await import('../src/live.js');
  const take=new LiveTake(4800,48000);
  assert.equal(take.append(new Float32Array(1600).fill(.125),0),false);
  take.stop(14400);
  assert.equal(take.append(new Float32Array(1920).fill(.25),1600),false);
  assert.equal(take.append(new Float32Array(3840).fill(.5),3520),true);
  const y=take.finish();
  assert.equal(y.length,3200);
  assert.equal(y[0],.25);
  assert.equal(y[1199],.25);
  assert.equal(y[1200],.5);
  assert.equal(y.at(-1),.5);
});

test('Ultra sheds work on backlog and can recover when the queue clears',async()=>{
  const steps=[];
  const pipeline=new LivePipeline({backend:'stream'},16000,.16,'4',async(pcm,opts)=>{
    steps.push(opts.steps);
    return {pcm,rate:16000,encoderMs:0,inputStats:{rms:.1},outputStats:{rms:.1,peak:.4}};
  });
  const pcm=new Float32Array(2560);
  await pipeline.process({pcm,reset:true});
  await pipeline.process({pcm},3);
  for(let i=0;i<40;i++)await pipeline.process({pcm});
  assert.deepEqual(steps.slice(0,2),[4,1]);
  assert.equal(steps.at(-1),4);
});

test('8-step ceiling ramps up through valid intermediate steps and recovers on a backlog',async()=>{
  const steps=[];
  const pipeline=new LivePipeline({backend:'stream'},16000,.16,'8',async(pcm,opts)=>{
    steps.push(opts.steps);
    return {pcm,rate:16000,encoderMs:0,inputStats:{rms:.1},outputStats:{peak:.2}};
  });
  const pcm=new Float32Array(BLOCK);
  for(let i=0;i<55;i++)await pipeline.process({pcm});
  await pipeline.process({pcm},3);
  assert.deepEqual([...new Set(steps)],[4,5,6,7,8,1]);
});
