import test from 'node:test';
import assert from 'node:assert/strict';
import {StreamModel} from '../src/stream-model.js';
import {comparable,deadline,median,selectVocoder} from '../src/acceleration.js';
import {overlapAdd} from '../src/gpu-vocos.js';

test('centered inverse STFT restores each hop and handles edges',()=>{
 for(const count of [12,14]){
  const window=Float32Array.from({length:640},(_,i)=>Math.sin(Math.PI*i/640)**4);
  const frames=Float32Array.from({length:count*640},(_,i)=>window[i%640]*(Math.floor(i/640)*160+i%640));
  const wav=overlapAdd(frames,window,count);
  assert.equal(wav.length,(count-1)*160);
  assert.ok(wav.every((x,i)=>Math.abs(x-(i+320))<.001));
 }
});

test('audio comparison rejects silent, shifted, nonfinite and out-of-range outputs',()=>{
 const v=[0,.1,.2,-.1];
 assert.ok(comparable(v,[0,.099,.204,-.11]));
 for(const other of [[],[0,0,0,0],[0,1,2,-1],[0,0,.1,.2],[0,NaN,.2,-.1]])
  assert.ok(!comparable(v,other));
 assert.equal(median([500,1,3,2]),2.5);
});

test('Auto chooses a fast working vocoder and releases slow or invalid ones',async()=>{
 const wav=Float32Array.of(.12,.27,-.22);
 const probes=ms=>Array.from({length:5},()=>({wav,ms}));
 let closed=0;
 const gpu={async init(){},async render(){return wav;},close(){closed++;}};
 const fast=await selectVocoder(gpu,null,probes(100),'auto');
 assert.equal(fast.gpu,gpu);
 assert.equal(closed,0);
 const slow=await selectVocoder(gpu,null,probes(0),'auto');
 assert.equal(slow.gpu,null);
 assert.equal(closed,1);
 gpu.render=async()=>new Float32Array(3);
 await assert.rejects(selectVocoder(gpu,null,probes(100),'gpu'),/check failed/);
 assert.equal(closed,2);
 await assert.rejects(deadline(new Promise(()=>{}),1),/timed out/);
});

test('WebGPU device loss retries the very same mel on CPU, then stays on CPU',async()=>{
 const model=new StreamModel(),mel=new Float32Array(80*12);
 let closed=false,gpu=0,cpu=0,notice;
 model.onFallback=s=>notice=s;
 model.gpu={async render(x,n){gpu++;assert.equal(x,mel);assert.equal(n,12);throw Error('lost');},close(){closed=true;}};
 model.float=(data,dims)=>({data,dims});
 model.run=async(name,input)=>{
  cpu++;assert.equal(name,'vocos');assert.equal(input.mel.data,mel);
  assert.deepEqual(input.mel.dims,[1,80,12]);return {wav:[.1]};
 };
 for(let i=0;i<2;i++)assert.deepEqual(await model.render(mel,12),[.1]);
 assert.equal(gpu,1);assert.equal(cpu,2);
 assert.equal(closed,true);
 assert.match(notice,/CPU/);
 assert.equal(model.status.provider,'WASM SIMD');
});
