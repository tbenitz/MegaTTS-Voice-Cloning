import test from 'node:test';
import assert from 'node:assert/strict';
import {analyze,segments,resample,pitch,wav,coarsePitch} from '../src/dsp.js';
import {validateTail} from '../src/gpu-tail.js';
test('audio statistics',()=>{let x=new Float32Array(16000);x.fill(.2,4000,12000);const s=analyze(x);assert.equal(s.seconds,1);assert.ok(Math.abs(s.silence-.5)<.03);assert.equal(s.clipping,0);});
test('segmentation preserves known speech region',()=>{const x=new Float32Array(48000);x.fill(.2,16000,32000);const a=segments(x,16000,{min:.5,max:2});assert.equal(a.length,1);assert.ok(a[0][0]<16000&&a[0][1]>32000);});
test('resampling and pitch',()=>{const x=Float32Array.from({length:16000},(_,i)=>.3*Math.sin(2*Math.PI*200*i/16000));const p=pitch(x);const voiced=Array.from(p).filter(Boolean);assert.ok(voiced.length>80);assert.ok(voiced.every(x=>Math.abs(x-200)<5));assert.equal(resample(x,16000,40000).length,40000);assert.ok(coarsePitch(p).every(x=>x>=1n&&x<=255n));});
test('WAV header',async()=>{const d=new DataView(await wav(new Float32Array(160),16000).arrayBuffer());assert.equal(d.getUint32(24,true),16000);assert.equal(d.getUint32(40,true),320);});
test('rejects unsupported tail',()=>assert.throws(()=>validateTail({format:'resonance-rvc-tail-v1',channels:32,kernel:6})));
