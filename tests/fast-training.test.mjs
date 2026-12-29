import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {correctMel,validateAdapter,WEIGHTS} from '../src/projection.js';
import {profile,readProfile} from '../src/profiles.js';
import {catalog} from '../src/catalog.js';
import {RVC_IDS} from '../src/model-assets.js';
import {melAnalyzer,partition,references,STRIDE,trainingFiles} from '../src/training-data.js';
import {standardize,loss} from '../src/gpu-train.js';

test('trained profiles round trip separately from old profiles and reject invalid weights',()=>{
 const original=profile('Voice',Array(256).fill(.2));
 const a={version:'meanvc2-projection-v1',weights:new Array(WEIGHTS).fill(.001)};
 const metrics={baseline:.06,best:.05,epoch:4,updates:16,trainFrames:400,testFrames:42,seconds:32};
 const saved={...original,adapter:a,metrics};
 assert.deepEqual(readProfile(JSON.parse(JSON.stringify(saved))),saved);
 assert.deepEqual(readProfile(original),original);
 for(const bad of [{...a,version:'other'},{...a,weights:[1]}, {...a,weights:Array(WEIGHTS).fill(0)},
    {...a,weights:a.weights.with(1,NaN)},{...a,weights:a.weights.with(5,11)}])
  assert.throws(()=>readProfile({...saved,adapter:bad}),/weights/);
});

test('training, reference and validation sets remain separate',()=>{
 const chunks=Array.from({length:75},(_,i)=>Float32Array.of(i));
 const {train,validation}=partition(chunks);
 assert.equal(validation.length,12);
 assert.equal(train.length,63);
 assert.equal(references(chunks).length,4);
 assert.ok(references(chunks).every(([v])=>v%6!==3));
 assert.ok(validation.every(a=>!train.includes(a)));
});

test('audio loader handles ten minutes, caps excess and rejects silence',async t=>{
 const speech=Float32Array.from({length:16000*8},(_,i)=>.13*Math.sin(i*.06));
 const signal=new AbortController().signal;
 const file={size:10,arrayBuffer:async()=>speech};
 globalThis.OfflineAudioContext=class{
  decodeAudioData(pcm){return {length:pcm.length,numberOfChannels:1,getChannelData:()=>pcm};}
 };
 t.after(()=>delete globalThis.OfflineAudioContext);
 const result=await trainingFiles(Array(76).fill(file),signal,()=>{});
 assert.equal(result.seconds,600);
 assert.equal(result.chunks.length,75);
 speech.fill(0);
 await assert.rejects(trainingFiles(Array(4).fill(file),signal,()=>{}),/30 seconds/);
});

test('mel analysis separates a tone from the noise floor',()=>{
 const analyze=melAnalyzer(),frame=new Float32Array(80);
 analyze(new Float32Array(640),320,frame);
 assert.ok(frame.every(x=>x===-1));
 analyze(Float32Array.from({length:640},(_,i)=>.15*Math.sin(2*Math.PI*i*440/16000)),320,frame);
 const bin=frame.indexOf(Math.max(...frame));
 assert.ok(bin>=9&&bin<=13);
 assert.ok(frame[bin]>0&&frame[bin]>frame[bin+20]);
});

test('folded weights match normalized prediction and the bounded inference path',()=>{
 const x=new Float32Array(STRIDE*2);
 x[0]=2;x[STRIDE]=6;
 const fold=standardize(x);
 assert.equal(x[0],-1);assert.equal(x[STRIDE],1);
 const w=new Float32Array(WEIGHTS);
 w[0]=.04;w[1]=.5;
 const fitted=fold(w),target=new Float32Array(STRIDE);
 target[0]=6;target[512]=1;target[513]=.04;target[514]=.14;
 assert.ok(loss(target,fitted)<1e-14);
 const original=new Float32Array(80);
 correctMel(original,target,fitted,0,1);
 assert.ok(original.every(v=>v===0));
 correctMel(original,target,fitted,1,1);
 assert.ok(Math.abs(original[0]-.04)<1e-6&&Math.abs(original[1]-.14)<1e-6);
 original.fill(-1);correctMel(original,target,fitted,1,1);
 assert.ok(original.every(v=>v===-1));
});

test('all RVC options have Fast live equivalents and the UI has just three pages',()=>{
 assert.equal(new Set(RVC_IDS).size,10);
 const script=readFileSync('tools/export_english.py','utf8');
 for(const id of RVC_IDS){
  assert.ok(catalog[id]);
  assert.ok(script.includes('"'+id+'": ('));
 }
 const html=readFileSync('index.html','utf8');
 const ids=[...html.matchAll(/ id="([^"]+)"/g)].map(m=>m[1]);
 assert.equal(new Set(ids).size,ids.length);
 assert.deepEqual([...html.matchAll(/data-page="([^"]+)"/g)].map(m=>m[1]),['live','voices','help']);
 for(const match of readFileSync('src/main.js','utf8').matchAll(/(?:\$|on|val|num)\('([\w-]+)'[,)]/g)){
  if(match[0].startsWith('on(')&&!match[0].endsWith(','))continue;
  assert.ok(ids.includes(match[1]),match[1]);
 }
});

test('four trained synthetic presets load distinct validated projection weights',()=>{
 const trained=Object.values(catalog).filter(v=>v.adapter);
 assert.equal(trained.length,4);
 assert.equal(new Set(trained.map(v=>v.adapter.weights)).size,4);
 for(const v of trained){
  assert.ok(v.synthetic);
  assert.equal(validateAdapter(v.adapter).weights.length,41040);
 }
});

test('speaker comparison can select an intermediate strength or leave the original profile active',async()=>{
 const {closestStrength}=await import('../src/profiles.js');
 const target=Array(256).fill(.1);
 const other=Array.from(target,(x,i)=>i%2?-x:x);
 const variants=[other,other,target,other,other];
 assert.equal(closestStrength(variants,target),50);
 assert.equal(closestStrength([target,...variants.slice(0,4)],target),0);
 assert.throws(()=>closestStrength([],target));
 assert.throws(()=>closestStrength([target,target,target,target,[NaN]],target));
 const v={...profile('Voice',target),adapter:{version:'meanvc2-projection-v1',weights:new Array(WEIGHTS).fill(.001)},
  calibration:0,strength:35};
 assert.deepEqual(readProfile(v),v);
 assert.equal(readProfile({...v,calibration:88}).calibration,undefined);
 assert.equal(readProfile({...v,strength:-1}).strength,undefined);
});
