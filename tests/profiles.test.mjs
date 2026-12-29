import test from 'node:test';
import assert from 'node:assert/strict';
import {profile,readProfile,phrase,reference} from '../src/profiles.js';
import {presets} from '../src/english-presets.js';

const tone=(seconds,volume=.15)=>Float32Array.from({length:seconds*16000},(_,i)=>volume*Math.sin(i*.07));

test('reference selection trims dead air and bounds the encoder input',()=>{
 const speech=new Float32Array(20*16000);
 speech.set(tone(4),12*16000);
 const clip=reference([phrase(speech)]);
 assert.equal(clip.length,16000*4.2);
 assert.deepEqual(clip.slice(1600,-1600),tone(4));
 assert.equal(reference([phrase(tone(18))]).length,8*16000);
});

test('short references combine and long references share the available time',()=>{
 const short=phrase(tone(1)),long=phrase(tone(10,.3));
 assert.equal(reference([short,short]).length,2*16000);
 const audio=reference([long,short,long]);
 assert.equal(audio.length,8*16000);
 assert.deepEqual(audio.slice(56000,72000),tone(1));
 assert.throws(()=>reference(Array(6).fill(short)),/five/);
});

test('silent, corrupted, DC-only, clipped and insufficient references are rejected locally',()=>{
 assert.throws(()=>phrase(tone(4,0)),/No usable/);
 assert.throws(()=>phrase(tone(4).fill(.2)),/No usable/);
 assert.throws(()=>phrase(tone(4).fill(Infinity)),/invalid/);
 assert.throws(()=>phrase(tone(4,1.2)),/distorted/);
 assert.throws(()=>reference([phrase(tone(1))]),/Too little/);
 assert.throws(()=>reference([]),/Choose/);
});

test('Fast live backup preserves the exact vector but cannot choose storage keys',()=>{
 const v=profile('  My name ',presets.en_f.embedding);
 const imported=readProfile(JSON.parse(JSON.stringify({...v,id:'asset:abc',created:123,pcm:[1]})));
 assert.deepEqual(imported,v);
 assert.equal(imported.name,'My name');
 assert.throws(()=>readProfile({...v,format:'resonance-voice-v1'}));
 for(const embedding of [[1],Array(256).fill(0),Array(256).fill('0'),Array(256).fill(Infinity),Array(256).fill(1e50)])
   assert.throws(()=>readProfile({...v,embedding}),/Invalid/);
 assert.throws(()=>profile('  ',presets.en_f.embedding));
});

test('detailed and thorough analysis draw independent sections from a long reference',async()=>{
 const {passages}=await import('../src/profiles.js');
 const long=phrase(tone(48));
 assert.equal(passages([long],1)[0].length,8*16000);
 assert.equal(passages([long],3).length,3);
 assert.equal(passages([long],6).length,6);
 assert.equal(passages([phrase(tone(1)),phrase(tone(1))],3)[0].length,2*16000);
});

test('a consistent voice outweighs an outlier and refinement preserves original profile',async()=>{
 const {combine}=await import('../src/profiles.js');
 const base=presets.en_m.embedding, other=presets.en_f.embedding;
 const copy=[...base];
 const variant=base.map((x,i)=>x+.01*Math.sin(i));
 const result=combine([base,other,variant]);
 assert.deepEqual(result.accepted,[0,2]);
 assert.ok(result.embedding.every(Number.isFinite));
 assert.throws(()=>combine([base,other]),/too different/);
 assert.throws(()=>combine([other],base),/too different/);
 const updated=combine([variant],base);
 assert.notDeepEqual(updated.embedding,base);
 assert.deepEqual(base,copy);
});
