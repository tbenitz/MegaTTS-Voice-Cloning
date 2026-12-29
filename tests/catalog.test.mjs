import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {catalog,matches} from '../src/catalog.js';
import {graphs,studioGraphs} from '../src/stream-assets.js';

test('English profiles have distinct vectors and traceable reference clips',()=>{
 const records=JSON.parse(readFileSync('tools/english-sources.json','utf8'));
 const rows=Object.values(catalog);
 assert.equal(rows.length,197);
 assert.equal(records.length,186);
 assert.equal(new Set(rows.map(v=>Array.from(v.embedding).join(','))).size,rows.length);
 for(const [id,v] of Object.entries(catalog)){
  assert.equal(v.embedding.length,256);
  assert.ok(v.embedding.every(Number.isFinite));
  if(v.synthetic)continue;
  if(id.startsWith('en_'))continue;
  const recording=records.find(r=>r.id===id);
  assert.equal(recording.gender,v.gender==='Unspecified'?'':v.gender[0]);
  assert.equal(recording.accent,v.group);
  assert.match(recording.sha,/^[a-f0-9]{64}$/);
 }
 assert.equal(matches('','LibriSpeech').length,80);
 assert.ok(matches('Female','American').length>5);
 assert.ok(matches('Male','Scottish').every(([,v])=>v.gender==='Male'&&v.group==='Scottish'));
});

test('Studio shares preprocessing and speaker models with Compact',()=>{
 for(const key of ['fbank','gtm'])assert.equal(studioGraphs[key],graphs[key]);
 for(const key of ['asr','dit','vocos']){
  assert.notEqual(studioGraphs[key][2],graphs[key][2]);
  assert.ok(studioGraphs[key][1]>graphs[key][1]);
 }
});
