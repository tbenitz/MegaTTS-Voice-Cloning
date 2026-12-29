import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {StreamModel,BLOCK} from '../dist/src/stream-model.js';
import {presets} from '../dist/src/english-presets.js';
import {graphs} from '../dist/src/stream-assets.js';

test('production WASM graphs run continuously for both English profiles',async()=>{
  const pack={},model=new StreamModel();
  for(const [name,[file]] of Object.entries(graphs))
    pack[name]=new Blob([await readFile('dist/models/stream/'+file)]);
  const input=Float32Array.from({length:BLOCK},(_,i)=>.16*Math.sin(i*Math.PI/50)+.08*Math.sin(i*Math.PI/25));
  try{
    await model.init({graphs:pack,embedding:presets.en_m.embedding});
    for(const preset of Object.values(presets)){
      await model.setVoice(preset.embedding);
      let peak=0,samples=0;
      for(let i=0;i<10;i++){
        const out=await model.convert(input,{stream:true,steps:i<5?1:2});
        peak=Math.max(peak,out.outputStats.peak);
        samples+=out.pcm.length;
        assert.ok(out.pcm.every(Number.isFinite));
        assert.ok(model.kv[0].length<=36*128);
      }
      // 160 frames less 4 lookahead frames produce 13 hops. The first hop holds back 20 ms.
      assert.equal(samples,13*1920-320);
      assert.ok(peak>.001);
      const clip=await model.convert(input);
      assert.equal(clip.pcm.length,input.length);
      assert.ok(clip.outputStats.peak>.001);
      const silence=await model.convert(new Float32Array(BLOCK));
      assert.ok(silence.pcm.every(x=>x===0));
    }
  }finally{await model.dispose();}
});

test('Studio loads full precision graphs and runs four synthesis steps',async()=>{
  const {studioGraphs}=await import('../dist/src/stream-assets.js');
  const {catalog}=await import('../dist/src/catalog.js');
  const pack={},model=new StreamModel();
  for(const [name,[file]] of Object.entries(studioGraphs))
    pack[name]=new Blob([await readFile('dist/models/stream/'+file)]);
  try{
    await model.init({graphs:pack,embedding:catalog.ike.embedding,adapter:catalog.ike.adapter});
    const speech=Float32Array.from({length:2*BLOCK},(_,i)=>.20*Math.sin(i*Math.PI/60));
    const clip=await model.convert(speech,{steps:4});
    assert.equal(clip.pcm.length,speech.length);
    assert.ok(clip.outputStats.peak>.001&&clip.outputStats.peak<=1);
    await assert.rejects(model.convert(speech,{steps:9}),/Invalid flow/);
  }finally{await model.dispose();}
});

test('trained profiles run on Compact including higher step counts and clear on voice change',async()=>{
 const {catalog}=await import('../dist/src/catalog.js');
 const model=new StreamModel(),pack={};
 for(const [name,[file]] of Object.entries(graphs))
  pack[name]=new Blob([await readFile('dist/models/stream/'+file)]);
 const input=Float32Array.from({length:BLOCK},(_,i)=>.16*Math.sin(i*Math.PI/50));
 try{
  await model.init({graphs:pack,embedding:catalog.queen.embedding,adapter:catalog.queen.adapter});
  for(const [i,v] of Object.values(catalog).filter(v=>v.synthetic).entries()){
   await model.setVoice(v.embedding,v.adapter);
   assert.equal(!!model.weights,!!v.adapter);
   const r=await model.convert(input,{stream:true,steps:[8,6,2,1][i]??1});
   assert.ok(r.pcm.every(Number.isFinite)&&r.outputStats.peak>0);
  }
  await model.setVoice(catalog.en_f.embedding);
  assert.equal(model.weights,null);
 }finally{await model.dispose();}
});
