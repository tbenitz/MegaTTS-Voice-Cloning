// This worker owns the large one-time model and is terminated after each job.
// Its only network input is a pinned, public ONNX file.
import {speakerAsset as asset} from './stream-assets.js';
import {downloadAsset} from './model-assets.js';
import {get,put} from './store.js';
import {combine,closestStrength} from './profiles.js';
import {hash} from './dsp.js';

const update=status=>postMessage({status});
async function load(file){
  const id='asset:'+asset.sha256;
  if(!file){
    const saved=await get('settings',id);
    if(saved?.blob?.size===asset.bytes)return {blob:saved.blob,cached:true};
    update('Downloading the speaker model for the first time…');
    let last=0;
    try{
      file=await downloadAsset(asset,undefined,(n,total)=>{
        if(n<total&&performance.now()-last<150)return;
        last=performance.now();
        update(n===total?'Verifying the speaker model…':'Downloading speaker model · '+(n/1e6).toFixed(1)+' / 387 MB');
      });
    }catch(e){throw Error(e.message+'. Try again or choose the speaker model manually below.');}
  }else{
    update('Verifying the selected speaker model…');
    if(file.size!==asset.bytes||await hash(file)!==asset.sha256)throw Error('Incorrect speaker model. Use the linked speaker.int8.onnx file.');
  }
  try{await put('settings',{id,blob:file});return {blob:file,cached:true};}
  catch{return {blob:file,cached:false};}
}

self.onmessage=async({data:{parts,file,anchor,compare}})=>{
  try{
    const {blob,cached}=await load(file);
    update('Opening speaker model on this device…');
    const ort=await import('../runtime/ort.wasm.min.mjs');
    ort.env.wasm.numThreads=1;
    ort.env.wasm.wasmPaths=new URL('../runtime/',import.meta.url).href;
    const session=await ort.InferenceSession.create(new Uint8Array(await blob.arrayBuffer()),{executionProviders:['wasm']});
    const vectors=[];
    for(const [i,pcm] of parts.entries()){
      update('Analyzing passage '+(i+1)+' of '+parts.length+' · '+(pcm.length/16000).toFixed(1)+' seconds…');
      const wav=new ort.Tensor('float32',pcm,[1,pcm.length]);
      const {embedding}=await session.run({wav});
      vectors.push(Array.from(embedding.data));
      embedding.dispose();wav.dispose();
    }
    if(compare){
      postMessage({calibration:closestStrength(vectors,anchor)});
      return;
    }
    const {embedding,accepted}=combine(vectors,anchor);
    const seconds=accepted.reduce((s,i)=>s+parts[i].length/16000,0);
    postMessage({embedding,cached,seconds,used:accepted.length,total:parts.length});
  }catch(e){postMessage({error:e.message||String(e)});}
};
