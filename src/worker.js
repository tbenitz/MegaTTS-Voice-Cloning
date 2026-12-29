import {StreamModel} from './stream-model.js';
import {RVC} from './rvc.js';
import {get,put} from './store.js';
let rvc=null,stop=false,training=false;
const reply=(id,data,transfer=[])=>postMessage({id,data},transfer);
self.onmessage=async({data:m})=>{
 try{
 if(m.type==='stop'){stop=true;return;}
 if(m.type==='init'){
   if(m.options.backend==='stream'&&rvc instanceof StreamModel){
     await rvc.setVoice(m.options.embedding,m.options.adapter);
     const status=await rvc.warmup(m.options.graphs.vocos,m.options.acceleration);
     reply(m.id,{engine:'MeanVC2',...status,reused:true});
     return;
   }
   await rvc?.dispose();
   const fast=m.options.backend==='stream';
   rvc=fast?new StreamModel():new RVC();
   const status=await rvc.init(m.options);
   if(fast){
     rvc.onFallback=message=>postMessage({event:'gpuFallback',message});
     Object.assign(status,await rvc.warmup(m.options.graphs.vocos,m.options.acceleration));
   }
   reply(m.id,status);
 }
 else if(m.type==='convert'){if(training)throw Error('Training is active');if(!rvc)throw Error('Load models first');const result=await rvc.convert(m.pcm,m.options);reply(m.id,result,[result.pcm.buffer]);}
 else if(m.type==='train'){
  if(training)throw Error('Training already active');if(!rvc?.tail)throw Error('Load split-generator models first');training=true;stop=false;const {ids,validation,epochs,lr,project,beginEpoch=0,beginBatch=0,cacheKey}=m.options;
  try{
   for(let epoch=beginEpoch;epoch<epochs&&!stop;epoch++){
    for(let batch=epoch===beginEpoch?beginBatch:0;batch<ids.length&&!stop;batch++){
     const seg=await get('segments',ids[batch]);if(!seg)throw Error('Missing training segment');
     const feat=await get('features',cacheKey+':'+seg.id)??await rvc.features(seg.pcm);
     if(!feat.id)await put('features',{...feat,id:cacheKey+':'+seg.id});
     const t=await rvc.train(seg.pcm,lr,feat);
     const state=await rvc.tail.checkpoint();
     await put('checkpoints',{id:project,created:Date.now(),epoch,batch:batch+1,state,options:m.options});
     postMessage({event:'step',epoch:epoch+1,batch:batch+1,total:ids.length,loss:t.loss,ms:t.ms,step:t.step,allocatedBytes:t.allocatedBytes});
    }
    if(stop)break;
    let loss=0;for(const id of validation){const s=await get('segments',id);loss+=(await rvc.train(s.pcm,0)).loss;}
    const state=await rvc.tail.checkpoint();await put('checkpoints',{id:project,created:Date.now(),epoch:epoch+1,batch:0,state,options:m.options,validationLoss:loss/validation.length});
    postMessage({event:'validation',epoch:epoch+1,loss:loss/validation.length});
   }
   reply(m.id,{paused:stop,state:await rvc.tail.checkpoint()});
  }finally{training=false;}
 }else if(m.type==='index'){
  if(!rvc||training)throw Error('Load models and finish training first');const list=[];let dim=0;
  for(let i=0;i<m.ids.length;i++){const s=await get('segments',m.ids[i]);const f=await rvc.features(s.pcm);dim=f.dim;const stride=Math.max(1,Math.ceil(f.n/Math.max(1,Math.floor(512/m.ids.length))));for(let j=0;j<f.n&&list.length<512;j+=stride)list.push(f.features.slice(j*dim,(j+1)*dim));postMessage({event:'index',done:i+1,total:m.ids.length});}
  const data=new Float32Array(list.length*dim);list.forEach((x,i)=>data.set(x,i*dim));reply(m.id,{dim,data},[data.buffer]);
 }else throw Error('Unknown worker command');
 }catch(e){reply(m.id,{error:String(e?.stack??e)});}
};
