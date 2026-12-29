import {StreamModel} from './stream-model.js';
import {features} from './training-data.js';
import {optimize} from './gpu-train.js';
import {STRENGTHS} from './profiles.js';

// Keep content, timing, diffusion noise and number of steps identical.
async function compare(model,embedding,adapter,probe){
 await model.setVoice(embedding,adapter);
 const clips=[];
 for(const strength of STRENGTHS){
  let seed=19590817;
  model.random=()=>((seed=(Math.imul(1664525,seed)+1013904223)>>>0)+.5)/4294967296;
  postMessage({status:'Rendering test phrase · '+strength+'%',fraction:.86+.06*clips.length/STRENGTHS.length});
  const {pcm}=await model.convert(probe,{steps:1,strength:strength/100});
  clips.push(pcm);
 }
 return clips;
}

self.onmessage=async({data:{graphs,embedding,chunks,updates,probe}})=>{
 const model=new StreamModel();
 try{
  let last=-1;
  postMessage({status:'Opening Fast live for training…',fraction:.12});
  await model.init({graphs,embedding,trainingOnly:!probe});
  const data=await features(model,chunks,fraction=>{
   const value=Math.floor(fraction*100);
   if(value===last)return;
   last=value;
   postMessage({status:'Analyzing speech · '+value+'%',fraction:.12+.56*fraction});
  });
  const result=await optimize(data,(status,f)=>postMessage({status,fraction:.68+.18*f}),updates);
  if(probe){
   try{result.clips=await compare(model,embedding,result.adapter,probe);}
   catch(e){result.warning=e.message;}
  }
  postMessage({result},result.clips?.map(p=>p.buffer)??[]);
 }catch(e){postMessage({error:e.message||String(e)});}
 finally{await model.dispose();}
};
