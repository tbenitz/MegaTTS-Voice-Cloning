import {StreamModel} from './stream-model.js';
import {features} from './training-data.js';
import {optimize} from './gpu-train.js';

self.onmessage=async({data:{graphs,embedding,chunks,updates}})=>{
 try{
  const model=new StreamModel();
  let data,last=-1;
  try{
   postMessage({status:'Opening Fast live for training…',fraction:.12});
   await model.init({graphs,embedding,trainingOnly:true});
   data=await features(model,chunks,fraction=>{
    const value=Math.floor(fraction*100);
    if(value===last)return;
    last=value;
    postMessage({status:'Analyzing speech · '+value+'%',fraction:.12+.64*fraction});
   });
  }finally{await model.dispose();}
  const result=await optimize(data,(status,f)=>postMessage({status,fraction:.76+.24*f}),updates);
  postMessage({result});
 }catch(e){postMessage({error:e.message||String(e)});}
};
