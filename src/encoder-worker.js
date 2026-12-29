// Optional live-only front end. One request at a time preserves ASR cache order.
import {StreamModel,BLOCK} from './stream-model.js';
const encoder=new StreamModel();
self.onmessage=async({data:m})=>{
 try{
  if(m.graphs){
   await encoder.init({graphs:m.graphs,encoderOnly:true});
   await encoder.encode(new Float32Array(BLOCK));
   self.postMessage({ready:true});
   return;
  }
  if(m.reset)encoder.reset();
  const encoded=await encoder.encode(m.pcm);
  self.postMessage({encoded},[encoded.buffer]);
 }catch(e){self.postMessage({error:e.message});}
};
