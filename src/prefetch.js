// At most one encoded block in front of synthesis. Do not enqueue a growing
// stream of messages in a Worker when the device falls behind.
export class Encoder {
 constructor(){
  this.worker=new Worker(new URL('./encoder-worker.js',import.meta.url),{type:'module'});
  this.worker.onmessage=({data})=>{
   if(!this.current)return;
   if(data.error)this.current.reject(Error(data.error));
   else this.current.resolve(data.encoded);
  };
  this.worker.onerror=e=>this.current?.reject(Error(e.message||'Speech encoder stopped'));
 }
 request(data,timeout){
  if(this.current)throw Error('Speech encoder is busy');
  return new Promise((resolve,reject)=>{
   const timer=setTimeout(()=>reject(Error('Speech encoder timed out')),timeout);
   this.current={resolve,reject,timer};this.worker.postMessage(data);
  }).finally(()=>{clearTimeout(this.current.timer);this.current=null;});
 }
 async init({asr,fbank}){await this.request({graphs:{asr,fbank}},30000);}
 encode(pcm,reset){return this.request({pcm,reset},4000);}
 close(){this.worker.terminate();this.current?.reject(Error('Speech encoder stopped'));}
}
