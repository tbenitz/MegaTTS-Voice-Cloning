export function convertPth(blob){
 if(!blob||blob.size>100*1024*1024)return Promise.reject(Error('Choose an inference-ready RVC v2 PTH under 100 MiB'));
 return new Promise((resolve,reject)=>{const w=new Worker(new URL('./pth-worker.js',import.meta.url),{type:'module'});let timer;
 const finish=(err,value)=>{clearTimeout(timer);w.terminate();err?reject(err):resolve(value);};
 w.onmessage=({data})=>data.error?finish(Error(data.error)):finish(null,{generator:new Blob([data.bytes],{type:'application/octet-stream'}),sampleRate:data.sampleRate});
 w.onerror=e=>finish(Error(e.message||'Local converter worker failed'));
 timer=setTimeout(()=>finish(Error('Local converter timed out; check available memory')),180000);w.postMessage({blob});
 });
}
