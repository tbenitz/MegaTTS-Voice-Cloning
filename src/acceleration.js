// Include transfers and readback in every benchmark, excluding shader startup.
export function median(times){
  const sorted=[...times].sort((a,b)=>a-b);
  const k=Math.floor(sorted.length/2);
  return (sorted[k]+sorted[sorted.length-1-k])/2;
}
export function deadline(task,ms){
  let timer;
  const timeout=new Promise((_,reject)=>{
    timer=setTimeout(()=>reject(Error('WebGPU timed out')),ms);
  });
  return Promise.race([task,timeout]).finally(()=>clearTimeout(timer));
}
export function comparable(a,b){
  if(a.length!==b.length||!a.length)return false;
  let cross=0,aa=0,bb=0;
  for(let i=0;i<a.length;i++){
    aa+=a[i]*a[i];bb+=b[i]*b[i];cross+=a[i]*b[i];
  }
  return aa>0&&bb>aa*.5&&bb<aa*2&&cross>.85*Math.sqrt(aa*bb);
}

export async function selectVocoder(gpu,blob,probes,mode){
  let keep=false;
  try{
    await deadline(gpu.init(blob,mode==='gpu'),10000);
    const timings=[];
    for(const {mel,count,wav} of probes){
      const start=performance.now();
      const result=await deadline(gpu.render(mel,count),timings.length?1500:5000);
      timings.push(performance.now()-start);
      if(!comparable(wav,result))throw Error('WebGPU audio check failed');
    }
    const cpuMs=median(probes.slice(1).map(p=>p.ms)),gpuMs=median(timings.slice(1));
    // A hop represents 120 ms. Even a preferred GPU must sustain that cadence.
    keep=gpuMs<120&&(mode==='gpu'||gpuMs<cpuMs*.95);
    const provider=keep?'WebGPU + WASM':'WASM SIMD';
    const acceleration='Vocoder test · WebGPU '+gpuMs.toFixed(1)+' ms · CPU '+cpuMs.toFixed(1)+' ms · using '+(keep?'WebGPU':'CPU')+'.';
    return {gpu:keep?gpu:null,provider,acceleration};
  }finally{
    if(!keep)gpu.close();
  }
}
