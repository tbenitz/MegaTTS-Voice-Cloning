export function stats(samples){
 if(!samples.length) throw Error('Empty recording');
 let peak=0,sum=0,clip=0,silent=0;
 for(const x of samples){if(!Number.isFinite(x))throw Error('Non-finite samples');const a=Math.abs(x);peak=Math.max(peak,a);sum+=x*x;clip+=a>=.999;silent+=a<.0031623;}
 return {peak,rms:Math.sqrt(sum/samples.length),clippingPercent:100*clip/samples.length,quietSamplePercent:100*silent/samples.length};
}
export async function decode(file){
 const ctx=new AudioContext();
 try{
  const decoded=await ctx.decodeAudioData(await file.arrayBuffer());
  const render=new OfflineAudioContext(1,Math.max(1,Math.round(decoded.duration*24000)),24000);
  const src=render.createBufferSource();src.buffer=decoded;src.connect(render.destination);src.start();
  const mono=(await render.startRendering()).getChannelData(0);
  return {samples:mono,sourceChannels:decoded.numberOfChannels,sourceDuration:decoded.duration,rate:24000,analysis:stats(mono)};
 }finally{await ctx.close();}
}
export function wav(samples,rate=24000){
 const buffer=new ArrayBuffer(44+2*samples.length),v=new DataView(buffer);
 const txt=(o,s)=>{for(let i=0;i<s.length;i++)v.setUint8(o+i,s.charCodeAt(i));};
 txt(0,'RIFF');v.setUint32(4,buffer.byteLength-8,true);txt(8,'WAVE');txt(12,'fmt ');v.setUint32(16,16,true);v.setUint16(20,1,true);v.setUint16(22,1,true);v.setUint32(24,rate,true);v.setUint32(28,rate*2,true);v.setUint16(32,2,true);v.setUint16(34,16,true);txt(36,'data');v.setUint32(40,samples.length*2,true);
 for(let i=0;i<samples.length;i++){const x=Math.max(-1,Math.min(1,samples[i]));v.setInt16(44+i*2,Math.round(x*(x<0?32768:32767)),true);}
 return new Blob([buffer],{type:'audio/wav'});
}
