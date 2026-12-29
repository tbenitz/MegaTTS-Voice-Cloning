// Match MeanVC2's preConfiged16K_10ms analysis. Offline only.
const N=1024, RATE=16000, HOP=160, CHANNELS=80;
const reverse=new Uint16Array(N);
const cosine=new Float32Array(N/2),sine=new Float32Array(N/2);
for(let i=0;i<N;i++){
 reverse[i]=(reverse[i>>1]>>1)|((i&1)<<9);
 if(i<N/2){cosine[i]=Math.cos(2*Math.PI*i/N);sine[i]=-Math.sin(2*Math.PI*i/N);}
}
const win=Float32Array.from({length:640},(_,i)=>.5-.5*Math.cos(2*Math.PI*i/640));
// Slaney mel scale and area normalization.
const logStep=Math.log(6.4)/27;
const edges=Array.from({length:82},(_,i)=>{
 const m=i*(15+Math.log(8)/logStep)/81;
 return m<15?m*200/3:1000*Math.exp((m-15)*logStep);
});
const filters=Array.from({length:CHANNELS},(_,i)=>{
 const [a,b,c]=edges.slice(i,i+3),weights=[];
 for(let k=Math.ceil(a*N/RATE);k<=c*N/RATE;k++){
  const hz=k*RATE/N;
  weights.push([k,Math.max(0,Math.min((hz-a)/(b-a),(c-hz)/(c-b)))*2/(c-a)]);
 }
 return weights;
});

export function melAnalyzer(){
 const re=new Float32Array(N),im=new Float32Array(N);
 return (audio,center,target)=>{
  re.fill(0);im.fill(0);
  for(let i=0;i<640;i++)re[reverse[i]]=(audio[center+i-320]??0)*win[i];
  for(let size=2;size<=N;size*=2){
   const half=size>>1;
   for(let k=0;k<N;k+=size)for(let i=0;i<half;i++){
    const a=k+i,b=a+half,t=i*N/size;
    const r=re[b]*cosine[t]-im[b]*sine[t],v=re[b]*sine[t]+im[b]*cosine[t];
    re[b]=re[a]-r;im[b]=im[a]-v;re[a]+=r;im[a]+=v;
   }
  }
  for(let k=0;k<=512;k++)re[k]=Math.sqrt(re[k]*re[k]+im[k]*im[k]);
  for(let j=0;j<80;j++){
   let mag=0;
   for(const [k,w] of filters[j])mag+=re[k]*w;
   target[j]=Math.min(1,Math.max(-1,2*(20*Math.log10(Math.max(1e-8,mag))+95)/115-1));
  }
 };
}

export const STRIDE=608; // hidden[512], bias, target residual[80], alignment
export const LIMIT=600*RATE;

export async function trainingFiles(files,signal,update){
 if(!files.length)throw Error('Select recordings of one speaker.');
 const chunks=[];
 let seconds=0;
 for(const [i,file] of files.entries()){
  signal.throwIfAborted();
  if(file.size>160*1024*1024)throw Error('Split recordings larger than 160 MB into shorter files.');
  update('Reading recording '+(i+1)+' of '+files.length+'…');
  let decoded;
  try{decoded=await new OfflineAudioContext(1,1,RATE).decodeAudioData(await file.arrayBuffer());}
  catch{throw Error('Cannot decode '+file.name+'. Try WAV or MP3.');}
  signal.throwIfAborted();
  const length=Math.min(decoded.length,LIMIT-seconds);
  const audio=new Float32Array(length);
  for(let c=0;c<decoded.numberOfChannels;c++){
   const data=decoded.getChannelData(c);
   for(let j=0;j<length;j++)audio[j]+=data[j]/decoded.numberOfChannels;
  }
  seconds+=length;
  // Split within each file so validation never shares a recurrent context.
  for(let start=0;start<length;start+=8*RATE){
   const x=audio.slice(start,start+8*RATE);
   if(x.length<1.5*RATE)continue;
   let power=0,peak=0,clips=0,mean=0;
   for(const v of x){power+=v*v;mean+=v;peak=Math.max(peak,Math.abs(v));if(Math.abs(v)>.999)clips++;}
   mean/=x.length;
   const rms=Math.sqrt(power/x.length-mean**2);
   if(!(rms>.002)||clips>x.length*.03||!Number.isFinite(peak))continue;
   const gain=Math.min(.95/peak,.085/rms,10);
   for(let j=0;j<x.length;j++)x[j]=(x[j]-mean)*gain;
   chunks.push(x);
  }
  if(seconds>=LIMIT)break;
 }
 const usable=chunks.reduce((sum,x)=>sum+x.length,0);
 if(usable<RATE*30||chunks.length<4)throw Error('Training needs 30 seconds of usable speech or more. Use a quick profile for shorter clips.');
 return {chunks,seconds:usable/RATE};
}

export function partition(chunks){
 const train=[],validation=[];
 for(const [i,x] of chunks.entries())(i%6===3?validation:train).push(x);
 return {train,validation};
}

export function references(chunks){
 // Draw across the full session, never from validation audio.
 const {train}=partition(chunks);
 const count=Math.min(4,train.length);
 return Array.from({length:count},(_,i)=>train[Math.floor((i+.5)*train.length/count)].slice());
}

export async function features(model,chunks,progress){
 const analyze=melAnalyzer(),gt=new Float32Array(80);
 const total=chunks.reduce((s,p)=>s+p.length,0);
 let done=0;
 let gates;
 async function collect(list,test=false){
  // One training example every 40 ms. Include the entire timeline.
  const max=list.reduce((s,p)=>s+Math.ceil(p.length/640),0);
  const rows=new Float32Array(max*STRIDE);
  if(test)gates=new Float32Array(max*80);
  let n=0;
  for(const audio of list){
   model.reset();
   let frame=0;
   model.collect=(pred,h)=>{
    for(let i=0;i<12;i++,frame++){
     const center=(frame-5)*HOP;
     if(frame%4||center<1600||center+480>=audio.length)continue;
     let energy=0;
     for(let j=center-240;j<center+240;j++)energy+=audio[j]**2;
     if(energy/480<.000016)continue;
     analyze(audio,center,gt);
     const base=STRIDE*n++;
     if(test)for(let j=0;j<80;j++)gates[(n-1)*80+j]=Math.min(1,Math.max(0,(pred[i*80+j]+1)*5));
     rows.set(h.subarray(i*512,i*512+512),base);
     rows[base+512]=1;
     // Remove loudness differences so the adapter learns spectral shape.
     let diff=0;
     for(let j=0;j<80;j++)diff+=gt[j]-pred[i*80+j];
     for(let j=0;j<80;j++)rows[base+513+j]=gt[j]-pred[i*80+j]-diff/80;
    }
   };
   const block=new Float32Array(2560);
   for(let p=0;p<audio.length+2560;p+=2560){
    block.fill(0);block.set(audio.subarray(p,p+2560));
    await model.step(block,1);
    progress(Math.min(done+p,audio.length+done)/total);
   }
   done+=audio.length;
  }
  model.collect=null;
  if(n<20)throw Error('Too little clear speech in the training or validation passages.');
  return rows.subarray(0,n*STRIDE);
 }
 const {train,validation}=partition(chunks);
 return {training:await collect(train),validation:await collect(validation,true),gates};
}

export function fitVoice(input,signal,progress){
 signal.throwIfAborted();
 const worker=new Worker(new URL('./train-worker.js',import.meta.url),{type:'module'});
 let cancel;
 return new Promise((resolve,reject)=>{
  cancel=()=>reject(signal.reason);
  signal.addEventListener('abort',cancel,{once:true});
  worker.onerror=e=>reject(Error(e.message||'Training stopped. Close other tabs and retry.'));
  worker.onmessage=({data})=>{
   if(data.status)progress(data.status,data.fraction);
   else if(data.error)reject(Error(data.error));
   else resolve(data.result);
  };
  worker.postMessage(input,input.chunks.map(x=>x.buffer));
 }).finally(()=>{
  signal.removeEventListener('abort',cancel);
  worker.terminate();
 });
}
