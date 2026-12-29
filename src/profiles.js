import {validateAdapter} from './projection.js';
// MeanVC2 expects the speaker encoder's raw 256 floats, including their scale.
export const STRENGTHS=[0,25,50,75,100];
export const PROFILE_PREFIX='fast-profile:';
const FORMAT='resonance-meanvc2-v1';
const RATE=16000, WINDOW=320, BUDGET=8*RATE;

export function profile(name,embedding){
  if(typeof name!=='string'||!name.trim()||name.length>64)throw Error('Enter a voice name of up to 64 characters.');
  if(!Array.isArray(embedding)||embedding.length!==256||
    !embedding.every(x=>Number.isFinite(x)&&Math.abs(x)<100)||!embedding.some(x=>Math.abs(x)>1e-5))
    throw Error('Invalid voice profile. Try a different recording or backup.');
  return {format:FORMAT,name:name.trim(),embedding};
}

export function readProfile(data){
  if(data?.format!==FORMAT)throw Error('Choose a Fast live profile exported from Voice library.');
  const v=profile(data.name,data.embedding);
  if(data.adapter){
    v.adapter=validateAdapter(data.adapter);
    if(STRENGTHS.includes(data.calibration))v.calibration=data.calibration;
    if(Number.isInteger(data.strength)&&data.strength>=0&&data.strength<=100)v.strength=data.strength;
    const m=data.metrics;
    if(m&&['baseline','best','epoch','updates','seconds','trainFrames','testFrames'].every(k=>
        Number.isFinite(m[k])&&m[k]>0&&m[k]<=100000)&&m.best<m.baseline&&m.epoch<=m.updates){
      const {baseline,best,epoch,updates,seconds,trainFrames,testFrames}=m;
      v.metrics={baseline,best,epoch,updates,seconds,trainFrames,testFrames};
    }
  }
  return v;
}

// Score 20 ms frames by energy after DC removal. Keep a contiguous phrase,
// including natural pauses, instead of joining isolated high-energy frames.
export function phrase(samples){
  const n=Math.floor(samples.length/WINDOW);
  const power=new Float32Array(n);
  let max=0,clipped=0;
  for(let i=0;i<n;i++){
    let sum=0,sq=0;
    for(let k=i*WINDOW;k<(i+1)*WINDOW;k++){
      const x=samples[k];
      if(!Number.isFinite(x))throw Error('The recording contains invalid samples.');
      sum+=x;sq+=x*x;
      if(Math.abs(x)>=.999)clipped++;
    }
    power[i]=sq/WINDOW-(sum/WINDOW)**2;
    max=Math.max(max,power[i]);
  }
  if(clipped>samples.length*.05)throw Error('Recording is distorted. Lower the microphone gain and try again.');
  const threshold=Math.max(.001**2,max*.001);
  const active=power.map(x=>Number(x>threshold));
  const first=active.indexOf(1), last=active.lastIndexOf(1);
  if(first<0)throw Error('No usable audio. Choose a recording with clear speech.');
  const start=Math.max(0,first-5),end=Math.min(n,last+6);
  return {samples,active,start,end};
}

function best(clip,frames){
  const {active,start,end,samples}=clip;
  const width=Math.min(end-start,frames);
  let count=0,score=-1,pos=start;
  for(let i=start;i<end;i++){
    count+=active[i];
    if(i>=start+width)count-=active[i-width];
    if(i>=start+width-1&&count>score){score=count;pos=i-width+1;}
  }
  return {pcm:samples.slice(pos*WINDOW,(pos+width)*WINDOW),score};
}

export function reference(clips){
  if(!clips.length||clips.length>5)throw Error('Choose one to five recordings of the same speaker.');
  // Share the budget equally, redistributing any unused time from short clips.
  let left=BUDGET/WINDOW, voiced=0;
  const parts=[];
  const width=i=>clips[i].end-clips[i].start;
  const order=clips.map((_,i)=>i).sort((a,b)=>width(a)-width(b));
  for(const [n,i] of order.entries()){
    const piece=best(clips[i],Math.floor(left/(clips.length-n)));
    parts[i]=piece.pcm;voiced+=piece.score;left-=piece.pcm.length/WINDOW;
  }
  if(voiced<100)throw Error('Too little speech. Use at least two seconds of clear speech, ideally 5–10 seconds.');
  const pcm=new Float32Array(BUDGET-left*WINDOW);
  let pos=0,peak=0;
  for(const p of parts){pcm.set(p,pos);pos+=p.length;}
  for(const x of pcm)peak=Math.max(peak,Math.abs(x));
  if(peak<.08)for(let i=0;i<pcm.length;i++)pcm[i]*=.5/peak;
  return pcm;
}

// Choose multiple non-overlapping passages, favoring a different recording
// each round. Keep encoder calls bounded on memory-constrained devices.
export function passages(clips,limit){
  if(![1,3,6].includes(limit))throw Error('Unknown reference analysis mode.');
  if(limit===1)return [reference(clips)];
  const candidates=clips.map(clip=>{
    const {start,end}=clip;
    const count=Math.max(1,Math.ceil((end-start)*WINDOW/BUDGET));
    const parts=[];
    for(let i=0;i<count;i++){
      const lo=start+Math.floor((end-start)*i/count);
      const hi=start+Math.floor((end-start)*(i+1)/count);
      const piece=best({...clip,start:lo,end:hi},BUDGET/WINDOW);
      if(piece.score>=100)parts.push(piece);
    }
    return parts.sort((a,b)=>b.score-a.score);
  });
  const chosen=[];
  for(let round=0;round<limit&&chosen.length<limit;round++){
    const options=candidates.map(row=>row[round]).filter(Boolean).sort((a,b)=>b.score-a.score);
    for(const option of options.slice(0,limit-chosen.length))chosen.push(reference([phrase(option.pcm)]));
  }
  // Several short clips can add up to one valid reference.
  if(!chosen.length)return [reference(clips)];
  return chosen;
}

function dot(a,b){
  let value=0;
  for(let i=0;i<a.length;i++)value+=a[i]*b[i];
  return value;
}
function cosine(a,b){return dot(a,b)/Math.sqrt(dot(a,a)*dot(b,b));}

// Aggregate only consistent samples. Cosine is a heuristic for rejecting
// outliers, never a verification of speaker identity. Keep the original norm.
export function combine(vectors,anchor=null){
  if(!vectors.length)throw Error('No speaker samples.');
  for(const v of vectors)profile('sample',v);
  const support=v=>vectors.reduce((s,x)=>s+cosine(v,x),0);
  const center=anchor??vectors.reduce((best,v)=>support(v)>support(best)?v:best);
  const accepted=[];
  for(let i=0;i<vectors.length;i++){
    if(cosine(center,vectors[i])>=.45)accepted.push(i);
  }
  if(!accepted.length||(!anchor&&vectors.length>1&&accepted.length<=vectors.length/2))
    throw Error('The passages sound too different. Try cleaner recordings of one speaker without music.');
  const inputs=accepted.map(i=>vectors[i]);
  if(anchor)inputs.push(anchor);
  if(inputs.length===1)return {embedding:inputs[0],accepted};
  const sum=new Array(256).fill(0);
  let norm=0;
  for(const v of inputs){
    const length=Math.sqrt(dot(v,v));
    norm+=length;
    for(let i=0;i<256;i++)sum[i]+=v[i]/length;
  }
  const gain=norm/(inputs.length*Math.sqrt(dot(sum,sum)));
  return {embedding:sum.map(x=>x*gain),accepted};
}

export async function fromFiles(files,signal,limit=1){
  if(!files.length||files.length>5)throw Error('Choose one to five recordings of the same speaker.');
  const clips=[];
  for(const f of files){
    if(f.size>32*1024*1024)throw Error('Choose a short reference clip under 32 MB.');
    signal.throwIfAborted();
    let decoded;
    try{decoded=await new OfflineAudioContext(1,1,RATE).decodeAudioData(await f.arrayBuffer());}
    catch{throw Error('Cannot decode '+f.name+'. Try WAV, MP3 or WebM audio.');}
    signal.throwIfAborted();
    // Limit downstream memory for long recordings and multichannel sources.
    const samples=new Float32Array(Math.min(decoded.length,60*RATE));
    for(let c=0;c<decoded.numberOfChannels;c++){
      const data=decoded.getChannelData(c);
      for(let i=0;i<samples.length;i++)samples[i]+=data[i]/decoded.numberOfChannels;
    }
    clips.push(phrase(samples));
  }
  return passages(clips,limit);
}

export function closestStrength(vectors,anchor){
 if(vectors.length!==STRENGTHS.length)throw Error('Incomplete strength comparison.');
 profile('target',anchor);
 const scores=vectors.map(v=>cosine(profile('trial',v).embedding,anchor));
 return STRENGTHS[scores.indexOf(Math.max(...scores))];
}

export function extract(parts,file,signal,update,anchor,compare=false){
  signal.throwIfAborted();
  const worker=new Worker(new URL('./speaker-worker.js',import.meta.url),{type:'module'});
  let cancel;
  return new Promise((resolve,reject)=>{
    cancel=()=>reject(signal.reason);
    signal.addEventListener('abort',cancel,{once:true});
    worker.onerror=e=>reject(Error(e.message||'Speaker encoder stopped. Close other tabs and retry.'));
    worker.onmessage=({data})=>{
      if(data.status)update(data.status);
      else if(data.error)reject(Error(data.error));
      else resolve(data);
    };
    worker.postMessage({parts,file,anchor,compare},parts.map(p=>p.buffer));
  }).finally(()=>{
    signal.removeEventListener('abort',cancel);
    worker.terminate();
  });
}
