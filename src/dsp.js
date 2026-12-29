// The fractional sample positions repeat every to / gcd(from, to) samples.
// Cache the same 32-tap windowed sinc across microphone and playback blocks.
const filters = new Map();
function buildPhase(weights, offset, fraction, cutoff) {
 let norm = 0;
 for (let j = 0; j < 32; j++) {
  const d = j - 15 - fraction, a = Math.PI * d * cutoff;
  const w = (Math.abs(a) < 1e-8 ? cutoff : Math.sin(a) / (Math.PI * d)) *
            (.5 + .5 * Math.cos(Math.PI * d / 16));
  weights[offset + j] = w;
  norm += w;
 }
 return norm;
}
function filterFor(from, to) {
 if (!Number.isSafeInteger(from) || !Number.isSafeInteger(to)) return null;
 let a = from, b = to;
 while (b) [a, b] = [b, a % b];
 const phases = to / a, step = from / a;
 // Keep uncommon ratios from creating a large table for a single conversion.
 if (phases > 512) return null;
 const key = step + '/' + phases;
 if (filters.has(key)) return filters.get(key);
 const weights = new Float64Array(phases * 32), norms = new Float64Array(phases);
 const cutoff = Math.min(1, to / from) * .94;
 for (let i = 0; i < phases; i++) {
  norms[i] = buildPhase(weights, i * 32, (i * step % phases) / phases, cutoff);
 }
 const filter = {weights, norms};
 if (filters.size >= 8) filters.delete(filters.keys().next().value);
 filters.set(key, filter);
 return filter;
}
export function resample(x, from, to) {
 if (from === to) return x.slice();
 if (!(from > 0 && to > 0 && Number.isFinite(from) && Number.isFinite(to))) throw Error('Invalid sample rate');
 const n = Math.max(1, Math.floor(x.length * to / from)), y = new Float32Array(n);
 const filter = filterFor(from, to), weights = filter?.weights ?? new Float64Array(32);
 const cutoff = Math.min(1, to / from) * .94;
 for (let i = 0; i < n; i++) {
  const p = i * from / to, start = Math.floor(p) - 15;
  const phase = filter ? i % filter.norms.length : 0, offset = phase * 32;
  let norm = filter ? filter.norms[phase] : buildPhase(weights, 0, p - Math.floor(p), cutoff);
  let sum = 0;
  if (start >= 0 && start + 32 <= x.length) {
   for (let j = 0; j < 32; j++) sum += x[start + j] * weights[offset + j];
  } else {
   // Renormalize truncated kernels so quiet edges and short clips retain gain.
   norm = 0;
   const end = Math.min(32, x.length - start);
   for (let j = Math.max(0, -start); j < end; j++) {
    sum += x[start + j] * weights[offset + j];
    norm += weights[offset + j];
   }
  }
  y[i] = norm ? sum / norm : 0;
 }
 return y;
}
export async function decode(file, rate=16000){
 const ctx=new AudioContext();try{const a=await ctx.decodeAudioData(await file.arrayBuffer());
 const n=Math.max(1,Math.round(a.duration*rate)), offline=new OfflineAudioContext(1,n,rate);
 const s=offline.createBufferSource();s.buffer=a;s.connect(offline.destination);s.start();
 return {pcm:(await offline.startRendering()).getChannelData(0),rate,sourceRate:a.sampleRate,channels:a.numberOfChannels,duration:a.duration};
 }finally{await ctx.close();}
}
export function analyze(x,rate=16000,thresholdDb=-42){
 if(!x.length)throw Error('Empty audio');let sq=0,peak=0,clips=0,mean=0,quiet=0;const levels=[];
 const hop=Math.round(rate*.02),threshold=10**(thresholdDb/20);
 for(let i=0;i<x.length;i+=hop){let q=0;const n=Math.min(hop,x.length-i);for(let j=0;j<n;j++){const v=x[i+j];if(!Number.isFinite(v))throw Error('Invalid audio sample');q+=v*v;sq+=v*v;mean+=v;peak=Math.max(peak,Math.abs(v));if(Math.abs(v)>=.999)clips++;}
 const rms=Math.sqrt(q/n);levels.push(rms);if(rms<threshold)quiet+=n;}
 levels.sort((a,b)=>a-b);const db=v=>20*Math.log10(Math.max(v,1e-8));
 return {seconds:x.length/rate,usableSeconds:(x.length-quiet)/rate,peak,rms:Math.sqrt(sq/x.length),dc:mean/x.length,silence:quiet/x.length,clipping:clips/x.length,noiseFloorDb:db(levels[Math.floor(levels.length*.1)]),dynamicRangeDb:db(levels[Math.floor((levels.length-1)*.95)])-db(levels[Math.floor((levels.length-1)*.1)])};
}
export function segments(x,rate,{min=.5,max=3,thresholdDb=-42,silence=.15,padding=.04}={}){
 if(min<=0||max<min||silence<0)throw Error('Invalid segmentation settings');
 const threshold=10**(thresholdDb/20), hop=Math.round(rate*.02), starts=[];let first=-1,last=-1;
 for(let i=0;i<x.length;i+=hop){const end=Math.min(i+hop,x.length);let s=0;for(let j=i;j<end;j++)s+=x[j]*x[j];
 const voiced=Math.sqrt(s/(end-i))>=threshold;
 if(voiced){if(first<0)first=i;last=end;}if(first>=0&&((!voiced&&i-last>=silence*rate)||end-first>=max*rate||end===x.length)){
 const a=Math.max(0,first-Math.round(padding*rate)),b=Math.min(x.length,Math.max(last,a)+Math.round(padding*rate));
 if(b-a>=min*rate)starts.push([a,b]);first=-1;last=-1;}}
 return starts;
}
export function normalize(x){const a=analyze(x);const y=new Float32Array(x.length);let peak=0;for(let i=0;i<x.length;i++){y[i]=x[i]-a.dc;peak=Math.max(peak,Math.abs(y[i]));} const gain=Math.min(5,.9/Math.max(peak,1e-6));for(let i=0;i<y.length;i++)y[i]*=gain;return y;}
export function pitch(x,rate=16000){
 // Normalized autocorrelation, non-neural fallback explicitly labeled.
 const f=new Float32Array(Math.floor(x.length/160)), lo=Math.floor(rate/1000),hi=Math.floor(rate/65);
 for(let t=0;t<f.length;t++){const center=t*160+80,start=Math.max(0,center-320),end=Math.min(x.length,center+320);let energy=0;
 for(let i=start;i<end;i++)energy+=x[i]*x[i];if(energy/Math.max(1,end-start)<1e-5)continue;
 let best=0,lag=0,prev=0,prev2=0;
 for(let k=lo;k<=hi;k++){let xy=0,xx=0,yy=0;for(let i=start;i<end-k;i+=2){const a=x[i],b=x[i+k];xy+=a*b;xx+=a*a;yy+=b*b;}
 const c=xy/Math.sqrt(xx*yy+1e-12);if(k>lo+1&&prev>prev2&&prev>=c&&prev>.64&&prev>best+.035){best=prev;lag=k-1;}prev2=prev;prev=c;}
 if(lag)f[t]=rate/lag;
 }return f;
}
export function coarsePitch(f){const min=1127*Math.log1p(50/700),max=1127*Math.log1p(1100/700);return BigInt64Array.from(f,v=>BigInt(Math.round(Math.min(255,Math.max(1,(1127*Math.log1p(v/700)-min)*254/(max-min)+1)))));}
export function wav(x,rate){const b=new ArrayBuffer(44+x.length*2),v=new DataView(b);for(const [p,s] of [[0,'RIFF'],[8,'WAVE'],[12,'fmt '],[36,'data']])for(let i=0;i<s.length;i++)v.setUint8(p+i,s.charCodeAt(i));v.setUint32(4,b.byteLength-8,true);v.setUint32(16,16,true);v.setUint16(20,1,true);v.setUint16(22,1,true);v.setUint32(24,rate,true);v.setUint32(28,rate*2,true);v.setUint16(32,2,true);v.setUint16(34,16,true);v.setUint32(40,2*x.length,true);for(let i=0;i<x.length;i++)v.setInt16(44+2*i,Math.round(Math.max(-1,Math.min(1,x[i]))*32767),true);return new Blob([b],{type:'audio/wav'});}
export function concat(parts){const out=new Float32Array(parts.reduce((n,p)=>n+p.length,0));let i=0;for(const p of parts){out.set(p,i);i+=p.length;}return out;}
export async function hash(blob){return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',await blob.arrayBuffer())),n=>n.toString(16).padStart(2,'0')).join('');}
