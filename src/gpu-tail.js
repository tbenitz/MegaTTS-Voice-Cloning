// Actual trainable final RVC Conv1d + tanh. Frozen graph produces [1,C,T].
export const WGSL=`
struct P { n:u32,c:u32,k:u32,block:u32,lr:f32,bc1:f32,bc2:f32,eps:f32 };
@group(0) @binding(0) var<uniform> p:P;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read_write> w:array<f32>;
@group(0) @binding(3) var<storage,read_write> y:array<f32>;
@group(0) @binding(4) var<storage,read> reference_signal:array<f32>;
@group(0) @binding(5) var<storage,read_write> delta:array<f32>;
@group(0) @binding(6) var<storage,read_write> losses:array<f32>;
@group(0) @binding(7) var<storage,read_write> grad:array<f32>;
@group(0) @binding(8) var<storage,read_write> m:array<f32>;
@group(0) @binding(9) var<storage,read_write> v:array<f32>;
fn inp(c:u32,t:i32)->f32 {if(t<0||t>=i32(p.n)){return 0.0;}return x[c*p.n+u32(t)];}
@compute @workgroup_size(64) fn forward(@builtin(global_invocation_id) id:vec3<u32>){
 let t=id.x;if(t>=p.n){return;}var z=w[p.c*p.k];
 for(var c=0u;c<p.c;c++){for(var j=0u;j<p.k;j++){z+=w[c*p.k+j]*inp(c,i32(t)+i32(j)-i32(p.k/2u));}}
 y[t]=tanh(z);
}
// Phase-insensitive envelope target: mean squared log-energy difference in non-overlapping windows.
@compute @workgroup_size(64) fn objective(@builtin(global_invocation_id) id:vec3<u32>){
 let a=id.x*p.block;if(a>=p.n){return;}let b=min(a+p.block,p.n);let n=f32(b-a);var e=0.0;var r=0.0;
 for(var t=a;t<b;t++){e+=y[t]*y[t];r+=reference_signal[t]*reference_signal[t];}
 e=e/n+p.eps;r=r/n+p.eps;let diff=log(e)-log(r);let windows=f32((p.n+p.block-1u)/p.block);
 losses[id.x]=diff*diff/windows;
 for(var t=a;t<b;t++){let s=y[t];delta[t]=4.0*diff*s*(1.0-s*s)/(e*n*windows);}
}
@compute @workgroup_size(64) fn backward(@builtin(global_invocation_id) id:vec3<u32>){
 let q=id.x;if(q>p.c*p.k){return;}var sum=0.0;
 for(var t=0u;t<p.n;t++){var a=1.0;if(q<p.c*p.k){a=inp(q/p.k,i32(t)+i32(q%p.k)-i32(p.k/2u));}sum+=delta[t]*a;}
 grad[q]=sum;
}
@compute @workgroup_size(64) fn adam(@builtin(global_invocation_id) id:vec3<u32>){
 let q=id.x;if(q>p.c*p.k){return;}let g=clamp(grad[q],-1.0,1.0);
 m[q]=0.9*m[q]+0.1*g;v[q]=0.999*v[q]+0.001*g*g;
 w[q]-=p.lr*(m[q]/p.bc1)/(sqrt(v[q]/p.bc2)+1e-8);
}
`;
const ceil=(x,y)=>Math.ceil(x/y);
export function validateTail(t){if(t.format!=='resonance-rvc-tail-v1'||!['v1','v2'].includes(t.rvcVersion)||![32000,40000,48000].includes(t.sampleRate)||!Number.isInteger(t.channels)||t.channels<1||t.channels>256||!Number.isInteger(t.kernel)||t.kernel<1||t.kernel>15||t.kernel%2!==1||!Array.isArray(t.weights)||t.weights.length!==t.channels*t.kernel+1||!t.weights.every(Number.isFinite))throw Error('Invalid or unsupported split RVC tail manifest');return t;}
export async function createTail(t, state=null){
 validateTail(t);if(!navigator.gpu)throw Error('WebGPU required');const adapter=await navigator.gpu.requestAdapter();if(!adapter)throw Error('No WebGPU adapter');const device=await adapter.requestDevice();let lost=false;device.lost.then(()=>lost=true);
 const usage=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST, count=t.weights.length;let step=state?.step??0;
 const buf=(n,flags=usage)=>device.createBuffer({size:Math.max(4,n*4),usage:flags});
 const w=buf(count),m=buf(count),v=buf(count),p=buf(8,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST);
 for(const [b,a] of [[w,state?.weights??t.weights],[m,state?.m??new Float32Array(count)],[v,state?.v??new Float32Array(count)]]){if(a.length!==count||!Array.from(a).every(Number.isFinite))throw Error('Invalid checkpoint shape');device.queue.writeBuffer(b,0,Float32Array.from(a));}
 const shader=device.createShaderModule({code:WGSL});const info=await shader.getCompilationInfo();if(info.messages.some(x=>x.type==='error'))throw Error(info.messages.map(x=>x.message).join('\n'));
 const pipelines={};for(const name of ['forward','objective','backward','adam'])pipelines[name]=await device.createComputePipelineAsync({layout:'auto',compute:{module:shader,entryPoint:name}});
 async function read(b,n){const staging=buf(n,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ);try{const cmd=device.createCommandEncoder();cmd.copyBufferToBuffer(b,0,staging,0,n*4);device.queue.submit([cmd.finish()]);await staging.mapAsync(GPUMapMode.READ);const data=new Float32Array(staging.getMappedRange()).slice();staging.unmap();return data;}finally{staging.destroy();}}
 async function run(hidden,n,target=null,lr=0,returnAudio=false){
 if(lost)throw Error('GPU device lost; reload checkpoint');if(hidden.length!==t.channels*n||n<1||n>t.sampleRate*4||!Number.isFinite(lr)||lr<0||lr>.01)throw Error('Invalid or oversized training window');
 if(target&&target.length!==n)throw Error('Target must align with hidden output length');
 const block=Math.max(32,Math.round(t.sampleRate*.01)),windows=ceil(n,block);
 const x=buf(hidden.length),y=buf(n),tar=buf(n),d=buf(n),l=buf(windows),g=buf(count);const tmp=[x,y,tar,d,l,g];
 try{device.queue.writeBuffer(x,0,hidden);if(target)device.queue.writeBuffer(tar,0,target);
 const next=step+1, uniform=new ArrayBuffer(32);new Uint32Array(uniform,0,4).set([n,t.channels,t.kernel,block]);new Float32Array(uniform,16,4).set([lr,1-.9**next,1-.999**next,1e-5]);device.queue.writeBuffer(p,0,uniform);
 const dispatch=(name,entries,num)=>{const pipe=pipelines[name],cmd=device.createCommandEncoder(),pass=cmd.beginComputePass();pass.setPipeline(pipe);pass.setBindGroup(0,device.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:entries.map(([binding,buffer])=>({binding,resource:{buffer}}))}));pass.dispatchWorkgroups(ceil(num,64));pass.end();device.queue.submit([cmd.finish()]);};
 const start=performance.now();dispatch('forward',[[0,p],[1,x],[2,w],[3,y]],n);
 let loss=null,gradient=null;if(target){dispatch('objective',[[0,p],[3,y],[4,tar],[5,d],[6,l]],windows);const values=await read(l,windows);loss=values.reduce((a,b)=>a+b,0);if(!Number.isFinite(loss))throw Error('Non-finite loss');
 if(lr>0){dispatch('backward',[[0,p],[1,x],[5,d],[7,g]],count);gradient=await read(g,count);if(!gradient.every(Number.isFinite))throw Error('Non-finite gradient; optimizer skipped');dispatch('adam',[[0,p],[2,w],[7,g],[8,m],[9,v]],count);await device.queue.onSubmittedWorkDone();step=next;}}
 const audio=returnAudio?await read(y,n):null;if(audio&&!audio.every(Number.isFinite))throw Error('Non-finite waveform');
 return {loss,gradient,audio,step,ms:performance.now()-start,allocatedBytes:4*(hidden.length+3*n+windows+4*count+8)};
 }finally{tmp.forEach(b=>b.destroy());}}
 return {run,async checkpoint(){return {step,weights:Array.from(await read(w,count)),m:Array.from(await read(m,count)),v:Array.from(await read(v,count))};},dispose(){[w,m,v,p].forEach(b=>b.destroy());device.destroy();}};
}
