// Full-batch ridge-regularized least squares on the DiT output layer.
// Each row contains 512 centered hidden channels, a bias, and 80 residuals.
// Compute X'X and X'Y once, then run Adam updates entirely on the GPU.
import {STRIDE} from './training-data.js';
import {WEIGHTS} from './projection.js';

const moments=`
@group(0) @binding(0) var<storage,read> rows:array<f32>;
@group(0) @binding(1) var<storage,read_write> stats:array<f32>;
@group(0) @binding(2) var<uniform> span:vec4u;
var<workgroup> a:array<f32,256>;
var<workgroup> b:array<f32,256>;
@compute @workgroup_size(16,16)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_id) p:vec3u){
 let row=16u*g.y+p.y;
 let col=16u*g.x+p.x;
 let idx=16u*p.y+p.x;
 var sum=0.0;
 for(var start=span.x;start<span.y;start+=16u){
  let base=(start+p.y)*608u;
  a[idx]=rows[base+g.y*16u+p.x];
  b[idx]=rows[base+col];
  workgroupBarrier();
  for(var i=0u;i<16u;i++){sum+=a[i*16u+p.y]*b[i*16u+p.x];}
  workgroupBarrier();
 }
 if(row<513u){stats[row*608u+col]+=sum/f32(span.z);}
}`;

const adam=`
@group(0) @binding(0) var<storage,read> stats:array<f32>;
@group(0) @binding(1) var<storage,read> current:array<f32>;
@group(0) @binding(2) var<storage,read_write> next:array<f32>;
@group(0) @binding(3) var<storage,read_write> state:array<vec2f>;
@group(0) @binding(4) var<uniform> params:vec4f;
@compute @workgroup_size(16,8)
fn main(@builtin(global_invocation_id) pos:vec3u){
 if(pos.y>=513u){return;}
 let i=pos.y*80u+pos.x;
 let base=pos.y*608u;
 var grad=-stats[base+513u+pos.x];
 for(var j=0u;j<513u;j++){grad+=stats[base+j]*current[j*80u+pos.x];}
 if(pos.y<512u){grad+=params.w*current[i];}
 let mv=state[i]*vec2f(0.9,0.999)+vec2f(0.1*grad,0.001*grad*grad);
 state[i]=mv;
 next[i]=current[i]-params.x*(mv.x/params.y)/(sqrt(mv.y/params.z)+1e-8);
}`;

export function standardize(rows){
 const count=rows.length/STRIDE,mean=new Float64Array(512),scale=new Float64Array(512);
 for(let k=0;k<rows.length;k+=STRIDE)for(let i=0;i<512;i++){
  const x=rows[k+i];mean[i]+=x;scale[i]+=x*x;
 }
 for(let i=0;i<512;i++){
  mean[i]/=count;scale[i]=1/Math.sqrt(Math.max(.0001,scale[i]/count-mean[i]*mean[i]));
 }
 for(let k=0;k<rows.length;k+=STRIDE)for(let i=0;i<512;i++)
   rows[k+i]=(rows[k+i]-mean[i])*scale[i];
 // Fold the input transform into the fitted weights. No scaler at inference.
 return normalized=>{
  const w=normalized.slice();
  for(let i=0;i<512;i++)for(let j=0;j<80;j++){
   const k=i*80+j;
   w[k]*=scale[i];
   w[512*80+j]-=mean[i]*w[k];
  }
  return w;
 };
}

export function loss(rows,w,gates){
 let sum=0;
 const out=new Float32Array(80);
 for(let k=0;k<rows.length;k+=STRIDE){
  out.fill(0);
  if(w)for(let i=0;i<513;i++){
   const v=rows[k+i];
   for(let j=0;j<80;j++)out[j]+=v*w[i*80+j];
  }
  for(let j=0;j<80;j++){
   const correction=Math.min(.14,Math.max(-.14,out[j]))*(gates?.[k/STRIDE*80+j]??1);
   sum+=(correction-rows[k+513+j])**2;
  }
 }
 return sum/(rows.length/STRIDE*80);
}

export async function optimize({training,validation,gates},progress,epochs=32){
 const adapter=await navigator.gpu?.requestAdapter();
 if(!adapter)throw Error('WebGPU is unavailable. Try Quick profile or enable GPU acceleration in Chrome.');
 const d=await adapter.requestDevice();
 let lost=false;
 d.lost.then(()=>{lost=true;});
 const U=GPUBufferUsage;
 function buffer(size,usage=U.STORAGE|U.COPY_DST){return d.createBuffer({size,usage});}
 function uniform(data){const b=buffer(16,U.UNIFORM|U.COPY_DST);d.queue.writeBuffer(b,0,data);return b;}
 function pipeline(code){
  return d.createComputePipelineAsync({layout:'auto',compute:{module:d.createShaderModule({code}),entryPoint:'main'}});
 }
 function run(pipe,resources,width,height){
  if(lost)throw Error('WebGPU device disconnected. Close other GPU tabs and retry.');
  const entries=resources.map((buffer,binding)=>({binding,resource:{buffer}}));
  const enc=d.createCommandEncoder(),pass=enc.beginComputePass();
  pass.setPipeline(pipe);
  pass.setBindGroup(0,d.createBindGroup({layout:pipe.getBindGroupLayout(0),entries}));
  pass.dispatchWorkgroups(width,height);
  pass.end();d.queue.submit([enc.finish()]);
 }
 try{
  d.pushErrorScope('validation');
  const [reduce,update]=await Promise.all([pipeline(moments),pipeline(adam)]);
  const fold=standardize(training);
  const count=training.length/STRIDE,padded=Math.ceil(count/16)*16;
  const x=buffer(padded*STRIDE*4),stat=buffer(513*STRIDE*4);
  d.queue.writeBuffer(x,0,training);
  for(let k=0;k<padded;k+=256){
   const span=uniform(Uint32Array.of(k,Math.min(padded,k+256),count,0));
   run(reduce,[x,stat,span],38,33);
   if(k%1024===0||k+256>=padded){
    await d.queue.onSubmittedWorkDone();
    progress('WebGPU · preparing gradients',Math.min(1,(k+256)/padded)*.35);
   }
  }
  x.destroy();
  const bytes=WEIGHTS*4;
  const params=[buffer(bytes,U.STORAGE|U.COPY_SRC),buffer(bytes,U.STORAGE|U.COPY_SRC)];
  const state=buffer(bytes*2),reader=buffer(bytes,U.MAP_READ|U.COPY_DST);
  const baseline=loss(validation,null),lambda=Math.max(.25,Math.min(6,3500/count));
  let best=baseline,weights=null,epoch=0;
  for(let step=1;step<=epochs;step++){
   const rate=.00045*(1-.75*step/epochs);
   const hyper=uniform(Float32Array.of(rate,1-.9**step,1-.999**step,lambda));
   run(update,[stat,params[(step-1)%2],params[step%2],state,hyper],5,65);
   if(step%4===0||step===1||step===epochs){
    const enc=d.createCommandEncoder();
    enc.copyBufferToBuffer(params[step%2],0,reader,0,bytes);
    d.queue.submit([enc.finish()]);
    await reader.mapAsync(GPUMapMode.READ);
    const w=fold(new Float32Array(reader.getMappedRange()));
    reader.unmap();
    const error=loss(validation,w,gates);
    if(!Number.isFinite(error))throw Error('Training did not converge. Try cleaner recordings.');
    if(error<best){best=error;weights=w;epoch=step;}
    progress('WebGPU · update '+step+' / '+epochs+' · best validation loss '+best.toFixed(5),.35+.65*step/epochs);
   }
  }
  const err=await d.popErrorScope();
  if(err)throw Error(err.message);
  if(lost)throw Error('WebGPU device lost during training.');
  if(!weights||!(best<baseline*.999))throw Error('No improvement on held-out speech. The original voice is unchanged. Try longer, cleaner speech from one person.');
  return {adapter:{version:'meanvc2-projection-v1',weights:Array.from(weights)},
    metrics:{baseline,best,epoch,updates:epochs,trainFrames:count,testFrames:validation.length/STRIDE}};
 }finally{d.destroy();}
}
