// Specialized for the pinned MeanVC2 16 kHz Vocos export. Keep the reference
// WASM session available for benchmarking and re-rendering a failed hop.
import {matrixShader,normShader,spectrumShader} from './vocos-shaders.js';

const zeros=n=>new Float32Array(n);
function weights(model){
  const tensors=new Map(model.graph.initializer.map(t=>[t.name,t]));
  function fp(name){
    const t=tensors.get(name);
    if(t?.dataType!==1)throw Error('Unexpected Vocos weight '+name);
    return t.rawData.length?new Float32Array(Uint8Array.from(t.rawData).buffer):Float32Array.from(t.floatData);
  }
  function linear(index,cols){
    const key='onnx::MatMul_'+index;
    if(tensors.has(key))return fp(key); // FP32 export
    const t=tensors.get(key+'_quantized');
    const zero=tensors.get(key+'_zero_point'),scale=fp(key+'_scale');
    if(t?.dataType!==3||zero?.int32Data.length!==cols||zero.int32Data.some(x=>x!==0)||scale.length!==cols)
      throw Error('Incompatible quantized weights');
    const bytes=new Int8Array(t.rawData.buffer,t.rawData.byteOffset,t.rawData.byteLength);
    return Float32Array.from(bytes,(x,i)=>x*scale[i%cols]);
  }
  return {fp,linear};
}

// The exported inverse STFT uses two large transposed identity convolutions.
// Add the windowed inverse Fourier frames directly and trim the centered pad.
export function overlapAdd(frames,window,count){
  const len=(count-1)*160;
  const wave=zeros(len),norm=zeros(len);
  for(let i=0;i<count;i++){
    const start=i*160-320;
    for(let k=Math.max(0,-start);k<Math.min(640,len-start);k++){
      wave[start+k]+=frames[i*640+k];
      norm[start+k]+=window[k];
    }
  }
  for(let i=0;i<len;i++)wave[i]/=norm[i];
  return wave;
}

export class GpuVocos{
  async init(blob,allowSoftware=false){
    const adapter=await navigator.gpu?.requestAdapter();
    if(!adapter)throw Error('No WebGPU device available');
    if(adapter.info?.isFallbackAdapter&&!allowSoftware)throw Error('Only software WebGPU available');
    const d=await adapter.requestDevice();
    if(this.closed){d.destroy();throw Error('Canceled');}
    this.device=d;
    d.lost.then(()=>{this.lost=true;});
    d.addEventListener('uncapturederror',()=>{this.lost=true;});
    d.pushErrorScope('validation');
    d.pushErrorScope('out-of-memory');
    const pipeline=code=>d.createComputePipelineAsync({
      layout:'auto',compute:{module:d.createShaderModule({code}),entryPoint:'main'}
    });
    const [mat,ln,spec,{onnx}]=await Promise.all([
      pipeline(matrixShader),pipeline(normShader),pipeline(spectrumShader),
      import('../runtime/onnx-proto.mjs')
    ]);
    const {fp,linear}=weights(onnx.ModelProto.decode(new Uint8Array(await blob.arrayBuffer())));
    const U=GPUBufferUsage;
    function buffer(data,usage=U.STORAGE){
      if(typeof data==='number')return d.createBuffer({size:data*4,usage});
      const b=d.createBuffer({size:data.byteLength,usage,mappedAtCreation:true});
      new data.constructor(b.getMappedRange()).set(data);
      b.unmap();
      return b;
    }
    const uniform=(...values)=>buffer(Uint32Array.from(values),U.UNIFORM);
    this.ops=[];
    const add=(pipe,groups,...buffers)=>{
      const bind=d.createBindGroup({layout:pipe.getBindGroupLayout(0),
        entries:buffers.map((buffer,binding)=>({binding,resource:{buffer}}))});
      this.ops.push({pipe,groups,bind});
    };
    const dummy=buffer(4);
    function matrix(input,w,bias,out,mode=0,gamma=null){
      const cols=bias.length,width=w.length/cols;
      if(width%16||cols%32)throw Error('Wrong Vocos matrix dimensions');
      add(mat,cols/32,input,buffer(w),buffer(bias),gamma?buffer(gamma):dummy,out,uniform(width,cols/4,mode));
    }
    function norm(input,prefix,out,conv){
      add(ln,0,input,conv?buffer(fp(conv+'.weight')):dummy,conv?buffer(fp(conv+'.bias')):dummy,
        buffer(fp(prefix+'.weight')),buffer(fp(prefix+'.bias')),out,uniform(conv?1:0));
    }
    const x=buffer(16*320),hidden=buffer(16*1536),tmp=buffer(16*320);
    this.input=buffer(16*560,U.STORAGE|U.COPY_DST);
    this.patch=zeros(16*560);
    const embed=fp('backbone.embed.weight');
    const transposed=zeros(embed.length);
    for(let k=0;k<560;k++)for(let c=0;c<320;c++)transposed[k*320+c]=embed[c*560+k];
    matrix(this.input,transposed,fp('backbone.embed.bias'),tmp);
    norm(tmp,'backbone.norm',x);
    for(let i=0;i<8;i++){
      const path='backbone.convnext.'+i+'.';
      norm(x,path+'norm',tmp,path+'dwconv');
      matrix(tmp,linear(332+2*i,1536),fp(path+'pwconv1.bias'),hidden,1);
      matrix(hidden,linear(333+2*i,320),fp(path+'pwconv2.bias'),x,2,fp(path+'gamma'));
    }
    norm(x,'backbone.final_layer_norm',tmp);
    const project=zeros(320*672),polar=buffer(16*672),spectrum=buffer(16*656);
    const head=fp('onnx::MatMul_348'),bias=zeros(672);
    for(let i=0;i<320;i++)project.set(head.subarray(i*642,(i+1)*642),i*672);
    bias.set(fp('out.bias'));
    matrix(tmp,project,bias,polar);
    add(spec,Math.ceil(16*321/64),polar,spectrum);
    const basis=zeros(656*640);
    basis.set(fp('cr'));basis.set(fp('ci'),321*640);
    this.output=buffer(16*640,U.STORAGE|U.COPY_SRC);
    this.readback=buffer(16*640,U.MAP_READ|U.COPY_DST);
    matrix(spectrum,basis,zeros(640),this.output);
    this.window=fp('win_sq');
    const oom=await d.popErrorScope(),err=await d.popErrorScope();
    if(oom||err)throw Error((oom||err).message);
  }
  async render(mel,count){
    if(this.closed||this.lost)throw Error('WebGPU device lost');
    if(![12,14].includes(count)||mel.length!==80*count)throw Error('Wrong mel shape');
    // Turn the initial 7-tap convolution into a matrix product.
    const patch=this.patch;
    for(let i=0;i<count;i++)for(let c=0;c<80;c++)for(let k=0;k<7;k++){
      const t=i+k-3;
      patch[i*560+c*7+k]=t<0||t>=count?0:mel[c*count+t];
    }
    const d=this.device;
    d.queue.writeBuffer(this.input,0,patch);
    const enc=d.createCommandEncoder(),pass=enc.beginComputePass();
    for(const {pipe,bind,groups} of this.ops){
      pass.setPipeline(pipe);
      pass.setBindGroup(0,bind);
      pass.dispatchWorkgroups(groups||count);
    }
    pass.end();
    const size=count*640*4;
    enc.copyBufferToBuffer(this.output,0,this.readback,0,size);
    d.queue.submit([enc.finish()]);
    await this.readback.mapAsync(GPUMapMode.READ,0,size);
    try{
      const wave=overlapAdd(new Float32Array(this.readback.getMappedRange(0,size)),this.window,count);
      if(this.lost||!wave.every(x=>Number.isFinite(x)&&Math.abs(x)<8)||!wave.some(x=>x!==0))
        throw Error('Invalid WebGPU output');
      return wave;
    }finally{this.readback.unmap();}
  }
  close(){this.closed=true;this.device?.destroy();}
}
