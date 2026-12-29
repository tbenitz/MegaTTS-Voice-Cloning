export async function assess(){
 const info={webGPU:!!navigator.gpu, hardwareThreads:navigator.hardwareConcurrency, wasm:typeof WebAssembly!=='undefined', indexedDB:!!globalThis.indexedDB, opfs:!!navigator.storage?.getDirectory, browser:navigator.userAgent, gpuComputeVerified:false};
 try{const storage=await navigator.storage.estimate();info.storage=storage;}catch(e){info.storageError=String(e);}
 if(!navigator.gpu)return info;
 let device,output,read;
 try{
  const adapter=await navigator.gpu.requestAdapter();
  if(!adapter)throw Error('No adapter');
  info.adapter=adapter.info?{vendor:adapter.info.vendor,architecture:adapter.info.architecture,description:adapter.info.description}:null;
  info.fp16=adapter.features.has('shader-f16'); info.maxBufferSize=adapter.limits.maxBufferSize;info.maxStorageBinding=adapter.limits.maxStorageBufferBindingSize;
  device=await adapter.requestDevice();
  output=device.createBuffer({size:4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
  read=device.createBuffer({size:4,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
  const shader=device.createShaderModule({code:'@group(0) @binding(0) var<storage, read_write> out: array<u32>; @compute @workgroup_size(1) fn main(){out[0]=6u*7u;}'});
  const pipeline=await device.createComputePipelineAsync({layout:'auto',compute:{module:shader,entryPoint:'main'}});
  const bind=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:output}}]});
  const cmd=device.createCommandEncoder(); const pass=cmd.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,bind);pass.dispatchWorkgroups(1);pass.end();cmd.copyBufferToBuffer(output,0,read,0,4);
  device.queue.submit([cmd.finish()]); await read.mapAsync(GPUMapMode.READ);
  info.gpuComputeVerified=new Uint32Array(read.getMappedRange())[0]===42;read.unmap();
 }catch(e){info.gpuError=String(e);}
 finally{read?.destroy();output?.destroy();device?.destroy();}
 return info;
}
