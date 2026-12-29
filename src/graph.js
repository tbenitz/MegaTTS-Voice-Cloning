// Experimental graph execution. Never represent requested provider as proven operator placement.
export async function testEncoder(file,samples){
 if(!navigator.gpu)throw Error('WebGPU unavailable');
 const ort=await import('onnxruntime-web/webgpu');
 ort.env.wasm.numThreads=1;
 if(import.meta.env.PROD)ort.env.wasm.wasmPaths=new URL('./runtime/',document.baseURI).href;
 ort.env.logLevel='verbose';
 const started=performance.now();
 let session,input,result;
 try{
  session=await ort.InferenceSession.create(new Uint8Array(await file.arrayBuffer()),{executionProviders:['webgpu'],enableProfiling:true,logSeverityLevel:0});
  const initMs=performance.now()-started;
  if(!session.inputNames.includes('waveform')||!session.outputNames.includes('mean')||!session.outputNames.includes('std'))throw Error('Not the expected exported WavVAE encoder signature');
  input=new ort.Tensor('float32',samples,[1,samples.length]);
  const t=performance.now();result=await session.run({waveform:input});
  for(const key of ['mean','std']){if(!result[key].data.every(Number.isFinite))throw Error('Non-finite '+key);}
  const report={requestedProvider:'webgpu',operatorPlacement:'Not independently verified; inspect verbose runtime logs',initMs,runMs:performance.now()-t,inputSamples:samples.length,meanShape:result.mean.dims,stdShape:result.std.dims};
  session.endProfiling();
  return report;
 }finally{for(const tensor of Object.values(result??{}))tensor.dispose();input?.dispose();await session?.release();}
}
