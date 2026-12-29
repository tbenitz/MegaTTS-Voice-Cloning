// Conversion only: no Python, network or execution of checkpoint code.
self.onmessage=async({data})=>{try{
 const {parsePth,buildOnnxModel,serializeOnnx}=await import('../runtime/rvc-converter.mjs');
 const checkpoint=await parsePth(await data.blob.arrayBuffer());
 if(checkpoint.version!=='v2'||!checkpoint.useF0)throw Error('Only pitch-enabled RVC v2 inference checkpoints are supported');
 const sampleRate=checkpoint.config.sr;if(![32000,40000,48000].includes(sampleRate))throw Error('Unsupported sample rate '+sampleRate);
 const graph=buildOnnxModel(checkpoint,{opsetVersion:17,phoneLen:100});
 const bytes=serializeOnnx(graph);
 self.postMessage({bytes,sampleRate},[bytes.buffer]);
 }catch(e){self.postMessage({error:String(e.message||e)});}};
