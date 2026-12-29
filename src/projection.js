// The same 512-channel input to proj_out is available in both pinned DiTs.
// Keep the base weights intact and learn an additive output projection.
export const CHANNELS=512, BANDS=80, WEIGHTS=(CHANNELS+1)*BANDS;
export const HIDDEN='/norm_out/Add_2_output_0';
export async function exposeProjection(bytes){
 const {onnx}=await import('../runtime/onnx-proto.mjs');
 const model=onnx.ModelProto.decode(bytes);
 if(!model.graph.node.some(n=>n.output.includes(HIDDEN)))throw Error('Incompatible Fast live generator.');
 model.graph.output.push(onnx.ValueInfoProto.create({name:HIDDEN,type:{tensorType:{
  elemType:1,shape:{dim:[1,16,512].map(dimValue=>({dimValue}))}
 }}}));
 return onnx.ModelProto.encode(model).finish();
}

export function validateAdapter(a){
 if(!a)return null;
 if(a.version!=='meanvc2-projection-v1'||a.weights?.length!==WEIGHTS||
   !(Array.isArray(a.weights)||a.weights instanceof Float32Array)||
   !a.weights.every(v=>Number.isFinite(v)&&Math.abs(v)<=10)||!a.weights.some(v=>v!==0))
    throw Error('Invalid Fast live projection weights.');
 return {version:a.version,weights:Array.from(a.weights)};
}

export function correctMel(x,h,weights,strength=1,frames=12){
 if(!weights||!strength)return;
 const delta=new Float32Array(BANDS);
 for(let t=0;t<frames;t++){
  delta.set(weights.subarray(CHANNELS*BANDS));
  for(let c=0;c<CHANNELS;c++){
   const v=h[t*CHANNELS+c],offset=c*BANDS;
   for(let j=0;j<BANDS;j++)delta[j]+=v*weights[offset+j];
  }
  for(let j=0;j<BANDS;j++){
   const i=t*BANDS+j;
   // Limit correction to about 8 dB and leave the noise floor alone.
   x[i]+=strength*Math.min(1,Math.max(0,(x[i]+1)*5))*Math.max(-.14,Math.min(.14,delta[j]));
  }
 }
}
