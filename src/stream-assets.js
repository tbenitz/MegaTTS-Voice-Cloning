// MeanVC2 ONNX exports (Apache-2.0). No microphone upload.
export const source='https://huggingface.co/kiarina/MeanVC2-ONNX/resolve/2db97430c6e315a819daa30e255e14615205a3d1/';
export const graphs = {
  fbank:['fbank.onnx',908339,'ecbe193170abe98a8c0ba9299e8fe21b418145aca924e351c667b9257c3e28c8'],
  asr:['asr.int8.onnx',28655587,'553869e3159af4497582072e66f09c16032a3b98ac2bad5c195b7443627616be'],
  gtm:['gtm.onnx',17441893,'f03ff1e9da3c373445f7518fa36fc99980fe4326447235fa89ea1923f57ee224'],
  dit:['dit.int8.onnx',13849138,'52ac682ed1790b196333d1dbf99fa2806b6c52076c85e438c9dede968572675a'],
  vocos:['vocos.int8.onnx',12998461,'a0dbd4c83708f6e787ceebf1c1b0833398dbdea6af770887d27b19119bba2e16']
};
export const studioGraphs={
  ...graphs,
  asr:['asr.onnx',75781489,'27b03b3c64ef89d7d0b60e686b62f84ee5ef4f9ca943d1fab6def306721e33d9'],
  dit:['dit.onnx',53572968,'6e56208ad1de532ffac9c0fc622049049908096dabb1b9816e9ded45a505dce3'],
  vocos:['vocos.onnx',36489112,'f5f08602215204d1da27df5f74939084f0a9f7709fa1a1c976e330fa0391c95d']
};
export async function loadStreamPack(load,precision='compact'){
  const pack={};
  let i=0;
  for(const [key,[file,bytes,sha256]] of Object.entries(precision==='studio'?studioGraphs:graphs)){
    const asset={url:new URL('../models/stream/'+file,import.meta.url).href,bytes,sha256};
    const status='Live model '+(++i)+' of 5';
    try {pack[key]=await load(status,asset);}
    catch(e){
      if(e.name==='AbortError'||(!/HTTP 404|Failed to fetch/.test(e.message)))throw e;
      pack[key]=await load(status,{...asset,url:source+file});
    }
  }
  return pack;
}

// Optional reference encoder. Only needed while making a new profile.
export const speakerAsset={
  url:source+'speaker/speaker.int8.onnx',bytes:387106790,
  sha256:'ccd31b45eb2162937b94921d6e64fdd2cf5bf77193ad6f738e85f06a914a95ca'
};
