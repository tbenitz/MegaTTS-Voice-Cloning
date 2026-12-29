import queen from './adapter-queen.js';
import reagan from './adapter-reagan.js';
import jfk from './adapter-jfk.js';
import ike from './adapter-ike.js';
import {specials} from './special-voices.js';
import {presets} from './english-presets.js';
import {voices} from './english-library.js';

const gender=code=>({F:'Female',M:'Male'}[code]??'Unspecified');
export const catalog={
 en_m:{...presets.en_m,gender:'Male',group:'English',label:'Male · p226'},
 en_f:{...presets.en_f,gender:'Female',group:'English',label:'Female · p231'}
};
for(const [id,code,group,encoded] of voices){
 const label=gender(code)+' · '+(id.startsWith('l')?'LS '+id.slice(1):id);
 const data=Uint8Array.from(atob(encoded),c=>c.charCodeAt(0));
 catalog[id]={label,name:(group==='Unspecified'?'':group+' · ')+label,gender:gender(code),group,embedding:new Float32Array(data.buffer)};
}
for(const [id,label,group,encoded] of specials){
 const data=Uint8Array.from(atob(encoded),c=>c.charCodeAt(0));
 catalog[id]={label,name:label+' · synthetic',group,gender:group==='Kid-style characters'?'Unspecified':'Male',
   synthetic:true,embedding:new Float32Array(data.buffer)};
}
// Shipped adapters use signed 8-bit coefficients and an unquantized bias.
// Personal profiles keep their full precision in IndexedDB and on export.
for(const [id,{gain,bias,encoded}] of Object.entries({queen,reagan,jfk,ike})){
 const packed=Int8Array.from(atob(encoded),c=>c.charCodeAt(0));
 const weights=new Float32Array(513*80);
 weights.set(bias,512*80);
 for(let i=0;i<packed.length;i++)weights[i]=packed[i]*gain;
 catalog[id].adapter={version:'meanvc2-projection-v1',weights};
 catalog[id].name+=' · trained';
}
export function matches(gender,group){
 return Object.entries(catalog).filter(([,v])=>(!gender||v.gender===gender)&&(!group||v.group===group))
   .sort((a,b)=>a[1].group.localeCompare(b[1].group)||a[1].label.localeCompare(b[1].label,'en',{numeric:true}));
}
