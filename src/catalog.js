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
 catalog[id]={label,name:group+' · '+label,gender:gender(code),group,embedding:new Float32Array(data.buffer)};
}
export function matches(gender,group){
 return Object.entries(catalog).filter(([,v])=>(!gender||v.gender===gender)&&(!group||v.group===group))
   .sort((a,b)=>a[1].group.localeCompare(b[1].group)||a[1].label.localeCompare(b[1].label,'en',{numeric:true}));
}
