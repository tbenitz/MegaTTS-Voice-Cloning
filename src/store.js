const stores=['recordings','segments','models','checkpoints','voices','outputs','features','settings'];
export function openDB(){return new Promise((resolve,reject)=>{const r=indexedDB.open('resonance-live-v1',1);r.onupgradeneeded=()=>{for(const name of stores)r.result.createObjectStore(name,{keyPath:'id'});};r.onsuccess=()=>resolve(r.result);r.onerror=()=>reject(r.error);});}
async function tx(s,mode,fn){const d=await openDB();try{return await new Promise((resolve,reject)=>{const t=d.transaction(s,mode),r=fn(t.objectStore(s));t.oncomplete=()=>resolve(r.result);t.onerror=()=>reject(t.error);t.onabort=()=>reject(t.error||Error('Storage transaction aborted'));});}finally{d.close();}}
export const put=(s,v)=>tx(s,'readwrite',o=>o.put(v));
export const get=(s,id)=>tx(s,'readonly',o=>o.get(id));
export const all=(s)=>tx(s,'readonly',o=>o.getAll());
export const keys=(s)=>tx(s,'readonly',o=>o.getAllKeys());
export const del=(s,id)=>tx(s,'readwrite',o=>o.delete(id));
