function open(){return new Promise((resolve,reject)=>{const r=indexedDB.open('megatts-local-lab',1);r.onupgradeneeded=()=>r.result.createObjectStore('references',{keyPath:'id'});r.onsuccess=()=>resolve(r.result);r.onerror=()=>reject(r.error);});}
async function tx(mode,fn){const db=await open();try{return await new Promise((resolve,reject)=>{const t=db.transaction('references',mode);const req=fn(t.objectStore('references'));t.oncomplete=()=>resolve(req.result);t.onerror=()=>reject(t.error);t.onabort=()=>reject(t.error);});}finally{db.close();}}
export const saveReference=(record)=>tx('readwrite',s=>s.put(record));
export const listReferences=()=>tx('readonly',s=>s.getAll());
export const deleteReference=id=>tx('readwrite',s=>s.delete(id));
