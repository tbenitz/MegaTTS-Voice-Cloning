const CACHE='resonance-live-2026-12-v12';
const root=self.registration.scope;
self.addEventListener('install',event=>event.waitUntil((async()=>{
 const res=await fetch('./assets.json',{cache:'no-store'});
 if(!res.ok)throw Error('Asset manifest missing');
 const list=await res.json(),cache=await caches.open(CACHE);
 // Install the small WASM runtime for Fast live. Fetch optional GPU binaries
 // only when the RVC engine is used.
 for(let i=0;i<list.length;i+=4){
  await Promise.all(list.slice(i,i+4).map(path=>cache.add(new Request(new URL(path,root),{cache:'reload'}))));
 }
 await self.skipWaiting();
})()));
self.addEventListener('activate',event=>event.waitUntil((async()=>{
 for(const key of await caches.keys())if(key.startsWith('resonance-live-')&&key!==CACHE)await caches.delete(key);
 await self.clients.claim();
})()));
self.addEventListener('fetch',event=>{
 const {request}=event;
 if(request.method!=='GET'||!request.url.startsWith(root))return;
 // Models are verified separately and persisted in IndexedDB.
 if(request.url.startsWith(root+'models/'))return;
 event.respondWith((async()=>{
  const cache=await caches.open(CACHE);
  const hit=await cache.match(request);
  if(hit)return hit;
  if(request.mode==='navigate'){
   const index=await cache.match(new URL('index.html',root));
   if(index)return index;
  }
  const response=await fetch(request);
  if(response.status===200&&request.url.startsWith(root+'runtime/')){
   try{await cache.put(request,response.clone());}catch{}
  }
  return response;
 })());
});
