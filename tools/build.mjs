import {cp,mkdir,readdir,writeFile,rm} from 'node:fs/promises';
await rm('dist',{recursive:true,force:true});await mkdir('dist/runtime',{recursive:true});
for(const p of ['index.html','style.css','src','sw.js'])await cp(p,'dist/'+p,{recursive:true});
const source='node_modules/onnxruntime-web/dist';
const names=(await readdir(source)).filter(n=>n==='ort.webgpu.min.mjs'||/^ort-wasm.*\.(wasm|mjs)$/.test(n));
if(!names.includes('ort.webgpu.min.mjs')||!names.some(n=>n.endsWith('.wasm')))throw Error('Missing ONNX Runtime assets');
for(const name of names)await cp(source+'/'+name,'dist/runtime/'+name);
const src=(await readdir('src')).filter(n=>n.endsWith('.js')).map(n=>'src/'+n);
await writeFile('dist/assets.json',JSON.stringify(['index.html','style.css','sw.js','assets.json',...src,...names.map(n=>'runtime/'+n)]));
