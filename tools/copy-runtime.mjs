import { readdir, mkdir, copyFile } from 'node:fs/promises';
const src='node_modules/onnxruntime-web/dist', dst='dist/runtime';
await mkdir(dst,{recursive:true});
for(const name of await readdir(src)) if(/^ort-wasm.*\.(wasm|mjs)$/.test(name)) await copyFile(src+'/'+name,dst+'/'+name);
