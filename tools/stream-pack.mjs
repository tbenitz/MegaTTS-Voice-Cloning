// Package the pinned public conversion graphs on the same origin as the app.
import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {source,graphs,studioGraphs} from '../src/stream-assets.js';
const dir='dist/models/stream/';
await mkdir(dir,{recursive:true});
for(const [file,size,digest] of [...new Set([...Object.values(graphs),...Object.values(studioGraphs)]),...['NOTICE','licenses/Apache-2.0.txt','licenses/MIT-Vocos.txt'].map(file=>[file])]){
  const path=dir+file;
  if(process.env.STREAM_CACHE){
    await mkdir(dir+'licenses',{recursive:true});
    await writeFile(path,await readFile(process.env.STREAM_CACHE+'/'+file));
  }else{
    execFileSync('curl',['--fail','--location','--create-dirs','--silent','--show-error','--retry','3','--max-time','180',source+file,'-o',path]);
  }
  const data=await readFile(path);
  if(!data.length||digest&&(data.length!==size||createHash('sha256').update(data).digest('hex')!==digest))
    throw Error('Invalid live model asset '+file);
  console.log(file,data.length);
}
