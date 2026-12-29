import {trainingFiles,references,fitVoice} from './training-data.js';
import {Encoder} from './prefetch.js';
import {catalog,matches} from './catalog.js';
import {presets} from './english-presets.js';
import {PROFILE_PREFIX,profile,readProfile,fromFiles,extract} from './profiles.js';
import {graphs,studioGraphs,loadStreamPack,speakerAsset} from './stream-assets.js';
import {LiveQueue,LivePipeline,LiveTake,outputSample} from './live.js';
import {decode,analyze,segments,normalize,resample,wav,hash,concat} from './dsp.js';
import {get,put,keys,del} from './store.js';
import {createTail,validateTail} from './gpu-tail.js';
import {RVC_IDS,MODEL_PACK,downloadAsset,splitOnnx,promoteFp16,inspectGenerator,getVerifiedEnglish} from './model-assets.js';
import {convertPth} from './pth-convert.js';
const $=id=>document.getElementById(id),val=id=>$(id).value,num=id=>Number(val(id));
const pretty=o=>JSON.stringify(o,null,2),date=t=>new Date(t).toLocaleString(),uid=()=>crypto.randomUUID();
let quickRecording=false,quickBlob=null,initializing=false;
let worker,seq=0,pending=new Map(),loaded=null,training=false,converting=false,live=null,rec=null,trained=null,index=null,project=null,history=[],stopConvert=false;
function log(s){$('log').textContent=(new Date().toLocaleTimeString()+' '+s+'\n'+$('log').textContent).slice(0,18000);}
let toastTimer;function msg(s){$('toast').textContent=s;$('toast').classList.add('show');log(s);clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').classList.remove('show'),7000);}
function auth(){if(!$('consent').checked)throw Error('Confirm authorization first');}
function ready(){auth();if(!loaded||initializing)throw Error('Load a voice on the Live converter page');}
function idle(){const task=profileJob?'creating a voice':closing?'stopping audio':opening?'opening microphone':training?'training':live?'live microphone conversion':quickRecording?'quick recording':initializing?'model initialization':converting?'audio/model processing':null;if(task)throw Error('Active: '+task+'. Use Reset processing at the top of the page.');}
async function beforeModelChange(){if(live||opening)await stopLive();idle();}
function on(id,fn){$(id).onclick=async()=>{try{await fn();}catch(e){msg(String(e.message??e));}};}
function endWorker(reason='Processing canceled'){$('gpu').textContent='On device';frontEnd?.close();frontEnd=null;const w=worker;worker=null;w?.terminate();for(const p of pending.values())p.reject(Error(reason));pending.clear();loaded=null;setQuick(false);$('activeVoice').textContent='Model session stopped — reload cached model';}
function rpc(type,data={},transfer=[]){if(!worker&&type!=='init')return Promise.reject(Error('Voice session stopped. Reload the voice.'));if(!worker)spawn();return new Promise((resolve,reject)=>{const id=++seq;const ms=type==='convert'?90000:type==='init'?180000:0;const timer=ms?setTimeout(()=>endWorker(type+' timed out; reload cached model'),ms):null;pending.set(id,{resolve:v=>{clearTimeout(timer);resolve(v);},reject:e=>{clearTimeout(timer);reject(e);}});try{worker.postMessage({type,id,...data},transfer);}catch(e){pending.delete(id);clearTimeout(timer);reject(e);}});}
function spawn(){worker=new Worker(new URL('./worker.js',import.meta.url),{type:'module'});worker.onmessage=({data:m})=>{if(m.event){if(m.event==='gpuFallback'){streamProvider='WASM SIMD';$('gpu').textContent=engineName('stream');$('engineNote').textContent=m.message;log(m.message);}else if(m.event==='step'){history.push(m.loss);chart();$('trainStats').textContent=pretty(m);}else if(m.event==='validation'){$('trainStats').textContent+='\nValidation log-energy loss: '+m.loss.toFixed(5);log('Validation epoch '+m.epoch+': '+m.loss);}else if(m.event==='index')$('indexStatus').textContent=m.done+' / '+m.total;return;}const p=pending.get(m.id);if(p){pending.delete(m.id);m.data?.error?p.reject(Error(m.data.error)):p.resolve(m.data);}};worker.onerror=e=>{endWorker(e.message||'Inference worker failed');msg('Worker failed — reload cached model and checkpoint.');};}
function canvasDraw(id,arr,line=false){const c=$(id),g=c.getContext('2d'),w=c.width=Math.max(250,c.clientWidth*devicePixelRatio),h=c.height=Math.max(100,c.clientHeight*devicePixelRatio);g.clearRect(0,0,w,h);g.strokeStyle=getComputedStyle(document.body).getPropertyValue('--accent');g.lineWidth=Math.max(1,devicePixelRatio);g.beginPath();const count=Math.min(w,Math.max(1,arr.length));let min=0,max=1;if(line&&arr.length){min=Math.min(...arr.slice(-1000));max=Math.max(...arr.slice(-1000));if(max-min<1e-8)max=min+1;}for(let i=0;i<count;i++){const v=arr[Math.min(arr.length-1,Math.floor(i*arr.length/count))]||0,y=line?h-8-(h-16)*(v-min)/(max-min):h/2-v*h*.45,x=i*w/Math.max(1,count-1);if(i===0)g.moveTo(x,y);else g.lineTo(x,y);}g.stroke();}
function chart(){canvasDraw('lossChart',history.slice(-1000),true);}
let urls=new Map();function play(id,blob){if(urls.has(id))URL.revokeObjectURL(urls.get(id));const url=URL.createObjectURL(blob);urls.set(id,url);$(id).src=url;}
function download(blob,name){const a=document.createElement('a'),url=URL.createObjectURL(blob);a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),15000);}
function item(root,title,sub,buttons){const el=document.createElement('div');el.className='item';const info=document.createElement('div'),name=document.createElement('strong'),desc=document.createElement('small');name.textContent=title;desc.textContent=sub;info.append(name,desc);const group=document.createElement('div');group.className='actions';for(const [label,fn] of buttons){const b=document.createElement('button');b.textContent=label;b.onclick=async()=>{try{await fn();}catch(e){msg(String(e.message??e));}};group.append(b);}el.append(info,group);root.append(el);}
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>{document.querySelectorAll('nav button').forEach(x=>x.classList.toggle('selected',x===b));document.querySelectorAll('.page').forEach(x=>x.classList.toggle('active',x.id===b.dataset.page));$('heading').textContent=b.textContent.trim().replace(/^\S+\s+/,'');window.scrollTo(0,0);});
on('theme',()=>document.body.classList.toggle('light'));
async function refreshDataset(){const rs=await keys('recordings'),ss=await keys('segments');let duration=0,usable=0;const rroot=$('recordingsList'),sroot=$('segmentsList');rroot.replaceChildren();sroot.replaceChildren();
 for(const id of rs){const r=await get('recordings',id);duration+=r.stats.seconds;usable+=r.stats.usableSeconds;item(rroot,r.name,`${r.stats.seconds.toFixed(1)}s • ${(r.stats.silence*100).toFixed(1)}% silence • ${(r.stats.clipping*100).toFixed(2)}% clips • floor ${r.stats.noiseFloorDb.toFixed(1)} dB`,[['Play',()=>play('datasetPlayer',r.blob)],['Use for Fast live',()=>showProfileForm(r)],['Delete',async()=>{idle();if(!confirm('Delete source and its prepared segments?'))return;for(const sid of ss){const s=await get('segments',sid);if(s?.source===id)await del('segments',sid);}await del('recordings',id);await refreshDataset();}]]);}
 for(const id of ss.slice(0,300)){const s=await get('segments',id);if(!s)continue;item(sroot,s.name,`${(s.pcm.length/16000).toFixed(2)}s • 16 kHz`,[['Play',()=>play('datasetPlayer',wav(s.pcm,16000))],['Delete',async()=>{idle();await del('segments',id);await refreshDataset();}]]);}
 $('datasetStats').textContent=`${rs.length} recordings | ${ss.length} prepared segments (${Math.min(300,ss.length)} displayed)\nTotal: ${duration.toFixed(1)}s | Estimated usable speech: ${usable.toFixed(1)}s`;
}
async function ingest(file){const fingerprint=await hash(file);if(await get('recordings',fingerprint))return 'duplicate';const a=await decode(file),stats=analyze(a.pcm,16000,num('silence'));const settings={min:num('minSeg'),max:Math.min(3,num('maxSeg')),thresholdDb:num('silence')};const ranges=segments(a.pcm,16000,settings);await put('recordings',{id:fingerprint,name:file.name??'Microphone recording',blob:file,stats,sourceRate:a.sourceRate,channels:a.channels,created:Date.now()});for(let i=0;i<ranges.length;i++){const [l,r]=ranges[i];await put('segments',{id:fingerprint+'-'+i,source:fingerprint,name:(file.name??'Recording')+' · '+(i+1),pcm:normalize(a.pcm.slice(l,r)),start:l/16000,end:r/16000});}return ranges.length+' segments';}
on('importData',async()=>{auth();idle();const files=[...$('files').files,...$('folder').files];if(!files.length)throw Error('Choose audio files');$('importData').disabled=true;try{let i=0;for(const f of files){try{log(f.name+': '+await ingest(f));}catch(e){log(f.name+': rejected — '+e.message);}$('datasetStats').textContent='Processed '+(++i)+' / '+files.length;}await refreshDataset();msg('Import finished. See activity log for rejected files.');}finally{$('importData').disabled=false;}});
const themes=['the morning light through a window','a train arriving at the station','a blue notebook on the table','the smell of freshly baked bread','a quiet trail beside a river','a phone call from an old friend','a garden after the rain','a small bookstore downtown','a mountain covered in snow','a busy kitchen at lunchtime'];
const phrases=['Describe {x} in a calm, conversational voice.','Ask a question about {x} with a rising tone.','Say this slowly: I noticed {x}, and I wanted to remember it.','Sound excited: Did you see {x}? That was absolutely wonderful!','Read quickly: Yesterday I thought about {x}, but today everything feels different.','Whisper gently: Keep this between us; I saw {x}.','Speak clearly: One hundred twenty-three people talked about {x}.','Give a longer explanation of why {x} might be memorable.','Pause, take a breath, then say: I am grateful for {x}.','Begin with a natural laugh, then talk about {x} in your own words.'];let prompt=0;
function renderPrompt(){$('promptCount').textContent='Passage '+(prompt+1)+' / 100';$('passage').textContent=phrases[Math.floor(prompt/10)].replace('{x}',themes[prompt%10]);}
on('nextPrompt',()=>{prompt=(prompt+1)%100;renderPrompt();});renderPrompt();
on('recordStart',async()=>{auth();idle();if(rec)throw Error('Already recording');const stream=await navigator.mediaDevices.getUserMedia({audio:true}),ctx=new AudioContext(),source=ctx.createMediaStreamSource(stream),analyser=ctx.createAnalyser();analyser.fftSize=2048;source.connect(analyser);const mr=new MediaRecorder(stream),chunks=[],start=performance.now(),session=uid();let count=0;
 mr.ondataavailable=e=>{if(e.data.size){chunks.push(e.data);put('settings',{id:'recording-chunk:'+session+':'+count++,blob:e.data}).catch(err=>log('Incremental recording storage: '+err.message));}};
 const tick=()=>{if(rec?.mr!==mr)return;const a=new Float32Array(analyser.fftSize);analyser.getFloatTimeDomainData(a);canvasDraw('recordWave',a);const s=analyze(a,ctx.sampleRate);$('recordStats').textContent=`Elapsed ${((performance.now()-start)/1000).toFixed(1)}s | RMS ${s.rms.toFixed(3)} | clipping ${(100*s.clipping).toFixed(2)}%`;requestAnimationFrame(tick);};
 mr.onstop=async()=>{try{const blob=new Blob(chunks,{type:mr.mimeType}),f=new File([blob],'Recording '+new Date().toISOString().replaceAll(':','-')+'.webm',{type:blob.type});play('recordPreview',blob);await ingest(f);await refreshDataset();for(let i=0;i<count;i++)await del('settings','recording-chunk:'+session+':'+i);msg('Recording saved to dataset.');}catch(e){msg('Recording stopped: '+e.message);}finally{stream.getTracks().forEach(t=>t.stop());await ctx.close();rec=null;$('recordStart').disabled=false;$('recordStop').disabled=$('recordPause').disabled=true;}};
 rec={mr,stream};mr.start(1000);$('recordStart').disabled=true;$('recordStop').disabled=$('recordPause').disabled=false;tick();});
on('recordPause',()=>{if(rec?.mr.state==='recording')rec.mr.pause();else if(rec?.mr.state==='paused')rec.mr.resume();});on('recordStop',()=>rec?.mr.stop());
function modelConfig(){return {version:val('version'),sampleRate:num('rate'),speaker:num('speaker'),fixedFrames:num('fixedFrames')};}
const profiles=new Map();
let profileJob=null;
$('speakerLink').href=speakerAsset.url;
function openPage(id){
 const el=$(id),page=el.closest('.page');
 document.querySelector('nav button[data-page='+page.id+']').click();
 if(el!==page){
  el.open=true;
  el.scrollIntoView({block:'start'});
 }
}
$('training').ontoggle=()=>{if($('training').open)chart();};
const openLive=()=>openPage('live');
const profileStatus=text=>{$('profileStatus').textContent=text;};
function showProfileForm(recording){
 idle();openPage('profileForm');
 if(recording){
  const transfer=new DataTransfer();
  transfer.items.add(new File([recording.blob],recording.name,{type:recording.blob.type}));
  $('referenceAudio').files=transfer.files;
  $('profileName').value='';
  $('referenceAudio').onchange();
 }
 $('referenceAudio').focus();
}
on('addProfile',()=>showTraining());
on('newProfile',()=>{showProfileForm();$('refine').value='';});
$('refine').onchange=()=>{
 const base=profiles.get(val('refine'));
 if(base)$('profileName').value=base.name.slice(0,54)+' · refined';
};
$('referenceAudio').onchange=()=>{
 const f=$('referenceAudio').files[0];
 if(f&&!val('profileName').trim())$('profileName').value=f.name.replace(/\.[^.]+$/,'').slice(0,64);
 profileStatus('');
};
async function useProfile(id){
 auth();await beforeModelChange();
 openLive();$('profileForm').open=false;
 $('starterVoice').value=id;$('starterBackend').value='stream';
 changePicker();
 await loadStarter();
}
function renderProfiles(){
 const base=val('refine'),trainBase=val('trainBase');
 $('trainBase').replaceChildren(new Option('New voice',''));
 $('refine').replaceChildren(new Option('New voice',''));
 const selected=val('starterVoice'),group=$('myVoices'),list=$('profileList');
 group.replaceChildren();list.replaceChildren();
 group.hidden=!profiles.size;
 if(!profiles.size)list.textContent='No Fast live profiles yet.';
 for(const [id,v] of profiles){
  group.append(new Option(v.name+(v.adapter?' · WebGPU trained':''),id));
  $('trainBase').append(new Option(v.name,id));
  $('refine').append(new Option(v.name,id));
  const setting=v.calibration!=null?' · test phrase selected '+v.calibration+'%':'';
  const detail=v.adapter?'WebGPU trained · '+(v.metrics?fitSummary(v.metrics):'Fast live')+setting:('Quick profile · '+(v.analysis??'Fast live'));
  item(list,v.name,detail+' · '+date(v.created),[
   ['Use voice',()=>useProfile(id)],
   [v.adapter?'Train new copy':'Train',()=>showTraining(id)],
   ['Refine profile',()=>{showProfileForm();$('refine').value=id;$('refine').onchange();}],
   ['Export',()=>download(new Blob([JSON.stringify(readProfile(v))],{type:'application/json'}),v.name.replace(/[^a-z0-9_-]/gi,'_')+'.fast.json')],
   ['Rename',async()=>{
    idle();
    const name=prompt('Voice name',v.name);
    if(name===null)return;
    const updated={...v,...profile(name,v.embedding)};
    await put('settings',updated);profiles.set(id,updated);renderProfiles();
    if(loaded?.selection===id){
     loaded.source=updated.name;$('activeVoice').textContent=updated.name+' · 16000 Hz';
     starterStatus('Renamed voice to '+updated.name+'.');
    }
   }],
   ['Delete',async()=>{
    idle();if(!confirm('Delete '+v.name+' from this device?'))return;
    await del('settings',id);profiles.delete(id);
    if(loaded?.selection===id)endWorker();
    renderProfiles();
    if(!loaded||pickerChanged)changePicker();
   }]
  ]);
 }
 $('refine').value=profiles.has(base)?base:'';
 $('trainBase').value=profiles.has(trainBase)?trainBase:'';
 $('starterVoice').value=profiles.has(selected)||catalog[selected]?selected:'en_m';
}
async function refreshProfiles(){
 for(const id of await keys('settings')){
  if(!id.startsWith(PROFILE_PREFIX))continue;
  try{
   const v=await get('settings',id);
   profiles.set(id,{...readProfile(v),id,created:v.created,analysis:v.analysis});
  }catch(e){log('Skipped unreadable profile. '+e.message);}
 }
 renderProfiles();
}
async function saveProfile(v){
 const data={...v,id:PROFILE_PREFIX+uid(),created:Date.now()};
 await put('settings',data);
 profiles.set(data.id,data);renderProfiles();
 return data.id;
}
on('restoreProfile',async()=>{
 auth();idle();
 const f=$('profileBackup').files[0];
 if(!f||f.size>2*1024*1024)throw Error('Choose a Fast live .fast.json backup.');
 const v=readProfile(JSON.parse(await f.text()));
 const id=await saveProfile(v);
 $('profileBackup').value='';
 await useProfile(id);
});
function fitSummary(m){
 return Math.round(m.seconds)+' s analyzed · validation error '+m.baseline.toFixed(5)+' → '+m.best.toFixed(5)+
  ' · best update '+m.epoch+' of '+m.updates;
}
function showTraining(id=''){
 idle();
 openPage('voices');
 $('trainBase').value=id;
 $('trainName').value=id?profiles.get(id).name.slice(0,52)+' · trained':'';
 $('trainFiles').focus();
}
on('stopFit',()=>profileJob?.abort());
on('fitVoice',async()=>{
 auth();idle();
 const files=Array.from($('trainFiles').files),include=$('includeSaved').checked;
 const base=profiles.get(val('trainBase'));
 const name=val('trainName').trim()||(base?.name||'My voice').slice(0,52)+' · trained';
 const updates=num('fitUpdates');
 const {signal}=profileJob=new AbortController();
 const fields=['trainFiles','trainName','trainBase','speakerFile','startLive','includeSaved','fitUpdates'];
 lockPicker(true);setQuick(false);$('stopFit').hidden=false;
 for(const id of fields)$(id).disabled=true;
 const show=(message,fraction)=>{
  $('fitStatus').textContent=message;
  if(fraction!=null)$('fitProgress').value=fraction;
 };
 let saved;
 try{
  show('Checking WebGPU…',0);
  if(!await navigator.gpu?.requestAdapter())throw Error('WebGPU is unavailable. Quick profile below works without a GPU.');
  if(include)for(const id of await keys('recordings')){
   signal.throwIfAborted();
   const r=await get('recordings',id);
   if(r)files.push(new File([r.blob],r.name,{type:r.blob.type}));
  }
  const {chunks,seconds}=await trainingFiles(files,signal,show);
  if(worker)endWorker();
  $('activeVoice').textContent='Training a Fast live voice…';
  const manual=$('speakerFile').files[0];
  const {embedding,cached}=await extract(references(chunks),manual,signal,show,base?.embedding);
  show('Preparing the Compact model…',.10);
  const graphs=await loadStreamPack(assetLoader(signal,show));
  let probe,calibration;
  if(cached||manual){
   try{
    const {sample}=await import('./sample.js');
    const audio=await new OfflineAudioContext(1,1,16000).decodeAudioData(await sample.arrayBuffer());
    probe=audio.getChannelData(0).slice();
   }catch(e){log('Strength check unavailable. '+e.message);}
  }
  const {adapter,metrics,clips,warning}=await fitVoice({graphs,embedding,chunks,updates,probe},signal,show);
  if(warning)log('Strength check failed. '+warning);
  if(clips){
   try{
    const scores=await extract(clips,cached?null:manual,signal,
     message=>show('Checking speaker match · '+message,.93),embedding,true);
    calibration=scores.calibration;
   }catch(e){
    signal.throwIfAborted();
    log('Strength check failed. '+e.message);
   }
  }
  signal.throwIfAborted();
  $('stopFit').hidden=true;
  metrics.seconds=seconds;
  saved=await saveProfile(readProfile({...profile(name,embedding),adapter,metrics,calibration}));
  show('Saved · '+fitSummary(metrics),1);
  $('trainFiles').value=$('trainName').value=$('speakerFile').value=$('trainBase').value='';
  $('includeSaved').checked=false;
  msg('Voice saved. '+(calibration==null?'Set strength by ear.':calibration===0?
   'The original profile scored closest on the test phrase. Raise Training strength to try your new weights.':
   'The closest match on the test phrase was '+calibration+'% strength.'));
 }catch(e){
  if(!loaded)$('activeVoice').textContent='No voice loaded';
  show(signal.aborted?'Training canceled. Saved voices are unchanged.':e.message,0);
  if(!signal.aborted)throw e;
 }finally{
  profileJob=null;lockPicker(false);setQuick(!!loaded);$('stopFit').hidden=true;
  for(const id of fields)$(id).disabled=false;
 }
 if(saved&&!signal.aborted){
  await useProfile(saved);
 }
});
on('cancelProfile',()=>profileJob?.abort());
on('createProfile',async()=>{
 auth();idle();
 const files=[...$('referenceAudio').files],name=val('profileName').trim()||'My voice';
 if(!files.length)throw Error('Select your voice recordings first.');
 const {signal}=profileJob=new AbortController();
 const anchor=profiles.get(val('refine'))?.embedding;
 const fields=['analysisDepth','refine','referenceAudio','profileName','speakerFile','startLive'];
 lockPicker(true);setQuick(false);$('cancelProfile').hidden=false;
 for(const id of fields)$(id).disabled=true;
 let saved,cached,summary;
 try{
  profileStatus('Checking recordings…');
  const parts=await fromFiles(files,signal,num('analysisDepth'));
  signal.throwIfAborted();
  // Avoid keeping two inference workers alive alongside WavLM on small devices.
  if(worker){
   endWorker();
   $('activeVoice').textContent='Creating a Fast live profile…';
   starterStatus('Your previous voice can be reloaded from the voice picker.');
  }
  const result=await extract(parts,$('speakerFile').files[0],signal,profileStatus,anchor);
  signal.throwIfAborted();auth();
  cached=result.cached;
  $('cancelProfile').hidden=true;
  summary=result.used+' of '+result.total+' passages · '+result.seconds.toFixed(1)+' s'+(anchor?' · refined':'');
  saved=await saveProfile({...profile(name,result.embedding),analysis:summary});
  $('refine').value='';
  $('referenceAudio').value=$('profileName').value=$('speakerFile').value='';
  profileStatus('');$('manualModel').open=false;
 }catch(e){
  if(!loaded)$('activeVoice').textContent='No model loaded';
  profileStatus(signal.aborted?'Voice creation canceled.':e.message);
  return;
 }finally{
  profileJob=null;lockPicker(false);setQuick(!!loaded);$('cancelProfile').hidden=true;
  for(const id of fields)$(id).disabled=false;
 }
 msg(name+' saved · '+summary+'.'+(cached?'':' Storage was low. Creating another voice will require a model download.'));
 if(!signal.aborted)await useProfile(saved);
});

// RVC has independent generators for these speakers. Fast live can use their vectors too.
for(const id of RVC_IDS){
 const v=catalog[id];
 if(!presets[id])$('rvcTargets').append(new Option(v.name,id));
 $('rvcChoice').append(new Option(v.name,id));
}
on('loadRvc',async()=>{
 auth();idle();
 $('starterVoice').value=val('rvcChoice');
 $('starterBackend').value=val('rvcDevice');
 changePicker();openLive();
 await loadStarter();
});
const featured=['Older voices · historical','Kid-style characters','Vintage TV','Historical speeches'];
const groups=[...new Set([...featured,...Object.values(catalog).map(v=>v.group).sort()])];
for(const group of groups){
 const opt=document.createElement('optgroup');
 opt.label=group;opt.className='liveTargets';
 for(const [key,v] of matches('',group)){
  if(!RVC_IDS.includes(key))opt.append(new Option(v.name,key));
 }
 if(opt.children.length)$('starterVoice').append(opt);
 $('accentFilter').append(new Option(group,group));
}
$('voiceCount').textContent=Object.keys(catalog).length;
function filterCatalog(){
 const chosen=val('starterVoice');
 const selected=matches(val('genderFilter'),val('accentFilter'));
 const select=$('voiceMatch');
 select.replaceChildren(...selected.map(([id,v])=>new Option(v.name,id)));
 if(selected.some(([id])=>id===chosen))select.value=chosen;
 if(!selected.length)select.append(new Option('No matching voices',''));
 $('matchedCount').textContent=selected.length+' found';
}
$('genderFilter').onchange=$('accentFilter').onchange=filterCatalog;
filterCatalog();
for(const group of [...featured,'']){
 const button=document.createElement('button');
 button.textContent=group||'All English voices';
 button.onclick=()=>{
  if($('starterVoice').disabled){msg('Finish the current audio session before changing voices.');return;}
  openLive();
  if(val('starterBackend')!=='stream'){
   $('starterBackend').value='stream';changePicker();
  }
  $('accentFilter').value=group;
  $('genderFilter').value='';
  filterCatalog();$('browseVoices').open=true;
  $('voiceMatch').focus();
 };
 $('collections').append(button);
}
$('adaptStrength').oninput=()=>{
 const value=num('adaptStrength');
 $('strengthValue').value=value===0?'0% · profile only':value+'%';
};
$('adaptStrength').onchange=async()=>{
 const v=profiles.get(val('starterVoice'));
 if(!v?.adapter)return;
 const updated={...v,strength:num('adaptStrength')};
 profiles.set(v.id,updated);
 try{await put('settings',updated);}
 catch{msg('Strength changed for this session only. Check device storage.');}
};
async function chooseMatch(){
 const id=val('voiceMatch');
 if(!id)throw Error('Select a matching voice.');
 if(loaded?.backend==='stream'&&loaded.selection===id&&!pickerChanged)return;
 auth();idle();
 $('starterVoice').value=id;
 $('starterBackend').value='stream';
 changePicker();
 await loadStarter();
}
on('useMatch',async()=>{await chooseMatch();$('browseVoices').open=false;});
on('hearMatch',async()=>{
 auth();idle();
 $('samplePlayer').pause();
 await chooseMatch();
 ready();idle();converting=true;lockPicker(true);setQuick(false);
 try{
  const {sample}=await import('./sample.js');
  starterStatus('Rendering sample · '+loaded.source+'…');
  const {pcm}=await decode(sample);
  const r=await convertChunk(pcm,0);
  play('samplePlayer',wav(r.pcm,r.rate));
  $('samplePlayer').hidden=false;
  starterStatus('Ready · '+loaded.source+'.');
  await $('samplePlayer').play().catch(()=>msg('Press play to hear the sample.'));
 }catch(e){starterStatus('Sample failed. '+e.message);throw e;}
 finally{converting=false;lockPicker(false);setQuick(!!loaded);}
});

let frontEnd=null, pickerChanged=false, opening=null, quickSession=null, closing=false;
let streamProvider='WASM SIMD';
const engineName=b=>({stream:'MeanVC2 · '+streamProvider,webgpu:'RVC · WebGPU requested',wasm:'RVC · hybrid requested',cpu:'RVC · WASM CPU'}[b]);
function engineControls(backend){
 const fast=backend==='stream';
 $('fileSteps').closest('label').hidden=$('precisionLabel').hidden=$('browseVoices').hidden=!fast;
 for(const opt of document.querySelectorAll('.liveTargets'))opt.hidden=opt.disabled=!fast;
 $('myVoices').hidden=!fast||!profiles.size;
 $('myVoices').disabled=!fast;
 const target=profiles.get(val('starterVoice'))??catalog[val('starterVoice')];
 $('adaptControl').hidden=!fast||!target?.adapter;
 $('mixCaption').textContent=target?.calibration!=null?'Test phrase · '+target.calibration+'% matched closest':'Profile only → trained';
 if(!fast&&!RVC_IDS.includes(val('starterVoice')))$('starterVoice').value='en_m';
 if(!fast)$('rvcChoice').value=val('starterVoice');
 $('accelerationLabel').hidden=$('speedLabel').hidden=$('bufferLabel').hidden=!fast;
 document.querySelectorAll('.rvcOnly').forEach(x=>x.hidden=fast);
 $('fileShift').closest('label').hidden=fast;
 $('engineNote').textContent=fast?(val('precision')==='studio'?'Studio · 184 MB total · higher precision, heavier on your device.':'Compact · 74 MB · recommended for live speech on Chromebooks.'):'RVC downloads a 189 MB shared encoder and about 56 MB per voice. Choose Fast live if audio breaks up or WebGPU is unavailable.';
}
function changePicker(){
 pickerChanged=true;
 setQuick(false);
 engineControls(val('starterBackend'));
 starterStatus('Start live or load the selected voice to apply these settings.');
}
$('starterBackend').onchange=()=>{
 if(val('starterBackend')!=='stream'&&!RVC_IDS.includes(val('starterVoice')))$('starterVoice').value='en_m';
 changePicker();
};
$('starterVoice').onchange=()=>{
 if(!RVC_IDS.includes(val('starterVoice')))$('starterBackend').value='stream';
 changePicker();
};
$('precision').onchange=$('acceleration').onchange=changePicker;
engineControls(val('starterBackend'));
function lockPicker(value){
 for(const id of ['precision','accentFilter','genderFilter','voiceMatch','hearMatch','useMatch','starterBackend','starterVoice','downloadStarter','prepareStarter','acceleration','createProfile','addProfile','loadRvc','fitVoice'])$(id).disabled=value;
}
async function initModel(m,checkpoint=null){
 idle();auth();
 if(m.tail&&m.tail.bodySHA256!==m.generatorHash)throw Error('Split manifest SHA-256 does not match frozen graph');
 const fast=m.backend==='stream';
 if(worker&&((loaded?.backend==='stream')!==fast||(fast&&loaded.precision!==m.precision)))endWorker();
 if(m.adapter&&loaded?.selection!==m.selection){
  const v=profiles.get(m.selection);
  $('adaptStrength').value=String(v?.strength??v?.calibration??50);$('adaptStrength').oninput();
 }
 initializing=true;loaded=null;setQuick(false);
 $('activeVoice').textContent='Loading voice…';
 $('modelStatus').textContent='Initializing local inference sessions…';
 const opts=fast?{backend:m.backend,graphs:m.graphs,embedding:m.embedding,adapter:m.adapter,acceleration:m.acceleration}:
  {encoder:m.encoder,model:m.generator,rmvpe:m.pitch,tail:m.tail,config:m.config,checkpoint,backend:m.backend};
 try{
  // Keep the serial graphs available for preview, file conversion and devices
  // where a second worker would strain memory. Reuse both workers on voice change.
  let prepare;
  if(fast&&!frontEnd&&navigator.hardwareConcurrency>=4&&(navigator.deviceMemory??4)>=4){
   try{
    const extra=frontEnd=new Encoder();
    prepare=extra.init(m.graphs).catch(e=>{
     if(frontEnd===extra){extra.close();frontEnd=null;log('Using one voice worker. '+e.message);}
    });
   }catch(e){log('Using one voice worker. '+e.message);}
  }
  const [status]=await Promise.all([rpc('init',{options:opts}),prepare]);
  status.parallelEncoder=!!frontEnd;
  loaded=m;trained=checkpoint;index=null;pickerChanged=false;
  $('modelStatus').textContent=pretty({...status,bodySHA256:m.generatorHash,encoderSHA256:m.encoderHash,splitTail:!!m.tail});
  $('activeVoice').textContent=(checkpoint?'Adapted RVC · ':'')+(m.source||m.config.version)+' · '+m.config.sampleRate+' Hz';
  if(fast)streamProvider=status.provider;
  $('gpu').textContent=engineName(m.backend);
  if(catalog[m.selection]||profiles.has(m.selection))$('starterVoice').value=m.selection;
  $('starterBackend').value=m.backend;
  engineControls(m.backend);setQuick(true);
  if(fast&&status.acceleration)$('engineNote').textContent=(m.precision==='studio'?'Studio FP32':'Compact INT8')+' · 160 ms blocks · '+status.acceleration;
  $('latency').textContent='—';$('inputLevel').textContent=$('outputLevel').textContent='';
  $('liveMetrics').textContent='Start to measure processing time, playback buffer and dropped blocks.';
  canvasDraw('inputWave',[]);canvasDraw('outputWave',[]);
  $('quickStatus').textContent='Ready. Record or select audio to compare voices.';
  starterStatus('Ready · '+(m.source||'Imported RVC')+'.');
  log('Loaded '+engineName(m.backend));
  checkOffline();
 }catch(e){
  endWorker();
  $('modelStatus').textContent=e.message;
  $('activeVoice').textContent='Model unavailable';
  throw e;
 }finally{initializing=false;}
}
const preparedKey='encoder:fp32:'+MODEL_PACK.contentvec.sha256;
async function activeModel(){
 const m=await get('models','active');
 if(!m?.sharedEncoder)return m;
 const encoder=(await get('settings',preparedKey))?.blob;
 const generator=m.generator??(await get('settings','asset:'+m.generatorHash))?.blob;
 if(!encoder||!generator)throw Error('Shared RVC files missing. Load this voice again from Voice library.');
 return {...m,encoder,generator};
}
async function saveActiveModel(m){
 if(!m.sharedEncoder)return put('models',m);
 // Store a reference to the shared encoder and original generator instead
 // of duplicating hundreds of MB for every speaker and each active voice.
 const {encoder,generator,...meta}=m;
 if(m.tail)meta.generator=generator;
 return put('models',meta);
}
async function importModels(split=false){auth();await beforeModelChange();const encoder=$('encoder').files[0],originalGenerator=$('generator').files[0],pitch=$('pitchModel').files[0],tailFile=$('tail').files[0];if(!encoder||!originalGenerator)throw Error('Select encoder and generator files');let generator=originalGenerator,tail=tailFile?validateTail(JSON.parse(await tailFile.text())):null;if(split){if(tailFile)throw Error('Choose the original generator without a tail manifest');const result=await splitOnnx(originalGenerator,modelConfig());generator=result.body;tail=result.tail;}
 const m={id:'active',encoder,generator,pitch,tail,config:modelConfig(),backend:val('backend'),generatorHash:await hash(generator),encoderHash:await hash(encoder),pitchHash:pitch?await hash(pitch):null};if(tail&&tail.bodySHA256!==m.generatorHash)throw Error('Split manifest hash mismatch');await put('models',m);await initModel(m);}
on('saveModels',()=>importModels(false));on('splitImport',()=>importModels(true));
on('loadModels',async()=>{
 auth();await beforeModelChange();
 const m=await activeModel();
 if(!m){$('starterBackend').value='stream';await loadStarter();return;}
 m.backend=val('backend');
 if(RVC_IDS.includes(m.selection)&&m.compatibilityRevision!==7&&!m.tail){
  $('starterVoice').value=m.selection;$('starterBackend').value=m.backend;
  await loadStarter();return;
 }
 selectModel(m);await initModel(m);
});
let downloadController=null;
const setQuick=enabled=>{$('quickMic').disabled=$('quickConvert').disabled=!enabled||pickerChanged;};
function starterStatus(text){$('downloadStatus').textContent=$('trainModelStatus').textContent=text;}
function selectModel(m){$('version').value=m.config.version;$('rate').value=m.config.sampleRate;$('speaker').value=m.config.speaker;$('fixedFrames').value=m.config.fixedFrames??0;$('backend').value=m.backend;}
function assetLoader(signal,update,miss=()=>{}){
 return async(label,asset)=>{
  signal.throwIfAborted();
  const id='asset:'+asset.sha256;
  let cached;
  try{cached=await get('settings',id);}catch{miss();}
  if(cached?.blob?.size===asset.bytes)return cached.blob;
  let last=0;
  const blob=await downloadAsset(asset,signal,(n,total,speed)=>{
   if(n!==total&&performance.now()-last<80)return;
   last=performance.now();
   update(label+' · '+(n/1e6).toFixed(1)+' / '+(total/1e6).toFixed(1)+' MB · '+(speed/1e6).toFixed(1)+' MB/s');
  });
  try{await put('settings',{id,blob});}catch(e){miss();log(e.message);}
  return blob;
 };
}
async function loadStarter(split=false){
 auth();await beforeModelChange();if(downloadController)throw Error('Download active');
 const selection=val('starterVoice'),backend=split?'webgpu':val('starterBackend');
 const voice=profiles.get(selection)??catalog[selection];
 if(!voice)throw Error('Select an available voice first.');
 if(backend!=='stream'&&!RVC_IDS.includes(selection))throw Error('That voice uses Fast live. Choose one of the ten trained RVC voices first.');
 const {embedding}=voice,source=voice.name+(voice.adapter&&!voice.synthetic?' · trained':'');
 const {signal}=downloadController=new AbortController();
 lockPicker(true);setQuick(false);$('cancelDownload').disabled=false;converting=true;
 let memoryOnly=false;
 const load=assetLoader(signal,starterStatus,()=>{memoryOnly=true;});
 try{
  let m;
  if(backend==='stream'){
   starterStatus('Opening the shared live voice models…');
   const precision=val('precision');
   const graphs=loaded?.backend==='stream'&&loaded.precision===precision?loaded.graphs:await loadStreamPack(load,precision);
   m={backend,graphs,precision,selection,source,embedding,adapter:voice.adapter,acceleration:val('acceleration'),config:{sampleRate:16000}};
  }else{
   if(backend!=='cpu'&&!(await navigator.gpu?.requestAdapter()))throw Error('No WebGPU adapter. Choose Fast live for local conversion.');
   starterStatus('Checking verified English RVC model…');
   let asset=await getVerifiedEnglish(selection,signal);
   const infoKey='english:v7:'+selection;
   if(asset){try{await put('settings',{id:infoKey,asset});}catch{memoryOnly=true;}}
   else asset=(await get('settings',infoKey))?.asset;
   if(!asset)throw Error('The verified RVC model is unavailable. Try Fast live or reconnect to download RVC.');
   const prepared=await get('settings',preparedKey);
   let encoder=prepared?.blob,encoderHash=prepared?.sha256;
   if(!encoder){
    const raw=await load('ContentVec',MODEL_PACK.contentvec);
    starterStatus('Preparing the shared RVC encoder in FP32…');
    encoder=await promoteFp16(raw);
    encoderHash=await hash(encoder);
    // The checked FP32 version is all subsequent loads need. Keep the
    // smaller original if there is insufficient space to save the upgrade.
    try{
     await put('settings',{id:preparedKey,blob:encoder,sha256:encoderHash});
     await del('settings','asset:'+MODEL_PACK.contentvec.sha256);
    }catch{memoryOnly=true;}
   }
   let generator=await load('RVC '+source,asset),tail=null;
   const config={version:'v2',speaker:0,fixedFrames:0,sampleRate:asset.sampleRate,noiseScale:.666};
   if(split){
    starterStatus('Preparing the final convolution for training…');
    const parts=await splitOnnx(generator,config);
    generator=parts.body;tail=parts.tail;
   }
   m={id:'active',encoder,generator,tail,config,backend,generatorHash:tail?.bodySHA256??asset.sha256,
      encoderHash:encoderHash??await hash(encoder),pitchHash:null,source,selection,sharedEncoder:true,compatibilityRevision:7};
   selectModel(m);
  }
  signal.throwIfAborted();
  starterStatus('Warming up '+source+(backend==='stream'&&m.acceleration!=='cpu'?' and checking acceleration…':'…'));
  $('cancelDownload').disabled=true;
  converting=false;
  await initModel(m);
  if(backend!=='stream'&&!memoryOnly){
   try{await saveActiveModel(m);checkOffline();}catch{memoryOnly=true;}
  }
  if(split)starterStatus(source+' ready for final-layer training.');
  if(memoryOnly)starterStatus(source+' ready. Browser storage is unavailable, so some files will need to download again.');
 }catch(e){
  starterStatus(signal.aborted?'Download canceled.':'Voice setup failed. '+e.message);
  throw e;
 }finally{
  converting=false;downloadController=null;
  lockPicker(false);setQuick(!!loaded);$('cancelDownload').disabled=true;
 }
}
on('downloadStarter',()=>loadStarter(false));
on('prepareStarter',()=>loadStarter(true));
on('cancelDownload',()=>downloadController?.abort());
function microphone(){
 const id=val('mic');
 const raw=$('rawMic').checked?{noiseSuppression:false,autoGainControl:false,echoCancellation:false}:{};
 return navigator.mediaDevices.getUserMedia({audio:{channelCount:1,...raw,...(id?{deviceId:{exact:id}}:{})}});
}
async function preview(blob){
 ready();idle();converting=true;setQuick(false);
 $('quickStatus').textContent='Converting locally…';$('quickSave').disabled=true;quickBlob=null;
 $('quickOutput').removeAttribute('src');$('quickOutput').load();
 try{
  const a=await decode(blob);
  const limit=loaded.config.fixedFrames?Math.min(96000,loaded.config.fixedFrames*160):96000;
  const pcm=a.pcm.slice(0,limit);
  if(pcm.length<3200)throw Error('Record at least 0.2 seconds of audio');
  play('quickOriginal',wav(pcm,16000));
  const r=await convertChunk(pcm,num('shift'));
  if(r.silence)throw Error('The source is silent. Check the microphone selection and input level.');
  quickBlob=wav(r.pcm,r.rate);
  play('quickOutput',quickBlob);
  $('quickSave').disabled=false;
  $('quickStatus').textContent='Converted '+(r.pcm.length/r.rate).toFixed(2)+' s in '+(r.ms/1000).toFixed(2)+' s · '+engineName(loaded.backend)+' · '+(loaded.source||'Imported voice')+'\nInput RMS '+r.inputStats.rms.toFixed(5)+' · Output RMS '+r.outputStats.rms.toFixed(5)+' · Encoder '+Math.round(r.encoderMs)+' ms · Synthesis '+Math.round(r.synthesisMs)+' ms';
 }catch(e){$('quickStatus').textContent='Conversion failed. '+e.message;throw e;}
 finally{converting=false;setQuick(!!loaded);}
}
on('quickConvert',async()=>{const file=$('quickFile').files[0];if(!file)throw Error('Select an audio file first');await preview(file);});
on('quickMic',async()=>{
 ready();idle();quickRecording=true;setQuick(false);
 const session=quickSession={};
 let stream,timer;
 try{
  stream=await microphone();if(session!==quickSession)return;
  const mr=session.mr=new MediaRecorder(stream),chunks=[];
  const recorded=new Promise((resolve,reject)=>{
   mr.ondataavailable=e=>{if(e.data.size)chunks.push(e.data);};
   mr.onerror=e=>reject(e.error);
   mr.onstop=()=>resolve(new Blob(chunks,{type:mr.mimeType}));
  });
  $('quickStatus').textContent='Recording for 4 seconds. Speak now.';
  mr.start();timer=setTimeout(()=>{if(mr.state!=='inactive')mr.stop();},4000);
  const blob=await recorded;
  stream.getTracks().forEach(t=>t.stop());
  if(session!==quickSession)return;
  quickRecording=false;await preview(blob);
 }finally{
  clearTimeout(timer);stream?.getTracks().forEach(t=>t.stop());
  if(session===quickSession){quickSession=null;quickRecording=false;setQuick(!!loaded);}
 }
});
let convertedPth=null;
on('convertPth',async()=>{auth();await beforeModelChange();const f=$('pthFile').files[0];if(!f)throw Error('Choose a local RVC v2 PTH');converting=true;$('convertPth').disabled=true;$('pthSave').disabled=$('pthLoad').disabled=true;try{$('pthStatus').textContent='Converting locally…';convertedPth=await convertPth(f);await put('settings',{id:'lastConvertedPth',...convertedPth,name:f.name});$('pthStatus').textContent='ONNX created: '+(convertedPth.generator.size/1e6).toFixed(1)+' MB; '+convertedPth.sampleRate+' Hz; dynamic frames. Import via Model Manager with ContentVec or use Load converted voice.';$('pthSave').disabled=$('pthLoad').disabled=false;}catch(e){$('pthStatus').textContent=e.message;throw e;}finally{converting=false;$('convertPth').disabled=false;}});
on('pthSave',()=>{if(convertedPth)download(convertedPth.generator,'converted-rvc-v2.onnx');});
async function getStarterEncoder(){const key='encoder:fp32:'+MODEL_PACK.contentvec.sha256;const prepared=await get('settings',key);if(prepared?.blob)return prepared.blob;let encoder=(await get('settings','asset:'+MODEL_PACK.contentvec.sha256))?.blob;if(!encoder){encoder=await downloadAsset(MODEL_PACK.contentvec,undefined,(n,total)=>$('pthStatus').textContent='Downloading ContentVec '+(n/1e6).toFixed(1)+' MB');await put('settings',{id:'asset:'+MODEL_PACK.contentvec.sha256,blob:encoder});}encoder=await promoteFp16(encoder);await put('settings',{id:key,blob:encoder});return encoder;}
async function loadSingleGenerator(blob,rate,name,split=false){
 auth();await beforeModelChange();converting=true;
 try{$('pthStatus').textContent='Inspecting ONNX input shape and sample rate…';const info=await inspectGenerator(blob,rate);const config={version:info.version,sampleRate:info.sampleRate,speaker:0,fixedFrames:info.fixedFrames};$('pthStatus').textContent='Preparing cached ContentVec encoder…';const encoder=await getStarterEncoder();let generator=await promoteFp16(blob),tail=null;
 if(split){$('pthStatus').textContent='Preparing final convolution for experimental training…';const parts=await splitOnnx(generator,config);generator=parts.body;tail=parts.tail;}
 const m={id:'active',encoder,generator,tail,config,backend:split?'webgpu':val('backend'),generatorHash:tail?.bodySHA256??await hash(generator),encoderHash:await hash(encoder),pitchHash:null,source:name};
 selectModel(m);converting=false;await initModel(m);await put('models',m);$('pthStatus').textContent=(split?'Training model loaded. Open RVC fine-tuning.':'Model loaded. Open Live converter and use Quick voice test first.')+' '+config.sampleRate+' Hz, '+(config.fixedFrames||'dynamic')+' frames.';openPage(split?'training':'live');
 }catch(e){$('pthStatus').textContent='Load failed: '+e.message;throw e;}finally{converting=false;}
}
on('pthLoad',async()=>{const v=convertedPth??await get('settings','lastConvertedPth');if(!v)throw Error('Convert or select an ONNX file first');await loadSingleGenerator(v.generator,v.sampleRate,v.name??'Local PTH conversion');});
on('onnxLoad',async()=>{const f=$('singleOnnx').files[0];if(!f)throw Error('Choose your exported ONNX');await loadSingleGenerator(f,num('rate'),f.name);});
on('onnxTrain',async()=>{const f=$('singleOnnx').files[0];const v=convertedPth??await get('settings','lastConvertedPth');if(!f&&!v)throw Error('Choose an ONNX or convert a PTH first');await loadSingleGenerator(f??v.generator,f?num('rate'):v.sampleRate,f?.name??v.name??'Local PTH conversion',true);});
on('activeTrain',async()=>{auth();await beforeModelChange();const active=loaded??await activeModel();if(active?.backend==='stream'){await loadStarter(true);openPage('training');return;}if(!active)throw Error('Load a voice first');if(active.tail){await initModel({...active,backend:'webgpu'});openPage('training');return;}converting=true;try{$('trainModelStatus').textContent='Splitting active model…';const {body,tail}=await splitOnnx(active.generator,active.config);const m={...active,id:'active',generator:body,tail,generatorHash:tail.bodySHA256,backend:'webgpu'};converting=false;await initModel(m);await saveActiveModel(m);$('trainModelStatus').textContent='Training model loaded';openPage('training');}catch(e){$('trainModelStatus').textContent=e.message;throw e;}finally{converting=false;}});
get('settings','lastConvertedPth').then(v=>{if(v&&!convertedPth){convertedPth=v;$('pthSave').disabled=$('pthLoad').disabled=false;$('pthStatus').textContent='Previously converted ONNX restored from local storage.';}}).catch(e=>log(e.message));
on('resetProcessing',async()=>{downloadController?.abort();profileJob?.abort();cancelQuick();stopConvert=true;if(worker)endWorker('Stopped by user');if(live||opening)await stopLive();$('quickStatus').textContent='Processing stopped. Reload your cached model to retry.';msg('Stopped inference and released the model session. Saved files and checkpoints are unchanged.');});
on('quickSave',()=>{if(quickBlob)download(quickBlob,'resonance-pretrained-preview.wav');});
$('consent').addEventListener('change',async()=>{
 if(!$('consent').checked){
  downloadController?.abort();profileJob?.abort();
  if(live||opening)await stopLive();
  cancelQuick();
 }
});
function cancelQuick(){
 const mr=quickSession?.mr;
 quickSession=null;quickRecording=false;
 if(mr&&mr.state!=='inactive')mr.stop();
}
on('deleteModels',async()=>{idle();if(!confirm('Remove locally cached model files?'))return;for(const id of await keys('models'))await del('models',id);for(const key of await keys('settings'))if(key.startsWith('asset:')||key.startsWith('encoder:')||key.startsWith('english:'))await del('settings',key);endWorker();trained=null;setQuick(false);$('activeVoice').textContent='No model loaded';$('modelStatus').textContent='Models removed';starterStatus('Local model cache cleared.');checkOffline();});
const baseKey=m=>[m.generatorHash,m.encoderHash,m.pitchHash??'autocorr',m.config.version,m.config.sampleRate,m.config.speaker,m.config.fixedFrames??0].join(':');
async function trainRun(resume=false){
 ready();idle();if(!loaded.tail)throw Error('Training requires split RVC graph and manifest');if(loaded.backend!=='webgpu')throw Error('Training requires a WebGPU-requested frozen network');let options;
 if(resume){const ids=await keys('checkpoints');let latest;for(const id of ids){const c=await get('checkpoints',id);if(c.options.cacheKey===baseKey(loaded)&&(!latest||c.created>latest.created))latest=c;}if(!latest)throw Error('No matching checkpoint');const m=loaded;await initModel(m,latest.state);project=latest.id;options={...latest.options,epochs:Math.max(num('epochs'),latest.epoch+1),beginEpoch:latest.epoch,beginBatch:latest.batch};}
 else{if(trained?.step){const m=loaded;await initModel(m);}const ids=await keys('segments');if(ids.length<2)throw Error('Prepare at least two segments');const sources=new Map();for(const id of ids){const s=await get('segments',id);if(!sources.has(s.source))sources.set(s.source,[]);sources.get(s.source).push(id);}
 let validation,train;if(sources.size>1){const groups=[...sources.values()];validation=groups.slice(-Math.max(1,Math.floor(groups.length*.2))).flat();train=ids.filter(id=>!validation.includes(id));}else{validation=ids.slice(-Math.max(1,Math.floor(ids.length*.2)));train=ids.slice(0,-validation.length);log('Warning: validation shares source recording; not independent speaker test.');}
 project=uid();options={ids:train,validation,epochs:Math.floor(num('epochs')),lr:num('lr'),project,cacheKey:baseKey(loaded)};}
 if(options.epochs<1||options.epochs>10000||options.lr<=0||options.lr>.01)throw Error('Invalid training settings');
 training=true;history=[];$('train').disabled=$('resume').disabled=true;$('pause').disabled=false;$('saveVoice').disabled=true;try{const result=await rpc('train',{options});trained=result.state;$('saveVoice').disabled=!trained?.step;msg(result.paused?'Paused. Last completed step saved.':'Training run ended. Listen to conversion before judging quality.');}finally{training=false;$('train').disabled=$('resume').disabled=false;$('pause').disabled=true;}
}
on('train',()=>trainRun(false));on('resume',()=>trainRun(true));on('pause',()=>worker?.postMessage({type:'stop'}));
on('buildIndex',async()=>{ready();idle();if(loaded.backend==='stream')throw Error('Retrieval indexes require RVC.');const ids=await keys('segments');if(!ids.length)throw Error('Prepare dataset segments first');$('buildIndex').disabled=true;converting=true;try{index=await rpc('index',{ids});$('indexStatus').textContent=`${index.data.length/index.dim} real ContentVec vectors; ${index.data.byteLength.toLocaleString()} bytes`;await put('settings',{id:'retrieval:'+baseKey(loaded),index});}finally{converting=false;$('buildIndex').disabled=false;}});
async function refreshVoices(){const root=$('voicesList');root.replaceChildren();for(const id of await keys('voices')){const v=await get('voices',id);item(root,v.name,`${v.state.step} updates • ${v.config.version} • ${date(v.created)}`,[['Load',async()=>{const m=await activeModel();if(!m||baseKey(m)!==v.baseKey)throw Error('Matching cached base models required');await initModel(m,v.state);index=v.index??null;}],['Export',()=>download(new Blob([JSON.stringify(v)],{type:'application/json'}),v.name.replace(/[^a-z0-9_-]/gi,'_')+'.resonance.json')],['Delete',async()=>{idle();await del('voices',id);await refreshVoices();}]]);}}
on('saveVoice',async()=>{ready();if(!trained?.step)throw Error('No completed parameter updates');const name=val('voiceName').trim();if(!name)throw Error('Name required');const state=trained,v={format:'resonance-voice-v1',id:uid(),name,created:Date.now(),baseKey:baseKey(loaded),config:loaded.config,state,index:index?{dim:index.dim,data:Array.from(index.data)}:null};await put('voices',v);await refreshVoices();msg('Actual final-layer weights and optimizer state saved.');});
on('importVoice',async()=>{auth();idle();const f=$('importVoiceFile').files[0];if(!f)throw Error('Choose voice JSON');const v=JSON.parse(await f.text());if(v.format!=='resonance-voice-v1'||!v.state||!Number.isInteger(v.state.step)||v.state.step<1||typeof v.baseKey!=='string'||typeof v.name!=='string'||!['weights','m','v'].every(k=>Array.isArray(v.state[k])&&v.state[k].length<=4096&&v.state[k].every(Number.isFinite)))throw Error('Unsupported voice package');v.id=uid();await put('voices',v);await refreshVoices();});
async function convertChunk(pcm,shift,options={}){
 const retrieval=index?num('mix'):0;
 return rpc('convert',{pcm,options:{shift,index:retrieval?index:null,retrieval,strength:num('adaptStrength')/100,steps:num('quality')||2,...options}},[pcm.buffer]);
}
async function refreshOutputs(){const root=$('outputList');root.replaceChildren();for(const id of await keys('outputs')){const r=await get('outputs',id);item(root,r.name,date(r.created),[['Play',()=>play('convertedAudio',r.blob)],['WAV',()=>download(r.blob,r.name+'.wav')],['Delete',async()=>{await del('outputs',id);await refreshOutputs();}]]);}}
on('convert',async()=>{ready();idle();const files=[...$('convertFiles').files],steps=num('fileSteps')||num('quality')||2;if(!files.length)throw Error('Choose source audio');converting=true;stopConvert=false;$('convert').disabled=true;$('cancelConvert').disabled=false;try{for(const f of files){const a=await decode(f),parts=[];let totalMs=0;const hop=loaded.backend==='stream'?96000:32000,pad=3200;let rate=loaded.config.sampleRate;for(let i=0;i<a.pcm.length&&!stopConvert;i+=hop){const start=Math.max(0,i-pad),end=Math.min(a.pcm.length,i+hop+pad),r=await convertChunk(a.pcm.slice(start,end),num('fileShift'),{steps});rate=r.rate;const trim=Math.round((i-start)*rate/16000),count=Math.min(r.pcm.length-trim,Math.round(Math.min(hop,a.pcm.length-i)*rate/16000));if(count<=0)throw Error('Invalid generated duration');const part=r.pcm.slice(trim,trim+count);const fade=Math.min(Math.round(rate*.005),part.length>>1);for(let j=0;j<fade;j++){part[j]*=j/fade;part[part.length-j-1]*=j/fade;}parts.push(part);totalMs+=r.ms;$('convertStatus').textContent=`${f.name}: ${Math.min(100,100*(i+hop)/a.pcm.length).toFixed(0)}% • ${totalMs.toFixed(0)} ms inference`;}if(stopConvert)break;const pcm=concat(parts),blob=wav(pcm,rate);await put('outputs',{id:uid(),name:f.name.replace(/\.[^.]+$/,'')+' converted',blob,created:Date.now()});play('convertedAudio',blob);await refreshOutputs();msg('Converted '+f.name+' locally.');}}finally{converting=false;$('convert').disabled=false;$('cancelConvert').disabled=true;}});
on('cancelConvert',()=>stopConvert=true);
async function listMics(){
 try{
  const devices=await navigator.mediaDevices.enumerateDevices(),select=$('mic'),current=select.value;
  select.replaceChildren(new Option('Default device',''));
  for(const d of devices.filter(x=>x.kind==='audioinput'&&x.deviceId&&x.deviceId!=='default')){
   select.append(new Option(d.label||'Microphone '+select.options.length,d.deviceId));
  }
  if([...select.options].some(o=>o.value===current))select.value=current;
 }catch{}
}
function liveState(text,mode=''){
 $('liveState').textContent=text;$('liveState').dataset.mode=mode;
}
function lockLive(active){
 $('startLive').disabled=active;
 $('stopLive').disabled=!active;
 $('rawMic').disabled=$('mic').disabled=$('chunk').disabled=$('quality').disabled=$('buffer').disabled=active;
 lockPicker(active);setQuick(!active&&!!loaded);
}
function level(rms){return rms<.00001?'quiet':Math.round(20*Math.log10(rms))+' dBFS';}
function showMetrics(s){
 const result=s.result;
 if(!result)return;
 const {rtf,elapsed,input,outputRms,steps,blocks,silence}=result;
 const lag=Math.round((s.metrics.queued||0)*1000/s.ctx.sampleRate);
 const dropped=s.queue.dropped+(s.metrics.dropped||0);
 const waiting=s.queue.pending.length+(s.ahead?1:0);
 $('inputLevel').textContent=level(input);$('outputLevel').textContent=level(outputRms);
 $('latency').textContent=Math.round(elapsed)+' ms per '+Math.round(1000*s.pipeline.config.seconds)+' ms block';
 $('liveMetrics').textContent=[
   'Block load '+Math.round(rtf*100)+'%',s.pipeline.fast?steps+(steps===1?' step':' steps'):Math.round(result.encoderMs)+' ms encoder · '+Math.round(result.synthesisMs)+' ms generator',
   lag+' ms buffered',waiting+' waiting',dropped+' dropped', (s.metrics.underruns||0)+(s.metrics.underruns===1?' playback gap':' playback gaps')
 ].join(' · ');
 if(s.draining)liveState(s.overload?'Device overloaded · finishing captured speech…':'Finishing last words…');
 else if(blocks<3)liveState('Filling playback buffer…');
 else if(rtf>1)liveState(s.pipeline.fast?(steps===1?'Falling behind · close busy tabs or use a recorded test':'Falling behind · use Fastest'):'Falling behind · try Fast live','bad');
 else if(silence)liveState('Listening · check mic if speaking');
 else liveState($('monitor').checked?'Live':'Live · monitor muted','good');
}
function prepareNext(s){
 if(!s.encoder||s.ahead||!s.queue.pending.length)return;
 const item=s.queue.next();
 s.ahead=s.pipeline.prepare(item,s.encoder).catch(e=>{
  if(live===s){
   log('Returning to one worker. '+e.message);
   s.encoder.close();frontEnd=s.encoder=null;
  }
  return {...item,reset:true};
 });
}
async function pump(s){
 try{
  while(live===s){
   prepareNext(s);
   const item=s.ahead?await s.ahead:s.queue.next();
   s.ahead=null;
   if(!item||live!==s)break;
   prepareNext(s);
   if(s.rendered>=s.endSample)continue;
   const result=await s.pipeline.process(item,s.queue.pending.length+(s.ahead?1:0));
   if(live!==s)return;
   s.result=result;
   if(s.pipeline.fast){
    const done=s.take?.append(result.converted,s.rendered);
    s.rendered+=result.converted.length;
    if(done)finishTake(s);
   }
   let output=result.output;
   if(s.rendered>s.endSample){
    const padding=Math.round((s.rendered-s.endSample)*s.ctx.sampleRate/16000);
    output=output.subarray(0,Math.max(0,output.length-padding));
   }
   canvasDraw('outputWave',output);
   s.node.port.postMessage({type:'audio',pcm:output},[output.buffer]);
   showMetrics(s);
  }
 }catch(e){
  if(live===s){
   s.processing=null;
   await stopLive();
   liveState('Conversion failed','bad');
   $('liveMetrics').textContent=e.message;
   msg('Live conversion failed. '+e.message);
  }
 }finally{s.processing=null;flushPlayback(s);}
}
on('startLive',async()=>{
 auth();idle();$('samplePlayer').pause();
 if(!loaded||pickerChanged){
  $('startLive').disabled=true;
  try{await loadStarter();}finally{$('startLive').disabled=false;}
 }
 ready();idle();
 const token=opening={};
 lockLive(true);
 liveState('Waiting for microphone…');
 $('latency').textContent='—';
 $('liveMetrics').textContent='Starting local audio…';
 let stream,ctx;
 try{
  stream=await microphone();
  if(opening!==token)return;
  ctx=new AudioContext({latencyHint:'interactive'});
  await ctx.audioWorklet.addModule(new URL('./audio-worklet.js',import.meta.url));
  await ctx.resume();
  if(opening!==token)return;
  const node=new AudioWorkletNode(ctx,'resonance-stream',{channelCount:1,channelCountMode:'explicit',outputChannelCount:[1]});
  const gain=ctx.createGain(),dest=ctx.createMediaStreamDestination(),source=ctx.createMediaStreamSource(stream);
  gain.gain.value=$('monitor').checked?1:0;
  const pipeline=new LivePipeline(loaded,ctx.sampleRate,num('chunk'),val('quality'),
    (pcm,options)=>convertChunk(pcm,num('shift'),options));
  if(pipeline.fast)pipeline.config.bufferSeconds=num('buffer');
  const s={stream,ctx,node,gain,dest,source,pipeline,encoder:pipeline.fast?frontEnd:null,queue:new LiveQueue(pipeline.fast?24:1,pipeline.fast),metrics:{},record:null,rendered:0};
  node.port.onmessage=({data:m})=>{
   if(live!==s)return;
   if(m.type==='mark'){
    if(m.action==='finish')s.endSample=outputSample(m.frame,ctx.sampleRate);
    if(m.action==='start')s.take=new LiveTake(m.frame,ctx.sampleRate);
    else if(s.take){
     s.take.stop(m.frame);
     if(s.rendered>=s.take.end)finishTake(s);
    }
    return;
   }
   if(m.type==='captureEnd'){s.captureEnd=true;flushPlayback(s);return;}
   if(m.type==='drained'){
    // Let the final render quantum reach the destination before closing.
    setTimeout(()=>{if(live===s)stopLive();},Math.ceil(35+1000*(ctx.outputLatency||0)));
    return;
   }
   if(m.type==='metrics'){s.metrics=m;showMetrics(s);return;}
   if(m.type!=='chunk')return;
   canvasDraw('inputWave',m.pcm);
   const full=s.queue.push(m.pcm);
   if(full&&s.pipeline.fast&&!s.draining)finishLive(s,true);
   if(!s.processing)s.processing=pump(s);else prepareNext(s);
  };
  node.port.postMessage({type:'config',...pipeline.config,preserve:pipeline.fast});
  source.connect(node);node.connect(gain);gain.connect(ctx.destination);node.connect(dest);
  stream.getAudioTracks()[0].onended=()=>{if(live===s)finishLive(s);};
  live=s;opening=null;
  liveState('Listening…');
  $('liveRec').disabled=false;
  listMics();
 }catch(e){
  if(opening===token){
   lockLive(false);opening=null;
   liveState('Could not start microphone','bad');
   $('liveMetrics').textContent=e.name==='NotAllowedError'?'Allow microphone access in Chrome’s site settings, then start again.':e.message;
   throw e;
  }
 }finally{
  if(!live||live.stream!==stream){
   stream?.getTracks().forEach(t=>t.stop());
   await ctx?.close().catch(()=>{});
  }
 }
});
function flushPlayback(s){
 if(live!==s||!s.captureEnd||s.processing||s.ahead||s.queue.pending.length||s.flushing)return;
 s.flushing=true;
 s.node.port.postMessage({type:'flush'});
}
function finishLive(s,overload=false){
 if(!s?.pipeline.fast)return stopLive();
 if(s.draining)return;
 s.draining=true;s.overload=overload;
 $('liveRec').disabled=$('liveRecStop').disabled=true;
 $('stopLive').textContent='Stop now';
 liveState(overload?'Device overloaded · finishing captured speech…':'Finishing last words…');
 s.node.port.postMessage({type:'finish'});
 s.stream.getTracks().forEach(t=>t.stop());
 s.timeout=setTimeout(()=>{
  if(live===s){stopLive();msg('Device stalled. The last words may be incomplete. Try the Compact model.');}
 },20000);
}
async function stopLive(){
 opening=null;
 const s=live;
 if(!s){if(!closing)lockLive(false);liveState('Stopped');return;}
 live=null;
 clearTimeout(s.timeout);
 $('stopLive').textContent='Stop';
 if(s.take)finishTake(s);
 if(s.record&&s.record.state!=='inactive')s.record.stop();
 s.node.port.onmessage=null;s.source.disconnect();s.node.disconnect();s.gain.disconnect();
 s.stream.getTracks().forEach(t=>t.stop());
 s.dest.stream.getTracks().forEach(t=>t.stop());
 $('stopLive').disabled=$('liveRec').disabled=$('liveRecStop').disabled=true;
 closing=true;
 // A fast block is cheap to finish. Drain it before allowing the next session,
 // keeping the five WASM sessions warm. Cancel a stalled or heavy conversion.
 const closed=s.ctx.close().catch(()=>{});
 if(s.processing){
  if(s.pipeline.fast)await Promise.race([Promise.all([s.processing,s.ahead]),new Promise(resolve=>setTimeout(resolve,550))]);
  if(frontEnd?.current){frontEnd.close();frontEnd=null;}
  if(pending.size)endWorker('Live conversion stopped');
 }
 await closed;
 closing=false;
 lockLive(false);liveState('Stopped');
 if(s.overload)msg('Capture stopped to preserve queued speech. Try Compact and Fastest, or use File converter.');
 if(!loaded){
  pickerChanged=true;
  $('activeVoice').textContent='Stopped · Start live reloads cached models';
  starterStatus('Select Start live to reopen the cached voice.');
 }
}
on('stopLive',()=>live?.draining?stopLive():finishLive(live));
$('monitor').onchange=()=>{if(live)live.gain.gain.value=$('monitor').checked?1:0;};
async function saveTake(blob){
 play('liveAudio',blob);
 await put('outputs',{id:uid(),name:'Live conversion '+date(Date.now()),blob,created:Date.now()});
 await refreshOutputs();
}
async function finishTake(s){
 const take=s.take;s.take=null;
 try{
  const pcm=take.finish();
  if(!pcm.length)throw Error('No converted audio ready. Wait for speech before stopping.');
  await saveTake(wav(pcm,16000));
 }catch(e){msg(e.message);}
 finally{if(live===s&&!s.draining){$('liveRec').disabled=false;$('liveRecStop').disabled=true;}}
}
on('liveRec',()=>{
 if(!live)throw Error('Start conversion');
 if(live.pipeline.fast){
  live.node.port.postMessage({type:'mark',action:'start'});
  $('liveRec').disabled=true;$('liveRecStop').disabled=false;
  return;
 }
 const s=live,mr=new MediaRecorder(s.dest.stream),chunks=[],rate=loaded.config.sampleRate;
 mr.ondataavailable=e=>{if(e.data.size)chunks.push(e.data);};
 mr.onstop=async()=>{
  try{
   if(!chunks.length)throw Error('Recording was empty. Wait for audio before stopping.');
   const blob=new Blob(chunks,{type:mr.mimeType}),a=await decode(blob,rate),b=wav(a.pcm,a.rate);
   await saveTake(b);
  }catch(e){msg(e.message);}
  finally{if(live===s){$('liveRec').disabled=false;$('liveRecStop').disabled=true;}}
 };
 s.record=mr;mr.start(1000);
 $('liveRec').disabled=true;$('liveRecStop').disabled=false;
});
on('liveRecStop',()=>{
 if(live?.pipeline.fast){
  $('liveRecStop').disabled=true;
  live.node.port.postMessage({type:'mark',action:'stop'});
 }else if(live?.record?.state==='recording')live.record.stop();
});
on('checkGpu',async()=>{if(!navigator.gpu)throw Error('WebGPU unavailable');const adapter=await navigator.gpu.requestAdapter();if(!adapter)throw Error('No WebGPU adapter');const t={format:'resonance-rvc-tail-v1',rvcVersion:'v2',sampleRate:40000,channels:1,kernel:1,weights:[.2,0]};const tail=await createTail(t);try{const a=new Float32Array(400).fill(.5),y=new Float32Array(400).fill(.3),before=await tail.run(a,400,y,0,true);await tail.run(a,400,y,.001);const after=await tail.run(a,400,y,0,true),s=await tail.checkpoint();const passed=Math.abs(before.audio[0]-Math.tanh(.1))<1e-5&&after.loss<before.loss&&s.step===1&&s.weights[0]!==.2;$('gpu').textContent=passed?'GPU kernel test passed':'GPU kernel test failed';$('deviceStats').textContent=pretty({gpuKernelTest:passed,adapter:adapter.info?.description||adapter.info?.architecture||'Not disclosed',fp16:adapter.features.has('shader-f16'),maxBufferSize:adapter.limits.maxBufferSize,maxStorageBufferBindingSize:adapter.limits.maxStorageBufferBindingSize,threads:navigator.hardwareConcurrency,storage:await navigator.storage.estimate(),opfs:!!navigator.storage.getDirectory,lossBefore:before.loss,lossAfter:after.loss,steps:s.step,note:'Synthetic numerical kernel test only, not pretrained RVC voice validation'});}finally{tail.dispose();}});
on('persist',async()=>msg(await navigator.storage.persist()?'Persistent storage granted':'Persistence not granted by browser'));
async function checkOffline(){try{if(!('serviceWorker'in navigator))return;await navigator.serviceWorker.register('./sw.js');const r=await navigator.serviceWorker.ready;const c=await caches.open('resonance-live-2026-12-v12'),res=await c.match(new URL('assets.json',r.scope));if(!res)return;const items=await res.json();let n=0;for(const i of items)if(await c.match(new URL(i,r.scope)))n++;const saved=new Set(await keys('settings'));
 const fast=Object.values(graphs).every(([, ,digest])=>saved.has('asset:'+digest));
 const studio=Object.values(studioGraphs).every(([, ,digest])=>saved.has('asset:'+digest));
 const rvc=!!(await get('models','active'));
 $('offline').textContent=`Cached application assets ${n}/${items.length}. Compact ${fast?'cached':'not yet cached'}. Studio ${studio?'cached':'not yet cached'}. Speaker encoder ${saved.has('asset:'+speakerAsset.sha256)?'cached':'optional'}. RVC ${rvc?'cached':'not yet cached'}.`;}catch(e){$('offline').textContent='Offline cache unavailable: '+e.message;}}
refreshProfiles().catch(e=>log(e.message));refreshDataset().catch(e=>log(e.message));refreshVoices().catch(e=>log(e.message));refreshOutputs().catch(e=>log(e.message));listMics();checkOffline();
$('quickLink').onclick=e=>{e.preventDefault();$('newProfile').click();};
