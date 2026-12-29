// Bounded input and output queues; no inference in the audio callback.
class ResonanceStream extends AudioWorkletProcessor {
 constructor(){super();this.in=new Float32Array(Math.ceil(sampleRate*2));this.used=0;this.queue=[];this.offset=0;this.queued=0;this.chunk=Math.floor(sampleRate*.5);this.enabled=true;this.under=0;this.callbacks=0;this.dropped=0;this.port.onmessage=({data:m})=>{if(m.type==='config'){this.chunk=Math.min(this.in.length,Math.max(128,Math.round(sampleRate*m.seconds)));this.used=0;}if(m.type==='audio'){if(this.queued+m.pcm.length>sampleRate*2){this.dropped++;return;}this.queue.push(m.pcm);this.queued+=m.pcm.length;}if(m.type==='reset'){this.queue=[];this.queued=0;this.offset=0;}};}
 process(inputs,outputs){const input=inputs[0]?.[0],out=outputs[0]?.[0];if(!out)return true;
 if(input){let offset=0;while(offset<input.length){const n=Math.min(this.chunk-this.used,input.length-offset);this.in.set(input.subarray(offset,offset+n),this.used);this.used+=n;offset+=n;if(this.used===this.chunk){const chunk=this.in.slice(0,this.chunk);this.used=0;this.port.postMessage({type:'chunk',pcm:chunk},[chunk.buffer]);}}}
 out.fill(0);let i=0;while(i<out.length&&this.queue.length){const a=this.queue[0],n=Math.min(out.length-i,a.length-this.offset);out.set(a.subarray(this.offset,this.offset+n),i);i+=n;this.offset+=n;this.queued-=n;if(this.offset===a.length){this.queue.shift();this.offset=0;}}
 if(i<out.length)this.under++;if(++this.callbacks%64===0)this.port.postMessage({type:'metrics',queued:this.queued,underruns:this.under,dropped:this.dropped});
 return true;}
}
registerProcessor('resonance-stream',ResonanceStream);
