// Mono capture and bounded playback only. No neural work on the audio thread.
class ResonanceStream extends AudioWorkletProcessor {
  constructor(){
    super();
    this.buffer=new Float32Array(Math.ceil(sampleRate*2));
    this.used=0;
    this.chunk=this.captured=0;
    this.finishing=false;
    this.queue=[];
    this.offset=this.queued=this.prebuffer=0;
    this.playing=false;
    this.gaps=this.dropped=this.callbacks=0;
    this.port.onmessage=({data:m})=>{
      if(m.type==='config'){
        this.chunk=Math.min(this.buffer.length,Math.max(128,Math.round(sampleRate*m.seconds)));
        this.used=0;
        this.prebuffer=Math.ceil(sampleRate*m.bufferSeconds)||0;
        this.preserve=m.preserve;
        this.limit=Math.max(3*this.chunk,Math.ceil(.8*sampleRate));
      }else if(m.type==='mark'){
        this.port.postMessage({type:'mark',action:m.action,frame:this.captured});
      }else if(m.type==='finish'&&this.chunk){
        this.port.postMessage({type:'mark',action:'finish',frame:this.captured});
        // Return the unfinished mic block followed by enough context for
        // analysis padding, flow lookahead and the vocoder crossfade.
        if(this.used){
          const pcm=new Float32Array(this.chunk);
          pcm.set(this.buffer.subarray(0,this.used));
          this.port.postMessage({type:'chunk',pcm},[pcm.buffer]);
        }
        for(let i=0;i<2;i++)this.port.postMessage({type:'chunk',pcm:new Float32Array(this.chunk)});
        this.used=this.chunk=0;
        this.port.postMessage({type:'captureEnd'});
      }else if(m.type==='flush'){
        this.finishing=this.playing=true;
      }else if(m.type==='audio'&&m.pcm.length){
        while(!this.preserve&&this.queue.length&&this.queued+m.pcm.length>this.limit){
          this.queued-=this.queue.shift().length-this.offset;
          this.offset=0;
          this.dropped++;
        }
        this.queue.push(m.pcm);
        this.queued+=m.pcm.length;
        if(this.queued>=this.prebuffer)this.playing=true;
      }else if(m.type==='reset'){
        this.queue.length=0;
        this.queued=this.offset=this.used=0;
        this.playing=false;
      }
    };
  }
  process(inputs,outputs){
    const input=inputs[0]?.[0],out=outputs[0]?.[0];
    if(!out)return true;
    if(input&&this.chunk){
      this.captured+=input.length;
      let offset=0;
      while(offset<input.length){
        const n=Math.min(this.chunk-this.used,input.length-offset);
        this.buffer.set(input.subarray(offset,offset+n),this.used);
        this.used+=n;offset+=n;
        if(this.used===this.chunk){
          const pcm=this.buffer.slice(0,this.chunk);
          this.used=0;
          this.port.postMessage({type:'chunk',pcm},[pcm.buffer]);
        }
      }
    }
    out.fill(0);
    if(this.playing){
      let i=0;
      while(i<out.length&&this.queue.length){
        const a=this.queue[0],n=Math.min(out.length-i,a.length-this.offset);
        out.set(a.subarray(this.offset,this.offset+n),i);
        i+=n;this.offset+=n;this.queued-=n;
        if(this.offset===a.length){this.queue.shift();this.offset=0;}
      }
      if(this.finishing&&!this.queued){
        this.finishing=this.playing=false;
        this.port.postMessage({type:'drained'});
      }else if(i<out.length){
        this.gaps++;this.playing=false;
        // Recover from scheduling jitter without resuming on a tiny packet.
        if(this.preserve)this.prebuffer=Math.min(.6*sampleRate,this.prebuffer+.08*sampleRate);
      }
    }
    if(++this.callbacks%64===0)this.port.postMessage({
      type:'metrics',queued:this.queued,underruns:this.gaps,dropped:this.dropped,playing:this.playing
    });
    return true;
  }
}
registerProcessor('resonance-stream',ResonanceStream);
