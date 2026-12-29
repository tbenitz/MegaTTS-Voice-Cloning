import test from 'node:test';
import assert from 'node:assert/strict';
import {onnx} from '../dist/runtime/onnx-proto.mjs';
import {inspectGenerator,splitOnnx} from '../dist/src/model-assets.js';
function fixture(){
 const value=(name,elemType,dim)=>({name,type:{tensorType:{elemType,shape:{dim:dim.map(x=>typeof x==='number'?{dimValue:x}:{dimParam:x})}}}});
 const graph={name:'fixture',input:[value('phone',1,[1,'frames',768]),value('hidden',1,[1,1,'samples'])],output:[value('audio',1,[1,1,'samples']),value('sr',7,[1])],initializer:[{name:'w',dims:[1,1,1],dataType:1,floatData:[.5]},{name:'sr_const',dims:[1],dataType:7,int64Data:[40000]}],node:[{opType:'Conv',input:['hidden','w'],output:['conv']},{opType:'Tanh',input:['conv'],output:['tanh']},{opType:'Identity',input:['tanh'],output:['audio']},{opType:'Identity',input:['sr_const'],output:['sr']}]};
 return new Blob([onnx.ModelProto.encode(onnx.ModelProto.create({irVersion:8,opsetImport:[{domain:'',version:17}],graph})).finish()]);
}
test('converter ONNX auxiliary sample rate and identity wrappers',async()=>{const b=fixture(),info=await inspectGenerator(b,48000);assert.equal(info.sampleRate,40000);assert.equal(info.fixedFrames,0);assert.equal(info.version,'v2');const s=await splitOnnx(b,info);assert.equal(s.tail.channels,1);assert.deepEqual(s.tail.weights,[.5,0]);const graph=onnx.ModelProto.decode(new Uint8Array(await s.body.arrayBuffer())).graph;assert.equal(graph.output.length,1);assert.equal(graph.output[0].name,'resonance_hidden_fp32');});
