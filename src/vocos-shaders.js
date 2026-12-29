// Vocos is only 12 or 14 frames tall. Each workgroup computes all time
// steps for a tile of 32 output channels, reusing weights across 16 rows.
export const matrixShader=`
struct Params { width:u32, columns:u32, mode:u32 }
@group(0) @binding(0) var<storage,read> input:array<f32>;
@group(0) @binding(1) var<storage,read> weights:array<vec4f>;
@group(0) @binding(2) var<storage,read> bias:array<vec4f>;
@group(0) @binding(3) var<storage,read> gamma:array<vec4f>;
@group(0) @binding(4) var<storage,read_write> output:array<vec4f>;
@group(0) @binding(5) var<uniform> p:Params;
var<workgroup> left:array<f32,256>;
var<workgroup> right:array<vec4f,128>;
fn store(row:u32,col:u32,sum:vec4f){
  let ix=row*p.columns+col;
  let x=sum+bias[col];
  if(p.mode==1u){
    // GELU with tanh approximation
    output[ix]=0.5*x*(1.0+tanh(clamp(0.79788456*x*(1.0+0.044715*x*x),vec4f(-10.0),vec4f(10.0))));
  }else if(p.mode==2u){
    output[ix]+=x*gamma[col];
  }else{
    output[ix]=x;
  }
}
@compute @workgroup_size(8,8)
fn main(@builtin(local_invocation_id) pos:vec3u,
        @builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) i:u32){
  let col=group.x*8u+pos.x;
  var a=vec4f(0.0);
  var b=vec4f(0.0);
  for(var base=0u;base<p.width;base+=16u){
    for(var j=i;j<256u;j+=64u){
      left[j]=input[(j/16u)*p.width+base+j%16u];
    }
    right[i]=weights[(base+pos.y)*p.columns+col];
    right[i+64u]=weights[(base+pos.y+8u)*p.columns+col];
    workgroupBarrier();
    for(var k=0u;k<16u;k++){
      let w=right[k*8u+pos.x];
      a+=left[pos.y*16u+k]*w;
      b+=left[(pos.y+8u)*16u+k]*w;
    }
    workgroupBarrier();
  }
  store(pos.y,col,a);
  store(pos.y+8u,col,b);
}`;

// One workgroup per time step. Depthwise convolution and layer norm share
// registers. The seven taps must not read the padded rows of the matrix.
export const normShader=`
@group(0) @binding(0) var<storage,read> input:array<f32>;
@group(0) @binding(1) var<storage,read> conv:array<f32>;
@group(0) @binding(2) var<storage,read> bias:array<f32>;
@group(0) @binding(3) var<storage,read> scale:array<f32>;
@group(0) @binding(4) var<storage,read> shift:array<f32>;
@group(0) @binding(5) var<storage,read_write> output:array<f32>;
@group(0) @binding(6) var<uniform> depthwise:u32;
var<workgroup> partial:array<f32,64>;
fn average(x:f32,i:u32)->f32{
  partial[i]=x;
  workgroupBarrier();
  for(var s=32u;s>0u;s/=2u){
    if(i<s){partial[i]+=partial[i+s];}
    workgroupBarrier();
  }
  return workgroupUniformLoad(&partial[0])/320.0;
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) i:u32,
        @builtin(num_workgroups) size:vec3u){
  let t=group.x;
  var values:array<f32,5>;
  var sum=0.0;
  for(var j=0u;j<5u;j++){
    let c=i+64u*j;
    var v=input[t*320u+c];
    if(depthwise!=0u){
      v=bias[c];
      for(var k=0u;k<7u;k++){
        let frame=t+k-3u;
        if(frame<size.x){v+=input[frame*320u+c]*conv[7u*c+k];}
      }
    }
    values[j]=v;
    sum+=v;
  }
  let mean=average(sum,i);
  var sq=0.0;
  for(var j=0u;j<5u;j++){
    values[j]-=mean;
    sq+=values[j]*values[j];
  }
  let inv=inverseSqrt(average(sq,i)+0.000001);
  for(var j=0u;j<5u;j++){
    let c=i+64u*j;
    output[t*320u+c]=values[j]*inv*scale[c]+shift[c];
  }
}`;

export const spectrumShader=`
@group(0) @binding(0) var<storage,read> polar:array<f32>;
@group(0) @binding(1) var<storage,read_write> spectrum:array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u){
  let k=id.x%321u;
  let row=id.x/321u;
  if(row>=16u){return;}
  let magnitude=min(100.0,exp(polar[row*672u+k]));
  let phase=polar[row*672u+321u+k];
  spectrum[row*656u+k]=magnitude*cos(phase);
  spectrum[row*656u+321u+k]=magnitude*sin(phase);
}`;
