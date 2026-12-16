/// <reference path="../src/engine.ts" />
namespace Learn {
 export type Act='linear'|'tanh'|'relu'|'sigmoid';
 export type Dataset='xor'|'and'|'or'|'xnor';
 export interface Config {layers:number[]; activation:Act; activations?:Act[]; learning_rate:number; clip:number|null; clip_mode?:'norm'|'value'; seed:number; dataset?:Dataset}
 export interface Model {config:Config; weights:number[][][]; biases:number[][]; epoch:number}
 export const X=[[0,0],[0,1],[1,0],[1,1]], Y=[0,1,1,0];
 export const targets=(c:Config)=>({xor:Y,and:[0,0,0,1],or:[0,1,1,1],xnor:[1,0,0,1]})[c.dataset??'xor'];
 const acts=['linear','tanh','relu','sigmoid'];
 export function init(c:Config):Model {
  if(c.layers.length<2||c.layers.length>5||c.layers[0]!==2||c.layers[c.layers.length-1]!==1||c.layers.some(n=>!Number.isInteger(n)||n<1||n>8)||!Number.isInteger(c.seed)||c.seed<0||c.seed>4294967295||!Number.isFinite(c.learning_rate)||c.learning_rate<=0||c.learning_rate>5||!acts.includes(c.activation)||c.activations&&(c.activations.length!==c.layers.length-2||c.activations.some(a=>!acts.includes(a)))||c.clip!==null&&(!Number.isFinite(c.clip)||c.clip<=0)||c.clip_mode&&!['norm','value'].includes(c.clip_mode)||!targets(c))throw Error('Invalid bounded experiment configuration');
  let s=c.seed>>>0; const u=()=>{s=(Math.imul(1664525,s)+1013904223)>>>0;return(s+.5)/4294967296};
  const normal=()=>Math.sqrt(-2*Math.log(u()))*Math.cos(2*Math.PI*u());
  return {config:structuredClone(c),weights:c.layers.slice(1).map((n,l)=>Array.from({length:n},()=>Array.from({length:c.layers[l]},()=>normal()*Math.sqrt(2/(n+c.layers[l]))))),biases:c.layers.slice(1).map(n=>Array(n).fill(0)),epoch:0};
 }
 export function prediction(m:Model,x:number[]):FX.Trace {
  const t:FX.Trace={schema_version:'1.0',algorithm:'mlp_prediction',config:{...m.config,threshold:.5},events:m.weights.map((weights,l)=>({step:l,kind:'forward_layer',state:{layer:l+1,weights,biases:m.biases[l],inputs:Array(m.config.layers[l]).fill(0),activation:l===m.weights.length-1?'sigmoid':m.config.activations?.[l]??m.config.activation},metrics:{}}))};
  return FX.forward(t,x);
 }
 const d=(z:number,a:number,fn:string)=>fn==='linear'?1:fn==='relu'?Number(z>0):fn==='tanh'?1-a*a:a*(1-a);
 export function evaluate(m:Model){const y=targets(m.config),p=X.map(x=>prediction(m,x).events.at(-1)!.state.prediction[0] as number);return {p,loss:p.reduce((s,v,i)=>s+(v-y[i])**2,0)/4,accuracy:p.filter((v,i)=>Number(v>=.5)===y[i]).length/4};}
 export function step(m:Model):FX.Trace {
  const before=structuredClone(m), W=m.weights.map(a=>a.map(r=>r.map(()=>0))), B=m.biases.map(a=>a.map(()=>0));
  const beforeMetrics=evaluate(m), y=targets(m.config); const trace:FX.Trace={schema_version:'1.0',algorithm:'browser_mlp_step',config:structuredClone(m.config) as any,events:[]};
  const emit=(kind:string,state:Record<string,any>,metrics:Record<string,number>={})=>trace.events.push({step:trace.events.length,kind,state:structuredClone(state),metrics,provenance:'browser_recomputed'});
  emit('batch_forward',{inputs:X,targets:y,prediction:beforeMetrics.p},{loss_before:beforeMetrics.loss});
  const derivatives:any[]=[];
  X.forEach((x,i)=>{const layers=prediction(m,x).events.filter(e=>e.kind==='forward_layer').map(e=>e.state);let up=[2*(beforeMetrics.p[i]-y[i])/X.length];for(let l=layers.length-1;l>=0;l--){const a=layers[l],delta=a.outputs.map((v:number,j:number)=>up[j]*d(a.weighted_sum[j],v,a.activation));derivatives.push({sample:i,layer:l+1,activation_derivatives:a.outputs.map((v:number,j:number)=>d(a.weighted_sum[j],v,a.activation)),upstream:up,delta});for(let j=0;j<delta.length;j++){B[l][j]+=delta[j];for(let k=0;k<a.inputs.length;k++)W[l][j][k]+=delta[j]*a.inputs[k];}up=a.inputs.map((_:number,k:number)=>delta.reduce((s:number,v:number,j:number)=>s+v*m.weights[l][j][k],0));}});
  const raw=W.flat(2).concat(B.flat()), norm=Math.hypot(...raw); if(!Number.isFinite(norm))throw Error('Non-finite gradient');const clipped=m.config.clip===null?{clipped:raw,before:norm,after:norm,scale:1}:FX.clip(raw,m.config.clip,m.config.clip_mode??'norm');
  emit('backward_batch',{weight_gradients:W,bias_gradients:B,derivatives},{norm_before:norm});
  emit('gradient_clipping',{raw,clipped:clipped.clipped,scale:clipped.scale,threshold:m.config.clip,mode:m.config.clip_mode??'norm'},{norm_before:norm,norm_after:clipped.after});
  let k=0; const newW=m.weights.map(a=>a.map(r=>r.map(v=>v-m.config.learning_rate*clipped.clipped[k++]))),newB=m.biases.map(a=>a.map(v=>v-m.config.learning_rate*clipped.clipped[k++]));
  const next={...m,weights:newW,biases:newB,epoch:m.epoch+1}; const afterMetrics=evaluate(next);
  emit('parameter_update',{before:{weights:before.weights,biases:before.biases},after:{weights:newW,biases:newB},learning_rate:m.config.learning_rate});
  emit('post_update',{prediction:afterMetrics.p},{loss_after:afterMetrics.loss,accuracy:afterMetrics.accuracy}); Object.assign(m,next);return trace;
 }
}
