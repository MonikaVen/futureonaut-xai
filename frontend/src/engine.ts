/** Pure trace operations. JS forward results are separately labelled from Python observations. */
namespace FX {
 export interface Event { step:number; kind:string; state:Record<string, any>; metrics:Record<string,number>; equation?:string|null; explanation?:string|null; provenance?:string }
 export interface Trace { schema_version:string; algorithm:string; config:Record<string,any>; events:Event[] }
 export function activate(z:number, name:string):number {switch(name){case 'linear':return z;case 'relu':return Math.max(0,z);case 'tanh':return Math.tanh(z);case 'sigmoid':return z>=0?1/(1+Math.exp(-z)):Math.exp(z)/(1+Math.exp(z));default:throw Error('Unsupported activation '+name)}}
 export function forward(t:Trace, input:number[]):Trace {
  const layers=t.events.filter(e=>e.kind==='forward_layer');
  if(!layers.length || input.length!==layers[0].state.inputs.length || !input.every(Number.isFinite))throw Error('Invalid network or inputs');
  let a=input.slice(); const events:Event[]=[];
  const emit=(kind:string,state:Record<string,any>)=>events.push({step:events.length,kind,state,metrics:{},provenance:'browser_recomputed'});
  emit('input',{input:a});
  for(const e of layers){const s=e.state;const contributions:number[][]=s.weights.map((row:number[])=>row.map((w,i)=>w*a[i]));const z=contributions.map((r,j)=>r.reduce((p,v)=>p+v,0)+s.biases[j]);const next=z.map(v=>activate(v,s.activation));if(!z.every(Number.isFinite)||!next.every(Number.isFinite))throw Error('Non-finite prediction');emit('forward_layer',{...s,inputs:a,contributions,weighted_sum:z,outputs:next});a=next;}
  const state:Record<string,any>={prediction:a};if(a.length===1&&layers[layers.length-1]?.state.activation==='sigmoid')state.predicted_class=Number(a[0]>=(t.config.threshold??.5));emit('prediction',state);return {...t,events};
 }
 export function clip(g:number[], threshold:number,mode:'norm'|'value'):{raw:number[];clipped:number[];before:number;after:number;scale:number|null}{
  if(!g.length||!g.every(Number.isFinite)||!Number.isFinite(threshold)||threshold<=0)throw Error('Invalid clipping inputs');const before=Math.hypot(...g);if(!Number.isFinite(before))throw Error('Non-finite norm');const scale=before?Math.min(1,threshold/before):1;const clipped=g.map(v=>mode==='norm'?v*scale:Math.max(-threshold,Math.min(threshold,v)));return{raw:g,clipped,before,after:Math.hypot(...clipped),scale:mode==='norm'?scale:null};
 }
 export function validate(value:unknown):Trace {const t=value as Trace;if(!t||t.schema_version!=='1.0'||typeof t.algorithm!=='string'||!t.config||!Array.isArray(t.events)||!t.events.length||!t.events.every((e,i)=>e&&e.step===i&&typeof e.kind==='string'&&e.state&&e.metrics))throw Error('Expected nonempty schema 1.0 computation trace');return t;}
}
