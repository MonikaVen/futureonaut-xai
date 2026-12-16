/// <reference path="learning.ts" />
// One bounded chunk per message, allowing pause/cancel at chunk boundaries.
const workerScope = globalThis as any;
workerScope.onmessage = (e:any) => {
 const {model,count,job}=e.data; const history:number[]=[];let trace:FX.Trace|null=null;
 try {if(!Number.isInteger(count)||count<1||count>25)throw Error('Invalid training chunk'); for(let i=0;i<count;i++){trace=Learn.step(model);history.push(trace.events.at(-1)!.metrics.loss_after);}workerScope.postMessage({job,model,history,trace});}
 catch(error){workerScope.postMessage({job,model,history,trace,error:String(error)});}
};
