"""Teaching-scale XAI, policy learning, latent dynamics, retrieval and governance."""
import itertools, math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ..core import Trace
from .neural_labs import setup,arr,train,TinyCNN,images

def explainability(seed=42,steps=40):
    setup(seed);x=torch.randn(100,3);y=(x[:,0]+.7*x[:,1]-.5*x[:,2]>0).float()[:,None];m=nn.Sequential(nn.Linear(3,8),nn.Tanh(),nn.Linear(8,1));t=Trace('attribution_and_interventions',dict(seed=seed,steps=steps));train(m,x[:80],y[:80],t,F.binary_cross_entropy_with_logits,steps);z=x[80:];target=y[80:];base=F.binary_cross_entropy_with_logits(m(z),target).item();rng=np.random.default_rng(seed);imp=[]
    for i in range(3):
        a=z.clone();a[:,i]=z[rng.permutation(len(z)),i];imp.append(F.binary_cross_entropy_with_logits(m(a),target).item()-base)
    t.emit('permutation_importance',state={'features':[0,1,2],'importance':imp},metrics={'baseline_loss':base})
    p=z[:1];baseline=torch.zeros_like(p);f=lambda u:m(u).item();n=3;phi=np.zeros(n);coalitions={}
    for k in range(n+1):
        for S in itertools.combinations(range(n),k):
            v=baseline.clone();v[:,list(S)]=p[:,list(S)];coalitions[S]=f(v)
    for i in range(n):
        for S,v in coalitions.items():
            if i not in S:phi[i]+=math.factorial(len(S))*math.factorial(n-len(S)-1)/math.factorial(n)*(coalitions[tuple(sorted((*S,i)))]-v)
    t.emit('exact_baseline_shapley',state={'attribution':phi,'input':arr(p),'baseline':arr(baseline),'coalitions':{str(k):v for k,v in coalitions.items()}},metrics={'completeness_error':abs(phi.sum()-(f(p)-f(baseline)))})
    # LIME-style weighted ridge surrogate on local Gaussian perturbations.
    a=p.numpy()+rng.normal(0,.35,(256,3));d=((a-p.numpy())**2).sum(1);w=np.exp(-d/.3);X=np.c_[np.ones(len(a)),a];out=arr(m(torch.tensor(a,dtype=torch.float32)))[:,0];coef=np.linalg.solve(X.T@(w[:,None]*X)+np.diag([0,1e-3,1e-3,1e-3]),X.T@(w*out));t.emit('local_surrogate',state={'coefficients':coef,'perturbations':a[:16],'weights':w[:16]},metrics={'weighted_rmse':np.sqrt(np.average((X@coef-out)**2,weights=w))})
    points=torch.linspace(0,1,129)[:,None]*p;points.requires_grad_();g=torch.autograd.grad(m(points).sum(),points)[0];ig=p[0]*torch.trapezoid(g,dx=1/128,dim=0);t.emit('integrated_gradients',state={'attributions':arr(ig),'path_gradients':arr(g)},metrics={'completeness_error':abs(ig.sum().item()-(f(p)-f(baseline)))})
    # Bounded counterfactual search along input-gradient path; no guarantee.
    q=p.clone().requires_grad_();sgn=1 if f(p)>=0 else -1;initial=f(p)
    for _ in range(50):
        val=m(q); grad=torch.autograd.grad(sgn*val.sum(),q)[0];q=(q-.1*grad).detach().clamp(-4,4).requires_grad_();
        if sgn*f(q)<0:break
    t.emit('counterfactual',state={'original':arr(p),'candidate':arr(q)},metrics={'original_logit':initial,'candidate_logit':f(q),'flipped':int(sgn*f(q)<0),'distance':(q-p).norm().item()})
    h=m[1](m[0](p));clean=m[1](m[0](z[1:2]));patched=h.clone();patched[:,0]=clean[:,0];ablated=h.clone();ablated[:,0]=0;t.emit('activation_intervention',state={'original_activation':arr(h),'patched_activation':arr(patched),'ablated_activation':arr(ablated)},metrics={'original':m[2](h).item(),'patched':m[2](patched).item(),'ablated':m[2](ablated).item()})
    xx,yy=images(seed);cnn=TinyCNN();train(cnn,xx[:80],yy[:80],t,F.cross_entropy,steps);fm=cnn.features(xx[80:81]);logit=cnn.head(fm.mean((2,3)))[0,yy[80]];gr=torch.autograd.grad(logit,fm)[0];cam=F.relu((gr.mean((2,3),keepdim=True)*fm).sum(1));t.emit('grad_cam',state={'image':arr(xx[80,0]),'feature_maps':arr(fm[0]),'channel_weights':arr(gr.mean((2,3))),'heatmap':arr(cam[0])},metrics={'class_logit':logit.item()})
    return t

def trustworthy(seed=42,steps=30):
    setup(seed);rng=np.random.default_rng(seed);x=torch.randn(200,2);group=(x[:,1]>0).int();y=(x[:,0]+.3*x[:,1]>0).float()[:,None];m=nn.Linear(2,1);t=Trace('trustworthy_ai',dict(seed=seed,steps=steps));train(m,x[:140],y[:140],t,F.binary_cross_entropy_with_logits,steps)
    z=x[140:].clone().requires_grad_();yt=y[140:];loss=F.binary_cross_entropy_with_logits(m(z),yt);g=torch.autograd.grad(loss,z)[0];adv=z+.25*g.sign();pred=(m(z)>=0);at=(m(adv)>=0);t.emit('fgsm_synthetic',state={'perturbation':arr(adv-z)},metrics={'clean_accuracy':(pred==yt.bool()).float().mean().item(),'perturbed_accuracy':(at==yt.bool()).float().mean().item()})
    rates=[]
    for a in [0,1]:
        mask=group[140:]==a; pos=mask&yt[:,0].bool();r={'group':a,'count':int(mask.sum()),'positive_rate':pred[mask].float().mean().item(),'tpr':pred[pos].float().mean().item() if pos.any() else None};rates.append(r)
    t.emit('fairness',state={'group_metrics':rates},metrics={'demographic_parity_gap':abs(rates[0]['positive_rate']-rates[1]['positive_rate'])})
    # Laplace mechanism for a count with sensitivity 1, one release per condition.
    count=35
    for eps in [.1,1,5]:
        draws=count+rng.laplace(0,1/eps,1000);t.emit('privacy_laplace',state={'epsilon':eps,'sensitivity':1,'sample_noisy_counts':draws[:12]},metrics={'mean_absolute_error':np.abs(draws-count).mean()})
    # Safe simulated agent policy checks; no external tools, no secrets.
    for tool,approved in [('read',False),('write',False),('write',True),('unknown',True)]:
        allowed=tool=='read' or tool=='write' and approved;t.emit('permission',state={'tool':tool,'approved':approved,'allowed':allowed,'simulated':True},metrics={'executed':int(allowed)})
    return t

def retrieval(seed=42,steps=50):
    setup(seed);docs=['rover battery power','probe radio communication','rover cold temperature','battery capacity older plan'];queries=['battery power','radio antenna','cold rover','older capacity'];vocab=sorted(set(' '.join(docs+queries).split()));encode=lambda texts:torch.tensor([[s.split().count(w) for w in vocab] for s in texts],dtype=torch.float32);D=encode(docs);Q=encode(queries);m=nn.Linear(len(vocab),6,bias=False);opt=torch.optim.Adam(m.parameters(),lr=.04);t=Trace('neural_retrieval_and_hypotheses',dict(seed=seed,steps=steps))
    for i in range(steps):
        sim=F.normalize(m(Q),dim=1)@F.normalize(m(D),dim=1).T;loss=F.cross_entropy(sim/.15,torch.arange(4));opt.zero_grad();loss.backward();opt.step()
    sim=F.normalize(m(Q),dim=1)@F.normalize(m(D),dim=1).T;t.emit('embedding_retrieval',state={'docs':docs,'queries':queries,'scores':arr(sim),'embeddings':arr(m(D))},metrics={'training_recall_at_1':(sim.argmax(1)==torch.arange(4)).float().mean().item()})
    # Unseen query and extractive grounded synthesis, not LLM RAG.
    q=encode(['rover battery']);scores=(F.normalize(m(q),dim=1)@F.normalize(m(D),dim=1).T)[0];rank=scores.argsort(descending=True)[:2].tolist();t.emit('retrieval_grounded_answer',state={'query':'rover battery','ranked':rank,'scores':arr(scores),'cited_extracts':[{'id':i,'text':docs[i]} for i in rank]})
    # Knowledge graph / hypothesis update via Bayesian odds.
    triples=[('rover','has','battery'),('battery','affected_by','cold'),('rover','has','radio')];paths=[(a,b,d) for a,r,b in triples for c,s,d in triples if b==c];prior=np.array([.5,.5]);likelihood=np.array([.8,.2]);post=prior*likelihood;post/=post.sum();t.emit('hypothesis_update',state={'triples':triples,'two_hop_paths':paths,'hypotheses':['cold','radio fault'],'prior':prior,'likelihood':likelihood,'posterior':post})
    return t

def rl(seed=42,steps=60):
    setup(seed);rng=np.random.default_rng(seed);n=6;t=Trace('rl_policy_learning',dict(seed=seed,episodes=steps));transition=lambda s,a:(min(n-1,s+1) if a else max(0,s-1));reward=lambda s:1. if s==n-1 else -.05
    for name in ['sarsa','dqn','ppo']:
        Q=np.zeros((n,2));net=nn.Sequential(nn.Linear(n,12),nn.Tanh(),nn.Linear(12,2));target=nn.Sequential(nn.Linear(n,12),nn.Tanh(),nn.Linear(12,2));target.load_state_dict(net.state_dict());opt=torch.optim.Adam(net.parameters(),lr=.02);value=nn.Linear(n,1);vo=torch.optim.Adam(value.parameters(),lr=.03);eye=torch.eye(n);replay=[]
        for ep in range(steps):
            s=0;R=0;roll=[];a=int(rng.integers(2)) if rng.random()<.2 else int(Q[s].argmax())
            for j in range(25):
                if name=='dqn':a=int(rng.integers(2)) if rng.random()<.25 else int(net(eye[s]).argmax())
                if name=='ppo':dist=torch.distributions.Categorical(logits=net(eye[s]));a=int(dist.sample());lp=dist.log_prob(torch.tensor(a)).detach()
                nxt=transition(s,a);r=reward(nxt);done=nxt==n-1;R+=r
                if name=='sarsa':
                    na=int(rng.integers(2)) if rng.random()<.2 else int(Q[nxt].argmax());td=r+(0 if done else .95*Q[nxt,na])-Q[s,a];old_q=Q[s,a];Q[s,a]+=.3*td
                    if ep==0 and j==0:t.emit('sarsa_update',state={'state':s,'action':a,'next_action':na,'old':old_q,'new':Q[s,a],'terminal':done},metrics={'td_error':td})
                    a=na
                elif name=='dqn':
                    replay.append((s,a,r,nxt,done));batch=[replay[i] for i in rng.integers(len(replay),size=min(16,len(replay)))];ss,aa,rr,nnx,dd=map(torch.tensor,zip(*batch));pred=net(eye[ss]).gather(1,aa[:,None])[:,0];goal=rr+.95*(~dd)*target(eye[nnx]).max(1).values.detach();loss=F.mse_loss(pred,goal);opt.zero_grad();loss.backward();opt.step()
                    if ep==0 and j==0:t.emit('dqn_update',state={'states':arr(ss),'actions':arr(aa),'rewards':arr(rr),'done':arr(dd),'q_predictions':arr(pred),'targets':arr(goal)},metrics={'loss':loss.item()})
                else:roll.append((s,a,r,lp))
                s=nxt
                if done:break
            if name=='dqn' and ep%5==0:target.load_state_dict(net.state_dict())
            if name=='ppo':
                ss=torch.tensor([r[0] for r in roll]);aa=torch.tensor([r[1] for r in roll]);old=torch.stack([r[3] for r in roll]);ret=[];g=0
                for row in reversed(roll):g=row[2]+.95*g;ret.insert(0,g)
                ret=torch.tensor(ret);adv=ret-value(eye[ss])[:,0].detach()
                for update in range(3):
                    logp=torch.distributions.Categorical(logits=net(eye[ss])).log_prob(aa);ratio=(logp-old).exp();loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean();opt.zero_grad();loss.backward();opt.step();vl=F.mse_loss(value(eye[ss])[:,0],ret);vo.zero_grad();vl.backward();vo.step()
                    if ep==0:t.emit('ppo_update',state={'update':update,'ratios':arr(ratio),'clipped_ratios':arr(ratio.clamp(.8,1.2)),'advantages':arr(adv),'returns':arr(ret)},metrics={'policy_loss':loss.item(),'value_loss':vl.item()})
            if ep in (0,steps-1) or (ep+1)%10==0:t.emit('episode',state={'algorithm':name,'episode':ep+1,'policy_scores':Q if name=='sarsa' else arr(net(eye))},metrics={'return':R,'goal_reached':int(s==n-1)})
        scores=Q if name=='sarsa' else arr(net(eye));s=0;path=[s]
        for _ in range(25):
            s=transition(s,int(scores[s].argmax()));path.append(s)
            if s==n-1:break
        t.emit('policy_eval',state={'algorithm':name,'path':path},metrics={'goal_reached':int(s==n-1),'steps':len(path)-1})
    return t

def latent_world(seed=42,steps=70):
    setup(seed);s=torch.rand(160,1)*4-2;u=torch.rand(160,1)*2-1;n=.8*s+.6*u+.15*torch.sin(s);obs=lambda z:torch.cat([z,z.sin(),z.cos()],1);X=obs(s);Y=obs(n);enc=nn.Sequential(nn.Linear(3,12),nn.Tanh(),nn.Linear(12,2));dec=nn.Sequential(nn.Linear(2,12),nn.Tanh(),nn.Linear(12,3));dyn=nn.Sequential(nn.Linear(3,12),nn.Tanh(),nn.Linear(12,2));opt=torch.optim.Adam(list(enc.parameters())+list(dec.parameters())+list(dyn.parameters()),lr=.025);t=Trace('neural_latent_world_model',dict(seed=seed,steps=steps))
    for i in range(steps):
        z=enc(X[:120]);zp=dyn(torch.cat([z,u[:120]],1));target=enc(Y[:120]);rec=F.mse_loss(dec(z),X[:120])+F.mse_loss(dec(target),Y[:120]);pred=F.mse_loss(zp,target.detach());loss=rec+pred+F.mse_loss(dec(zp),Y[:120]);opt.zero_grad();loss.backward();opt.step()
        if i in (0,steps-1):t.emit('latent_training',state={'latent':arr(z[:8]),'predicted_latent':arr(zp[:8]),'target_latent':arr(target[:8])},metrics={'reconstruction_loss':rec.item(),'predictive_loss':pred.item()})
    with torch.no_grad():
        p=dec(dyn(torch.cat([enc(X[120:]),u[120:]],1)));t.emit('heldout_dynamics',state={'predicted':arr(p),'actual':arr(Y[120:])},metrics={'mse':F.mse_loss(p,Y[120:]).item()})
        z=enc(obs(torch.tensor([[0.]])));candidates=[]
        for actions in itertools.product([-1.,0.,1.],repeat=3):
            h=z.clone();path=[]
            for a in actions:h=dyn(torch.cat([h,torch.tensor([[a]])],1));path.append(dec(h)[0,0].item())
            candidates.append({'actions':actions,'predicted':path,'cost':sum((v-1.5)**2 for v in path)+.05*sum(a*a for a in actions)})
        best=min(candidates,key=lambda v:v['cost']);# compare same sequence under shifted dynamics
        actual=[];state=0.
        for a in best['actions']:state=.8*state+.4*a+.15*math.sin(state);actual.append(state)
        t.emit('latent_plan',state={'candidates':candidates,'selected':best,'shifted_actual':actual},metrics={'shifted_rollout_mae':np.mean(np.abs(np.array(actual)-best['predicted']))})
    return t

def uncertainty_planning(seed=42,steps=40):
    setup(seed);rng=np.random.default_rng(seed);s=torch.rand(96,1)*2-1;u=torch.rand(96,1)*2-1;y=.85*s+.6*u+.15*s.sin()+.08*torch.randn_like(s);X=torch.cat([s,u],1);t=Trace('ensemble_world_planning',dict(seed=seed,steps=steps));models=[]
    for _ in range(5):
        m=nn.Sequential(nn.Linear(2,8),nn.Tanh(),nn.Linear(8,1));idx=rng.integers(80,size=80);train(m,X[idx],y[idx],t,steps=steps);models.append(m)
    with torch.no_grad():
        actual=y[80:];pred=torch.stack([m(X[80:]) for m in models]);t.emit('ensemble_test',state={'member_predictions':arr(pred),'targets':arr(actual),'mean':arr(pred.mean(0)),'spread':arr(pred.std(0,unbiased=False))},metrics={'mse':F.mse_loss(pred.mean(0),actual).item()})
        candidates=[]
        for actions in itertools.product([-1.,0.,1.],repeat=3):
            costs=[];paths=[]
            for m in models:
                h=torch.zeros(1,1);p=[]
                for a in actions:h=m(torch.cat([h,torch.tensor([[a]])],1));p.append(h.item())
                paths.append(p);costs.append(sum((v-1.2)**2 for v in p))
            candidates.append({'actions':actions,'paths':paths,'mean_cost':np.mean(costs),'cost_std':np.std(costs)})
        for risk in [0.,1.,3.]:
            selected=min(candidates,key=lambda x:x['mean_cost']+risk*x['cost_std']);t.emit('risk_sensitive_plan',state={'risk_weight':risk,'selected':selected,'candidates':candidates},metrics={'mean_cost':selected['mean_cost'],'cost_std':selected['cost_std']})
    return t

def grounded_generation(seed=42,steps=60):
    """Mini retrieval-conditioned neural autoregressor; toy facts, no external LLM."""
    setup(seed);t=Trace('retrieval_conditioned_generation',dict(seed=seed,steps=steps));docs=['mars rover battery red','europa probe antenna blue','lunar rover wheel green','venus probe sensor yellow'];queries=['mars battery','europa antenna','lunar wheel','venus sensor'];colors=['red','blue','green','yellow'];vocab=sorted(set(' '.join(docs+queries).split())|{'<bos>','<eos>'});ids={w:i for i,w in enumerate(vocab)};bow=lambda s:torch.tensor([s.split().count(w) for w in vocab],dtype=torch.float32);D=torch.stack([bow(d) for d in docs]);Q=torch.stack([bow(q) for q in queries]);scores=F.normalize(Q,dim=1)@F.normalize(D,dim=1).T;sel=scores.argmax(1);m=nn.Sequential(nn.Linear(2*len(vocab),24),nn.Tanh(),nn.Linear(24,len(vocab)));one=lambda i:F.one_hot(torch.tensor(i),len(vocab)).float();X=[];Y=[]
    for i,c in enumerate(colors):
        X.extend([torch.cat([D[sel[i]],one(ids['<bos>'])]),torch.cat([D[sel[i]],one(ids[c])])]);Y.extend([ids[c],ids['<eos>']])
    train(m,torch.stack(X),torch.tensor(Y),t,F.cross_entropy,steps,.04)
    q=bow('mars rover');score=F.normalize(q[None],dim=1)@F.normalize(D,dim=1).T;idx=int(score.argmax());t.emit('retrieve',state={'query':'mars rover','scores':arr(score),'source_id':idx,'source':docs[idx]});prev=ids['<bos>'];generated=[]
    for j in range(3):
        p=m(torch.cat([D[idx],one(prev)])).softmax(-1);prev=int(p.argmax());generated.append(vocab[prev]);t.emit('generate',state={'source_id':idx,'probabilities':arr(p),'token':vocab[prev],'generated':generated.copy()});
        if vocab[prev]=='<eos>':break
    t.emit('grounding_check',state={'source':docs[idx],'generated':generated},metrics={'first_token_supported':int(bool(generated) and generated[0] in docs[idx].split())})
    return t
