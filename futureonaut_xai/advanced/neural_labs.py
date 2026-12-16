"""CPU-sized PyTorch experiments; optional dependency, actual autograd and training."""
import math
import numpy as np
from ..core import Trace
import torch
from torch import nn
from torch.nn import functional as F

def setup(seed):
    torch.manual_seed(seed); torch.set_num_threads(1)

def arr(x):return x.detach().cpu().numpy()
def train(model,x,y,t,lossfn=F.mse_loss,steps=30,lr=.03):
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    for i in range(steps):
        opt.zero_grad();pred=model(x);loss=lossfn(pred,y);loss.backward();opt.step()
        if i==0 or (i+1)%max(1,steps//5)==0 or i==steps-1:
            t.emit('train',state={'epoch':i+1,'parameters':sum(p.numel() for p in model.parameters())},metrics={'loss_before_update':loss.item(),'gradient_norm':math.sqrt(sum(p.grad.square().sum().item() for p in model.parameters() if p.grad is not None))})
    return model

def representation(seed=42,steps=35):
    setup(seed); z=torch.randn(100,2); x=torch.cat([z,z[:,0:1]*z[:,1:2],z.square()],1);a,b=x[:80],x[80:];t=Trace('autoencoder_contrastive',dict(seed=seed,steps=steps))
    enc=nn.Sequential(nn.Linear(5,8),nn.Tanh(),nn.Linear(8,2));dec=nn.Sequential(nn.Linear(2,8),nn.Tanh(),nn.Linear(8,5));m=nn.Sequential(enc,dec);train(m,a,a,t,steps=steps)
    t.emit('reconstruct',state={'input':arr(b),'latent':arr(enc(b)),'reconstructed':arr(m(b))},metrics={'heldout_mse':F.mse_loss(m(b),b).item()})
    # SimCLR-style paired views and NT-Xent, self-supervised synthetic data.
    opt=torch.optim.Adam(enc.parameters(),lr=.01)
    for i in range(steps):
        u=F.normalize(enc(a+.15*torch.randn_like(a)),dim=1);v=F.normalize(enc(a+.15*torch.randn_like(a)),dim=1);h=torch.cat([u,v]);sim=h@h.T/.2;sim=sim.masked_fill(torch.eye(len(h),dtype=torch.bool),-1e9);targets=(torch.arange(len(h))+len(a))%len(h);loss=F.cross_entropy(sim,targets);opt.zero_grad();loss.backward();opt.step()
        if i in (0,steps-1): t.emit('contrastive',state={'positive_pairs':arr((u*v).sum(1)),'similarities_first8':arr(sim[:8,:8]),'target_indices':arr(targets)},metrics={'nt_xent':loss.item()})
    return t

def regularization(seed=42,steps=30):
    setup(seed);x=torch.randn(60,4); y=x[:,:1]*2;t=Trace('dropout_normalization',dict(seed=seed,steps=steps))
    linear=nn.Linear(4,8);bn=nn.BatchNorm1d(8);ln=nn.LayerNorm(8);z=linear(x);b=bn(z);l=ln(z);mask=(torch.rand_like(b)>.3).float();out=b*mask/.7
    t.emit('normalization_dropout',state={'preactivation':arr(z[:4]),'batch_normalized':arr(b[:4]),'layer_normalized':arr(l[:4]),'batch_mean':arr(b.mean(0)),'layer_mean':arr(l.mean(1)[:4]),'dropout_mask':arr(mask[:4]),'dropout_output':arr(out[:4])})
    for name in ['plain','regularized']:
        setup(seed);m=nn.Sequential(nn.Linear(4,8),nn.Tanh(),nn.Dropout(.3 if name=='regularized' else 0),nn.Linear(8,1));opt=torch.optim.AdamW(m.parameters(),lr=.03,weight_decay=.05 if name=='regularized' else 0)
        for i in range(steps):
            m.train();loss=F.mse_loss(m(x[:40]),y[:40]);opt.zero_grad();loss.backward();opt.step()
        m.eval();t.emit('regularization',state={'model':name},metrics={'train_mse':F.mse_loss(m(x[:40]),y[:40]).item(),'heldout_mse':F.mse_loss(m(x[40:]),y[40:]).item(),'weight_norm':math.sqrt(sum(p.square().sum().item() for p in m.parameters()))})
    # Xavier vs He initialization
    for name,fn in [('xavier',nn.init.xavier_uniform_),('he',nn.init.kaiming_uniform_)]:
        w=torch.empty(64,64);fn(w);t.emit('initialization',state={'method':name,'sample_weights':arr(w[:4,:4])},metrics={'variance':w.var().item()})
    return t

class CausalTCN(nn.Module):
    def __init__(self,width=8,k=3,blocks=2):
        super().__init__();self.k=k;self.inp=nn.Conv1d(1,width,1);self.blocks=nn.ModuleList(nn.Conv1d(width,width,k,dilation=2**i) for i in range(blocks));self.out=nn.Linear(width,1)
    def forward(self,x):
        h=self.inp(x.transpose(1,2));
        for c in self.blocks:h=h+F.relu(c(F.pad(h,((self.k-1)*c.dilation[0],0))))
        return self.out(h[:,:,-1])
class Recurrent(nn.Module):
    def __init__(self,kind):
        super().__init__();self.r={'rnn':nn.RNN,'lstm':nn.LSTM,'gru':nn.GRU}[kind](1,8,batch_first=True);self.out=nn.Linear(8,1)
    def forward(self,x):return self.out(self.r(x)[0][:,-1])
class SelectiveSSM(nn.Module):
    """Simplified diagonal selective recurrence, not a Mamba implementation."""
    def __init__(self,selective=True):
        super().__init__();self.selective=selective;self.a=nn.Parameter(torch.zeros(8));self.b=nn.Linear(1,8);self.dt=nn.Linear(1,8);self.c=nn.Linear(8,1)
    def forward(self,x):
        h=torch.zeros(len(x),8,device=x.device)
        for u in x.unbind(1):
            dt=F.softplus(self.dt(u)) if self.selective else torch.ones_like(h);a=torch.exp(-F.softplus(self.a)*dt);h=a*h+(1-a)*self.b(u)
        return self.c(h)

def sequence_models(seed=42,steps=40):
    setup(seed);time=torch.arange(220)*.13;s=torch.sin(time)+.25*torch.sin(3*time);windows=s.unfold(0,13,1);x=windows[:,:12,None];y=windows[:,12,None];a=x[:140];b=x[152:];c=y[:140];d=y[152:];t=Trace('sequence_forecasting',dict(seed=seed,steps=steps))
    for name in ['rnn','lstm','gru','tcn','ssm','selective_ssm']:
        setup(seed);m=Recurrent(name) if name in ['rnn','lstm','gru'] else CausalTCN() if name=='tcn' else SelectiveSSM(name=='selective_ssm');t.emit('model_start',state={'model':name});train(m,a,c,t,steps=steps);pred=m(b);t.emit('forecast',state={'model':name,'target':arr(d[:,0]),'prediction':arr(pred[:,0])},metrics={'test_mse':F.mse_loss(pred,d).item(),'parameters':sum(p.numel() for p in m.parameters())})
        if name=='tcn':
            h=m.inp(b[:1].transpose(1,2)); layers=[]
            for layer in m.blocks:
                residual=F.relu(layer(F.pad(h,((m.k-1)*layer.dilation[0],0))));layers.append({'dilation':layer.dilation[0],'weights':arr(layer.weight),'input':arr(h),'convolution':arr(residual),'output':arr(h+residual)});h=h+residual
            t.emit('trained_tcn',state={'layers':layers},metrics={'receptive_field':1+sum((m.k-1)*c.dilation[0] for c in m.blocks)})
        if name in ['ssm','selective_ssm']:
            u0=b[:1,0];dt=F.softplus(m.dt(u0)) if m.selective else torch.ones(1,8);a0=torch.exp(-F.softplus(m.a)*dt);t.emit('state_space_transition',state={'model':name,'dt':arr(dt),'transition':arr(a0),'input_projection':arr(m.b(u0)),'next_state_from_zero':arr((1-a0)*m.b(u0))})
        if name in ['lstm','gru']:
            # first step from zero state, PyTorch gate order i,f,g,o / r,z,n
            r=m.r;g=F.linear(a[:1,0],r.weight_ih_l0,r.bias_ih_l0)+r.bias_hh_l0
            gates=g.chunk(4 if name=='lstm' else 3,dim=1)
            if name=='lstm': i,f,candidate,o=gates; cell=i.sigmoid()*candidate.tanh(); h=o.sigmoid()*cell.tanh(); vals={'input':arr(i.sigmoid()),'forget':arr(f.sigmoid()),'candidate':arr(candidate.tanh()),'output':arr(o.sigmoid()),'cell':arr(cell),'hidden':arr(h)}
            else:
                gi=F.linear(a[:1,0],r.weight_ih_l0,r.bias_ih_l0).chunk(3,dim=1);gh=r.bias_hh_l0.chunk(3);reset=(gi[0]+gh[0]).sigmoid();update=(gi[1]+gh[1]).sigmoid();candidate=(gi[2]+reset*gh[2]).tanh();h=(1-update)*candidate;vals={'reset':arr(reset),'update':arr(update),'candidate':arr(candidate),'hidden':arr(h)}
            actual=r(a[:1,:1])[0][:,0];t.emit('gates',state={'model':name,**vals},metrics={'reconstruction_error':(actual-h).abs().max().item()})
    return t

class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__();self.conv=nn.Conv2d(1,4,3,padding=1);self.res=nn.Conv2d(4,4,3,padding=1);self.head=nn.Linear(4,2)
    def features(self,x):
        h=F.relu(self.conv(x));return F.relu(h+self.res(h))
    def forward(self,x):return self.head(self.features(x).mean((2,3)))
def images(seed=42):
    gen=torch.Generator().manual_seed(seed);x=.15*torch.randn(100,1,8,8,generator=gen);y=torch.arange(100)%2
    for i in range(len(x)):
        if y[i]==0:x[i,0,2:4,:]+=1
        else:x[i,0,:,2:4]+=1
    return x,y
class TinyViT(nn.Module):
    def __init__(self):
        super().__init__();self.patch=nn.Conv2d(1,8,4,stride=4);self.pos=nn.Parameter(torch.randn(1,4,8)*.1);self.block=nn.TransformerEncoderLayer(8,2,16,dropout=0,batch_first=True);self.out=nn.Linear(8,2)
    def forward(self,x):return self.out(self.block(self.patch(x).flatten(2).transpose(1,2)+self.pos).mean(1))
def vision(seed=42,steps=30):
    setup(seed);x,y=images(seed);t=Trace('trainable_vision',dict(seed=seed,steps=steps))
    for name,m in [('residual_cnn',TinyCNN()),('tiny_vit',TinyViT())]:
        t.emit('model_start',state={'model':name});train(m,x[:80],y[:80],t,F.cross_entropy,steps); pred=m(x[80:]);state={'architecture':name,'prediction':arr(pred.argmax(1)),'target':arr(y[80:]),'input':arr(x[80,0])}
        if name=='residual_cnn':state['feature_maps']=arr(m.features(x[80:81])[0]);state['kernels']=arr(m.conv.weight)
        else:state['patch_embeddings']=arr(m.patch(x[80:81]).flatten(2).transpose(1,2))
        t.emit('vision_test',state=state,metrics={'accuracy':(pred.argmax(1)==y[80:]).float().mean().item()})
    return t

class TinyTransformer(nn.Module):
    """One pre-norm causal block, explicit projections, RoPE, incremental KV cache."""
    def __init__(self,vocab=8,d=16,heads=2):
        super().__init__();assert d%heads==0 and (d//heads)%2==0;self.d=d;self.heads=heads;self.emb=nn.Embedding(vocab,d);self.norm1=nn.LayerNorm(d);self.qkv=nn.Linear(d,3*d);self.out=nn.Linear(d,d);self.norm2=nn.LayerNorm(d);self.ff=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d));self.head=nn.Linear(d,vocab);self.final=nn.LayerNorm(d)
    def rope(self,x,offset=0):
        n=x.shape[-2];p=torch.arange(offset,offset+n,device=x.device);freq=10000**(-torch.arange(0,x.shape[-1],2,device=x.device)/x.shape[-1]);theta=p[:,None]*freq;u,v=x[...,::2],x[...,1::2];return torch.stack([u*theta.cos()-v*theta.sin(),u*theta.sin()+v*theta.cos()],-1).flatten(-2)
    def forward(self,tokens,cache=None,observe=False):
        x=self.emb(tokens);b,n,d=x.shape;offset=0 if cache is None else cache[0].shape[-2];z=self.norm1(x);q,k,v=self.qkv(z).reshape(b,n,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0);q=self.rope(q,offset);k=self.rope(k,offset)
        if cache is not None:k=torch.cat([cache[0],k],-2);v=torch.cat([cache[1],v],-2)
        scores=q@k.transpose(-1,-2)/math.sqrt(d//self.heads);mask=torch.arange(k.shape[-2],device=x.device)[None,:]>torch.arange(offset,offset+n,device=x.device)[:,None];a=scores.masked_fill(mask,-torch.inf).softmax(-1);att=self.out((a@v).transpose(1,2).reshape(b,n,d));r=x+att;ff=self.ff(self.norm2(r));logits=self.head(self.final(r+ff))
        if observe:return logits,(k,v),{'embedding':arr(x),'q':arr(q),'k':arr(k),'v':arr(v),'attention':arr(a),'residual':arr(r),'ffn':arr(ff)}
        return logits

def language(seed=42,steps=50,heads=2):
    setup(seed);t=Trace('tiny_transformer_language_lora',dict(seed=seed,steps=steps,heads=heads));m=TinyTransformer(heads=heads)
    # Synthetic token corpus: independent sequences, deterministic cyclic rules.
    starts=torch.randint(0,8,(100,1));seq=(starts+torch.arange(9))%8;x,y=seq[:,:-1],seq[:,1:];ce=lambda p,y:F.cross_entropy(p.flatten(0,1),y.flatten());train(m,x[:80],y[:80],t,ce,steps,.02)
    logits,cache,state=m(x[80:81],observe=True);parts=[];kv=None
    for j in range(x.shape[1]):
        p,kv,_=m(x[80:81,j:j+1],cache=kv,observe=True);parts.append(p)
    t.emit('transformer',state={**state,'tokens':arr(x[80:81]),'logits':arr(logits)},metrics={'heldout_cross_entropy':ce(m(x[80:]),y[80:]).item(),'cache_error':(logits-torch.cat(parts,1)).abs().max().item()})
    tokens=x[80:81,:2];generated=tokens.clone()
    for _ in range(5):
        p=m(generated)[:,-1].softmax(-1);new=torch.multinomial(p,1);t.emit('sample',state={'probabilities':arr(p),'token':int(new.item())});generated=torch.cat([generated,new],1)
    # LoRA adaptation of frozen output head to reverse cyclic rule; backbone fixed.
    for p in m.parameters():p.requires_grad_(False)
    A=nn.Parameter(torch.randn(2,m.d)*.02);B=nn.Parameter(torch.zeros(8,2));opt=torch.optim.Adam([A,B],lr=.05);target=(x-1)%8;features={}
    hook=m.head.register_forward_pre_hook(lambda module,args:features.update(h=args[0].detach()))
    with torch.no_grad(): base=m(x);h=features['h']
    hook.remove();before=ce(base[80:],target[80:]).item()
    for i in range(steps):
        pred=base[:80]+h[:80]@A.T@B.T;loss=ce(pred,target[:80]);opt.zero_grad();loss.backward();opt.step()
    after=ce(base[80:]+h[80:]@A.T@B.T,target[80:]).item();t.emit('lora',state={'rank':2,'A':arr(A),'B':arr(B),'delta_weight':arr(B@A),'base_frozen':True},metrics={'before':before,'after':after,'trainable_parameters':A.numel()+B.numel()})
    return t

def generative(seed=42,steps=45):
    setup(seed);x=torch.cat([torch.randn(64,2)*.3-1,torch.randn(64,2)*.3+1]);t=Trace('vae_gan_diffusion',dict(seed=seed,steps=steps));enc=nn.Sequential(nn.Linear(2,12),nn.Tanh(),nn.Linear(12,4));dec=nn.Sequential(nn.Linear(2,12),nn.Tanh(),nn.Linear(12,2));opt=torch.optim.Adam(list(enc.parameters())+list(dec.parameters()),lr=.02)
    for i in range(steps):
        mu,lv=enc(x).chunk(2,dim=1);z=mu+torch.exp(.5*lv)*torch.randn_like(mu);recon=dec(z);rec=F.mse_loss(recon,x);kl=-.5*(1+lv-mu.square()-lv.exp()).sum(1).mean();loss=rec+.1*kl;opt.zero_grad();loss.backward();opt.step()
        if i in (0,steps-1):t.emit('vae',state={'mu':arr(mu[:8]),'logvar':arr(lv[:8]),'z':arr(z[:8]),'reconstruction':arr(recon[:8])},metrics={'reconstruction_loss':rec.item(),'kl':kl.item()})
    G=nn.Sequential(nn.Linear(2,16),nn.Tanh(),nn.Linear(16,2));D=nn.Sequential(nn.Linear(2,16),nn.Tanh(),nn.Linear(16,1));go=torch.optim.Adam(G.parameters(),lr=.01);do=torch.optim.Adam(D.parameters(),lr=.01)
    for i in range(steps):
        fake=G(torch.randn_like(x));dl=F.softplus(-D(x)).mean()+F.softplus(D(fake.detach())).mean();do.zero_grad();dl.backward();do.step();gl=F.softplus(-D(G(torch.randn_like(x)))).mean();go.zero_grad();gl.backward();go.step()
        if i in (0,steps-1):t.emit('gan',state={'real':arr(x[:16]),'generated':arr(fake[:16])},metrics={'generator_loss':gl.item(),'discriminator_loss':dl.item()})
    # DDPM with a 16-step schedule, learned epsilon predictor.
    n=16;beta=torch.linspace(.01,.18,n);alpha=1-beta;abar=alpha.cumprod(0);model=nn.Sequential(nn.Linear(3,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,2));opt=torch.optim.Adam(model.parameters(),lr=.01)
    for i in range(steps*3):
        ts=torch.randint(n,(len(x),));eps=torch.randn_like(x);noisy=abar[ts,None].sqrt()*x+(1-abar[ts,None]).sqrt()*eps;pred=model(torch.cat([noisy,ts[:,None]/n],1));loss=F.mse_loss(pred,eps);opt.zero_grad();loss.backward();opt.step()
        if i in (0,steps*3-1):t.emit('diffusion_train',state={'beta':arr(beta),'noisy':arr(noisy[:8]),'epsilon':arr(eps[:8]),'predicted_epsilon':arr(pred[:8])},metrics={'noise_mse':loss.item()})
    with torch.no_grad():
        z=torch.randn(16,2)
        for i in reversed(range(n)):
            eps=model(torch.cat([z,torch.full((len(z),1),i/n)],1));mean=(z-beta[i]/torch.sqrt(1-abar[i])*eps)/alpha[i].sqrt();variance=beta[i]*(1-abar[i-1])/(1-abar[i]) if i else 0;z=mean+torch.sqrt(variance)*torch.randn_like(z) if i else mean;t.emit('denoise',state={'step':i,'samples':arr(z)})
    return t

def tokenization(seed=42,merges=6):
    """Tiny deterministic byte-pair encoder. Vocabulary trained on training words only."""
    from collections import Counter
    corpus=['rover','rovers','robot','robots','robotic','rover','robot','orbit'];words=[tuple(w)+('</w>',) for w in corpus];t=Trace('byte_pair_tokenization',dict(seed=seed,merges=merges));rules=[]
    def merge(w,pair):
        out=[];i=0
        while i<len(w):
            if i+1<len(w) and (w[i],w[i+1])==pair:out.append(''.join(pair));i+=2
            else:out.append(w[i]);i+=1
        return tuple(out)
    for i in range(merges):
        pairs=Counter(p for w in words for p in zip(w,w[1:]));
        if not pairs:break
        pair=min(pairs,key=lambda p:(-pairs[p],p));rules.append(pair);words=[merge(w,pair) for w in words];t.emit('bpe_merge',state={'pair':pair,'count':pairs[pair],'tokens':words})
    query=tuple('robotics')+('</w>',)
    for pair in rules:query=merge(query,pair)
    t.emit('heldout_tokenization',state={'word':'robotics','tokens':query,'rules':rules});return t
