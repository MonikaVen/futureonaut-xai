"""Small inspectable foundations and search algorithms (NumPy only)."""
import itertools
import math
import numpy as np
from ..core import Trace

class Value:
    """Scalar reverse-mode autodifferentiation; shared DAG paths accumulate."""
    def __init__(self, value, parents=(), op='input'):
        self.value=float(value); self.parents=parents; self.op=op; self.grad=0.
    @staticmethod
    def as_value(v): return v if isinstance(v, Value) else Value(v)
    def __add__(self, b):
        b=self.as_value(b); return Value(self.value+b.value,((self,1.),(b,1.)),'add')
    __radd__=__add__
    def __mul__(self,b):
        b=self.as_value(b); return Value(self.value*b.value,((self,b.value),(b,self.value)),'multiply')
    __rmul__=__mul__
    def __neg__(self): return self*-1
    def __sub__(self,b): return self+-self.as_value(b)
    def __pow__(self,p): return Value(self.value**p,((self,p*self.value**(p-1)),),'power')
    def tanh(self):
        v=math.tanh(self.value); return Value(v,((self,1-v*v),),'tanh')
    def backward(self):
        nodes=[]; seen=set()
        def visit(n):
            if n not in seen:
                seen.add(n)
                for p,_ in n.parents: visit(p)
                nodes.append(n)
        visit(self)
        for n in nodes: n.grad=0.
        self.grad=1.; t=Trace('reverse_mode_autodiff')
        ids={n:i for i,n in enumerate(nodes)}
        for n in nodes:
            t.emit('forward',state={'node':ids[n],'op':n.op,'value':n.value,'parents':[ids[p] for p,_ in n.parents]})
        for n in reversed(nodes):
            for p,d in n.parents: p.grad+=n.grad*d
            t.emit('backward',state={'node':ids[n],'gradient':n.grad,'local_derivatives':[d for _,d in n.parents],'parent_gradients':[p.grad for p,_ in n.parents]})
        return t

def probability(seed=42, prior=.1, sensitivity=.9, false_positive=.05):
    t=Trace('bayes_likelihood_information',dict(seed=seed,prior=prior,sensitivity=sensitivity,false_positive=false_positive))
    evidence=prior*sensitivity+(1-prior)*false_positive
    posterior=prior*sensitivity/evidence
    t.emit('bayes',state={'prior':prior,'likelihood':sensitivity,'evidence':evidence},metrics={'posterior':posterior})
    # Bernoulli MLE and Beta(2,2) MAP, uniform grid for log likelihood.
    rng=np.random.default_rng(seed); x=rng.binomial(1,.7,20); n=x.size; s=int(x.sum()); grid=np.linspace(.01,.99,99)
    ll=s*np.log(grid)+(n-s)*np.log(1-grid)
    t.emit('estimate',state={'observations':x,'grid':grid,'log_likelihood':ll,'log_posterior_unnormalized':ll+np.log(grid)+np.log(1-grid)},metrics={'mle':s/n,'map':(s+1)/(n+2)})
    p=np.array([.2,.3,.5]); q=np.array([.3,.3,.4]); H=-p@np.log(p); CE=-p@np.log(q)
    t.emit('information',state={'p':p,'q':q},metrics={'entropy':H,'cross_entropy':CE,'kl':CE-H})
    a=Value(.6); b=Value(-.2); y=(a*b+a**2).tanh(); g=y.backward()
    t.emit('autodiff',state={'graph':g.to_dict(),'x_grad':a.grad,'y_grad':b.grad},metrics={'output':y.value})
    return t

def optimizers(seed=42,steps=50,lr=.05):
    t=Trace('optimizer_race',dict(steps=steps,lr=lr,seed=seed)); rng=np.random.default_rng(seed); noise=rng.normal(0,.1,(steps,2)); A=np.array([1.,10.])
    for name in ['sgd','momentum','adam','adamw']:
        w=np.array([3.,-2.]); m=np.zeros(2); v=m.copy()
        for i in range(1,steps+1):
            g=A*w+noise[i-1]; rate=lr*(.5 if i>steps//2 else 1); old=w.copy()
            if name=='sgd': update=g
            elif name=='momentum': m=.9*m+g; update=m
            else:
                m=.9*m+.1*g; v=.999*v+.001*g*g; update=(m/(1-.9**i))/(np.sqrt(v/(1-.999**i))+1e-8)
            w=w-rate*update-(rate*.01*old if name=='adamw' else 0)
            t.emit('optimizer_update',state={'optimizer':name,'epoch':i,'old':old,'gradient':g,'first_moment_or_velocity':m,'second_moment':v,'update':update,'new':w,'learning_rate':rate},metrics={'loss':float(.5*np.sum(A*w*w))})
    return t

def reasoning(seed=42):
    t=Trace('search_logic_and_probability',dict(seed=seed)); graph={0:[1,2],1:[3,4],2:[5],3:[],4:[5],5:[]}; stack=[0]; visited=[]
    while stack:
        s=stack.pop()
        if s in visited: continue
        visited.append(s); stack.extend(reversed(graph[s])); t.emit('dfs',state={'node':s,'stack':stack.copy(),'visited':visited.copy()})
    leaves=[3,5,6,9,1,2,0,-1]; count=0
    def minimax(xs, maximize, alpha=-math.inf,beta=math.inf,prune=True):
        nonlocal count
        if len(xs)==1: count+=1; return xs[0]
        v=-math.inf if maximize else math.inf
        for x in (xs[:len(xs)//2],xs[len(xs)//2:]):
            r=minimax(x,not maximize,alpha,beta,prune); v=max(v,r) if maximize else min(v,r)
            if maximize: alpha=max(alpha,v)
            else: beta=min(beta,v)
            if prune and beta<=alpha: break
        return v
    full=minimax(leaves,True,prune=False); n=count; count=0; pruned=minimax(leaves,True)
    t.emit('minimax',state={'leaves':leaves},metrics={'value':pruned,'full_value':full,'full_leaves':n,'pruned_leaves':count})
    solutions=[c for c in itertools.product(range(3),repeat=4) if all(c[i]!=c[j] for i,j in [(0,1),(1,2),(2,3),(3,0),(0,2)])]
    t.emit('constraint_satisfaction',state={'solutions':solutions},metrics={'solutions':len(solutions)})
    # Binary Bayesian network Rain -> Sprinkler; both -> Wet. Exact enumeration.
    rows=[]
    for r,s,w in itertools.product([0,1],repeat=3):
        pr=.2; ps=.05 if r else .4; pw={(0,0):.01,(0,1):.8,(1,0):.9,(1,1):.99}[r,s]
        rows.append((r,s,w,(pr if r else 1-pr)*(ps if s else 1-ps)*(pw if w else 1-pw)))
    posterior=sum(p for r,s,w,p in rows if r and w)/sum(p for r,s,w,p in rows if w)
    t.emit('bayesian_network',state={'joint':rows},metrics={'rain_given_wet':posterior,'normalization':sum(x[-1] for x in rows)})
    return t
