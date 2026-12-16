"""Independent, runnable worked examples for the coding parts of the labs.

These are NumPy teaching references, not a second complete implementation of
all browser algorithms. Synthetic data only. Run from repository root.
"""
import numpy as np
from futureonaut_xai.world_models import LinearWorldModel

def regression_test(seed=42):
    rng=np.random.default_rng(seed)
    x=np.linspace(-1,1,16); y=np.sin(3*x)+rng.uniform(-.5,.5,len(x))
    val=np.linspace(-1,1,81); vy=np.sin(3*val)+rng.uniform(-.5,.5,len(val))
    fitted=[]
    for d in range(1,13):
        w=np.polynomial.chebyshev.chebfit(x,y,d)
        fitted.append((np.mean((np.polynomial.chebyshev.chebval(val,w)-vy)**2),d,w))
    score,d,w=min(fitted,key=lambda a:a[0])
    # Generate a new test sample only after selecting the degree.
    test=rng.uniform(-1,1,200); ty=np.sin(3*test)+rng.uniform(-.5,.5,len(test))
    return dict(degree=d,validation_mse=float(score),test_mse=float(np.mean((np.polynomial.chebyshev.chebval(test,w)-ty)**2)))

def custom_kernel():
    image=np.tile(np.r_[np.zeros(3),np.ones(4)],(7,1))
    kernel=np.array([[-1,0,1],[-2,0,2],[-1,0,1]])
    return np.array([[np.sum(image[y:y+3,x:x+3]*kernel) for x in range(5)] for y in range(5)])

def recurrent_gradient(w=1.2,impulse=.2,n=8):
    def loss(w):
        h=[0.]
        for t in range(n): h.append(np.tanh(w*h[-1]+(impulse if t==0 else 0)))
        return .5*(h[-1]-1)**2,np.asarray(h)
    L,h=loss(w); delta=h[-1]-1; analytic=0.
    for t in range(n-1,-1,-1):
        dz=delta*(1-h[t+1]**2);analytic+=dz*h[t];delta=dz*w
    eps=1e-5; numeric=(loss(w+eps)[0]-loss(w-eps)[0])/(2*eps)
    assert np.isclose(analytic,numeric,atol=1e-6)
    return dict(loss=float(L),analytic=float(analytic),finite_difference=float(numeric))

def projected_attention(seed=42):
    rng=np.random.default_rng(seed);X=np.array([[1.,0.],[0.,1.],[1.,1.]])
    # Illustrate arbitrary projection matrices, not trained weights.
    Q,K,V=[X@rng.normal(size=(2,2)) for _ in range(3)]
    score=Q@K.T/np.sqrt(2);score-=score.max(axis=1,keepdims=True)
    A=np.exp(score);A/=A.sum(axis=1,keepdims=True)
    return A@V

def bigram_perplexity():
    train='the rover sees mars the rover explores mars the rover sees ice the robot sees ice the robot explores europa the rover explores ice'.split()
    vocab=sorted(set(train));held='the robot explores mars'.split();counts={w:np.ones(len(vocab)) for w in vocab}
    for x,y in zip(train,train[1:]):counts[x][vocab.index(y)]+=1
    logs=[-np.log(counts[x][vocab.index(y)]/counts[x].sum()) for x,y in zip(held,held[1:])]
    return float(np.exp(np.mean(logs)))

def open_loop_world(seed=42):
    rng=np.random.default_rng(seed);states=rng.uniform(-2,2,(32,1));actions=rng.uniform(-1,1,(32,1));next_states=.85*states+.7*actions+.1
    model=LinearWorldModel();model.fit(states,actions,next_states)
    u=np.ones((8,1));roll,_=model.imagine(np.array([0.]),u)
    actual=[0.]
    for a in u[:,0]:actual.append(.85*actual[-1]+.7*.3*a+.1)
    pred=np.asarray(roll).reshape(-1)
    # Existing implementation includes initial state; handle both conventions.
    real=np.asarray(actual if len(pred)==len(actual) else actual[1:])
    return dict(predicted=pred.tolist(),shifted=real.tolist(),mae=float(np.mean(abs(pred-real))))

if __name__=='__main__':
    print('W06 fresh test:',regression_test())
    print('W08 custom kernel:\n',custom_kernel())
    print('W09 gradient:',recurrent_gradient())
    print('W10 arbitrary projected attention:\n',projected_attention())
    print('W11 held-out perplexity:',bigram_perplexity())
    print('W14 open-loop:',open_loop_world())
