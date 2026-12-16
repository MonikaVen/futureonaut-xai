"""Small NumPy MLPs with exact forward, backward and parameter-update traces.

Weight convention: W[layer][output_neuron, input_neuron]. No hidden state.
The teaching loss is mean squared error over samples AND output units.
"""
import numpy as np
from .core import Trace
from .optim import clip_gradients


def _activation(z, name):
    if name=='linear': return z.copy()
    if name=='relu': return np.maximum(z,0)
    if name=='tanh': return np.tanh(z)
    if name=='sigmoid':
        return np.exp(-np.logaddexp(0,-z))
    raise ValueError('Unknown activation: '+str(name))


def _derivative(z,a,name):
    if name=='linear': return np.ones_like(z)
    if name=='relu': return (z>0).astype(float)
    if name=='tanh': return 1-a*a
    if name=='sigmoid': return a*(1-a)
    raise ValueError('Unknown activation')


class MLP:
    def __init__(self, layers, activation='tanh', *, output_activation='sigmoid', seed=42):
        self.layers=tuple(layers)
        if len(self.layers)<2 or any(not isinstance(n,(int,np.integer)) or n<1 for n in self.layers):
            raise ValueError('layers must contain at least two positive integer widths')
        if activation not in ('linear','relu','tanh','sigmoid') or output_activation not in ('linear','relu','tanh','sigmoid'):
            raise ValueError('Unsupported activation')
        self.activations=[activation]*(len(self.layers)-2)+[output_activation]
        self.seed=seed
        rng=np.random.default_rng(seed)
        self.weights=[rng.normal(0,np.sqrt(2/(i+o)),(o,i)) for i,o in zip(self.layers[:-1],self.layers[1:])]
        self.biases=[np.zeros(o) for o in self.layers[1:]]

    def _input(self,x):
        x=np.asarray(x,dtype=float)
        if x.ndim==1: x=x[None,:]
        if x.ndim!=2 or x.shape[1]!=self.layers[0] or len(x)==0 or not np.isfinite(x).all():
            raise ValueError('Expected finite nonempty [samples,input_width]')
        return x

    def _targets(self,y,n):
        y=np.asarray(y,dtype=float)
        if y.ndim==1 and self.layers[-1]==1: y=y[:,None]
        if y.shape!=(n,self.layers[-1]) or not np.isfinite(y).all():
            raise ValueError('Expected finite targets [samples,output_width]')
        return y

    def _forward(self,x):
        a=[x]; z=[]
        for w,b,fn in zip(self.weights,self.biases,self.activations):
            z.append(a[-1]@w.T+b)
            a.append(_activation(z[-1],fn))
        if not all(np.isfinite(v).all() for v in z+a):
            raise ValueError('Non-finite forward computation')
        return a,z

    def predict(self,x):
        """Return [samples, outputs]. For sigmoid outputs, no calibration is implied."""
        return self._forward(self._input(x))[0][-1]

    def trace_forward(self,x,*,threshold=0.5):
        """Trace every contribution for exactly one sample; no training or mutation."""
        x=self._input(x)
        if len(x)!=1: raise ValueError('trace_forward requires one sample')
        if not np.isfinite(threshold) or not 0<=threshold<=1: raise ValueError('threshold must be in [0,1]')
        a,z=self._forward(x)
        t=Trace('mlp_prediction',{'layers':self.layers,'activations':self.activations,'seed':self.seed,'threshold':threshold})
        t.emit('input',state={'input':a[0][0]},explanation='The input layer holds the observed feature values.')
        for i,(w,b,fn) in enumerate(zip(self.weights,self.biases,self.activations)):
            contributions=w*a[i][0][None,:]
            t.emit('forward_layer',state={'layer':i+1,'inputs':a[i][0],'weights':w,'biases':b,
                   'contributions':contributions,'weighted_sum':z[i][0],'activation':fn,'outputs':a[i+1][0]},
                   equation=r'z_j=\sum_i W_{ji}a_i+b_j;\quad a_j=f(z_j)',
                   explanation='Multiply each incoming activation by its connection weight, sum the products and bias, then apply the activation.')
        state={'prediction':a[-1][0]}
        if self.layers[-1]==1 and self.activations[-1]=='sigmoid': state['predicted_class']=int(a[-1][0,0]>=threshold)
        t.emit('prediction',state=state,explanation='The final activation is the model output; thresholding a single sigmoid output gives a binary class.')
        return t

    def gradients(self,x,y):
        """Compute exact analytic MSE gradients and all layer intermediates."""
        x=self._input(x); y=self._targets(y,len(x)); a,z=self._forward(x)
        residual=a[-1]-y; loss=float(np.mean(residual**2))
        upstream=2*residual/residual.size
        gradients={}; back=[]
        for i in reversed(range(len(self.weights))):
            deriv=_derivative(z[i],a[i+1],self.activations[i]); delta=upstream*deriv
            dw=delta.T@a[i]; db=delta.sum(axis=0)
            gradients[f'W{i+1}']=dw; gradients[f'b{i+1}']=db
            back.append({'layer':i+1,'upstream_gradient':upstream,'activation_derivative':deriv,
                         'delta':delta,'weight_gradient':dw,'bias_gradient':db,'inputs':a[i]})
            upstream=delta@self.weights[i]
        return loss,gradients,back

    def train_step(self,x,y,*,learning_rate=0.1,max_norm=None,clip_mode='norm'):
        """Full-batch SGD: forward -> loss -> backprop -> optional clipping -> update."""
        if not np.isfinite(learning_rate) or learning_rate<=0: raise ValueError('learning_rate must be positive and finite')
        x=self._input(x); y=self._targets(y,len(x)); a,z=self._forward(x)
        loss,raw,back=self.gradients(x,y)
        t=Trace('mlp_train_step',{'layers':self.layers,'activations':self.activations,'learning_rate':learning_rate,
                                'max_norm':max_norm,'clip_mode':clip_mode,'loss':'mean_squared_error'})
        t.emit('batch_forward',state={'inputs':x,'targets':y,'activations':a,'preactivations':z,'weights':self.weights,'biases':self.biases},explanation='Record a complete forward pass on the batch.')
        t.emit('loss',state={'prediction':a[-1],'targets':y,'residuals':a[-1]-y},metrics={'loss_before':loss},equation=r'L=\operatorname{mean}((\hat y-y)^2)')
        for event in back:
            t.emit('backward_layer',state=event,equation=r'\delta=\nabla_a L\odot f\prime(z);\quad \nabla_W L=\delta^T A',explanation='Apply the chain rule, then accumulate gradients over the batch.')
        if max_norm is not None:
            applied,ct=clip_gradients(raw,max_norm,mode=clip_mode)
            e=ct.events[0]; t.emit(e['kind'],state=e['state'],metrics=e['metrics'],equation=e['equation'],explanation=e['explanation'])
        else:
            applied=raw
        before={**{f'W{i+1}':v for i,v in enumerate(self.weights)},**{f'b{i+1}':v for i,v in enumerate(self.biases)}}
        after={k:v-learning_rate*applied[k] for k,v in before.items()}
        t.emit('parameter_update',state={'before':before,'raw_gradients':raw,'applied_gradients':applied,'after':after},equation=r'\theta\prime=\theta-\eta g\prime',explanation='SGD subtracts the applied gradient times the learning rate.')
        old_w,old_b=self.weights,self.biases
        self.weights=[after[f'W{i+1}'] for i in range(len(old_w))]; self.biases=[after[f'b{i+1}'] for i in range(len(old_b))]
        try:
            post=self.predict(x); t.emit('post_update',state={'prediction':post},metrics={'loss_after':float(np.mean((post-y)**2))})
        except Exception:
            self.weights,self.biases=old_w,old_b
            raise
        return t

    def fit(self,x,y,*,epochs=100,learning_rate=.1,max_norm=None,clip_mode='norm',trace_every=1):
        """Train with full-batch SGD; record scalar metrics each epoch and sampled detailed steps.

        Use small batches/networks: full per-step traces are intentionally verbose.
        """
        if not isinstance(epochs,int) or epochs<1 or not isinstance(trace_every,int) or trace_every<1:
            raise ValueError('epochs and trace_every must be positive integers')
        t=Trace('mlp_fit',{'layers':self.layers,'activations':self.activations,'epochs':epochs,'learning_rate':learning_rate,'max_norm':max_norm,'clip_mode':clip_mode,'trace_every':trace_every,'seed':self.seed})
        for i in range(epochs):
            st=self.train_step(x,y,learning_rate=learning_rate,max_norm=max_norm,clip_mode=clip_mode)
            update=next(e for e in st.events if e['kind']=='parameter_update')['state']
            raw=update['raw_gradients']; applied=update['applied_gradients']
            norm=lambda d: float(np.linalg.norm(np.concatenate([np.asarray(v).ravel() for v in d.values()])))
            metrics={'loss_before':st.events[1]['metrics']['loss_before'],'loss_after':st.events[-1]['metrics']['loss_after'],'norm_before':norm(raw),'norm_after':norm(applied)}
            state={'epoch':i+1}
            if i%trace_every==0 or i==epochs-1: state['detail']=st.to_dict()
            t.emit('epoch',state=state,metrics=metrics)
        return t
