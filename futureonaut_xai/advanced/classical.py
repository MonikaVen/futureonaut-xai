"""Classical ML, probabilistic clustering and reliability experiments."""
import numpy as np
from ..core import Trace

def classification(seed=42,depth=3,neighbors=5):
    from sklearn.datasets import make_moons
    from sklearn.model_selection import train_test_split
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    X,y=make_moons(n_samples=240,noise=.23,random_state=seed)
    a,b,c,d=train_test_split(X,y,test_size=.3,random_state=seed,stratify=y)
    t=Trace('classical_classifiers',dict(seed=seed,depth=depth,neighbors=neighbors))
    for name,m in [('knn',KNeighborsClassifier(neighbors)),('tree',DecisionTreeClassifier(max_depth=depth,random_state=seed)),('forest',RandomForestClassifier(n_estimators=20,max_depth=depth,random_state=seed,n_jobs=1)),('linear_svm',SVC(kernel='linear')),('rbf_svm',SVC(kernel='rbf',gamma=2))]:
        m.fit(a,c); pred=m.predict(b); state={'model':name,'test_features':b,'targets':d,'predictions':pred}
        if name=='knn':
            dist,idx=m.kneighbors(b[:1]);state.update(distances=dist,neighbor_labels=c[idx])
        if name=='tree':
            q=m.tree_; state.update(nodes={'feature':q.feature,'threshold':q.threshold,'impurity':q.impurity,'counts':q.n_node_samples,'left':q.children_left,'right':q.children_right})
        if name=='forest': state['tree_votes']=[q.predict(b[:5]) for q in m.estimators_]
        if name.endswith('svm'):
            state.update(support_vectors=m.support_vectors_,dual=m.dual_coef_,decision=m.decision_function(b),kernel_matrix=np.exp(-2*((a[:8,None]-a[None,:8])**2).sum(-1)) if name=='rbf_svm' else a[:8]@a[:8].T)
        t.emit('classifier',state=state,metrics={'train_accuracy':m.score(a,c),'test_accuracy':np.mean(pred==d)})
    return t

def mixture(seed=42,steps=15):
    rng=np.random.default_rng(seed); x=np.r_[rng.normal(-2,.6,50),rng.normal(2,1.,50)]; mu=np.array([-1.,1.]); var=np.ones(2); pi=np.ones(2)/2;t=Trace('gaussian_mixture_em',dict(seed=seed,steps=steps))
    for i in range(steps):
        density=pi*np.exp(-.5*(x[:,None]-mu)**2/var)/np.sqrt(2*np.pi*var); z=density/density.sum(1,keepdims=True); ll=np.log(density.sum(1)).sum(); mass=z.sum(0);mu=z.T@x/mass;var=(z*(x[:,None]-mu)**2).sum(0)/mass;var=np.maximum(var,1e-8);pi=mass/len(x)
        t.emit('em',state={'observations':x,'responsibilities':z,'means':mu,'variance':var,'mixing_weights':pi},metrics={'log_likelihood_before_update':ll})
    # held-out anomaly score, no label used in fitting
    samples=np.array([0.,2.,8.]); score=-np.log((pi*np.exp(-.5*(samples[:,None]-mu)**2/var)/np.sqrt(2*np.pi*var)).sum(1));t.emit('anomaly_score',state={'samples':samples,'negative_log_density':score})
    return t

def reliability(seed=42):
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss,precision_recall_curve,roc_curve
    X,y=make_classification(n_samples=500,n_features=10,weights=[.85,.15],random_state=seed)
    a,b,c,d=train_test_split(X,y,test_size=.4,stratify=y,random_state=seed); v,z,vy,zy=train_test_split(b,d,test_size=.5,stratify=d,random_state=seed)
    model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=200)); scores=cross_val_score(model,a,c,cv=StratifiedKFold(5,shuffle=True,random_state=seed),scoring='roc_auc');model.fit(a,c)
    sigmoid=lambda x:1/(1+np.exp(-x)); vl=2*model.decision_function(v); zl=2*model.decision_function(z); temps=np.linspace(.25,5,80); losses=[log_loss(vy,sigmoid(vl/T)) for T in temps]; T=temps[np.argmin(losses)]
    t=Trace('evaluation_calibration',dict(seed=seed));t.emit('cross_validation',state={'fold_aucs':scores,'split_sizes':[len(a),len(v),len(z)],'validation_temperature_grid':temps,'validation_nll':losses},metrics={'cv_auc':scores.mean(),'temperature':T})
    for name,p in [('uncalibrated',sigmoid(zl)),('calibrated',sigmoid(zl/T))]:
        bins=[]
        for i in range(10):
            mask=(p>=i/10)&(p<=(i+1)/10 if i==9 else p<(i+1)/10)
            if mask.any():bins.append([p[mask].mean(),zy[mask].mean(),int(mask.sum())])
        ece=sum(abs(a-b)*n for a,b,n in bins)/len(p); fpr,tpr,_=roc_curve(zy,p); precision,recall,_=precision_recall_curve(zy,p)
        t.emit('reliability',state={'model':name,'probabilities':p,'targets':zy,'bins':bins,'roc':np.c_[fpr,tpr],'pr':np.c_[recall,precision]},metrics={'roc_auc':roc_auc_score(zy,p),'average_precision':average_precision_score(zy,p),'brier':brier_score_loss(zy,p),'ece':ece,'nll':log_loss(zy,p)})
    # paired bootstrap of held-out Brier difference, not a population-wide claim
    rng=np.random.default_rng(seed); diff=(sigmoid(zl/T)-zy)**2-(sigmoid(zl)-zy)**2; boot=diff[rng.integers(0,len(diff),(500,len(diff)))].mean(1)
    t.emit('paired_bootstrap',state={'brier_difference_ci95':np.quantile(boot,[.025,.975])},metrics={'mean_difference':diff.mean()})
    return t

def uncertainty(seed=42):
    """Bootstrap ensemble and leakage counterexample using independent synthetic data."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score,StratifiedKFold
    from sklearn.feature_selection import SelectKBest,f_classif
    from sklearn.pipeline import make_pipeline
    rng=np.random.default_rng(seed);x=rng.normal(size=(120,2));y=(x[:,0]+.5*x[:,1]+rng.normal(0,.7,120)>0).astype(int);q=np.array([[0,0],[1,1],[4,-4],[-5,4]])
    p=[]
    for _ in range(12):
        idx=rng.integers(len(x),size=len(x));p.append(LogisticRegression().fit(x[idx],y[idx]).predict_proba(q)[:,1])
    p=np.asarray(p);t=Trace('uncertainty_and_leakage',dict(seed=seed));t.emit('ensemble',state={'queries':q,'member_probabilities':p,'mean_probability':p.mean(0),'ensemble_variance':p.var(0),'mean_bernoulli_variance':(p*(1-p)).mean(0)},explanation='Bootstrap disagreement is an epistemic proxy, not a guarantee of OOD detection.')
    X=rng.normal(size=(100,500));labels=np.repeat([0,1],50);rng.shuffle(labels);cv=StratifiedKFold(5,shuffle=True,random_state=seed);leaked=SelectKBest(f_classif,k=15).fit_transform(X,labels);wrong=cross_val_score(LogisticRegression(),leaked,labels,cv=cv);right=cross_val_score(make_pipeline(SelectKBest(f_classif,k=15),LogisticRegression()),X,labels,cv=cv)
    t.emit('leakage',state={'invalid_scores':wrong,'valid_scores':right},metrics={'invalid_mean':wrong.mean(),'valid_mean':right.mean()},explanation='Feature selection before cross-validation leaks labels; pipeline fits within each fold.')
    return t
