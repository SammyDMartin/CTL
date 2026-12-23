import sys,warnings;sys.path.insert(0,'/home/user/CTL');warnings.filterwarnings('ignore')
import numpy as np
from sklearn.gaussian_process.kernels import WhiteKernel,ConstantKernel as C
from ctl.kernels import *; from ctl.scoring import loo_score
from ctl.experiments import generate_linear,generate_periodic
for nm,g in [('LIN',generate_linear),('PER',generate_periodic)]:
    X,y=g(n=40,noise=.15,rng=np.random.default_rng(1))
    k=to_sklearn(KernelNode(nm))
    a,s=loo_score(X,y,k,n_restarts=5); b,t=loo_score(X,y,C()*k+WhiteKernel(.1),n_restarts=5)
    print(nm,'as shipped',round(s,1),a.kernel_,'| with noise',round(t,1),b.kernel_)
