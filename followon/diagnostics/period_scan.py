import sys;import os;_h=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[_h+'/../..',_h+'/..']
import numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize
from analysis import rows,TRUTH
from ctl.engine import GP
R=rows("thesis","RBFPER")
def f(a):
    i,p=a;r=R[i];g=GP(TRUTH["RBFPER"],r["x"][:250],r["y"][:250]);best=(1e9,)
    for ell in(.1,.3):
        for wid in (.6,1.5):
            base=dict(var=.5,ell=ell,wid=wid,per=p,noise=.1,off=.5)
            th=np.clip([np.log(base[k]) for k in g.kinds],*np.array(g.bounds).T)
            o=minimize(g.nll,th,jac=True,method="L-BFGS-B",bounds=g.bounds,options=dict(maxiter=60))
            if o.fun<best[0]: best=(o.fun,dict(zip(range(9),np.exp(o.x).round(3))),(p,ell,wid))
    return i,best
if __name__=="__main__":
    for i in (2,3,7):
        r=R[i]; q=np.random.default_rng([91,300,r["r"]]); print(i,"true ell,per,wid: see draw", )
        g=GP(TRUTH["RBFPER"],r["x"][:250],r["y"][:250]); print(g.kinds,"peaks",np.round(g._peaks(),3))
    J=[(i,p) for i in (2,3,7) for p in np.geomspace(.2,1.0,14)]
    with Pool(4) as p: out=p.map(f,J,chunksize=1)
    for i in (2,3,7):
        for b in sorted((o[1] for o in out if o[0]==i),key=lambda b:b[0])[:3]: print(i,round(-b[0],1),b[1:])
