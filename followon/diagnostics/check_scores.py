import sys;import os;_h=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[_h+'/../..',_h+'/..']
import numpy as np
from multiprocessing import Pool
from analysis import *; from ctl.engine import GP
def f(a):
    r,k,n=a;g=GP(k,r["x"][:r["ntr"]],r["y"][:r["ntr"]]);return g.fit(restarts=n,seed=7).bic
if __name__=="__main__":
    print("LOO/ML margin and rank of truth")
    for s in("loo","logml","bic"):
        for k in KINDS:
            q=[]
            for r in rows("grid",k,80):
                e=ev(r,s);v=sorted(e.values(),reverse=True);q.append((v.index(e[TRUTH[k]])+1,v[0]-e[TRUTH[k]]))
            print(s,k,"median rank,gap",np.median(q,0).round(2))
    T=rows("thesis","RBFPER")
    with Pool(4) as p:
        new=p.map(f,[(r,k,8) for r in T for k in (TRUTH["RBFPER"],best(ev(r)))],chunksize=1)
    for i,r in enumerate(T):
        e=ev(r);b=best(e);print(r["r"],name(b),"truth",round(e[TRUTH["RBFPER"]],2),"->",round(new[2*i],2),"| winner",round(e[b],2),"->",round(new[2*i+1],2))
    d=np.array([[lpd(r,evaluate([r],[], "flat")[0],0),lpd(r,evaluate([r],[],"flat")[0],1),r["n"]] for k in KINDS for r in rows("grid",k)])
    print("flat MAP lpd pct",np.percentile(d[:,0],[0,1,5,10,25,50,75]).round(2)); print("bad (<-5) by n",[(n,(d[d[:,2]==n,0]<-5).mean()) for n in SIZES])
