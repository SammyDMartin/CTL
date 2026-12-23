import sys;import os;_h=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[_h+'/../..',_h+'/..']
import numpy as np
from multiprocessing import Pool
from analysis import *; from ctl.engine import GP
def f(a):
    r,k,n=a;g=GP(k,r["x"][:r["ntr"]],r["y"][:r["ntr"]]);return g.fit(restarts=n).bic
if __name__=="__main__":
    r=rows("grid","LIN",80)[0];e=ev(r,"loo")
    for k in sorted(e,key=e.get,reverse=True)[:3]:
        g=GP(k,r["x"][:80],r["y"][:80]);F=g.fit();print(name(k),F.loo,F.logml,dict(zip(g.kinds,np.exp(F.theta).round(4))))
    g=GP(TRUTH["LIN"],r["x"][:80],r["y"][:80]);F=g.fit();print("LIN",F.loo,F.logml)
    T=rows("thesis","RBFPER");K=[TRUTH["RBFPER"],BY["PER + LIN×RBF"],BY["PER×RBF"]]
    with Pool(4) as p: new=p.map(f,[(r,k,3) for r in T for k in K],chunksize=1)
    for i,r in enumerate(T): print(r["r"],np.round(new[3*i:3*i+3],1),"old best",round(max(ev(r).values()),1))
