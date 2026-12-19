from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
from features import HERE,DISPLAY
import csv

def data():
    import argparse
    from features import extract
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path, help="Path to the ESC-50 audio folder")
    files = sorted(parser.parse_args().audio.glob("*.wav"))
    if len(files) != 2000:
        parser.error("Expected 2000 ESC-50 WAV files")
    names = np.array([p.name for p in files])
    x = np.stack([extract(p) for p in files])
    folds=np.array([int(n[0]) for n in names])
    y=np.array([int(n[:-4].split('-')[-1]) for n in names])
    assert x.shape==(2000,430) and np.all(np.bincount(folds*50+y)[50:]==8)
    return x,y,folds,names

def group(y):
    return np.select([y==0,y==43,y==10],[0,1,2],3)

def fit(x,y):
    center=x.mean(0)
    scale=x.std(0).clip(1e-6)
    z=(x-center)/scale
    d=cdist(z,z,'euclidean')/np.sqrt(z.shape[1])
    K=np.exp(-d)
    w=solve(K+.05*np.eye(len(z)),np.eye(50)[y],assume_a='pos')
    return dict(center=center,scale=scale,z=z,w=w)

def scores(x,m):
    d=cdist((x-m['center'])/m['scale'],m['z'])/np.sqrt(x.shape[1])
    s=np.exp(-d)@m['w']
    return s[:,[0,43,10]],np.delete(s,[0,43,10],axis=1).max(1)

def decide(s,b,t):
    return np.where(s.max(1)>b*t,s.argmax(1),3)

def matrix(y,p):
    return np.bincount(4*y+p,minlength=16).reshape(4,4)

def quality(a):
    return (a.diagonal()/a.sum(1)).mean()

def classify(s,b,ratio,minimum):
    p=decide(s,b,.75)
    return np.where((p==0)&((s[:,0]<=ratio*b)|(s[:,0]<minimum)),3,p)

def main():
    x,y,f,n=data()
    dev=f<5
    s=np.zeros((len(x),3))
    b=np.zeros(len(x))
    for k in range(1,5):
        tr=dev & (f!=k)
        s[f==k],b[f==k]=scores(x[f==k],fit(x[tr],y[tr]))
    g=group(y)
    def evaluate(r,h):
        return matrix(g[dev],classify(s[dev],b[dev],r,h))
    baseline=evaluate(.75,0)
    choices=[]
    for r in range(75,151,5):
        for h in range(0,31,5):
            a=evaluate(r/100,h/100)
            if a[0,0]==baseline[0,0]:
                choices.append((a[1:,0].sum(),h/100,r/100))
    _,minimum,ratio=min(choices)
    print('Validation V6 / V7',baseline,evaluate(ratio,minimum),ratio,minimum)
    m=fit(x[dev],y[dev])
    np.savez_compressed(HERE/'model.npz',**m,ratio=ratio,minimum=minimum)
    s,b=scores(x[~dev],m)
    old=decide(s,b,.75)
    p=classify(s,b,ratio,minimum)
    print('Reused fold 5 V6 / V7',matrix(g[~dev],old),matrix(g[~dev],p))
    with (HERE/'results.csv').open('w',newline='') as out:
        wr=csv.writer(out)
        wr.writerow(['filename','expected','predicted','v6'])
        for name,i,j,k in zip(n[~dev],g[~dev],p,old):
            wr.writerow([name,DISPLAY[i],DISPLAY[j],DISPLAY[k]])
if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
