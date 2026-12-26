"""NumPy-only nearest-neighbour inference, reconstructed from locked team evidence."""
import numpy as np

def standardize(train, query):
    mu=train.mean(0); sd=np.maximum(train.std(0),np.float32(1e-8))
    return (train-mu)/sd,(query-mu)/sd

def neighbors(train,labels,query,metric,ks):
    ks=list(ks)
    if metric not in ('euclidean','cosine') or min(ks)<1 or max(ks)>len(train): raise ValueError('invalid K or distance')
    A,B=standardize(train,query)
    if metric=='cosine':
        A=A/np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-8)
        B=B/np.maximum(np.linalg.norm(B,axis=1,keepdims=True),1e-8)
    ref2=(A*A).sum(1); kmax=max(ks); store={k:[] for k in ks}
    for i in range(0,len(B),256):
        q=B[i:i+256]; dot=q@A.T
        dist=-dot if metric=='cosine' else (q*q).sum(1)[:,None]+ref2[None,:]-2*dot
        ix=np.argpartition(dist,kmax-1,axis=1)[:,:kmax]
        ix=np.take_along_axis(ix,np.argsort(np.take_along_axis(dist,ix,axis=1),axis=1),axis=1)
        for k in ks:
            for lab in labels[ix[:,:k]]:
                count=np.bincount(lab,minlength=37)
                # Majority vote; tied classes are resolved by the closest neighbour.
                store[k].append(next(int(v) for v in lab if count[v]==count.max()))
    return {k:np.array(v) for k,v in store.items()}

def metrics(y,p,n_classes=37):
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=int)
    cm=np.bincount(y*n_classes+p,minlength=n_classes**2).reshape(n_classes,n_classes)
    den=cm.sum(0)+cm.sum(1)
    f=np.divide(2*np.diag(cm),den,out=np.zeros(n_classes),where=den>0)
    return float(np.mean(y==p)),float(f.mean()),cm
