import numpy as np, glob
from PIL import Image
R='/Users/baris/Projects/MoireLab/data/real_full/'
def load(split,step=4):
    cs=sorted(glob.glob(R+split+'/corrupted/*.png')); ts=sorted(glob.glob(R+split+'/clean/*.png'))
    for c,t in zip(cs,ts):
        x=np.asarray(Image.open(c).convert('RGB'),np.float32)/255; y=np.asarray(Image.open(t).convert('RGB'),np.float32)/255
        yield x,y
def psnr(m): return 10*np.log10(1/m)
H,W=1080,1920
yy,xx=np.mgrid[0:H,0:W]; u=(xx/W-0.5)*2; v=(yy/H-0.5)*2
def feats(x,spatial):
    f=[x, x**2, x**3, np.ones_like(x[...,:1])]
    if spatial:
        g=x.mean(-1,keepdims=True)
        for s in (u,v,u*u,v*v,u*v): f.append(g*s[...,None]); f.append(s[...,None]+0*g)
    return np.concatenate(f,-1)
# fit fixed global maps on train (subsampled pixels)
for spatial in (False,True):
    AtA=0;AtB=0
    for x,y in load('train'):
        F=feats(x[::6,::6],spatial).reshape(-1,feats(x[:2,:2],spatial).shape[-1]) if not spatial else None
        if spatial:
            fx=feats(x,True)[::6,::6]; F=fx.reshape(-1,fx.shape[-1])
        AtA=AtA+F.T.astype(np.float64)@F; AtB=AtB+F.T.astype(np.float64)@y[::6,::6].reshape(-1,3)
    C=np.linalg.solve(AtA+1e-6*np.eye(len(AtA)),AtB)
    g=[];o=[]
    for x,y in load('validation'):
        Fx=feats(x,spatial); p=np.clip(Fx.reshape(-1,Fx.shape[-1])@C,0,1).reshape(H,W,3)
        m0=((x-y)**2).mean(); g.append(psnr(((p-y)**2).mean())-psnr(m0))
        # per-image oracle with same feature set
        Fs=Fx[::3,::3].reshape(-1,Fx.shape[-1]); c2,*_=np.linalg.lstsq(Fs,y[::3,::3].reshape(-1,3),rcond=None)
        q=np.clip(Fx.reshape(-1,Fx.shape[-1])@c2,0,1).reshape(H,W,3); o.append(psnr(((q-y)**2).mean())-psnr(m0))
    g=np.array(g);o=np.array(o)
    print('spatial=%s  FIXED(train-fit) on val: mean %+.2f dB median %+.2f, worse imgs %d/61 | per-image ORACLE %+.2f dB'%(spatial,g.mean(),np.median(g),(g<-0.1).sum(),o.mean()))
