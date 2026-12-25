import numpy as np, glob, os, sys
from PIL import Image
root='/Users/baris/Projects/MoireLab/data/real_full/validation'
cs=sorted(glob.glob(root+'/corrupted/*.png')); ts=sorted(glob.glob(root+'/clean/*.png'))
assert len(cs)==len(ts)
def psnr(m): return 10*np.log10(1/m)
M=np.array([[0.299,0.587,0.114],[-0.168736,-0.331264,0.5],[0.5,-0.418688,-0.081312]])
rows=[]
for c,t in zip(cs,ts):
    x=np.asarray(Image.open(c).convert('RGB'),np.float64)/255; y=np.asarray(Image.open(t).convert('RGB'),np.float64)/255
    H,W,_=x.shape; mse0=((x-y)**2).mean()
    # global per-channel offset
    xo=np.clip(x-x.mean((0,1))+y.mean((0,1)),0,1); mse1=((xo-y)**2).mean()
    # global 3x3 affine color
    A=np.c_[x.reshape(-1,3),np.ones(H*W)]; B=y.reshape(-1,3)
    coef,*_=np.linalg.lstsq(A,B,rcond=None); xa=np.clip((A@coef).reshape(H,W,3),0,1); mse2=((xa-y)**2).mean()
    r=(y-xa)  # residual after global color
    rY=r@M.T  # residual in YCbCr (linear transform of RGB residual)
    fy=np.fft.fftfreq(H)[:,None]; fx=np.fft.fftfreq(W)[None,:]; R=np.sqrt(fx**2+fy**2)
    bands=[(0,0.004),(0.004,0.02),(0.02,0.08),(0.08,0.25),(0.25,1)]
    # energy per band per YCbCr channel, expressed as RGB-MSE contribution
    Minv=np.linalg.inv(M)
    out={}
    tot=0
    E=np.zeros((len(bands),3))
    Fs=[np.fft.fft2(rY[:,:,k]) for k in range(3)]
    for bi,(lo,hi) in enumerate(bands):
        msk=(R>=lo)&(R<hi)
        comp=np.stack([np.real(np.fft.ifft2(Fs[k]*msk)) for k in range(3)],-1)  # YCbCr band
        for k in range(3):
            e=np.zeros_like(comp); e[...,k]=comp[...,k]
            rgb=e@Minv.T
            E[bi,k]=(rgb**2).mean()
    rows.append((os.path.basename(c),mse0,mse1,mse2,E))
mse0=np.array([r[1] for r in rows]);mse1=np.array([r[2] for r in rows]);mse2=np.array([r[3] for r in rows]);E=np.array([r[4] for r in rows])
print('N',len(rows))
print('raw PSNR %.2f | +offset %.2f | +affine3x3 %.2f'%(psnr(mse0).mean(),psnr(mse1).mean(),psnr(mse2).mean()))
print('gain offset %.2f  affine %.2f dB'%((psnr(mse1)-psnr(mse0)).mean(),(psnr(mse2)-psnr(mse0)).mean()))
names=['<0.004','0.004-0.02','0.02-0.08','0.08-0.25','>0.25']
share=E/E.sum((1,2),keepdims=True)
print('residual energy share after affine (mean over imgs), cols Y Cb Cr:')
for bi,n in enumerate(names): print('  %-11s'%n, ' '.join('%5.1f%%'%(100*share[:,bi,k].mean()) for k in range(3)))
# oracle ceilings: remove a band set perfectly
def ceil(sel):
    rem=mse2-sum(E[:,b,k] for b,k in sel)
    rem=np.maximum(rem,1e-8); return (psnr(rem)-psnr(mse0)).mean()
allb=range(5)
print('ceiling dB vs raw: remove all chroma bands >=0.004: %.2f'%ceil([(b,k) for b in range(1,5) for k in (1,2)]))
print('  remove low-freq (<0.02) all ch: %.2f'%ceil([(b,k) for b in (0,1) for k in range(3)]))
print('  remove chroma 0.004-0.25 (classic moire band): %.2f'%ceil([(b,k) for b in (1,2,3) for k in (1,2)]))
print('  remove luma+chroma 0.02-0.25: %.2f'%ceil([(b,k) for b in (2,3) for k in range(3)]))
print('  remove everything below 0.08: %.2f'%ceil([(b,k) for b in (0,1,2) for k in range(3)]))
