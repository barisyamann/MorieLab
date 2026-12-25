"""Fit and evaluate a classical, scene-disjoint RGB calibration for FHDMi."""
from pathlib import Path
import argparse
import json
import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from skimage.metrics import structural_similarity

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DATA=ROOT/"data/real_v1"
STEP=8
SIGMAS=(1.,4.,12.)
QS=(.02,.10,.25,.50,.75,.90,.98)
RIDGES=(.025,.15,1.)
CAM=np.array([.299,.587,.114])
CACHE=HERE/"cache"


def rgb(path):
    with Image.open(path) as im:
        return np.array(im.convert("RGB"), dtype=np.float32)/255


def coarse(x):
    h,w=x.shape[:2]
    z=np.pad(x,((0,(-h)%STEP),(0,(-w)%STEP),(0,0)),mode="edge")
    return z.reshape(z.shape[0]//STEP,STEP,z.shape[1]//STEP,STEP,3).mean(axis=(1,3),dtype=np.float64)


def blurred(x,sigma):
    return gaussian_filter(x,(sigma,sigma,0),mode="nearest",truncate=3)


def global_features(x,z):
    q=np.quantile(z.reshape(-1,3),QS,axis=0)
    rgbmean=z.mean((0,1))
    sat=z.max(2)-z.min(2)
    h=z-blurred(z,1)
    return np.r_[q.ravel(),rgbmean,sat.mean(),sat.std(),np.mean(abs(h),axis=(0,1)),
                 np.std(h,axis=(0,1)),np.mean(x<.02,axis=(0,1)),np.mean(x>.98,axis=(0,1))]


def local_features(z,context):
    sm=[blurred(z,s) for s in SIGMAS]
    near,mid,far=sm
    p=z@CAM
    u=p[...,None]
    t=(z-near,near-mid,mid-far,z-far)
    clr=z-u
    g=np.broadcast_to(context[:3],z.shape)
    fields=[z,z*z,z*z*z,clr,abs(clr),*t,far,
            (z-far)*u,(z-far)*(1-u),clr*u,clr*g,
            z*g, np.maximum(u-.48,0),np.maximum(.25-u,0)]
    v=np.concatenate(fields,axis=2)
    return v-v.mean((0,1))


def prepare(row):
    file=CACHE/f"{row.SourceID}.npz"
    if file.exists():
        with np.load(file) as f:
            return {k:f[k] for k in f}
    x=rgb(row.Original_Source_File); y=rgb(row.Original_Target_File)
    z=coarse(x); target=coarse(y)-z
    g=global_features(x,z)
    m=y.mean((0,1),dtype=np.float64)-x.mean((0,1),dtype=np.float64)
    a=local_features(z,z.mean((0,1)))
    # Equal area sampling and equal per-source weight.
    a=a[1::3,1::3].reshape(-1,a.shape[2])
    b=(target-target.mean((0,1)))[1::3,1::3].reshape(-1,3)
    result=dict(g=g,m=m,a=a.astype(np.float32),b=b.astype(np.float32))
    with file.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,**result)
    file.with_suffix(".tmp").replace(file)
    return result


def fit_global(G,Y,reg):
    avg=G.mean(0); scale=np.maximum(G.std(0),.006)
    z=(G-avg)/scale
    Z=np.column_stack([z,np.clip(z,-3,3)**2])
    center=Z.mean(0); a=Z-center
    w=np.linalg.solve(a.T@a/len(a)+reg*np.eye(a.shape[1]),a.T@(Y-Y.mean(0))/len(a))
    return dict(Mean=avg,Scale=scale,FeatureMean=center,Weights=w,Offset=Y.mean(0))


def fit_local(items,reg):
    A=np.vstack([q["a"] for q in items]).astype(np.float64); B=np.vstack([q["b"] for q in items]).astype(np.float64)
    scale=np.maximum(A.std(0),.008)
    A/=scale
    W=np.linalg.solve(A.T@A/len(A)+reg*np.eye(A.shape[1]),A.T@B/len(A))
    return dict(Scale=scale,Weights=W)


def global_delta(g,c):
    z=(g-np.asarray(c["Mean"]))/np.asarray(c["Scale"])
    a=np.r_[z,np.clip(z,-3,3)**2]-np.asarray(c["FeatureMean"])
    return np.clip(a@np.asarray(c["Weights"])+np.asarray(c["Offset"]),-.16,.16)


def restore(x,c,mode="full"):
    z=coarse(x); g=global_features(x,z)
    dc=global_delta(g,c["Global"]) if mode!="local" else np.zeros(3)
    delta=np.zeros(z.shape)
    if mode!="global":
        a=local_features(z,z.mean((0,1)))
        l=c["Local"]
        delta=np.clip((a/np.asarray(l["Scale"]))@np.asarray(l["Weights"]),-.14,.14)
        delta-=delta.mean((0,1))
    yy,xx=np.meshgrid((np.arange(x.shape[0])+.5)/STEP-.5,(np.arange(x.shape[1])+.5)/STEP-.5,indexing="ij")
    residual=np.stack([map_coordinates(delta[...,k],[yy,xx],order=1,mode="nearest",prefilter=False) for k in range(3)],axis=2)
    residual-=residual.mean((0,1))
    return np.clip(x+dc+residual,0,1)


def serialize(c):
    return json.loads(json.dumps(c,default=lambda x:x.tolist()))


def manifests():
    train=pd.read_csv(DATA/"train/metadata.csv")
    val=pd.read_csv(DATA/"validation/metadata.csv")
    assert not set(train.SceneID)&set(val.SceneID)
    assert not set(train.SourceID)&set(val.SourceID)
    previous=pd.read_csv(ROOT/"outputs/classical_v8/development_manifest.csv")
    fixed=sorted(set(previous.SceneID))
    other=sorted(set(train.SceneID)-set(fixed))
    selected=set(fixed)|{name for name in other if int(hashlib.sha256(name.encode()).hexdigest()[:8],16)%13==0}
    fit=train[~train.SceneID.isin(selected)].drop_duplicates("SourceID")
    dev=train[train.SceneID.isin(selected)].drop_duplicates("SourceID")
    return fit,dev,val


def learn():
    CACHE.mkdir(exist_ok=True)
    fit,dev,_=manifests()
    with ThreadPoolExecutor(3) as pool:
        data=[]
        for i,item in enumerate(pool.map(prepare,fit.itertuples()),1):
            data.append(item)
            if i%25==0: print("prepared",i,len(fit),flush=True)
    G=np.stack([q["g"] for q in data]); Y=np.stack([q["m"] for q in data])
    models={r:dict(Global=fit_global(G,Y,r),Local=fit_local(data,r)) for r in RIDGES}
    scores=[]
    for i,row in enumerate(dev.itertuples(),1):
        x=rgb(row.Original_Source_File); y=rgb(row.Original_Target_File)
        base=psnr(x,y)
        # Evaluate each regularizer on the same incoming full frames.
        for r,c in models.items():
            for mode in ("global","full"):
                z=restore(x,c,mode)
                scores.append(dict(SourceID=row.SourceID,SceneID=row.SceneID,Ridge=r,Mode=mode,
                                   PSNR=psnr(z,y),DeltaPSNR=psnr(z,y)-base))
        if i%5==0: print("development",i,len(dev),flush=True)
    d=pd.DataFrame(scores); d.to_csv(HERE/"development.csv",index=False)
    best=d.groupby(["Ridge","Mode"]).DeltaPSNR.mean().idxmax()
    r,mode=best
    model=serialize(models[r])
    model.update({"Ridge":r,"Mode":mode,"Step":STEP,"TrainingSources":len(fit),
                  "DevelopmentSources":len(dev),"FitSources":fit.SourceID.tolist(),
                  "DevelopmentSourcesIDs":dev.SourceID.tolist(),"DevelopmentMeanDeltaPSNR":float(d.groupby(["Ridge","Mode"]).DeltaPSNR.mean().loc[best])})
    (HERE/"calibration.json").write_text(json.dumps(model,indent=2),encoding="utf-8")
    print(d.groupby(["Ridge","Mode"]).DeltaPSNR.agg(["mean","median"]).to_string(),flush=True)


def psnr(x,y):
    return -10*np.log10(np.mean((x-y)**2,dtype=np.float64))


def metrics(z,y):
    e=z-y
    dc=np.mean(e.mean((0,1),dtype=np.float64)**2)
    mse=np.mean(e**2,dtype=np.float64)
    return psnr(z,y),structural_similarity(y,z,data_range=1,channel_axis=2,gaussian_weights=True,
                                           sigma=1.5,use_sample_covariance=False),mse,dc,mse-dc


def evaluate():
    fit,dev,val=manifests()
    with (HERE/"calibration.json").open() as f: c=json.load(f)
    assert set(c["FitSources"])==set(fit.SourceID) and set(c["DevelopmentSourcesIDs"])==set(dev.SourceID)
    fixed=pd.read_csv(ROOT/"outputs/classical_v7/validation/manifest.csv",dtype={"ID":str})
    rows=[]; clean=[]; full_rows=[]
    images=HERE/"examples"; images.mkdir(exist_ok=True)
    for i,(source,group) in enumerate(val.groupby("SourceID"),1):
        row=group.iloc[0]
        x=rgb(row.Original_Source_File); y=rgb(row.Original_Target_File)
        variants={"Identity":x,"Calibrated":restore(x,c,c["Mode"]),"GlobalOnly":restore(x,c,"global"),
                  "LocalOnly":restore(x,c,"local")}
        for name,z in variants.items():
            mse=np.mean((z-y)**2,dtype=np.float64)
            dc=np.mean((z-y).mean((0,1),dtype=np.float64)**2)
            full_rows.append(dict(SourceID=source,SceneID=row.SceneID,Method=name,PSNR=-10*np.log10(mse),MSE=mse,DCMSE=dc,ACMSE=mse-dc))
        # Target images supply an out-of-domain clean identity check only.
        clean_result=restore(y,c,c["Mode"])
        a,b,_,_,_=metrics(clean_result[256:512,512:768],y[256:512,512:768])
        clean.append(dict(SourceID=source,SceneID=row.SceneID,PSNR=a,SSIM=b))
        for q in fixed[fixed.SourceID==source].itertuples():
            boxes=np.s_[q.Patch_Y:q.Patch_Y+256,q.Patch_X:q.Patch_X+256]
            v=y[boxes]
            for name,z in variants.items():
                p,s,m,dc,ac=metrics(z[boxes],v)
                rows.append(dict(ID=q.ID,SourceID=source,SceneID=q.SceneID,Method=name,PSNR=p,SSIM=s,MSE=m,DCMSE=dc,ACMSE=ac))
            if i in (1,10,20,30,40,50,61) and q.ID==fixed[fixed.SourceID==source].ID.iloc[0]:
                panel=np.concatenate([x[boxes],variants["GlobalOnly"][boxes],variants["Calibrated"][boxes],v],axis=1)
                Image.fromarray(np.uint8(np.clip(np.rint(panel*255),0,255))).save(images/(q.ID+".png"))
        if i==1:
            Image.fromarray(np.uint8(np.rint(variants["Calibrated"]*255))).save(HERE/"first_full.png")
            from scipy.io import savemat
            savemat(HERE/"parity_fixture.mat",{"Input":np.rint(x*255).astype(np.uint8),"Output":variants["Calibrated"]},do_compression=True)
        if i%10==0: print("validation",i,flush=True)
    d=pd.DataFrame(rows)
    assert d.ID.nunique()==244
    d.to_csv(HERE/"validation.csv",index=False)
    pd.DataFrame(clean).to_csv(HERE/"clean_control.csv",index=False)
    pd.DataFrame(full_rows).to_csv(HERE/"full_validation.csv",index=False)

def evaluate_patches():
    c=json.loads((HERE/"calibration.json").read_text())
    fixed=pd.read_csv(ROOT/"outputs/classical_v7/validation/manifest.csv",dtype={"ID":str})
    rows=[]
    for row in fixed.itertuples():
        x=rgb(DATA/"validation"/"corrupted"/(row.ID+".png"))
        y=rgb(DATA/"validation"/"clean"/(row.ID+".png"))
        p,s,m,dc,ac=metrics(restore(x,c,c["Mode"]),y)
        rows.append(dict(ID=row.ID,SourceID=row.SourceID,SceneID=row.SceneID,Method="CalibratedPatch",
                         PSNR=p,SSIM=s,MSE=m,DCMSE=dc,ACMSE=ac))
    pd.DataFrame(rows).to_csv(HERE/"patch_validation.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["learn","evaluate","evaluate-patches"])
    args=p.parse_args()
    {"learn":learn,"evaluate":evaluate,"evaluate-patches":evaluate_patches}[args.stage]()
