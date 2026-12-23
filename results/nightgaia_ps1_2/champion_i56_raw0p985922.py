import math
import random

def _engineer_features(raw):
    f = list(raw)
    bands = {}
    band_names = ['g', 'r', 'i', 'z', 'y']
    for b in range(5):
        base = b * 6
        bands[band_names[b]] = {
            'mag': f[base], 'err': f[base+1], 'std': f[base+2],
            'min': f[base+3], 'max': f[base+4], 'npt': f[base+5],
        }
    d = []
    colors = [bands['g']['mag']-bands['r']['mag'], bands['r']['mag']-bands['i']['mag'],
              bands['i']['mag']-bands['z']['mag'], bands['z']['mag']-bands['y']['mag'],
              bands['g']['mag']-bands['i']['mag'], bands['r']['mag']-bands['z']['mag'],
              bands['g']['mag']-bands['y']['mag'], bands['i']['mag']-bands['y']['mag']]
    d.extend(colors)
    for b in range(5):
        base = b*6
        d.append(f[base+4]-f[base+3])
    for b in range(5):
        base = b*6
        d.append(f[base+2]/f[base+1] if f[base+1]>1e-10 else 0.0)
    for b in range(5):
        base = b*6
        rng = f[base+4]-f[base+3]
        d.append(rng/f[base+1] if f[base+1]>1e-10 else 0.0)
    stds = [bands[bn]['std'] for bn in band_names]
    d.append(sum(stds)); d.append(max(stds)); d.append(min(stds))
    d.append((bands['g']['max']-bands['g']['min'])-(bands['y']['max']-bands['y']['min']))
    d.append((bands['r']['max']-bands['r']['min'])-(bands['y']['max']-bands['y']['min']))
    d.append(sum(bands[bn]['mag'] for bn in band_names)/5.0)
    d.append(f[30]); d.append(f[31])
    d.append(f[30]/f[31] if f[31]>0 else 0.0)
    g_r=colors[0]; r_i=colors[1]; i_z=colors[2]; z_y=colors[3]
    d.append(g_r-r_i); d.append(r_i-i_z); d.append(g_r-i_z); d.append(r_i-z_y)
    for bn1,bn2 in [('g','y'),('r','y'),('i','y'),('g','r'),('g','i')]:
        s1=bands[bn1]['std']; s2=bands[bn2]['std']
        d.append(s1/s2 if s2>1e-10 else 0.0)
    d.append(g_r*g_r); d.append(max(colors)); d.append(sum(colors))
    max_std=max(stds)
    d.append(max(colors)*max_std); d.append(g_r*max_std)
    for b in range(5):
        base=b*6; d.append(f[base+5]/f[31] if f[31]>0 else 0.0)
    for bn in band_names:
        d.append(math.log1p(bands[bn]['std']*100)/100)
    d.append(2.0*(bands['i']['mag']-bands['y']['mag']))
    d.append(1.5*(bands['r']['mag']-bands['y']['mag']))
    for bn in ['i','z','y']:
        base={'i':2,'z':3,'y':4}[bn]*6
        d.append(f[base+2]/f[base+1] if f[base+1]>1e-10 else 0.0)
    red_stds=[bands[bn]['std'] for bn in ['i','z','y']]
    red_errs=[bands[bn]['err'] for bn in ['i','z','y']]
    d.append(sum(s/e for s,e in zip(red_stds,red_errs)) if all(e>1e-10 for e in red_errs) else 0.0)
    d.append(bands['y']['mag']); d.append(bands['z']['mag'])
    d.append((bands['z']['mag']+bands['y']['mag'])/2)
    d.append(bands['g']['mag']-bands['y']['mag']); d.append(bands['g']['mag']-bands['z']['mag'])
    d.append(bands['g']['std']/bands['y']['std'] if bands['y']['std']>1e-10 else 0.0)
    d.append(bands['g']['std']/bands['i']['std'] if bands['i']['std']>1e-10 else 0.0)
    d.append(bands['g']['max']-bands['y']['max']); d.append(bands['r']['max']-bands['y']['max'])
    d.append(bands['g']['min']-bands['y']['min']); d.append(bands['r']['min']-bands['y']['min'])
    total_range=sum(bands[bn]['max']-bands[bn]['min'] for bn in band_names)
    d.append((bands['g']['max']-bands['g']['min'])/total_range if total_range>1e-10 else 0.0)
    d.append(g_r**3); d.append(colors[6]**2); d.append(colors[6]**3)
    d.append(colors[6]*stds[4]); d.append(colors[6]*stds[2]); d.append(colors[6]*stds[0])
    if sum(stds)>1e-10:
        for b_idx in range(5):
            d.append(colors[6]*stds[b_idx]/sum(stds))
    d.append(bands['g']['max']-bands['g']['min']); d.append(bands['y']['max']-bands['y']['min'])
    d.append((bands['g']['max']-bands['g']['min'])/(bands['y']['max']-bands['y']['min']+1e-10))
    d.append(colors[6]*(stds[0]+stds[1]+stds[2])/3.0)
    for b_idx in range(5):
        base=b_idx*6
        d.append(f[base+2]/f[base+1] if f[base+1]>1e-10 else 0.0)
    tvs=0.0
    for b_idx in range(5):
        base=b_idx*6
        if f[base+1]>1e-10: tvs+=f[base+2]/f[base+1]
    d.append(tvs)
    d.append(bands['g']['std']*10)
    d.append(bands['g']['std']/(bands['g']['err']+1e-10))
    d.append(bands['g']['std']**2); d.append(bands['g']['std']**0.5)
    d.append(bands['g']['std']/bands['r']['std'] if bands['r']['std']>1e-10 else 0.0)
    d.append(bands['g']['std']*colors[6]); d.append(bands['g']['std']*colors[6]**2)
    g_range=bands['g']['max']-bands['g']['min']
    d.append(g_range/bands['g']['err'] if bands['g']['err']>1e-10 else 0.0)
    d.append(stds[0]+0.8*stds[1]+0.6*stds[2]+0.4*stds[3]+0.2*stds[4])
    bv=stds[0]+stds[1]; rv=stds[3]+stds[4]
    d.append(bv/rv if rv>1e-10 else 0.0)
    d.append(bands['g']['max']); d.append(bands['g']['min'])
    d.append(bands['y']['max']); d.append(bands['y']['min'])
    g_asym=(bands['g']['max']-bands['g']['mag'])-(bands['g']['mag']-bands['g']['min'])
    d.append(g_asym)
    d.append(g_asym/bands['g']['std'] if bands['g']['std']>1e-10 else 0.0)
    d.append(bands['g']['mag']-1.5*bands['r']['mag']+0.5*bands['i']['mag'])
    for b_idx in range(5):
        base=b_idx*6; mag=f[base]; std=f[base+2]
        d.append(std/(mag**0.5) if mag>0 else 0.0)
    cs=(bands['y']['mag']-bands['g']['mag'])/4.0
    d.append(cs); d.append(cs**2)
    vs=(stds[4]-stds[0])/4.0
    d.append(vs); d.append(abs(vs))
    d.append(colors[6]*stds[0]*(stds[0]/(f[1]+1e-10) if f[1]>1e-10 else 0))
    d.append(bands['y']['mag']**2)
    d.append(bands['y']['mag']*colors[6]); d.append(bands['y']['mag']*stds[0])
    return f + d

def _dot(a, b):
    return sum(x*y for x,y in zip(a,b))

def _sigmoid(x):
    if x>35: return 1.0
    if x<-35: return 0.0
    return 1.0/(1.0+math.exp(-x))

def _train_logistic(X, y, lr=0.15, epochs=60, l2=1e-6):
    n=len(X); d=len(X[0])
    w=[0.0]*d; b=0.0
    for epoch in range(epochs):
        indices=list(range(n)); random.shuffle(indices)
        gw=[0.0]*d; gb=0.0
        for idx in indices:
            xi=X[idx]; yi=y[idx]
            p=_sigmoid(_dot(w,xi)+b)
            err=p-yi; gb+=err
            for j in range(d): gw[j]+=err*xi[j]
        sc=lr/n; b-=sc*gb
        for j in range(d): w[j]-=sc*(gw[j]+l2*w[j])
    return w,b

def _normalize_stats(X):
    n=len(X); d=len(X[0])
    mean=[0.0]*d; std=[0.0]*d
    for row in X:
        for j in range(d): mean[j]+=row[j]
    for j in range(d): mean[j]/=n
    for row in X:
        for j in range(d): std[j]+=(row[j]-mean[j])**2
    for j in range(d):
        std[j]=math.sqrt(std[j]/n)
        if std[j]<1e-10: std[j]=1.0
    return mean,std

def _apply_normalize(X, mean, std):
    return [[(row[j]-mean[j])/std[j] for j in range(len(row))] for row in X]

def rank(train, test):
    random.seed(42)
    tf=[]; tl=[]
    for feats,label in train:
        tf.append(_engineer_features(feats)); tl.append(label)
    te=[_engineer_features(feats) for feats in test]
    mean,std=_normalize_stats(tf)
    tn=_apply_normalize(tf,mean,std)
    ten=_apply_normalize(te,mean,std)
    w,b=_train_logistic(tn,tl)
    scores=[(_dot(w,x)+b,i) for i,x in enumerate(ten)]
    scores.sort(key=lambda x:-x[0])
    return [idx for _,idx in scores]
