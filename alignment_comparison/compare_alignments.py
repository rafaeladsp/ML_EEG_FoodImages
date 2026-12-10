"""Paired Healthy? decoding: prompt, response and HMP3; matched trials and CV."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import argparse,json,hashlib,time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedGroupKFold,cross_val_score
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats,ndimage

ROOT=Path(__file__).resolve().parent
LABELS=['prompt','response','hmp3']

def load_pair(native_path,hmp_path,subject):
    with xr.open_dataset(native_path,engine='netcdf4') as n,xr.open_dataset(hmp_path,engine='netcdf4') as h:
        ns=n.sel(recording=subject);hs=h.sel(recording=subject)
        if not np.array_equal(n.channel.values,h.channel.values):raise ValueError('Channel mismatch')
        sf=float(n.attrs['sfreq'])
        if sf!=float(h.attrs['sfreq']):raise ValueError('Sample rate mismatch')
        mask=(hs.event_name.values=='choice')&(hs.event_type.values=='health')&np.isin(hs.resp_choice.values,['Yes','No'])
        hs=hs.isel(epoch=np.flatnonzero(mask));ns=ns.sel(epoch=hs.epoch)
        for key in ['food_image_code','resp_choice','event_type','trial_total']:
            if not np.array_equal(ns[key].values,hs[key].values):raise ValueError(f'Trial metadata mismatch: {key}')
        if not np.all(ns.event_name.values=='choice'):raise ValueError('Expected native question epochs')
        # Exactly the HMP notebook grid: first 190 samples, 38 adjacent 5-point bins.
        relative=h['sample'].values[:190]
        if len(relative)!=190 or not np.allclose(relative,np.rint(relative)):raise ValueError('Unexpected HMP time grid')
        offsets=np.rint(relative).astype(int)
        Xh=hs.data.transpose('epoch','channel','sample').values[:,:,:190]
        raw=ns.data.transpose('epoch','channel','sample').values
        first=int(n['sample'].values[0]);rt=ns.response_time.values.astype(float)*sf
        if np.any(np.isfinite(rt)&(abs(rt-np.rint(rt))>1e-5)):raise ValueError('Response time not on sample grid')
        shift=np.where(np.isfinite(rt),np.rint(rt),0).astype(int)
        prompt_indices=offsets-first
        response_indices=shift[:,None]+offsets[None,:]-first
        bounds=np.isfinite(rt)&(response_indices.min(axis=1)>=0)&(response_indices.max(axis=1)<raw.shape[-1])
        Xp=raw[:,:,prompt_indices]
        safe=np.clip(response_indices,0,raw.shape[-1]-1)
        Xr=np.take_along_axis(raw,safe[:,None,:],axis=-1)
        finite=np.isfinite(Xh).all(axis=(1,2))&np.isfinite(Xp).all(axis=(1,2))&np.isfinite(Xr).all(axis=(1,2))
        keep=bounds&finite
        y=(hs.resp_choice.values=='Yes').astype(int)[keep];groups=hs.food_image_code.values[keep].astype(str)
        if len(np.unique(groups))!=len(groups):raise ValueError('Duplicate health image')
        metadata=dict(subject=subject,n_initial=len(hs.epoch),n_matched=int(keep.sum()),
            n_bad_response_bounds=int((~bounds).sum()),n_nonfinite=int((~finite).sum()),
            n_yes=int(y.sum()),n_no=int((1-y).sum()),epochs=hs.epoch.values[keep].tolist(),images=groups.tolist())
        arrays=[x[keep].reshape(keep.sum(),raw.shape[1],38,5).mean(axis=-1)*1e6 for x in [Xp,Xr,Xh]]
        times=(relative/sf*1000).reshape(38,5).mean(axis=1)
        return arrays,y,groups,times,metadata


def calculate(subject,native,hmp):
    start=time.perf_counter();arrays,y,groups,times,meta=load_pair(native,hmp,subject)
    if min(meta['n_yes'],meta['n_no'])<10:
        return dict(**meta,status='excluded_minority_below_10',times=times.tolist(),seconds=time.perf_counter()-start)
    folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=0).split(np.zeros((len(y),1)),y,groups))
    curves={}
    with threadpool_limits(limits=1):
        for label,X in zip(LABELS,arrays):
            model=make_pipeline(StandardScaler(),LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto'))
            curves[label]=[float(cross_val_score(model,X[:,:,b],y,cv=folds,scoring='roc_auc',n_jobs=1,error_score='raise').mean()) for b in range(38)]
    return dict(**meta,status='ok',times=times.tolist(),curves=curves,seconds=time.perf_counter()-start)


def group_report(results,out,permutations=5000):
    included=[r for r in results if r['status']=='ok']
    pd.DataFrame([{k:v for k,v in r.items() if k not in ['curves','times','epochs','images','fingerprint']} for r in results]).to_csv(out/'participants.csv',index=False,float_format='%.4f')
    if not included:raise ValueError('No eligible participants')
    times=np.array(included[0]['times']);matrices={label:np.array([r['curves'][label] for r in included]) for label in LABELS}
    rows=[];summaries=[]
    for label,m in matrices.items():
        for r,curve in zip(included,m):
            rows.extend(dict(subject=r['subject'],alignment=label,time_ms=t,auc=a) for t,a in zip(times,curve))
        mean=m.mean(axis=0);sem=stats.sem(m,axis=0) if len(m)>1 else np.zeros(38)
        summaries.extend(dict(alignment=label,time_ms=t,mean_auc=a,sem_auc=s,n=len(m)) for t,a,s in zip(times,mean,sem))
    pd.DataFrame(rows).to_csv(out/'curves_detail.csv',index=False,float_format='%.4f')
    pd.DataFrame(summaries).to_csv(out/'curves_summary.csv',index=False,float_format='%.4f')
    fig,ax=plt.subplots(figsize=(10,4))
    for label,m in matrices.items():
        mean=m.mean(0);sem=stats.sem(m,axis=0) if len(m)>1 else np.zeros(38)
        line=ax.plot(times,mean,label=label)[0];ax.fill_between(times,mean-sem,mean+sem,color=line.get_color(),alpha=.15)
    ax.axhline(.5,color='gray',ls='--');ax.axvline(0,color='gray',ls='--')
    ax.set(xlabel='Time relative to each alignment landmark (ms)',ylabel='AUC',title=f'Healthy? — identical trials and folds (n={len(included)})')
    ax.legend();fig.tight_layout();fig.savefig(out/'alignment_comparison.png',dpi=160);plt.close(fig)
    # Predefined primary comparison: mean curve over the entire common grid.
    # No choosing peaks/windows using the test curves. Paired sign flips; Holm over 2 tests.
    if len(included)<3:return
    differences=np.stack([matrices['hmp3']-matrices[l] for l in ['prompt','response']])
    rng=np.random.default_rng(42);signs=rng.choice([-1,1],size=(permutations,len(included)))
    pvalues=[];comparisons=[]
    for baseline,diff in zip(['prompt','response'],differences):
        per_subject=diff.mean(axis=1);observed=per_subject.mean();null=signs@per_subject/len(per_subject)
        p=(1+np.sum(abs(null)>=abs(observed)))/(permutations+1);pvalues.append(p)
        comparisons.append(dict(comparison='hmp3_minus_'+baseline,mean_delta_auc=observed,p_two_sided=p,n=len(included)))
    order=np.argsort(pvalues);adjusted=np.empty(2);last=0
    for rank,index in enumerate(order):last=max(last,min(1,pvalues[index]*(2-rank)));adjusted[index]=last
    for r,p in zip(comparisons,adjusted):r['p_holm']=p
    pd.DataFrame(comparisons).to_csv(out/'paired_tests.csv',index=False,float_format='%.6f')
    # Exploratory paired temporal clusters: correct jointly over times and both comparisons.
    def tstat(a):
        sd=a.std(axis=-2,ddof=1)/np.sqrt(a.shape[-2]);return np.divide(a.mean(axis=-2),sd,out=np.zeros_like(sd),where=sd>0)
    threshold=stats.t.ppf(.975,len(included)-1)
    def clusters(t):
        found=[]
        for direction in [1,-1]:
            labels,n=ndimage.label(direction*t>threshold)
            for k in range(1,n+1):
                ix=np.flatnonzero(labels==k);found.append((ix,float(np.abs(t[ix]).sum())))
        return found
    observed=tstat(differences);nullmax=[]
    for sign in signs:
        ts=tstat(differences*sign[None,:,None]);nullmax.append(max([mass for curve in ts for _,mass in clusters(curve)],default=0))
    cluster_rows=[]
    for baseline,curve in zip(['prompt','response'],observed):
        for ix,mass in clusters(curve):cluster_rows.append(dict(comparison='hmp3_minus_'+baseline,start_ms=times[ix[0]],end_ms=times[ix[-1]],direction='hmp3_higher' if curve[ix[0]]>0 else 'hmp3_lower',p_corrected=(1+np.sum(np.array(nullmax)>=mass))/(permutations+1)))
    pd.DataFrame(cluster_rows,columns=['comparison','start_ms','end_ms','direction','p_corrected']).to_csv(out/'paired_clusters.csv',index=False,float_format='%.6f')


def cached_subject(subject,native,hmp,out,fingerprint):
    cache=Path(out)/f'{subject}.json'
    if cache.exists():
        old=json.loads(cache.read_text())
        if old.get('fingerprint')==fingerprint:return old
    result=calculate(subject,native,hmp);result['fingerprint']=fingerprint
    tmp=cache.with_suffix('.tmp');tmp.write_text(json.dumps(result));tmp.replace(cache)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--native',default=str(Path.home()/'Downloads/epoch_data.nc'));parser.add_argument('--hmp',default=str(ROOT.parent/'food_prof/event_wise_activity/epoch_data_3.nc'));parser.add_argument('--out',default=str(ROOT/'results'));parser.add_argument('--subjects',type=int,default=None);parser.add_argument('--workers',type=int,default=1);args=parser.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    sources=[Path(args.native),Path(args.hmp)];stamp=dict(code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),inputs=[dict(size=p.stat().st_size,mtime=p.stat().st_mtime_ns) for p in sources],protocol='health only; intersection of finite trials and response bounds; 38x5 samples; train-fold z-score+LDA lsqr shrinkage auto; SGKF5 seed0')
    fingerprint=hashlib.sha256(json.dumps(stamp,sort_keys=True).encode()).hexdigest()
    with xr.open_dataset(sources[1],engine='netcdf4') as ds:subjects=list(map(str,ds.recording.values))
    if args.subjects is not None:subjects=subjects[:args.subjects]
    results=[]
    if args.workers==1:
        for subject in subjects:
            result=cached_subject(subject,*sources,out,fingerprint);results.append(result)
            print(f'{subject}: {result["status"]}; trials={result["n_matched"]}; {result["seconds"]:.1f}s ({len(results)}/{len(subjects)})',flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            tasks=[pool.submit(cached_subject,subject,*sources,out,fingerprint) for subject in subjects]
            for future in as_completed(tasks):
                result=future.result();results.append(result)
                print(f'{result["subject"]}: {result["status"]}; trials={result["n_matched"]}; {result["seconds"]:.1f}s ({len(results)}/{len(subjects)})',flush=True)
        results.sort(key=lambda r:subjects.index(r['subject']))
    (out/'protocol.json').write_text(json.dumps(stamp,indent=2));group_report(results,out)
    print('FINISHED',flush=True)

if __name__=='__main__':main()
