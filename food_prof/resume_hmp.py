"""Resume the professor's event-3 Healthy? protocol, preserving existing NPZ files."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import numpy as np
import xarray as xr
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold,cross_val_score
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'event_wise_activity/epoch_data_3.nc'
OUT=ROOT/'choice'
BIN=5

def valid_cache(path,n_bins):
    try:
        with np.load(path,allow_pickle=False) as z:
            curve=z['auc_time']
            return (curve.shape==(n_bins,) and np.isfinite(curve).all()
                and ((curve>=0)&(curve<=1)).all() and int(z['n_h'])>0 and int(z['n_u'])>0)
    except (OSError,ValueError,KeyError,EOFError):return False

def decode(name):
    with threadpool_limits(limits=1):
        with xr.open_dataset(DATA,engine='netcdf4') as ds:
            s=ds.sel(recording=name)
            mask=((s.event_name.values=='choice')&(s.event_type.values=='health')
                &np.isin(s.resp_choice.values,['Yes','No']))
            idx=np.flatnonzero(mask)
            X=s['data'].isel(epoch=idx).transpose('epoch','channel','sample').values*1e6
            y=(s.resp_choice.values[mask]=='Yes').astype(int)
            groups=s.food_image_code.values[mask]
            ok=~np.isnan(X).any(axis=(1,2))
            X,y,groups=X[ok],y[ok],groups[ok]
        n_bins=X.shape[2]//BIN
        features=X[:,:,:n_bins*BIN].reshape(len(X),X.shape[1],n_bins,BIN).mean(axis=3)
        clf=make_pipeline(StandardScaler(),LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto'))
        cv=StratifiedGroupKFold(5,shuffle=True,random_state=0)
        curve=np.array([cross_val_score(clf,features[:,:,b],y,groups=groups,cv=cv,
            scoring='roc_auc',n_jobs=1,error_score='raise').mean() for b in range(n_bins)])
        if not np.isfinite(curve).all():raise ValueError('Nonfinite AUC')
        target=OUT/f'{name}_3.npz'
        temporary=target.with_suffix('.npz.tmp')
        with temporary.open('wb') as handle:
            np.savez(handle,auc_time=curve,n_h=int(y.sum()),n_u=int((1-y).sum()))
        temporary.replace(target)
        return name

def main():
    OUT.mkdir(exist_ok=True);(ROOT/'plots').mkdir(exist_ok=True)
    with xr.open_dataset(DATA,engine='netcdf4') as ds:
        subjects=[str(s) for s in ds.recording.values]
        times=ds['sample'].values/float(ds.attrs['sfreq'])*1000
    n_bins=len(times)//BIN
    t_bins=times[:n_bins*BIN].reshape(n_bins,BIN).mean(axis=1)
    pending=[s for s in subjects if not valid_cache(OUT/f'{s}_3.npz',n_bins)]
    workers=min(4,int(os.environ.get('SLURM_CPUS_PER_TASK','1')))
    print(f'{len(subjects)-len(pending)}/{len(subjects)} valid caches; {len(pending)} pending; {workers} workers',flush=True)
    failures=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks={pool.submit(decode,s):s for s in pending}
        for future in as_completed(tasks):
            name=tasks[future]
            try:print(f'{future.result()}: saved',flush=True)
            except Exception as exc:
                failures.append(name);print(f'{name}: FAILED {type(exc).__name__}: {exc}',flush=True)
    curves=[];included=[]
    for s in subjects:
        path=OUT/f'{s}_3.npz'
        if not valid_cache(path,n_bins):continue
        with np.load(path,allow_pickle=False) as z:
            if int(z['n_h'])<10 or int(z['n_u'])<10:continue
            curves.append(z['auc_time'].copy());included.append(s)
    if curves:
        curves=np.asarray(curves);mean=curves.mean(axis=0)
        sem=curves.std(axis=0,ddof=1)/np.sqrt(len(curves)) if len(curves)>1 else np.zeros_like(mean)
        np.savetxt(ROOT/'plots/hmp_event3_group.csv',np.column_stack([t_bins,mean,sem]),delimiter=',',
            header='time_ms,mean_auc,sem_auc',comments='',fmt='%.6f')
        fig,ax=plt.subplots(figsize=(9,4));ax.plot(t_bins,mean,color='black')
        ax.fill_between(t_bins,mean-sem,mean+sem,color='gray',alpha=.3)
        ax.axhline(.5,color='gray',ls='--');ax.axvline(0,color='gray',ls='--')
        ax.set(title=f'Healthy? — HMP event 3 (n={len(curves)})',xlabel='Time from HMP event 3 (ms)',ylabel='AUC')
        fig.tight_layout();fig.savefig(ROOT/'plots/decoding_hmp_event3.png',dpi=160);plt.close(fig)
    (ROOT/'plots/resume_status.json').write_text(json.dumps(dict(total=len(subjects),included=included,
        failed=failures,protocol='Professor event 3; health only; BIN=5; StandardScaler + LDA lsqr shrinkage auto; SGKF5 seed0. Existing caches assumed same protocol; shape/range checked only. Exploratory; no permutation inference.'),indent=2))
    print(f'FINISHED: {len(included)} participants included in plot; {len(failures)} failures',flush=True)
    if failures:raise SystemExit(1)

if __name__=='__main__':main()
