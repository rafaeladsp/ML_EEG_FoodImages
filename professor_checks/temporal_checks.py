"""Native-sample temporal decoding; independent classifier at every time point."""
from pathlib import Path
import hashlib,json,time
import numpy as np
import pandas as pd
import xarray as xr
from scipy.signal import butter,sosfiltfilt
from scipy.ndimage import uniform_filter1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_checks import ROOT,VARIANTS,folds,score


def run(subjects=None,data_file=None,output_dir=None,variants=None,max_points=None):
    subjects=list(subjects) if subjects is not None else pd.read_csv(ROOT/'analysis35/subjects.csv').participant_id.tolist()
    data_file=Path(data_file or Path.home()/'Downloads/epoch_data.nc')
    out=Path(output_dir or ROOT/'professor_checks/temporal_results');out.mkdir(parents=True,exist_ok=True)
    variants=list(variants or VARIANTS)
    config=dict(subjects=subjects,variants=variants,max_points=max_points,
        data_path=str(data_file),data_size=data_file.stat().st_size,data_mtime=data_file.stat().st_mtime_ns,
        code=hashlib.sha256(Path(__file__).read_bytes()+(Path(__file__).parent/'run_checks.py').read_bytes()).hexdigest(),
        folds=5,seed=42,rejection_window_ms=500,threshold_volts=1e-4)
    key=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    (out/'protocol.json').write_text(json.dumps(config,indent=2))
    for subject in subjects:
        cache=out/f'{subject}.csv';stamp=out/f'{subject}.json'
        if cache.exists() and stamp.exists() and json.loads(stamp.read_text()).get('key')==key:
            print(f'{subject}: cached',flush=True);continue
        rows=[];started=time.perf_counter()
        with xr.open_dataset(data_file,engine='netcdf4') as ds:
            s=ds.sel(recording=subject+'_task-categorisation')
            sf=float(ds.attrs['sfreq']);times=ds['sample'].values/sf*1000
            for event in ['display','choice']:
                tr=s.isel(epoch=np.flatnonzero(s.event_name.values==event))
                raw=tr.data.transpose('epoch','channel','sample').values.astype(float)
                groups=tr.food_image_code.values.astype(str);answers=tr.resp_choice.values.astype(str)
                questions=tr.event_type.values.astype(str)
                tasks=[]
                for target,q in [('healthiness','health'),('tastiness','taste'),('willingness','decision')]:
                    sel=(questions==q)&np.isin(answers,['Yes','No'])
                    codes=groups[sel]
                    if len(codes)!=len(np.unique(codes)):raise ValueError('Duplicate question/image')
                    mapping=dict(zip(codes,answers[sel]=='Yes'))
                    valid=np.array([g in mapping for g in groups]);y=np.array([mapping.get(g,False) for g in groups],int)
                    tasks.append((target,y,valid,False))
                if event=='choice':
                    pos=tr.button_position.values.astype(str);side=tr.resp_position.values.astype(str)
                    valid=np.isin(pos,['YN','NY'])&np.isin(answers,['Yes','No'])&np.isin(side,['Left','Right'])&(questions=='health')
                    right=((pos=='YN')&(answers=='No'))|((pos=='NY')&(answers=='Yes'))
                    if not np.all(right[valid]==(side[valid]=='Right')):raise ValueError('Response side mismatch')
                    tasks.append(('response_side',right.astype(int),valid,True))
                for target,y,valid,hand in tasks:
                    rt=tr.response_time.values.astype(float)*1000 if hand else np.zeros(len(raw))
                    if hand:
                        grid=np.arange(-400,100+1e-6,1000/sf)
                        valid &= np.isfinite(rt)&(rt+grid[0]>=times[0])&(rt+grid[-1]<=times[-1])
                    else:
                        grid=times[(times>=-100)&(times<= (1000 if event=='display' else 1500))]
                    if max_points is not None:grid=grid[:max_points]
                    ix=np.flatnonzero(valid);yy=y[ix];gg=groups[ix];splits=folds(yy,gg)
                    for variant in variants:
                        if variant.startswith('highpass_'):
                            hz=int(variant.split('_')[1][0]);z=sosfiltfilt(butter(4,hz,btype='highpass',fs=sf,output='sos'),raw,axis=-1)
                        elif variant=='moving_average_11':z=uniform_filter1d(raw,11,axis=-1,mode='reflect')
                        else:z=raw
                        if hand:
                            sampled=np.array([[np.interp(grid+rt[i],times,z[i,c]) for c in range(z.shape[1])] for i in ix])
                        else:
                            ti=np.searchsorted(times,grid);sampled=z[ix][:,:,ti]
                        for k,t in enumerate(grid):
                            keep=np.ones(len(ix),bool)
                            if variant=='reject_100uV':
                                for j,i in enumerate(ix):
                                    center=t+rt[i]
                                    if center-250<times[0] or center+250>times[-1]:keep[j]=False;continue
                                    mask=(times>=center-250)&(times<center+250)
                                    keep[j]=np.isfinite(raw[i,:,mask]).all() and np.max(abs(raw[i,:,mask]))<=1e-4
                            features=sampled[:,:,k]
                            keep &= np.isfinite(features).all(axis=1)
                            auc,acc,status=score(features,yy,splits,keep)
                            rows.append(dict(subject=subject,event=event,target=target,variant=variant,time_ms=float(t),
                                auc=auc,accuracy=acc,n_before=len(ix),n_kept=int(keep.sum()),status=status))
                        print(f'{subject} {event} {target} {variant}: {len(grid)} classifiers/fold',flush=True)
        frame=pd.DataFrame(rows);tmp=cache.with_suffix('.tmp');frame.to_csv(tmp,index=False,float_format='%.8f');tmp.replace(cache)
        stamp.write_text(json.dumps(dict(key=key,seconds=time.perf_counter()-started)))
        print(f'{subject}: complete in {time.perf_counter()-started:.1f}s',flush=True)
    return aggregate(out,subjects)


def aggregate(out,subjects):
    out=Path(out)
    detail=pd.concat([pd.read_csv(out/f'{s}.csv') for s in subjects],ignore_index=True)
    summary=detail.groupby(['event','target','variant','time_ms']).agg(mean_auc=('auc','mean'),std_auc=('auc','std'),
        n_subjects=('auc','count'),mean_accuracy=('accuracy','mean'),mean_trials_kept=('n_kept','mean')).reset_index()
    summary.to_csv(out/'summary.csv',index=False,float_format='%.4f')
    tasks=summary[['event','target']].drop_duplicates()
    fig,axes=plt.subplots(len(tasks),1,figsize=(11,3*len(tasks)),squeeze=False)
    for ax,(event,target) in zip(axes[:,0],tasks.itertuples(index=False,name=None)):
        subset=summary[(summary.event==event)&(summary.target==target)]
        for variant,g in subset.groupby('variant'):
            ax.plot(g.time_ms,g.mean_auc,label=variant,linewidth=1.2)
        ax.axhline(.5,color='black',ls='--',lw=.8);ax.axvline(0,color='gray',lw=.8)
        ax.set(title=f'{event} / {target}',xlabel='Time (ms; response-aligned for response_side)',ylabel='Mean AUC')
        ax.legend(fontsize=8,ncol=3)
    fig.tight_layout();fig.savefig(out/'temporal_comparison.png',dpi=130);plt.close(fig)
    return summary

if __name__=='__main__':run()
