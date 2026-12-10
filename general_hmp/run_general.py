"""Leave-one-participant-out Yes-minus-No template, matched prompt/response/HMP3."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,json,hashlib,time,sys
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
from scipy import stats

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'alignment_comparison'))
from compare_alignments import load_pair,group_report
ALIGNMENTS=['prompt','response','hmp3']


def prepare(subject,native,hmp,cache_dir,key):
    cache=Path(cache_dir)/f'{subject}.npz'
    if cache.exists():
        with np.load(cache,allow_pickle=False) as z:
            if str(z['key'].item())==key:return subject
    arrays,y,images,times,meta=load_pair(native,hmp,subject)
    tmp=cache.with_suffix('.tmp')
    with tmp.open('wb') as handle:
        np.savez_compressed(handle,key=key,X=np.stack(arrays).astype(np.float32),y=y,
            images=np.asarray(images,dtype=str),times=times,metadata=json.dumps(meta))
    tmp.replace(cache);return subject


def template_fold(data,train_images,test_images,labels):
    """Fit on source participants and training images only. No target calibration."""
    n=len(data);n_align,_,n_channel,n_time=data[0]['X'].shape
    patterns=[];sums=[];squares=[];counts=[];train_masks=[];test_masks=[]
    for s,d in enumerate(data):
        tr=np.isin(d['images'],train_images);te=np.isin(d['images'],test_images)
        train_masks.append(tr);test_masks.append(te)
        X=d['X'][:,tr].astype(np.float64);y=labels[s][tr]
        if len(np.unique(y))!=2:raise ValueError('A source training fold contains only one class')
        patterns.append(X[:,y==1].mean(axis=1)-X[:,y==0].mean(axis=1))
        sums.append(X.sum(axis=1));squares.append((X*X).sum(axis=1));counts.append(int(tr.sum()))
    patterns=np.asarray(patterns);sums=np.asarray(sums);squares=np.asarray(squares);counts=np.asarray(counts)
    total_pattern=patterns.sum(axis=0);total_sum=sums.sum(axis=0);total_sq=squares.sum(axis=0);total_n=counts.sum()
    output=[]
    for s,d in enumerate(data):
        # Global feature scaling from OTHER participants' TRAINING images.
        # It is fitted without any EEG or labels from the held-out participant.
        count=total_n-counts[s]
        mean=(total_sum-sums[s])/count
        variance=np.maximum((total_sq-squares[s])/count-mean*mean,0)
        scale=np.sqrt(variance);scale=np.where(scale>1e-12,scale,1.)
        template=(total_pattern-patterns[s])/(n-1)/scale
        te=test_masks[s]
        X=(d['X'][:,te].astype(np.float64)-mean[:,None])/scale[:,None]
        scores=np.einsum('aict,act->ait',X,template)
        output.append((te,scores))
    return output


def decode(data,repeats,seed):
    images=np.unique(np.concatenate([d['images'] for d in data]))
    real=[d['y'] for d in data]
    rng=np.random.default_rng(12345)
    shuffled=[rng.permutation(y) for y in real]
    results={label:np.zeros((len(data),3,38)) for label in ['real','shuffled']}
    counts={label:np.zeros((len(data),3,38),int) for label in results}
    for repeat in range(repeats):
        for fold,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=seed+repeat).split(images)):
            train,test=images[tr],images[te]
            assert not set(train)&set(test)
            for label,labels in [('real',real),('shuffled',shuffled)]:
                for s,(mask,scores) in enumerate(template_fold(data,train,test,labels)):
                    y=labels[s][mask]
                    if len(np.unique(y))<2:continue
                    n1=int(y.sum());n0=len(y)-n1
                    ranks=stats.rankdata(scores,axis=1)
                    auc=(ranks[:,y==1,:].sum(axis=1)-n1*(n1+1)/2)/(n1*n0)
                    results[label][s]+=auc
                    counts[label][s]+=1
            print(f'General: repeat {repeat+1}/{repeats}, image fold {fold+1}/5 complete',flush=True)
    return {label:np.divide(v,counts[label],out=np.full_like(v,np.nan),where=counts[label]>0) for label,v in results.items()},counts


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--native',default=str(Path.home()/'Downloads/epoch_data.nc'))
    parser.add_argument('--hmp',default=str(ROOT.parent/'food_prof/event_wise_activity/epoch_data_3.nc'))
    parser.add_argument('--out',default=str(ROOT/'results'))
    parser.add_argument('--subjects',type=int,default=None)
    parser.add_argument('--repeats',type=int,default=10)
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    cache_dir=out/'features';cache_dir.mkdir(exist_ok=True)
    native,hmp=Path(args.native),Path(args.hmp)
    file_stamp=[dict(size=p.stat().st_size,mtime=p.stat().st_mtime_ns) for p in [native,hmp]]
    key=hashlib.sha256(json.dumps(file_stamp).encode()+(ROOT.parent/'alignment_comparison/compare_alignments.py').read_bytes()).hexdigest()
    with xr.open_dataset(hmp,engine='netcdf4') as ds:subjects=list(map(str,ds.recording.values))
    if args.subjects is not None:subjects=subjects[:args.subjects]
    if args.workers==1:
        for i,s in enumerate(subjects):prepare(s,native,hmp,cache_dir,key);print(f'Features {i+1}/{len(subjects)}: {s}',flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            tasks=[pool.submit(prepare,s,native,hmp,cache_dir,key) for s in subjects]
            for i,f in enumerate(as_completed(tasks)):print(f'Features {i+1}/{len(subjects)}: {f.result()}',flush=True)
    data=[];metadata=[]
    for subject in subjects:
        with np.load(cache_dir/f'{subject}.npz',allow_pickle=False) as z:
            meta=json.loads(str(z['metadata'].item()));meta['status']='ok' if min(meta['n_yes'],meta['n_no'])>=10 else 'excluded_minority_below_10'
            metadata.append(meta)
            if meta['status']=='ok':data.append(dict(subject=subject,X=z['X'].copy(),y=z['y'].copy(),images=z['images'].copy(),times=z['times'].copy()))
    pd.DataFrame([{k:v for k,v in r.items() if k not in ['images','epochs']} for r in metadata]).to_csv(out/'participants.csv',index=False)
    if len(data)<3:raise ValueError('Need at least 3 eligible participants')
    result_key=hashlib.sha256((key+str(args.repeats)+','.join(d['subject'] for d in data)).encode()+Path(__file__).read_bytes()).hexdigest()
    score_file=out/'general_scores.npz'
    scores=None
    if score_file.exists():
        with np.load(score_file,allow_pickle=False) as z:
            if str(z['key'].item())==result_key:scores={k:z[k].copy() for k in ['real','shuffled']}
    if scores is None:
        scores,counts=decode(data,args.repeats,0)
        np.savez_compressed(score_file,key=result_key,real=scores['real'],shuffled=scores['shuffled'],
            fold_counts_real=counts['real'],fold_counts_shuffled=counts['shuffled'],
            subjects=np.array([d['subject'] for d in data]),times=data[0]['times'])
    for label in ['real','shuffled']:
        dest=out/label;dest.mkdir(exist_ok=True)
        report=[]
        for i,d in enumerate(data):
            meta=next(r for r in metadata if r['subject']==d['subject'])
            report.append(dict(**meta,times=d['times'].tolist(),curves={a:scores[label][i,j].tolist() for j,a in enumerate(ALIGNMENTS)}))
        group_report(report,dest)
    rows=[]
    for a,label in enumerate(ALIGNMENTS):
        real=scores['real'][:,a].mean(axis=1);shuffled=scores['shuffled'][:,a].mean(axis=1)
        for i,d in enumerate(data):rows.append(dict(subject=d['subject'],alignment=label,mean_auc=real[i],mean_shuffled_auc=shuffled[i],delta=real[i]-shuffled[i]))
    frame=pd.DataFrame(rows);frame.to_csv(out/'real_vs_shuffled_detail.csv',index=False,float_format='%.4f')
    frame.groupby('alignment')[['mean_auc','mean_shuffled_auc','delta']].mean().to_csv(out/'real_vs_shuffled_summary.csv',float_format='%.4f')
    protocol=dict(n_subjects=len(data),repeats=args.repeats,folds=5,seed=0,method='Equal-weight mean source participant Yes-minus-No templates; no covariance correction / no pooled LDA',
        normalization='Per-feature pooled source training-image mean/std; target participant completely excluded, no target calibration',
        data='Matched Healthy? trials across prompt, response, HMP3; same extraction as alignment_comparison',
        leakage_checks='Held-out participant subtracted from source sums/squares/pattern; global image folds exclude test images from every source participant',
        shuffled='One fixed label permutation per participant, reused across all alignments/folds; descriptive noisy control, not 5000 label-refits',
        caveats=['Not numerically identical to final-notebook participant-wide z-scoring; preprocessing here avoids test-image and target-EEG fitting.',
        'General template differs from own LDA. Compare HMP vs prompt/response within this general model to assess alignment.',
        'All professor recordings considered; external official exclusion list not additionally applied.',
        'HMP estimation itself is supplied by professor: its training scope and baseline handling still require clarification.',
        'Paired sign-flip tests and clusters compare alignments; participant scores share training participants and images, hence exploratory inference only.',
        'One fixed label shuffle is a diagnostic reference, not a full permutation null.'],code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2));print(f'FINISHED: general model, {len(data)} participants',flush=True)

if __name__=='__main__':main()
