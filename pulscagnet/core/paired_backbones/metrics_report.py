#!/usr/bin/env python3
"""N2V6 SS6 Official R3T vs CleanT replay and scientific lock audit.
Pure CPU, read-only inputs, NO Test, NO backbone train, NO Test/FREEZE authorization.
Three distinct frozen arms: R3 G27/R3T; R3 G27/CleanT pool only;
CLEAN G27/CleanT (different Gate fit, explicitly labelled).
"""
from __future__ import annotations
import argparse, hashlib, io, json, re, zipfile, gzip
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax, expit

CLASSES=('surface','internal','corona','notpd')
ARMS=('R3_G27_R3T_OFFICIAL','R3_G27_CLEANT_POOL_ONLY','CLEAN_G27_CLEANT_FULL_GATE')
PRE='N2V6_DIRECT_EXECUTION_20261107/'
HASH_B2='c4903aa8c441e887a27fe983bcd71d619fd56c1437fac6b041daecaa28e39ca4'
HASH_G27='693fd1425c2906f46900442a243e271e669edc6ce71f6a458060373b7e6a1117'
HASH_COLS='c28571b23af1e3c25100433b6e3a4d600a612ad7017df62755b4366474896772'

def sha(data):return hashlib.sha256(data).hexdigest()
def group_id(s):
    split,cls,stem=str(s).split('/')
    assert split=='val' and cls in CLASSES and 'test' not in s.lower()
    return cls+'::'+re.sub(r'_aug\d+$','',stem)
def gate(p1,p2,f6,cwt5,g):
    n=len(p1)
    sa,sb=np.sort(p1,axis=1),np.sort(p2,axis=1)
    ix,iy=p1.argmax(1),p2.argmax(1)
    h1=-(p1*np.log(np.maximum(p1,1e-12))).sum(1)/np.log(4.)
    h2=-(p2*np.log(np.maximum(p2,1e-12))).sum(1)/np.log(4.)
    p15=np.column_stack((sa[:,-1],sb[:,-1],sa[:,-1]-sa[:,-2],sb[:,-1]-sb[:,-2],h1,h2,(ix==iy).astype(float),np.eye(4)[ix],np.eye(4)[iy]))
    m=(p1+p2)*.5
    jsd=.5*np.sum(p1*np.log(np.maximum(p1,1e-12)/np.maximum(m,1e-12))+p2*np.log(np.maximum(p2,1e-12)/np.maximum(m,1e-12)),axis=1)/np.log(2.)
    x=np.column_stack((p15,2.5*np.tanh(f6/2.5),cwt5,jsd))
    assert x.shape==(n,27) and np.isfinite(x).all()
    mu=np.asarray(g['scaler_mean'],dtype=float);s=np.asarray(g['scaler_scale'],dtype=float)
    w=np.asarray(g['weights'],dtype=float).reshape(-1)
    assert mu.shape==(27,) and s.shape==(27,) and w.shape==(27,) and (s>0).all()
    return expit(((x-mu)/s)@w+float(g['intercept'][0]))

def metrics(p,y):
    pred=np.asarray(p).argmax(1);y=np.asarray(y)
    f1=[]
    for k in range(4):
        tp=np.sum((y==k)&(pred==k));fp=np.sum((y!=k)&(pred==k));fn=np.sum((y==k)&(pred!=k))
        f1.append(2*tp/max(2*tp+fp+fn,1))
    o=np.eye(4)[y];conf=p.max(1);ok=(pred==y)
    ece=0
    for j in range(15):
        mask=(conf>=j/15)&((conf<(j+1)/15) if j<14 else (conf<=1))
        if mask.any(): ece+=float(mask.mean())*abs(float(ok[mask].mean())-float(conf[mask].mean()))
    return {'n':len(y),'accuracy':float(ok.mean()),'macro_f1':float(np.mean(f1)),
            'nll':float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-15)).mean()),
            'brier':float(np.mean(np.sum((p-o)**2,axis=1))),
            'ece15':float(ece),'internal_as_corona':int(np.sum((y==1)&(pred==2))),
            'corona_as_internal':int(np.sum((y==2)&(pred==1)))}

def bootstrap_pair(data,arm,seed=20261109,B=1200):
    # Cluster bootstrap by original augmentation group. Every repetition,
    # protocol and both seeds for one group are resampled together.
    groups,gi=np.unique(data['group'].to_numpy(),return_inverse=True)
    n=len(groups);y=data['label'].to_numpy(dtype=int)
    pr=data['R3_G27_R3T_OFFICIAL'].to_numpy(dtype=int)
    pc=data[arm].to_numpy(dtype=int)
    pnll=data['R3_G27_R3T_OFFICIAL_nll'].to_numpy(dtype=float)
    cnll=data[arm+'_nll'].to_numpy(dtype=float)
    pp_b=data['R3_G27_R3T_OFFICIAL_brier'].to_numpy(dtype=float)
    cp_b=data[arm+'_brier'].to_numpy(dtype=float)
    group_n=np.bincount(gi,minlength=n)
    ad=np.bincount(gi,weights=(pc==y).astype(int)-(pr==y).astype(int),minlength=n)
    nd=np.bincount(gi,weights=cnll-pnll,minlength=n)
    bd=np.bincount(gi,weights=cp_b-pp_b,minlength=n)
    rcm=np.zeros((n,4,4),dtype=int);ccm=np.zeros_like(rcm)
    np.add.at(rcm,(gi,y,pr),1);np.add.at(ccm,(gi,y,pc),1)
    def cmf(c):
        tp=np.diagonal(c,axis1=-2,axis2=-1)
        denom=c.sum(axis=-2)+c.sum(axis=-1)
        return np.divide(2*tp,denom,out=np.zeros_like(tp,dtype=float),where=denom>0).mean(axis=-1)
    rng=np.random.default_rng(seed);aa=[];nn=[];bb=[];ff=[]
    for j in range(0,B,64):
        draws=rng.integers(0,n,size=(min(64,B-j),n))
        den=group_n[draws].sum(axis=1)
        aa.extend((100*ad[draws].sum(axis=1)/den).tolist())
        nn.extend((nd[draws].sum(axis=1)/den).tolist())
        bb.extend((bd[draws].sum(axis=1)/den).tolist())
        ff.extend((100*(cmf(ccm[draws].sum(axis=1))-cmf(rcm[draws].sum(axis=1)))).tolist())
    def ci(a):return list(map(float,np.quantile(a,[.025,.975])))
    nr=pr==y;nc=pc==y
    return {'n':int(len(y)),'groups':n,'arm':arm,
            'delta_accuracy_pp':float((nc.mean()-nr.mean())*100),'accuracy_ci95_pp':ci(aa),
            'delta_macro_f1_pp':float((cmf(ccm.sum(axis=0))-cmf(rcm.sum(axis=0)))*100),'f1_ci95_pp':ci(ff),
            'delta_nll':float(np.mean(cnll-pnll)),'nll_ci95':ci(nn),
            'delta_brier':float(np.mean(cp_b-pp_b)),'brier_ci95':ci(bb),
            'rescue':int((~nr&nc).sum()),'harm':int((nr&~nc).sum()),'bootstrap':B}

def run(input_zip,output_dir,B=1200):
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    readlog=[]
    with zipfile.ZipFile(input_zip) as z:
        def get(name):
            forbidden=name.lower()
            if 'test' in forbidden or '90_test_locked' in forbidden:raise RuntimeError('TEST_GUARD')
            b=z.read(name);readlog.append({'name':name,'sha256':sha(b),'size':len(b)})
            return b
        provenance=json.loads(get('REFERENCES/R3_PROVENANCE.json'))
        ref=pd.read_csv(io.BytesIO(gzip.decompress(get('REFERENCES/R3_VAL_PAIRED_ROWS.csv.gz'))))
        states={}
        for seed in (1002,1003):
            raw=get(f'DATA/states/S{seed}_R3.json')
            assert sha(raw)==provenance['frozen_gate_sha256'][str(seed)], 'R3 gate provenance SHA mismatch'
            r=json.loads(raw)
            clean=json.loads(get(f'DATA/states/S{seed}_CLEAN.json'))
            assert r['status']=='FITTED' and r['n_train_fit_rows']==6965 and r['n_independent_train_groups']==1289
            assert len(clean['G27']['weights'][0])==27
            assert clean['g27_columns_sha256']==HASH_COLS
            states[seed]=(r,clean)
        for f,h in [('SCIENTIFIC/training_core.py',HASH_B2),('SCIENTIFIC/fusion_features.py',HASH_G27)]:
            assert sha(get(f))==h,'Scientific source digest mismatch '+f
        rows=[]; summary=[];seen=set();check=0;clean_ids={}
        import csv
        for seed in (1002,1003):
            r,clean=states[seed]
            for protocol in ('TIM2026_COMPOSITE_RF','EMPIRICAL_NOTPD_MIX'):
                for snr in (0,5,10,15,20):
                    for rep in (0,1,2):
                        label=f'S{seed}/{protocol}/{snr}/{rep}'
                        nm=f'DATA/S{seed}/val/val_{protocol}_snr{snr:02d}_rep{rep:02d}.npz'
                        with np.load(io.BytesIO(get(nm)),allow_pickle=False) as znp:
                            ids=np.array(znp['ids']).astype(str)
                            l1=np.asarray(znp['logits_1d'],float);l2=np.asarray(znp['logits_2d'],float)
                            f6=np.asarray(znp['f6_std'],float);cwt=np.asarray(znp['cwt5'],float)
                        assert len(ids)==232 and len(set(ids))==232 and l1.shape==(232,4) and l2.shape==(232,4)
                        assert f6.shape==(232,6) and cwt.shape==(232,5) and all(np.isfinite(t).all() for t in (l1,l2,f6,cwt))
                        if seed not in clean_ids:clean_ids[seed]=set(ids)
                        assert set(ids)==clean_ids[seed]
                        y=np.array([CLASSES.index(i.split('/')[1]) for i in ids],dtype=int)
                        p1=softmax(l1/r['temperatures'][0],axis=1);p2=softmax(l2/r['temperatures'][1],axis=1)
                        q1=softmax(l1/clean['temperature'][0],axis=1);q2=softmax(l2/clean['temperature'][1],axis=1)
                        a_r3=gate(p1,p2,f6,cwt,r['G27'])
                        a_clean=gate(q1,q2,f6,cwt,clean['G27'])
                        prob={ARMS[0]:(1-a_r3[:,None])*p1+a_r3[:,None]*p2,
                              ARMS[1]:(1-a_r3[:,None])*q1+a_r3[:,None]*q2,
                              ARMS[2]:(1-a_clean[:,None])*q1+a_clean[:,None]*q2}
                        for arm,P in prob.items():
                            assert np.isfinite(P).all() and np.allclose(P.sum(1),1,atol=1e-9)
                            summary.append({'seed':seed,'protocol':protocol,'snr_db':snr,'rep':rep,'arm':arm,**metrics(P,y)})
                        for i,sid in enumerate(ids):
                            key=(seed,protocol,snr,rep,sid)
                            assert key not in seen;seen.add(key)
                            rec={'seed':seed,'protocol':protocol,'snr_db':snr,'rep':rep,'sample_id':sid,'group':group_id(sid),'label':int(y[i]),'alpha_r3':a_r3[i],'alpha_clean':a_clean[i]}
                            for arm,P in prob.items():
                                rec[arm]=int(P[i].argmax());rec[arm+'_nll']=float(-np.log(max(P[i,y[i]],1e-15)))
                                rec[arm+'_brier']=float(np.sum((P[i]-np.eye(4)[y[i]])**2))
                                for k in range(4):rec[arm+'_p'+str(k)]=float(P[i,k])
                            rows.append(rec)
        assert len(rows)==13920 and len(summary)==180 and len(seen)==13920
        assert clean_ids[1002]==clean_ids[1003]
        frame=pd.DataFrame(rows)
        # Independently reproduce archived official R3 G27 correctness bits.
        ref_key=['seed','protocol','snr_db','rep','sample_id']
        expected=ref[ref_key+['correct_R3 G27 OOF15+5 donor-isolated']]
        assert len(expected)==13920 and not expected.duplicated(ref_key).any()
        merged=frame.merge(expected,on=ref_key,how='outer',validate='one_to_one',indicator=True)
        assert (merged['_merge']=='both').all()
        baseline=(merged['R3_G27_R3T_OFFICIAL']==merged['label']).astype(int)
        check=int((baseline==merged['correct_R3 G27 OOF15+5 donor-isolated']).sum())
        assert check==13920,'Official R3 baseline reproducibility test failed'
        # Condition coverage 232 x 2 seeds x 2 protocols x 5 SNR x 3 reps.
        counts=frame.groupby(['seed','protocol','snr_db','rep']).size()
        assert len(counts)==60 and (counts==232).all()
        for seed in (1002,1003):
            assert (frame[frame.seed==seed].groupby('sample_id').size()==30).all()
        by_slice=pd.DataFrame(summary)
        for scope,cols in [('pooled',['snr_db']),('seed',['seed','snr_db']),('protocol',['protocol','snr_db'])]:
            for kv,subset in frame.groupby(cols):
                if not isinstance(kv,tuple):kv=(kv,)
                y=subset.label.to_numpy(int)
                for arm in ARMS:
                    probs=subset[[arm+'_p'+str(k) for k in range(4)]].to_numpy()
                    base=dict(zip(cols,kv));base.update({'scope':scope,'arm':arm,**metrics(probs,y)})
                    summary.append(base)
        by_scope=pd.DataFrame(summary[180:])
        pair=[]
        for col,values in [('snr_db',(0,5,10,15,20))]:
            for val in values:
                subset=frame[frame[col]==val]
                for arm in ARMS[1:]:pair.append({'scope':'pooled_snr','snr_db':val,**bootstrap_pair(subset,arm,B=B,seed=20261109+val+(1 if arm==ARMS[1] else 2))})
        # Also stratify by seed for stability (not independent confirmation).
        for seed in (1002,1003):
            for arm in ARMS[1:]:
                subset=frame[frame.seed==seed]
                pair.append({'scope':'by_seed_all_noisy','seed':seed,**bootstrap_pair(subset,arm,B=B,seed=seed)})
        pair=pd.DataFrame(pair)
        # Full-five is a separate nested refit, NOT an unbiased replay of R3 frozen Gate.
        fullfive=pd.read_csv(io.BytesIO(get('TRAIN_EVIDENCE/TRAIN_ONLY_NESTED_SUMMARY.csv')))
        train_ci=pd.read_csv(io.BytesIO(get('TRAIN_EVIDENCE/NESTED_SELECTED_VS_LINEAR_R3T_CI95.csv')))
        train_repaired=pd.read_csv(io.BytesIO(get('TRAIN_EVIDENCE/EXTENDED_0_10_20_PAIRED_CI95.csv')))
        # Rule: None of these results authorizes statistical winner / official Test/FREEZE.
        # Additional data gap: CLEAN Validation needs matched features for official R3 Gate,
        # not merely the archived CLEAN Gate's own final probability outputs.
        clean_ready=False
        decision={
         'status':'CONDITIONAL_CONFIG_LOCK_RECOMMEND_R3_G27_R3T_NOT_FINAL_FREEZE',
         'recommended_rule':'KEEP_OFFICIAL_HISTORICAL_R3_G27_R3T',
         'clean_temperature_candidate':'NOT_PROMOTED',
         'basis':'No robust Train-only gain demonstrated; 0dB Train NLL deterioration and weak accuracy CI. Validation descriptive only.',
         'official_r3_reference_reproduction':f'{check}/13920 PASS',
         'noisy_validation_slices':60,'noisy_rows_per_arm':13920,
         'clean_validation_status':'BLOCKED_MISSING_MATCHED_LOGITS_F6_CWT5_IN_REPLAY_PACKAGE',
         'approval_state':'AUDIT_COMPLETE_NOISY__FINAL_FREEZE_BLOCKED_CLEAN_AND_INDEPENDENT_VALIDATION',
         'limitations':['Only SS6 seeds 1002/1003','Original Full checkpoints used Val for early stopping',
                         'Validation already informed R1–R5 design and is not selection-independent',
                         'R3T proxy in Train nested CV is not historical frozen R3 Gate',
                         'No per-sample bitwise noise realization SHA in replayed NPZ',
                         'CLEAN Validation missing matching raw CWT5 for R3/Clean Gate apples-to-apples audit',
                         'Two-seed correlated repeated measures, augmentation-group CI not independent seeds'],
         'test_access':False,'freeze_authorized':False,'no_gpu':True,'no_backbone_train':True,
         'scientific_pins':{'training_core.py':HASH_B2,'fusion_features.py':HASH_G27,
                             'G27_columns':HASH_COLS},
         'frozen_r3_gate_sha256':provenance['frozen_gate_sha256'],
         'comparator_definitions':{
             ARMS[0]:'R3 trained G27 weights and scaler; R3 temperatures used for Gate+linear pooling',
             ARMS[1]:'R3 trained G27 weights and R3-temperature Gate alpha fixed; only pooling expert probabilities use Clean temperatures',
             ARMS[2]:'CLEAN trained G27 weights and Clean temperatures for Gate and pooling; different Gate learning scope'},
         'train_nested_provenance':'Separate meta-refit experiment, not R3 frozen-Gate',
         'validation_selection_allowed':False,
         'next_required':['Obtain clean Val 232 IDs with matching full expert logits, F6, exact PNG-derived CWT5 for both seeds',
                          'Check derived Gate alpha/probs vs stored official CLEAN reference where available',
                          'Sign method/config contract only; no Test unless authorized separately']}
        (output/'OFFICIAL_REPLAY_DECISION.json').write_text(json.dumps(decision,indent=2,ensure_ascii=False))
        frame.to_csv(output/'OFFICIAL_NOISY_PAIRED_PER_SAMPLE.csv',index=False)
        by_slice.to_csv(output/'OFFICIAL_NOISY_BY_SLICE.csv',index=False)
        by_scope.to_csv(output/'OFFICIAL_NOISY_METRICS_BY_SCOPE.csv',index=False)
        pair.to_csv(output/'OFFICIAL_NOISY_PAIRED_GROUP_BOOTSTRAP.csv',index=False)
        fullfive.to_csv(output/'TRAIN_ONLY_NESTED_SUMMARY_REFERENCE.csv',index=False)
        train_ci.to_csv(output/'TRAIN_ONLY_NESTED_CI_REFERENCE.csv',index=False)
        train_repaired.to_csv(output/'TRAIN_ONLY_0_10_20_CI_REFERENCE.csv',index=False)
        (output/'READ_INPUT_SHA256.json').write_text(json.dumps(readlog,indent=2,ensure_ascii=False))
        lines=['# N2V6 · Official R3 G27 vs CleanT Replay — SS6 (09/11/2026)',
           '', '**Decision: CONDITIONAL CONFIG LOCK — retain historical R3 G27/R3T. NO final FREEZE / NO Test.**',
           '', '## Audit checks',
           f'- Frozen historical R3 Gate SHA provenance: PASS, seed 1002/1003.',
           f'- Scientific pinned sources B2/G27 SHA: PASS.',
           f'- 60 noise Validation slices, 13,920 matched records per method: PASS.',
           f'- Original R3 correctness exact-match: **{check}/13,920 PASS**.',
           '- G27 has no true inference SNR input. Same expert logits/F6/CWT5 per comparison.',
           '', '## Experimental arms',
           'A: Original frozen R3 G27+R3T.',
           'B: Same frozen R3 G27 alpha + CleanT probabilities for **pooling only** (controlled temperature ablation).',
           'C: Clean-fitted G27+CleanT (different Gate fit; cannot interpret as temperature-only).',
           '', '## Noisy Validation (descriptive, not independent selection)',
           '| SNR | Arm | Accuracy | Macro-F1 | NLL | Brier | ECE-15 |',
           '|---|---|---:|---:|---:|---:|---:|']
        for snr in [0,5,10,15,20]:
            for arm in ARMS:
                r=by_scope[(by_scope.scope=='pooled')&(by_scope.snr_db==snr)&(by_scope.arm==arm)].iloc[0]
                lines.append(f"| {snr} | {arm} | {r.accuracy:.4f} | {r.macro_f1:.4f} | {r.nll:.4f} | {r.brier:.4f} | {r.ece15:.4f} |")
        lines += ['','## Statistical limits',
           '- Repeated noisy Validation samples are clustered by original augmentation group for paired CIs; seeds 1002/1003 are not independent datasets.',
           '- CLEAN Validation cannot be replayed **with the same R3 G27** from this source ZIP: matched CWT5 of original CLEAN 224×224 RGB is absent.',
           '- Original full checkpoints were early-stopped using Validation, and the R1–R5 design consulted Validation; these descriptive numbers must not be used to claim a fresh holdout.',
           '- The nested Train R3T control is a *proxy refit*, not the historic R3 Gate. Do not conflate their test statistics.',
           '- This report does not request access to Test, does not authorize FREEZE, and does not replace R3 artifact.',
           '','## Next concrete action',
           'Acquire CLEAN Val 232x2 raw CWT5 + exact full expert logits/F6 from frozen checkpoints, replay A/B/C on CLEAN, verify no regression, then sign config manifest (still no Test).']
        (output/'SCIENTIFIC_VERDICT.md').write_text('\n'.join(lines),encoding='utf-8')
        print('CPU OFFICIAL REPLAY PASS:',check,'/13920; outputs:',output)
        print(by_scope[(by_scope.scope=='pooled')&(by_scope.snr_db.isin([0,5,10,15,20]))][['snr_db','arm','accuracy','macro_f1','nll','brier','ece15']].round(5).to_string(index=False))
        print('VERDICT:',decision['status'])
        return decision

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--output',required=True);ap.add_argument('--bootstrap',type=int,default=1200)
    a=ap.parse_args();run(a.input,a.output,a.bootstrap)
