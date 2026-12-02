"""Shared, READ-ONLY DilatedTCN-ResNet18-Test-cache inference for SS6, X_C and X_E.

This program NEVER trains, changes an expert, fits Temperature/G27, regenerates
Test noise, or chooses seeds. It requires three valid frozen run/checkpoint pairs
before the first Test view is opened. Checkpoint hashes, class/order, donor
contract, source data checksum and per-view contents are checked.

Source modules are byte-for-byte snapshots, unchanged. Test outputs go directly
under the requested PD FINAL model folder. Resume is per model/seed/condition.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax

from test_core import (SOURCE_ROOT, VARIANT, BACKENDS, CLASSES, PROTOCOLS, SNR,
                         SEEDS, code_env, sha_file, require, frozen_model, metric,
                         paired_group_ci_mean30, atomic_json)

MODEL_DIRS={'DilatedTCN-ResNet18':'DilatedTCN-ResNet18', 'CNN1D-MobileNetV3-Large': 'CNN1D-MobileNetV3-Large', 'InceptionTime-MobileNetV3-Large': 'InceptionTime-MobileNetV3-Large', 'InceptionTime-ResNet18': 'InceptionTime-ResNet18', 'DilatedTCN-MobileNetV3-Large': 'DilatedTCN-MobileNetV3-Large', 'DilatedTCN-ResNet50': 'DilatedTCN-ResNet50', 'CNN1D-ResNet18': 'CNN1D-ResNet18'}

SS6_ARCHIVE={
    1001:'SS6_seed1001_VAL_R3T_FULLSNR',
    1002:'SS6_seed1002_VAL_R3T_FULLSNR',
    1003:'seed_1003__VAL_R3T_FULLSNR',
}
SRC_INV_SHA='3b8a94c5ee1158661b58f4422393a69d50bf12169d8b72aaf7f1acd4969e9f30'
SRC_DATA_SHA='b0fbd0a4b7431a2fb611ec461f6bd61334940ab67e75e62525da30aed626be71'
VIEWS_COMPLETE_SHA='2dc9db5c5c7f5ea0f88cbe21cd4b1d68b2b9bc7ea8c654dbfa1417dc3f7b7eaf'
VIEW_CONTRACT={'split':'test','n':248,'donor_policy':'TEST_ONLY_NOTPD_NO_SELF_GROUP',
                'source_sha256':SRC_DATA_SHA,'protocols':list(PROTOCOLS),
                'snrs':list(SNR),'repetitions':[0,1,2]}
SPECS=[('CLEAN',-1,0)]+[(p,s,r) for p in PROTOCOLS for s in SNR for r in range(3)]


def json_read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def sha_expect(path, expected):
    require(Path(path).is_file(),'Missing file: '+str(path))
    found=sha_file(path)
    require(found==expected,f'SHA256 mismatch {path} got={found} expected={expected}')
    return found


def seed_directory(model,root,seed):
    base=Path(root)/MODEL_DIRS[model]
    return base/SS6_ARCHIVE[seed] if model=='SS6' else base/'TRAIN_VAL'/model/f'seed_{seed}'/'full_noise'


def verify_receipted(path, original_name, complete):
    entries=[e for e in complete['files'] if e['file']==original_name]
    require(len(entries)==1,'Missing/ambiguous original receipt: '+original_name)
    return sha_expect(path,entries[0]['sha256'])


def freeze_before_test(model,root,rows):
    path=Path(root)/MODEL_DIRS[model]/'FROZEN_BEFORE_TEST.json'
    value={'model':model,'seeds':list(SEEDS),'artifacts':rows,'test_read':False,
           'runner_sha256':sha_file(__file__)}
    if path.exists():
        require(json_read(path)==value,'Frozen artifacts/runner changed; refuse Test access')
    else:
        require(not (path.parent/'TEST_FINAL_SHARED_20261120'/'TEST_SOURCE_REFERENCE.json').exists(),
                'Legacy Test access exists without this freeze receipt; audit before migration')
        atomic_json(path,value)
    return value


def preflight_model(model,root,full_model_check=True):
    """Never reads Test inventory/cache; uses ONLY frozen Train artifacts."""
    import torch
    B,G,O,backbone,folder=code_env(BACKENDS[model],model)
    pins={name:sha_file(folder/name) for name in ('training_core.py',
              'fusion_features.py','calibration.py')}
    rows=[]
    manifests=[]
    for seed in SEEDS:
        rd=seed_directory(model,root,seed)
        require(rd.is_dir(),f'Missing model seed folder: {rd}')
        complete=rd/'COMPLETE.json'
        manifest=rd/'RUN_MANIFEST.json'
        require(complete.is_file() and manifest.is_file(),f'Missing manifest/COMPLETE: {rd}')
        c,m=json_read(complete),json_read(manifest)
        require(c.get('status')=='EXECUTED_REAL_PASS_CONTROLLED_REFIT',f'Run not complete: {rd}')
        require(c.get('test_access') is False and m.get('test_access') is False,f'Source already opened Test: {rd}')
        require(m.get('architecture')==model and int(m.get('seed'))==seed, f'Model/seed mismatch: {rd}')
        require(c.get('run_manifest_sha256')==sha_file(manifest),f'Manifest no longer matches COMPLETE: {rd}')
        for key in ('architecture','data_sha256','renderer','training_config','precision','source_pins'):
            require(key in m,'Missing training provenance: '+key)
            if manifests:require(m[key]==manifests[0][key],'Three-seed provenance differs: '+key)
        manifests.append(m)
        for name,sha in m.get('source_pins',{}).items():
            sha_expect(folder/name,sha)
        # Freeze enforcement: the extension used for training MUST match this Test source.
        if model in ('CNN1D-MobileNetV3-Large', 'InceptionTime-MobileNetV3-Large', 'InceptionTime-ResNet18', 'DilatedTCN-MobileNetV3-Large', 'DilatedTCN-ResNet50', 'CNN1D-ResNet18'):
            extension=json_read(rd/'EXTENSION_INSTALL_PROVENANCE.json')
            require(extension['model']==model and extension['seed']==seed and extension['uses_test'] is False,
                    'Invalid extension provenance')
            sha_expect(folder/'backbones.py',extension['extension_sha256'])
            sha_expect(folder/'train_runner.py',extension['runner_sha256'])
            sha_expect(folder/'training_core.py',extension['pinned_B2_sha256'])
        gate_path=(rd/'FULLSNR_GATE_STATE.json' if model=='SS6' else
                   rd/'GATES'/VARIANT/'GATE_STATE.json')
        require(gate_path.is_file(),f'Missing FULLSNR Gate state: {gate_path}')
        gate=json_read(gate_path)
        verify_receipted(gate_path,'GATES/'+VARIANT+'/GATE_STATE.json',c)
        oof_path=rd/('TRAIN_OOF.csv' if model=='SS6' else 'OOF_PREDICTIONS/TRAIN_OOF.csv')
        verify_receipted(oof_path,'OOF_PREDICTIONS/TRAIN_OOF.csv',c)
        require(gate.get('input_oof',{}).get('sha256')==sha_file(oof_path),'Gate OOF lineage mismatch')
        require(gate.get('scope')=='train_oof_only','Gate fitted outside Train OOF')
        require(gate.get('variant')==VARIANT,'Gate protocol mismatch')
        require(gate.get('architecture')==model and int(gate.get('seed'))==seed,
                'Gate model/seed mismatch')
        require(gate.get('columns_sha256')==G.COLUMNS_SHA256,'G27 feature columns mismatch')
        require(gate.get('G27',{}).get('kind')=='LOGISTIC_INFORMED','Gate is not Logistic G27')
        require(len(gate.get('temperatures',[]))==2 and np.isfinite(gate['temperatures']).all() and min(gate['temperatures'])>0,
                'Temperature scalar invalid')
        ckptpaths={branch:(rd/('FULL_1D_COMPLETE.pt' if branch=='1d' else 'FULL_2D_COMPLETE.pt') if model=='SS6'
                    else None) for branch in ('1d','2d-guided')}
        lineage=rd/('CHECKPOINT_LINEAGE.csv' if model=='SS6' else 'CLEAN_CHECKPOINTS/CHECKPOINT_LINEAGE.csv')
        require(lineage.is_file(),f'FULL checkpoint lineage missing: {lineage}')
        verify_receipted(lineage,'CLEAN_CHECKPOINTS/CHECKPOINT_LINEAGE.csv',c)
        li=pd.read_csv(lineage).fillna('')
        full=li[li.fold.astype(str)=='FULL']
        require(len(full)==2 and set(full.branch)=={'1d','2d-guided'},f'FULL lineage incomplete for {rd}')
        ck_sha={}
        for r in full.itertuples(index=False):
            path=ckptpaths[r.branch] if model=='SS6' else rd/r.checkpoint
            require(path.is_file(),f'Missing checkpoint for {r.branch}: {path}')
            verify_receipted(path,r.checkpoint,c)
            ck_sha[r.branch]=sha_expect(path,r.sha256)
            if full_model_check:
                torch_ck=torch.load(path,map_location='cpu',weights_only=True)
                identity=torch_ck.get('identity',{})
                require(torch_ck.get('status')=='complete' and identity.get('fold')=='FULL' and
                        identity.get('branch')==r.branch and identity.get('backbone')==model and
                        int(identity.get('seed',-1))==seed,
                        f'Checkpoint identity mismatch for {path}')
                require(identity.get('fit',{}).get('scaler') is not None,
                        f'Fold scaler not frozen in {path}')
                del torch_ck
        rows.append({'model':model,'seed':seed,'run':str(rd),'complete_sha256':sha_file(complete),
                     'manifest_sha256':sha_file(manifest),'gate_sha256':sha_file(gate_path),
                     'ckpt1d_sha256':ck_sha['1d'],'ckpt2d_sha256':ck_sha['2d-guided'],
                     'status':'FROZEN_3SEED_PREFLIGHT_PASS','verification':'FULL_SHA_AND_IDENTITY'})
        print('PREFLIGHT PASS',model,'seed',seed,flush=True)
    return rows, (B,G,O,backbone,folder)


def verify_views(root,verify_full=True):
    """Read existing cache ONLY; never creates noisy inputs."""
    root=Path(root)
    sha_expect(root/'TEST_VIEWS_FROZEN'/'TEST_VIEWS_COMPLETE.json',VIEWS_COMPLETE_SHA)
    contract=json_read(root/'TEST_VIEWS_FROZEN'/'VIEW_CONTRACT.json')
    for key,value in VIEW_CONTRACT.items():
        require(contract.get(key)==value, f'Shared Test contract changed: {key}')
    inv=root/'TEST_INVENTORY.csv'
    sha_expect(inv,SRC_INV_SHA)
    inventory=pd.read_csv(inv)
    require(len(inventory)==248 and inventory.sample_id.is_unique,'Test inventory wrong cardinality')
    require(set(inventory.label)==set(CLASSES) and
            inventory.groupby('label').size().eq(62).all(), 'Test class distribution differs')
    require(inventory.sample_id.tolist()==sorted(inventory.sample_id.tolist()),'Test inventory order changed')
    complete=json_read(root/'TEST_VIEWS_FROZEN'/'TEST_VIEWS_COMPLETE.json')
    expected={f'{p}_{s}_{r}' for p,s,r in SPECS}
    require(set(complete['views'])==expected,'Test cache coverage differs')
    if verify_full:
        for name in sorted(expected):
            path=root/'TEST_VIEWS_FROZEN'/(name+'.npz')
            sha_expect(path,complete['views'][name])
            receipt=json_read(root/'TEST_VIEWS_FROZEN'/(name+'.json'))
            require(receipt['sha256']==complete['views'][name] and
                    receipt['source_sha256']==SRC_DATA_SHA and receipt['n_rows']==248,
                    f'Test receipt mismatch: {name}')
        print('SHARED CACHE SHA PASS: 31/31 frozen views; donor policy disclosed',flush=True)
    return inventory,complete


def load_pair(B,model,rd,seed,device):
    import torch
    cfg=B.CFG(device=device,amp=False,log_gain=160.0,snr_def='window')
    lineage=rd/('CHECKPOINT_LINEAGE.csv' if model=='SS6' else 'CLEAN_CHECKPOINTS/CHECKPOINT_LINEAGE.csv')
    line=pd.read_csv(lineage).fillna('');full=line[line.fold.astype(str)=='FULL']
    models={};scalers=[]
    for r in full.itertuples(index=False):
        name={'1d':'FULL_1D_COMPLETE.pt','2d-guided':'FULL_2D_COMPLETE.pt'}[r.branch]
        path=rd/name if model=='SS6' else rd/r.checkpoint
        one,scaler=frozen_model(B,model,path,r.branch,seed,cfg)
        require(B.digest(scaler)==r.scaler_sha256,'FoldScaler SHA mismatch')
        models[r.branch]=one.to(device).eval();scalers.append(scaler)
    require(len(scalers)==2 and scalers[0]==scalers[1],'Experts need the same FULL scaler')
    return models['1d'],models['2d-guided'],scalers[0]


def atomic_npz(path,values):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp.npz')
    np.savez_compressed(temp,**values)
    os.replace(temp,path)


def single_condition(model,seed,spec,run,input_root,out,source,device,inv,complete,B,G,O,one,two,scaler,gate):
    p,s,r=spec;name=f'{p}_{s}_{r}'
    source_npz=Path(input_root)/'TEST_VIEWS_FROZEN'/(name+'.npz')
    dest=Path(out)/f'SEED_{seed}'/(name+'.npz')
    receipt=dest.with_suffix('.json')
    inputs={'model':model,'seed':seed,'view':name,'test_view_sha256':complete['views'][name],
            'ckpt1d_sha256':source['ckpt1d_sha256'],
            'ckpt2d_sha256':source['ckpt2d_sha256'],'gate_sha256':source['gate_sha256'],
            'sample_inventory_sha256':SRC_INV_SHA}
    if dest.exists() or receipt.exists():
        require(dest.exists() and receipt.exists(),'Partial Test result; manual inspection required '+str(dest))
        meta=json_read(receipt)
        require(meta['inputs']==inputs and meta['outputs_sha256']==sha_file(dest),
                'Resume Test receipt mismatch; refuse overwrite '+str(dest))
        return
    with np.load(source_npz,allow_pickle=False) as v:
        ids=v['sample_id'];wave=v['voltage'];f6=v['f6'];rgb=v['rgb']
        require(ids.tolist()==inv.sample_id.tolist(),f'Wrong Test sample_id order {name}')
        require(wave.shape==(248,1280) and f6.shape==(248,6) and
                rgb.shape==(248,224,224,3),f'Bad Test tensor shape in {name}')
        z1,z2,f6std=O.forward_1d_2d_pair(one,two,scaler,wave,f6,rgb,
                       device=device,batch_size=int(B.HPARAMS[model]['batch_size']))
        t1,t2=gate['temperatures']
        q1,q2=softmax(z1/t1,axis=1),softmax(z2/t2,axis=1)
        F=G.g27_matrix(q1,q2,f6std,G.cwt5_from_rgb(rgb))
        qf,alpha=O.apply_serialized_gate(gate['G27'],F,q1,q2)
        qu=(q1+q2)/2
        for q in (q1,q2,qf,qu):
            require(np.isfinite(q).all() and np.allclose(q.sum(1),1,atol=1e-7),
                    f'Invalid probabilities at {model} {seed} {name}')
        atomic_npz(dest,{'sample_id':ids.astype(str),'p1':q1.astype(np.float64),
                         'p2':q2.astype(np.float64),'pu':qu.astype(np.float64),
                         'pf':qf.astype(np.float64),'alpha':np.asarray(alpha,dtype=np.float64)})
    atomic_json(receipt,{'inputs':inputs,'outputs_sha256':sha_file(dest)})
    print('INFERENCE DONE',model,seed,name,flush=True)


def aggregate(model,root,test_dir,view_dir,inv,complete):
    y=inv.label_index.to_numpy(int)
    frame_rows=[];pred_rows=[]
    for seed in SEEDS:
        for protocol,snr,rep in SPECS:
            name=f'{protocol}_{snr}_{rep}'
            path=Path(test_dir)/f'SEED_{seed}'/(name+'.npz')
            require(path.exists(),'Missing final Test condition: '+str(path))
            rec=json_read(path.with_suffix('.json'))
            require(sha_file(path)==rec['outputs_sha256'] and
                    rec['inputs']['test_view_sha256']==complete['views'][name],
                    'Test condition checksum mismatch '+str(path))
            with np.load(path,allow_pickle=False) as a:
                require(a['sample_id'].tolist()==inv.sample_id.tolist(),'Condition changed sample order')
                p1,p2,pu,pf,alpha=(a[k] for k in ('p1','p2','pu','pf','alpha'))
            methods={'1D':p1,'2D_GUIDED':p2,'UNIFORM':pu,'FUSION':pf}
            for meth,prob in methods.items():
                frame_rows.append({'model':model,'seed':seed,'method':meth,'protocol':protocol,
                                   'snr_db':snr,'rep':rep,**metric(y,prob)})
            z1,z2,zf=p1.argmax(1),p2.argmax(1),pf.argmax(1)
            for i in range(248):
                correct=(z1[i]==y[i],z2[i]==y[i],zf[i]==y[i])
                row={'model':model,'seed':seed,'sample_id':inv.sample_id.iloc[i],
                     'group':inv.group.iloc[i],'label':int(y[i]),'protocol':protocol,
                     'snr_db':snr,'rep':rep,'pred_1d':int(z1[i]),'pred_2d':int(z2[i]),
                     'pred_fusion':int(zf[i]),'correct_1d':int(correct[0]),
                     'correct_2d':int(correct[1]),'correct_fusion':int(correct[2]),
                     'case':''.join('D' if k else 'S' for k in correct),
                     'rescue_vs_1d':int(not correct[0] and correct[2]),
                     'harm_vs_1d':int(correct[0] and not correct[2]),
                     'rescue_vs_2d':int(not correct[1] and correct[2]),
                     'harm_vs_2d':int(correct[1] and not correct[2]),
                     'alpha_2d':float(alpha[i])}
                for meth,prob in methods.items():
                    for j in range(4):row[f'p_{meth.lower()}_{j}']=float(prob[i,j])
                pred_rows.append(row)
    out=Path(test_dir);t=pd.DataFrame(frame_rows);pred=pd.DataFrame(pred_rows)
    require(len(t)==372 and len(pred)==23064,'Incomplete Test metric tensor')
    t.to_csv(out/'TEST_METRICS_BY_CONDITION.csv',index=False)
    pred.to_csv(out/'TEST_PREDICTIONS_BY_SAMPLE.csv',index=False)
    noisy=t[t.protocol.isin(PROTOCOLS)]
    require((noisy.groupby(['seed','method']).size()==30).all(),'Mean30 requires exactly 30 conditions')
    mm=noisy.groupby(['model','seed','method'],as_index=False)[
        ['accuracy','macro_f1','f1_internal_corona','nll','brier','ece15']].mean()
    mm.to_csv(out/'TEST_MEAN30_PER_SEED.csv',index=False)
    agg=mm.groupby(['model','method'])[['accuracy','macro_f1','f1_internal_corona','nll','brier','ece15']].agg(['mean','std'])
    agg.columns=['_'.join(k) for k in agg.columns]
    agg.reset_index().to_csv(out/'TEST_MEAN30_3SEED_MEAN_SD.csv',index=False)
    t[t.protocol=='CLEAN'].drop(columns='cm4').to_csv(out/'TEST_CLEAN_BY_SEED.csv',index=False)
    case=pred[pred.protocol.isin(PROTOCOLS)].groupby(['model','seed'],as_index=False)[
        ['rescue_vs_1d','harm_vs_1d','rescue_vs_2d','harm_vs_2d']].sum()
    case.to_csv(out/'TEST_RESCUE_HARM.csv',index=False)
    ci=[]
    for seed in SEEDS:
        part=paired_group_ci_mean30(pred[pred.seed==seed].reset_index(drop=True))
        part.insert(0,'model',model);part.insert(1,'seed',seed);ci.append(part)
    pd.concat(ci,ignore_index=True).to_csv(out/'TEST_PAIRED_MEAN30_CI95_BY_SEED.csv',index=False)
    report=['TEST_METRICS_BY_CONDITION.csv','TEST_PREDICTIONS_BY_SAMPLE.csv','TEST_MEAN30_PER_SEED.csv',
            'TEST_MEAN30_3SEED_MEAN_SD.csv','TEST_CLEAN_BY_SEED.csv','TEST_RESCUE_HARM.csv',
            'TEST_PAIRED_MEAN30_CI95_BY_SEED.csv']
    atomic_json(out/'TEST_COMPLETE.json',{'model':model,'seeds':list(SEEDS),
      'primary_variant':VARIANT,'test_set':'Frozen_Test_20261120','source_inventory_sha256':SRC_INV_SHA,
      'test_source_sha256':SRC_DATA_SHA,'noisy_conditions_per_seed':30,'clean_conditions_per_seed':1,
      'n':248,'test_noise_donor_policy':'TEST_ONLY_NOTPD_NO_SELF_GROUP',
      'files':{f:sha_file(out/f) for f in report}})
    print('FINAL TEST COMPLETED',model,'results:',out,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['preflight','test'])
    p.add_argument('--model',choices=tuple(MODEL_DIRS),required=True)
    p.add_argument('--project-root',required=True)
    p.add_argument('--shared-test-dir',default='')
    a=p.parse_args()
    import torch
    root=Path(a.project_root).resolve()
    require(root.is_dir(),'PD FINAL master Drive folder missing: '+str(root))
    modeldir=root/MODEL_DIRS[a.model]
    check,environment=preflight_model(a.model,root)
    freeze_before_test(a.model,root,check)
    if a.command=='preflight':
        print('READY: All 3 full checkpoints + Gate states verified; Test NOT opened',flush=True)
        return
    require(torch.cuda.is_available(),'Use Colab GPU (T4 or faster).')
    require(a.shared_test_dir,'A frozen shared Test cache directory is required')
    viewroot=Path(a.shared_test_dir).resolve()
    inv,views=verify_views(viewroot,verify_full=True)
    out=modeldir/'TEST_FINAL_SHARED_20261120'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'TEST_COMPLETE.json').is_file():
        result=json_read(out/'TEST_COMPLETE.json')
        require(result.get('model')==a.model,'Test output previously completed for another model')
        for fname,h in result['files'].items():sha_expect(out/fname,h)
        print('NO TEST RE-RUN: existing completed results passed SHA check',out,flush=True)
        return
    atomic_json(out/'TEST_SOURCE_REFERENCE.json',{'shared_cache':str(viewroot),
              'source_test_views_sha256':sha_file(viewroot/'TEST_VIEWS_FROZEN'/'TEST_VIEWS_COMPLETE.json'),
              'source_inventory_sha256':SRC_INV_SHA,'source_test_data_sha256':SRC_DATA_SHA,
              'donor_policy':'TEST_ONLY_NOTPD_NO_SELF_GROUP',
              'warning':'Test Empirical uses same-partition Not-PD donors; disclose in publications'})
    atomic_json(out/'FROZEN_PREFLIGHT_3_SEEDS.json',check)
    B,G,O,backbone,folder=environment
    require(backbone==a.model,'Wrong installed architecture')
    for seed,source in zip(SEEDS,check):
        rd=seed_directory(a.model,root,seed)
        one,two,scaler=load_pair(B,a.model,rd,seed,'cuda')
        state=json_read(rd/('FULLSNR_GATE_STATE.json' if a.model=='SS6' else
                            'GATES/'+VARIANT+'/GATE_STATE.json'))
        for view in SPECS:
            single_condition(a.model,seed,view,rd,viewroot,out,source,'cuda',inv,views,B,G,O,
                             one,two,scaler,state)
        del one,two
        torch.cuda.empty_cache()
    aggregate(a.model,root,out,viewroot,inv,views)

if __name__=='__main__':main()
