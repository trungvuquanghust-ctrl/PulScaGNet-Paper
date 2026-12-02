"""Final frozen TEST evaluation for PulScaGNet; no training, fit, or model selection.

The only Test access is after explicit `release_test=true` in the configuration.
Original source modules under core/ remain byte-unchanged.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib, json, os, shutil, sys, time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

CLASSES = ('surface', 'internal', 'corona', 'notpd')
PROTOCOLS = ('TIM2026_COMPOSITE_RF', 'EMPIRICAL_NOTPD_MIX')
SNR = (0, 5, 10, 15, 20)
SEEDS = (1001, 1002, 1003)
SELECTED_MODELS = ('SS6', 'DilatedTCN-ResNet18', 'X_C', 'X_E', 'IFCNN', 'CNNLSTM')
BACKENDS = {'CNN1D-MobileNetV3-Large':'paired_backbones','InceptionTime-MobileNetV3-Large':'paired_backbones','InceptionTime-ResNet18':'paired_backbones','DilatedTCN-MobileNetV3-Large':'paired_backbones','DilatedTCN-ResNet50':'paired_backbones','CNN1D-ResNet18':'paired_backbones','SS6':'paired_backbones', 'DilatedTCN-ResNet18':'paired_backbones', 'X_C':'paired_backbones', 'X_E':'multie',
            'IFCNN':'twopaper', 'CNNLSTM':'twopaper'}
VARIANT = 'FULLSNR_0_5_10_15_20'
SOURCE_ROOT = Path(__file__).resolve().parent / 'core'


def require(expr, message):
    if not expr: raise RuntimeError('TEST_RELEASE_BLOCKED: ' + str(message))


def sha_file(p):
    h = hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def digest(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def atomic_json(path,value):
    path = Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp = Path(str(path)+'.tmp');temp.write_text(json.dumps(value,sort_keys=True,indent=2,ensure_ascii=False),encoding='utf8');os.replace(temp,path)


def data_manifest(test_mat,test_png,B,cfg):
    rows = []; seen = set()
    for cls,label in enumerate(CLASSES):
        pm = Path(test_mat)/'test'/label
        pp = Path(test_png)/'test'/label
        require(pm.is_dir() and pp.is_dir(),f'Missing Test data folders for {label}: {pm}, {pp}')
        mats={p.stem:p for p in pm.iterdir() if p.suffix.lower()=='.mat'}
        pngs={p.stem:p for p in pp.iterdir() if p.suffix.lower()=='.png'}
        require(len(mats)==len(pngs)==62 and mats.keys()==pngs.keys(),f'Test paired count/stems mismatch in {label}')
        for stem in sorted(mats):
            mat,png=mats[stem],pngs[stem]
            raw,_=B.load_waveform(mat.read_bytes(),cfg)
            B.load_png(png.read_bytes(),cfg)
            sid=f'test/{label}/{stem}'
            require(sid not in seen,'Duplicate sample_id');seen.add(sid)
            rows.append({'sample_id':sid,'split':'test','label':label,'label_index':cls,'stem':stem,
                         'normalized_stem':B.normalize_stem(stem),'group_key':B.digest(['test',label,B.normalize_stem(stem)]),
                         'mat_path':str(mat.resolve()),'png_path':str(png.resolve()),
                         'mat_sha256':sha_file(mat),'png_sha256':sha_file(png),'waveform_sha256':B.waveform_hash(raw)})
    df=pd.DataFrame(rows)
    require(len(df)==248,'Test count must equal 248')
    require(df.sample_id.is_unique,'Test sample IDs not unique')
    return df.sort_values('sample_id').reset_index(drop=True)


def code_env(backend,model_name):
    """Import verbatim code snapshot, patch only the original nonparametric adapters."""
    require(backend in ('paired_backbones','multie','twopaper'),'Unknown code backend')
    folder=SOURCE_ROOT/backend
    require(folder.is_dir(),'Missing code source folder')
    sys.path.insert(0,str(folder))
    import training_core as B
    import fusion_features as G
    import calibration as O
    if model_name in ('BASELINE_RESNET12','RESNET12'):
        from resnet12 import install
        install(B,'RESNET12',source_sha=sha_file(folder/'resnet12.py'))
        old=B.build_model
        def fixed_pool(branch,backbone,cfg):
            m=old(branch,backbone,cfg)
            if backbone=='RESNET12' and branch in ('2d-guided','2d-independent'):
                import torch
                m.core.encoder.features[-1]=torch.nn.AvgPool2d(2,2)
            return m
        B.build_model=fixed_pool
        backbone='RESNET12'
    elif model_name in ('SS6','DilatedTCN-ResNet18'):
        backbone=model_name
    elif model_name in ('CNN1D-MobileNetV3-Large', 'InceptionTime-MobileNetV3-Large', 'InceptionTime-ResNet18', 'DilatedTCN-MobileNetV3-Large', 'DilatedTCN-ResNet50', 'CNN1D-ResNet18'):
        from backbones import install
        install(B,model_name)
        backbone=model_name
    elif model_name in ('IFCNN','CNNLSTM'):
        import paper_models, types
        stub=types.SimpleNamespace(B2=B,ARCH={},PINS={},sha=lambda p:sha_file(p),
                    runtime_renderer_manifest=lambda cfg:{'test_only':True})
        paper_models.install(stub)
        backbone=model_name
    else: raise RuntimeError('Unsupported model: '+model_name)
    return B,G,O,backbone,folder


def scan_runs(model_root,model_name):
    root=Path(model_root).expanduser().resolve()
    require(root.is_dir(),f'Model result folder missing: {root}')
    runs={}
    for candidate in root.rglob('CLEAN_CHECKPOINTS/CHECKPOINT_LINEAGE.csv'):
        rd=candidate.parent.parent
        manifest=rd/'RUN_MANIFEST.json'
        complete=rd/'COMPLETE.json'
        if not (manifest.is_file() and complete.is_file()): continue
        m=json.loads(manifest.read_text())
        if str(m.get('architecture'))!=model_name:continue
        seed=int(m.get('seed',-1))
        require(seed in SEEDS,f'Unexpected seed {seed} in {rd}')
        require(seed not in runs,f'Duplicate run for seed {seed}; specify a narrower root')
        runs[seed]=rd
    require(set(runs)==set(SEEDS),f'Expected all seeds {SEEDS} for {model_name}, found {sorted(runs)}')
    return runs


def validate_source_pins(run,code_folder):
    m=json.loads((run/'RUN_MANIFEST.json').read_text())
    for name,h in m.get('source_pins',{}).items():
        p=code_folder/name
        if p.exists():require(sha_file(p)==h,f'Source hash mismatch in {run}: {name}')
        elif name in ('train_variant.py','provenance.py','run_pulsca_paper.py'):
            raise RuntimeError(f'Missing pinned runner source {name} under {code_folder}')
    return m


def verify_run(run,seed,code_folder,model_name):
    m=validate_source_pins(run,code_folder)
    c=json.loads((run/'COMPLETE.json').read_text())
    require(m.get('test_access') is False,'Original run already marks Test access')
    require(int(m['seed'])==seed and m['architecture']==model_name,'Architecture/seed mismatch')
    require(c.get('status') not in ('FAILED','PENDING',None),'No completed training receipt')
    require(c.get('test_access') is False,'Training completion unexpectedly contains Test')
    manifest_key='run_manifest_sha256' if 'run_manifest_sha256' in c else 'manifest_sha256'
    require(c.get(manifest_key)==sha_file(run/'RUN_MANIFEST.json'),'Training manifest SHA mismatch')
    for it in c['files']:
        fn=Path(it['file'])
        require(not fn.is_absolute() and '..' not in fn.parts,'Invalid completion path')
        path=run/fn
        require(path.is_file(),f'Missing training file: {path}')
        require(sha_file(path)==it['sha256'],f'Training file SHA mismatch: {path}')
    return m,c


def run_checkpoint_info(run,seed,model_name):
    line=pd.read_csv(run/'CLEAN_CHECKPOINTS/CHECKPOINT_LINEAGE.csv').fillna('')
    full=line[line.fold.astype(str)=='FULL']
    require(len(full)==2 and set(full.branch)=={'1d','2d-guided'},'FULL checkpoint branches missing/ambiguous')
    require((full.experiment_seed.astype(int)==seed).all(),'FULL checkpoint seed mismatch')
    return {r.branch:r for r in full.itertuples(index=False)}


def frozen_model(B,backbone,checkpoint,expected_branch,expected_seed,cfg):
    import torch
    file=Path(checkpoint)
    blob=torch.load(file,map_location='cpu',weights_only=True)
    ident=blob.get('identity',{})
    require(blob.get('status')=='complete','Checkpoint not COMPLETE')
    require(ident.get('branch')==expected_branch and ident.get('fold')=='FULL','Checkpoint not FULL '+expected_branch)
    require(ident.get('seed')==expected_seed,'Checkpoint seed identity mismatch')
    require(ident.get('backbone')==backbone,'Backbone identity mismatch')
    scaler=ident.get('fit',{}).get('scaler')
    require(isinstance(scaler,dict) and all(k in scaler for k in ('mean','scale','fit_ids','fold','source_digest')),
            'Missing original FULL FoldScaler')
    model=B.build_model(expected_branch,backbone,cfg)
    model.load_state_dict(blob['best_state'],strict=True)
    model.eval()
    return model,scaler


def load_frozen_pair(B,run,seed,model_name,backbone,cfg):
    info=run_checkpoint_info(run,seed,model_name)
    models={};scalers=[]
    for branch in ('1d','2d-guided'):
        r=info[branch]
        f=run/r.checkpoint
        require(sha_file(f)==r.sha256,'Checkpoint SHA mismatch: '+str(f))
        model,scaler=frozen_model(B,backbone,f,branch,seed,cfg)
        scalers.append(scaler);models[branch]=model
        require(B.digest(scaler)==r.scaler_sha256,'Scaler hash mismatch: '+branch)
    require(scalers[0]==scalers[1],'FULL experts must share FoldScaler')
    return models['1d'],models['2d-guided'],scalers[0],info


def read_state(run,variant):
    state_path=run/'GATES'/variant/'GATE_STATE.json'
    require(state_path.is_file(),'Missing frozen Gate: '+str(state_path))
    s=json.loads(state_path.read_text())
    require(s.get('scope')=='train_oof_only' and s.get('G27',{}).get('kind')=='LOGISTIC_INFORMED',
            'Gate is not frozen Train-OOF logistic')
    require(len(s.get('temperatures',[]))==2 and min(s['temperatures'])>0,'Invalid temperatures')
    return s


def test_views(root,B,cfg,manifest):
    """One shared fixed set of clean/noisy Test views for every model/seed."""
    viewroot=Path(root)/'TEST_VIEWS_FROZEN'
    viewroot.mkdir(parents=True,exist_ok=True)
    df=manifest
    members=[]
    for row in df.itertuples():
        raw,_=B.load_waveform(Path(row.mat_path).read_bytes(),cfg)
        members.append(B.NoiseMember(row.sample_id,'test','FULL/test',row.normalized_stem,row.group_key,
                                     row.waveform_sha256,row.label,raw))
    bank=B.NoiseBank(members)
    source_hash=digest(df[['sample_id','mat_sha256','png_sha256']].to_dict('records'))
    index={'split':'test','source_sha256':source_hash,'n':248,'classes':list(CLASSES),
           'protocols':list(PROTOCOLS),'snrs':list(SNR),'repetitions':[0,1,2],
           'noise_sha256':B.digest(B.NOISE_CONFIG),'render':B.digest(B.renderer_manifest(cfg)),
           'generator':'training_core.unit_noise/inject_noise', 'donor_policy':'TEST_ONLY_NOTPD_NO_SELF_GROUP'}
    path=viewroot/'VIEW_CONTRACT.json'
    if path.exists():require(json.loads(path.read_text())==index,'Test views contract changed; refuse mixed views')
    else:atomic_json(path,index)
    specs=[('CLEAN',-1,0)]+[(p,s,r) for p in PROTOCOLS for s in SNR for r in range(3)]
    for protocol,snr,rep in specs:
        name=f'{protocol}_{snr}_{rep}'
        dest=viewroot/(name+'.npz')
        receipt=viewroot/(name+'.json')
        if dest.exists() and receipt.exists():
            meta=json.loads(receipt.read_text())
            require(meta['sha256']==sha_file(dest) and meta['source_sha256']==source_hash,
                    f'Corrupted/incompatible cached Test view: {name}')
            continue
        if dest.exists() or receipt.exists():raise RuntimeError('Partial Test view cache: '+name)
        vs,fs,imgs,measured,prov=[],[],[],[],[]
        for row,tar in zip(df.itertuples(),members):
            if protocol=='CLEAN':
                w=tar.voltage;img=B.load_png(Path(row.png_path).read_bytes(),cfg);snr_actual=np.nan;rec={}
            else:
                w,rec=B.inject_noise(tar,protocol,snr,rep,cfg,bank)
                img=B.render_scalogram(w,cfg);snr_actual=rec['measured_snr']
                if protocol=='EMPIRICAL_NOTPD_MIX':
                    require(rec['donor_id'] is not None,'Empirical donor must be populated')
            vs.append(w);fs.append(B.feature6_exact(w,cfg));imgs.append(img)
            measured.append(snr_actual);prov.append(json.dumps(rec,sort_keys=True))
        arr={'sample_id':df.sample_id.to_numpy(dtype=str),'voltage':np.stack(vs),
             'f6':np.stack(fs),'rgb':np.stack(imgs),'measured_snr':np.array(measured),
             'noise_receipt':np.array(prov,dtype=str)}
        temp=dest.with_suffix('.tmp.npz')
        np.savez_compressed(temp,**arr);os.replace(temp,dest)
        atomic_json(receipt,{'name':name,'sha256':sha_file(dest),'source_sha256':source_hash,
                             'n_rows':len(df),'input_grid':str((protocol,snr,rep))})
        print('CACHED',name,'rows',len(df),flush=True)
    atomic_json(viewroot/'TEST_VIEWS_COMPLETE.json',{'contract_sha256':sha_file(path),
               'views':{f'{p}_{s}_{r}':sha_file(viewroot/f'{p}_{s}_{r}.npz') for p,s,r in specs}})
    return viewroot


def metric(y,p):
    from sklearn.metrics import confusion_matrix
    from metrics_report import metrics as m
    r=m(p,y)
    c=confusion_matrix(y,p.argmax(1),labels=[0,1,2,3])
    f1=np.divide(2*np.diag(c),c.sum(0)+c.sum(1),out=np.zeros(4,dtype=float),where=(c.sum(0)+c.sum(1))>0)
    return {**r,'f1_internal_corona':float(f1[[1,2]].mean()),
            'f1_surface':float(f1[0]),'f1_internal':float(f1[1]),
            'f1_corona':float(f1[2]),'f1_notpd':float(f1[3]),'cm4':json.dumps(c.tolist())}


def paired_group_ci_mean30(frame, repeats=2000):
    """Paired cluster bootstrap targeting average of 30 condition-wise metrics."""
    methods = ('1D','2D_GUIDED','UNIFORM')
    df = frame.loc[frame.protocol.isin(PROTOCOLS)].copy()
    groups = sorted(df['group'].unique())
    conds = [(p,s,r) for p in PROTOCOLS for s in SNR for r in range(3)]
    gi = pd.Categorical(df.group,categories=groups).codes
    ci = pd.MultiIndex.from_tuples(conds).get_indexer(pd.MultiIndex.from_frame(df[['protocol','snr_db','rep']]))
    require(np.all(ci>=0), 'Unexpected noisy condition in CI')
    y=df.label.to_numpy(dtype=int)
    rng=np.random.default_rng(20261120)
    ng=len(groups)
    draws=rng.multinomial(ng,np.repeat(1/ng,ng),size=repeats)
    result=[]
    for other in methods:
        def pred_for(method):
            if method=='1D':return df.pred_1d.to_numpy(dtype=int)
            if method=='2D_GUIDED':return df.pred_2d.to_numpy(dtype=int)
            if method=='FUSION':return df.pred_fusion.to_numpy(dtype=int)
            return df[[f'p_uniform_{i}' for i in range(4)]].to_numpy(float).argmax(1)
        a,b=pred_for(other),pred_for('FUSION')
        cms=np.zeros((ng,30,2,4,4),dtype=np.float64)
        np.add.at(cms,(gi,ci,0,y,a),1)
        np.add.at(cms,(gi,ci,1,y,b),1)
        def scored(cm):
            # cm (..., 30, 2, 4, 4). Do not pool conditions.
            tp=np.diagonal(cm,axis1=-2,axis2=-1)
            den=cm.sum(-2)+cm.sum(-1)
            f1=np.divide(2*tp,den,out=np.zeros_like(tp),where=den>0)
            mf1=f1.mean(-1).mean(-2)
            f1ic=f1[...,1:3].mean(-1).mean(-2)
            acc=tp.sum(-1)/np.maximum(cm.sum((-2,-1)),1)
            acc=acc.mean(-2)
            return {'macro_f1':mf1,'f1_internal_corona':f1ic,'accuracy':acc}
        point=scored(cms.sum(0))
        draw_cm=np.einsum('bg,gcmij->bcmij',draws,cms,optimize=True)
        sampled=scored(draw_cm)
        for k in point:
            delta_point=float(point[k][1]-point[k][0])
            delta=sampled[k][:,1]-sampled[k][:,0]
            lo,hi=np.quantile(delta,[0.025,0.975])
            result.append({'baseline':other,'candidate':'FUSION','metric':k,
                           'delta':delta_point,'ci95_lo':float(lo),'ci95_hi':float(hi),
                           'n_groups':ng,'bootstrap_draws':repeats,'estimand':'PAIRED_MEAN30'})
    return pd.DataFrame(result)


def infer_one(config,model,backend,runroot,viewroot,outroot):
    import torch
    B,G,O,backbone,code_folder=code_env(backend,model)
    runs=scan_runs(runroot,model)
    output=Path(outroot)/model;output.mkdir(parents=True,exist_ok=True)
    archive=Path(viewroot)
    view_meta=json.loads((archive/'VIEW_CONTRACT.json').read_text())
    assert view_meta['n']==248
    specs=[('CLEAN',-1,0)]+[(p,s,r) for p in PROTOCOLS for s in SNR for r in range(3)]
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print('EVAL',model,'GPU/CPU',device,flush=True)
    rows=[];pred_rows=[]
    for seed in SEEDS:
        run=runs[seed]
        m,complete=verify_run(run,seed,code_folder,model)
        train_cfg=m.get('training_config',{})
        renderer=m.get('renderer',{}).get('parameters',{})
        cfg=B.CFG(device=device,amp=False,log_gain=float(renderer.get('log_gain',160.0)))
        # Always verify preprocessing identity from frozen training metadata.
        for name in ('fs','length','image_size','n_scales','intermediate_size','wavelet','colormap','snr_def'):
            expected=renderer.get(name,train_cfg.get(name))
            if expected is not None: require(getattr(cfg,name)==expected,f'Frozen config mismatch {name}')
        one,two,scaler,ckpts=load_frozen_pair(B,run,seed,model,backbone,cfg)
        state=read_state(run,VARIANT)
        require(state.get('columns_sha256')==G.COLUMNS_SHA256,'Gate G27 columns SHA mismatch')
        one=one.to(device);two=two.to(device)
        tag={'source_run':str(run),'source_complete_sha256':sha_file(run/'COMPLETE.json'),
             'gate_sha256':sha_file(run/'GATES'/VARIANT/'GATE_STATE.json'),
             'ckpt_1d_sha256':ckpts['1d'].sha256,'ckpt_2d_sha256':ckpts['2d-guided'].sha256,
             'scaler_sha256':B.digest(scaler)}
        atomic_json(output/f'SEED_{seed}_FROZEN_SOURCE.json',tag)
        for protocol,snr,rep in specs:
            name=f'{protocol}_{snr}_{rep}'
            with np.load(archive/(name+'.npz'),allow_pickle=False) as a:
                v=a['voltage'];f6=a['f6'];rgb=a['rgb'];sid=a['sample_id']
            df=pd.DataFrame({'sample_id':sid})
            require(df.sample_id.is_unique and len(df)==248,'Test view coverage mismatch')
            # This sample order was fixed in the shared Test inventory.
            inventory=pd.read_csv(Path(outroot)/'TEST_INVENTORY.csv')
            require(df.sample_id.tolist()==inventory.sample_id.tolist(),'Test view/inventory ID mismatch')
            y=inventory.label_index.to_numpy(dtype=int)
            z1,z2,f6std=O.forward_1d_2d_pair(one,two,scaler,v,f6,rgb,device=device,
                                      batch_size=int(B.HPARAMS[backbone]['batch_size']))
            t1,t2=state['temperatures'];p1,p2=softmax(z1/t1,axis=1),softmax(z2/t2,axis=1)
            x=G.g27_matrix(p1,p2,f6std,G.cwt5_from_rgb(rgb))
            pf,alpha=O.apply_serialized_gate(state['G27'],x,p1,p2)
            pu=(p1+p2)/2
            pset={'1D':p1,'2D_GUIDED':p2,'UNIFORM':pu,'FUSION':pf}
            require(np.allclose(pf.sum(1),1,atol=1e-8) and np.isfinite(pf).all(),'Invalid fused probabilities')
            for method,p in pset.items():
                rows.append({'model':model,'seed':seed,'method':method,'protocol':protocol,
                             'snr_db':snr,'rep':rep,**metric(y,p)})
            pp=[p.argmax(1) for p in (p1,p2,pf)]
            for i,original in enumerate(sid):
                c=[int(p[i]==y[i]) for p in pp]
                row={'model':model,'seed':seed,'sample_id':original,'group':inventory.group.iloc[i],
                     'label':int(y[i]),'protocol':protocol,'snr_db':snr,'rep':rep,
                     'pred_1d':int(pp[0][i]),'pred_2d':int(pp[1][i]),'pred_fusion':int(pp[2][i]),
                     'correct_1d':c[0],'correct_2d':c[1],'correct_fusion':c[2],
                     'case':''.join('D' if ok else 'S' for ok in c),
                     'rescue_vs_1d':int(not c[0] and c[2]),'harm_vs_1d':int(c[0] and not c[2]),
                     'rescue_vs_2d':int(not c[1] and c[2]),'harm_vs_2d':int(c[1] and not c[2]),
                     'alpha_2d':float(alpha[i])}
                for key,p in pset.items():
                    for j in range(4):row[f'p_{key.lower()}_{j}']=float(p[i,j])
                pred_rows.append(row)
            print('DONE',model,seed,name,flush=True)
        del one,two
        if device=='cuda':torch.cuda.empty_cache()
    t=pd.DataFrame(rows);p=pd.DataFrame(pred_rows)
    require(len(t)==3*31*4 and len(p)==3*31*248,'Incomplete Test outputs')
    t.to_csv(output/'TEST_METRICS_BY_CONDITION.csv',index=False)
    p.to_csv(output/'TEST_PREDICTIONS_BY_SAMPLE.csv',index=False)
    noisy=t[t.protocol.isin(PROTOCOLS)]
    mean=(noisy.groupby(['model','seed','method'],as_index=False)
          [['accuracy','macro_f1','f1_internal_corona','nll','brier','ece15']].mean())
    require((noisy.groupby(['seed','method']).size()==30).all(),'Mean30 requires exactly 30 conditions')
    mean.to_csv(output/'TEST_MEAN30_PER_SEED.csv',index=False)
    agg=mean.groupby(['model','method'])[['accuracy','macro_f1','f1_internal_corona','nll','brier','ece15']].agg(['mean','std'])
    agg.columns=['_'.join(c) for c in agg.columns];agg.reset_index().to_csv(output/'TEST_MEAN30_3SEED_MEAN_SD.csv',index=False)
    clean=t[t.protocol=='CLEAN'].drop(columns='cm4');clean.to_csv(output/'TEST_CLEAN_BY_SEED.csv',index=False)
    case=p[p.protocol.isin(PROTOCOLS)].groupby(['model','seed'],as_index=False)[['rescue_vs_1d','harm_vs_1d','rescue_vs_2d','harm_vs_2d']].sum()
    case.to_csv(output/'TEST_RESCUE_HARM.csv',index=False)
    cis=[]
    for seed in SEEDS:
        part=paired_group_ci_mean30(p[p.seed==seed].reset_index(drop=True))
        part.insert(0,'model',model);part.insert(1,'seed',seed);cis.append(part)
    pd.concat(cis,ignore_index=True).to_csv(output/'TEST_PAIRED_MEAN30_CI95_BY_SEED.csv',index=False)
    atomic_json(output/'TEST_COMPLETE.json',{'model':model,'variant':VARIANT,'seeds':list(SEEDS),
               'noisy_conditions_per_seed':30,'test_samples':248,'method_count':4,
               'files':{f:sha_file(output/f) for f in ['TEST_METRICS_BY_CONDITION.csv',
               'TEST_PREDICTIONS_BY_SAMPLE.csv','TEST_MEAN30_PER_SEED.csv',
               'TEST_MEAN30_3SEED_MEAN_SD.csv','TEST_CLEAN_BY_SEED.csv','TEST_RESCUE_HARM.csv','TEST_PAIRED_MEAN30_CI95_BY_SEED.csv']}})
    print('TEST COMPLETE',model,'result',output,flush=True)


def preflight_models(config, *, verify_all_files=True):
    """Run BEFORE any Test file access; check frozen training artifacts only."""
    model_roots=config.get('model_roots',{})
    require(set(model_roots)==set(SELECTED_MODELS),
            f'Exactly six table models required, got {list(model_roots)}')
    require(all(model_roots[m].get('enabled') is True for m in SELECTED_MODELS),
            'All six selected models must be enabled before final Test release')
    evidence=[]
    for model in SELECTED_MODELS:
        item=model_roots[model]
        backend=item.get('backend')
        require(backend==BACKENDS[model],f'Wrong backend for {model}: {backend}')
        code_folder=SOURCE_ROOT/backend
        require(code_folder.is_dir(),f'Missing pinned source for {model}')
        runs=scan_runs(item['path'],model)
        for seed in SEEDS:
            run=runs[seed]
            source_manifest=validate_source_pins(run,code_folder)
            require(source_manifest['seed']==seed and source_manifest['architecture']==model,
                    f'Wrong run/seed: {run}')
            require(source_manifest.get('test_access') is False,
                    f'Test already marked accessed in source run: {run}')
            complete=json.loads((run/'COMPLETE.json').read_text())
            require(complete.get('status') not in ('FAILED','PENDING',None),
                    f'Incomplete source run: {run}')
            require(complete.get('test_access') is False,
                    f'Test was accessed in source run: {run}')
            require(complete.get('run_manifest_sha256')==sha_file(run/'RUN_MANIFEST.json'),
                    f'Manifest SHA incorrect: {run}')
            info=run_checkpoint_info(run,seed,model)
            require(len(info)==2,'Expected two FULL experts')
            for branch,r in info.items():
                path=run/r.checkpoint
                require(path.is_file(),f'Full checkpoint missing: {path}')
                if verify_all_files: require(sha_file(path)==r.sha256,f'Full SHA mismatch: {path}')
            gate=run/'GATES'/VARIANT/'GATE_STATE.json'
            read_state(run,VARIANT)
            require(gate.is_file(),'Gate state missing')
            if verify_all_files:verify_run(run,seed,code_folder,model)
            evidence.append({'model':model,'seed':seed,'run':str(run),
                             'sha256_complete':sha_file(run/'COMPLETE.json'),
                             'sha256_gate':sha_file(gate),
                             'sha256_full_1d':info['1d'].sha256,
                             'sha256_full_2d':info['2d-guided'].sha256,
                             'status':'FROZEN_PREFLIGHT_PASS'})
        print('FROZEN PREFLIGHT PASS',model,'3 seeds',flush=True)
    require(len(evidence)==18,'Preflight must cover 18 model-seed runs')
    return evidence


def aggregate_six_models(outroot):
    """Descriptive aggregation only; no winner selection or model tuning."""
    all_rows=[]; clean_rows=[]
    for model in SELECTED_MODELS:
        folder=Path(outroot)/model
        complete=folder/'TEST_COMPLETE.json'
        require(complete.is_file(),f'Test incomplete for {model}')
        meta=json.loads(complete.read_text())
        require(meta['model']==model and meta['seeds']==list(SEEDS),'Test completion identity differs')
        for filename,h in meta['files'].items():
            require(sha_file(folder/filename)==h,f'Test result checksum differs: {model}/{filename}')
        df=pd.read_csv(folder/'TEST_MEAN30_3SEED_MEAN_SD.csv')
        df['table_configuration']={
           'SS6':'CNN1D + MobileNetV3 Large',
           'DilatedTCN-ResNet18':'TCN + ResNet18',
           'X_C':'InceptionTime 1D + MobileNetV3 Large',
           'X_E':'InceptionTime 1D + ResNet18',
           'IFCNN':'CNN1D deep + CNN2D deep (matched)',
           'CNNLSTM':'LSTM + CNN2D (matched)'}[model]
        all_rows.append(df)
        c=pd.read_csv(folder/'TEST_CLEAN_BY_SEED.csv')
        c['table_configuration']=df.table_configuration.iloc[0]
        clean_rows.append(c)
    df=pd.concat(all_rows,ignore_index=True)
    df.to_csv(Path(outroot)/'SIX_MODELS_TEST_NOISY_MEAN30.csv',index=False)
    pd.concat(clean_rows,ignore_index=True).to_csv(Path(outroot)/'SIX_MODELS_TEST_CLEAN_3SEED.csv',index=False)
    print('FINAL SIX-MODEL TABLES SAVED; no Test ranking used for training',flush=True)


def run(args):
    cfg_path=Path(args.config).expanduser().resolve()
    config=json.loads(cfg_path.read_text())
    require(config.get('release_test_final') is True,'Test release flag must explicitly be true')
    require(config.get('primary_variant')==VARIANT,'Gate variant differs from pre-registered primary')
    require(config.get('protocols')==list(PROTOCOLS) and config.get('snrs_db')==list(SNR)
            and config.get('repetitions')==3,'Test protocol differs from preregistered grid')
    require(config.get('seeds')==list(SEEDS),'Unapproved seed selection')
    # Check every selected run BEFORE opening any Test MAT/PNG or noise cache.
    checks=preflight_models(config, verify_all_files=True)
    if args.phase=='preflight':
        print(json.dumps({'status':'READY_FOR_FINAL_TEST','runs':len(checks),
                          'models':list(SELECTED_MODELS)},ensure_ascii=False,indent=2))
        return
    if config.get('require_gpu',True):
        import torch
        require(torch.cuda.is_available(),'Colab GPU required (Runtime > Change runtime type > T4 GPU)')
    outroot=Path(config['output_root']).expanduser().resolve()
    outroot.mkdir(parents=True,exist_ok=True)
    # Pin Test source paths and protocol; the model roots can subsequently be read-only.
    frozen={'release_test_final':True,'test_mat_root':str(Path(config['test_mat_root']).resolve()),
            'test_png_root':str(Path(config['test_png_root']).resolve()),
            'primary_variant':VARIANT,'protocols':list(PROTOCOLS),'snrs_db':list(SNR),
            'repetitions':3,'seeds':list(SEEDS),'output_contract':'FROZEN_FINAL_NO_TRAIN_NO_TUNE_V1'}
    plan=outroot/'FROZEN_TEST_PROTOCOL.json'
    if plan.exists():require(json.loads(plan.read_text())==frozen,'Test protocol changed after release')
    else:atomic_json(plan,frozen)
    backend='paired_backbones';folder=SOURCE_ROOT/backend;sys.path.insert(0,str(folder))
    import training_core as B
    B.require('scipy.signal')
    cfg=B.CFG(log_gain=160.0,device='cpu',amp=False,snr_def='window')
    inventory=data_manifest(config['test_mat_root'],config['test_png_root'],B,cfg)
    inv=inventory.copy()
    inv['group']=inv['label']+'::'+inv['normalized_stem']
    inv.to_csv(outroot/'TEST_INVENTORY.csv',index=False)
    contract={'count':len(inventory),'test_source_sha256':digest(inventory[['sample_id','mat_sha256','png_sha256']].to_dict('records')),
              'test_inventory_sha256':sha_file(outroot/'TEST_INVENTORY.csv'),'model_list':list(config['model_roots'])}
    contract_path=outroot/'TEST_SOURCE_CONTRACT.json'
    if contract_path.exists():require(json.loads(contract_path.read_text())==contract,'Test source changed after release')
    else:atomic_json(contract_path,contract)
    viewroot=test_views(outroot,B,cfg,inventory)
    atomic_json(outroot/'FROZEN_MODEL_PREFLIGHT.json',checks)
    if args.phase=='prep':print('FINAL TEST VIEWS READY',viewroot);return
    for name in SELECTED_MODELS:
        item=config['model_roots'][name]
        if not item.get('enabled',False): continue
        if args.model and args.model!=name:continue
        # Invoke isolated Python process for each model to avoid cross-patching builder.
        import subprocess
        command=[sys.executable,str(Path(__file__).resolve()),'infer',str(cfg_path),name]
        subprocess.run(command,check=True)
    if not args.model:aggregate_six_models(outroot)
    print('REQUESTED TEST MODELS COMPLETE. No Test-based tuning performed.')


def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('run');p.add_argument('config');p.add_argument('--phase',choices=['preflight','prep','all'],default='all');p.add_argument('--model',default='')
    p=sub.add_parser('infer');p.add_argument('config');p.add_argument('model')
    args=parser.parse_args()
    if args.command=='run':return run(args)
    config=json.loads(Path(args.config).expanduser().resolve().read_text())
    require(config.get('release_test_final') is True,'Not released')
    model=args.model;item=config['model_roots'][model]
    infer_one(config,model,item.get('backend','paired_backbones'),item['path'],
              Path(config['output_root'])/'TEST_VIEWS_FROZEN',config['output_root'])

if __name__=='__main__':main()
