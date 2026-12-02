"""Read locked Validation noise cache; keep Train OOF donor-isolated generation unchanged."""
import hashlib,json,os
from pathlib import Path
import numpy as np
import pandas as pd
import train_runner as R
import calibration as O
B=R.B2
_ADAPTER=None

def resolve_cache(value):
    p=Path(value).expanduser()
    candidates=[p,p/'DATA_7979fbfba6f1b800']
    for c in candidates:
        if (c/'CACHE_CONTRACT.json').is_file() and (c/'INDEX.csv').is_file():
            R.guard_parts(c.resolve().parts)
            return c.resolve()
    raise FileNotFoundError('NOISY_ROOT must point to N2V6_NOISY_CACHE_V1 or its DATA_7979fbfba6f1b800 child')

class ValidationCache:
    def __init__(self,root):
        self.root=resolve_cache(root)
        audit=O.audit_noisy_cache(self.root,run_train_oof=False)
        self.contract=audit['contract'];self.index=audit['index_df'];self.signature=audit['signature']
        R.need(self.contract.get('partitions',{}).get('val')=='FULL/validation','Cache Validation partition differs')
        R.need(self.contract.get('clean_source')=='ORIGINAL_PNG_ONLY','Unexpected CLEAN source policy')
        R.need(self.contract.get('val_reps')==3 and self.contract.get('snr_def')=='window','Wrong cache repetitions/SNR definition')
        R.need(not self.index.duplicated(['sample_id','protocol','snr_db','noise_rep']).any(),'Duplicate noisy-cache keys')
        self.identity={'signature':self.signature,'contract_sha256':R.sha(self.root/'CACHE_CONTRACT.json'),
                       'status_sha256':R.sha(self.root/'CACHE_STATUS.json'),'index_sha256':R.sha(self.root/'INDEX.csv'),
                       'validation_policy':'LOCKED_EXTERNAL_CACHE_REQUIRED_NO_FALLBACK',
                       'train_policy':'GENERATE_PER_FOLD_DONOR_FIT_ONLY_NEVER_FULL_FIT_CACHE'}
        self.verified_chunks={};self.preflight_done=False

    def safe_chunk(self,relative):
        p=Path(str(relative));R.need(not p.is_absolute() and p.parts and p.parts[0]=='CHUNKS','Unexpected cache chunk path')
        R.guard_parts(p.parts)
        result=self.root/p
        R.need(result.resolve().is_relative_to(self.root),'Cache chunk escapes root')
        return result

    def verify_chunks(self,sub):
        for name,block in sub.groupby('chunk',sort=True):
            path=self.safe_chunk(name)
            hashes=block.chunk_sha256.unique();R.need(len(hashes)==1,'Conflicting chunk hashes')
            receipt=Path(str(path)+'.receipt.json')
            R.need(receipt.is_file(),'Missing cache chunk receipt: '+str(name))
            rec=json.loads(receipt.read_text())
            stat=path.stat();token=(stat.st_size,stat.st_mtime_ns,str(hashes[0]),R.sha(receipt))
            if self.verified_chunks.get(str(path))==token:continue
            R.need(R.sha(path)==hashes[0],'Cache chunk SHA mismatch: '+str(name))
            R.need(rec.get('sha256')==hashes[0] and rec.get('split')=='val','Cache receipt split/hash mismatch')
            for col in ['snr_db','noise_rep','protocol','label']:
                values=block[col].unique()
                R.need(len(values)==1 and str(rec.get(col))==str(values[0]),'Cache receipt mismatch: '+col)
            R.need(rec.get('schema')=='N2V6_NOISY_PAIRED_CWT_V1' and rec.get('signature')==self.signature,'Cache receipt schema/signature differs')
            R.need(rec.get('partition')=='FULL/validation' and rec.get('path')==str(name),'Cache receipt partition/path differs')
            R.need(int(rec.get('size_bytes',-1))==stat.st_size,'Cache receipt byte size differs')
            expected_bank=self.contract.get('bank_sha256',{}).get('val')
            R.need(expected_bank is not None and rec.get('bank_sha256')==expected_bank,'Cache donor-bank identity differs')
            R.need(int(rec.get('n',-1))==len(block),'Cache receipt row count differs')
            for row in block.itertuples():
                for field,column in [('sample_ids','sample_id'),('mat_sha256s','mat_sha256'),('png_sha256s','png_sha256')]:
                    values=rec.get(field,[]);offset=int(row.offset)
                    R.need(0<=offset<len(values) and values[offset]==getattr(row,column),'Cache receipt source/offset differs: '+column)
            self.verified_chunks[str(path)]=token

    def match_sources(self,sources):
        # Entire index is metadata only; Train chunks are never consumed.
        meta=self.index[['sample_id','split','label','mat_sha256','png_sha256']].drop_duplicates()
        R.need(not meta.sample_id.duplicated().any(),'Inconsistent cached source identity')
        expected=sources[['sample_id','split','label','mat_sha256','png_sha256']].sort_values('sample_id').reset_index(drop=True)
        actual=meta.sort_values('sample_id').reset_index(drop=True)
        R.need(len(actual)==len(expected),'Cache/source sample inventory differs')
        for col in expected:R.need(actual[col].astype(str).equals(expected[col].astype(str)),'Cache source mismatch: '+col)

    def load(self,ids,view):
        protocol,snr,rep=view
        sub=self.index[self.index.split.eq('val')&self.index.protocol.eq(protocol)&self.index.snr_db.eq(snr)&self.index.noise_rep.eq(rep)]
        R.need(len(sub)==232 and set(sub.sample_id)==set(ids),'Validation cache coverage mismatch')
        self.verify_chunks(sub)
        values=O.load_and_verify_noisy_slice(self.root,self.index,'val',protocol,int(snr),int(rep),ids,R.G)
        wave,f6,rgb,measured=[values[k] for k in ['voltage','f6','rgb','measured_snr_db']]
        R.need(wave.shape==(232,1280) and f6.shape==(232,6) and rgb.shape==(232,224,224,3) and rgb.dtype==np.uint8,'Invalid cache tensor shapes/dtypes')
        R.need(np.isfinite(wave).all() and np.isfinite(f6).all() and np.isfinite(measured).all(),'Nonfinite cache tensor')
        R.need(np.max(np.abs(measured-float(snr)))<=.01,'Cached SNR outside tolerance')
        by_id=sub.set_index('sample_id')
        receipts=[json.dumps({'source':'LOCKED_EXTERNAL_VALIDATION_CACHE','cache_signature':self.signature,
                              'sample_id':sid,'protocol':protocol,'snr_db':int(snr),'noise_rep':int(rep),
                              'partition':'FULL/validation','index_sha256':self.identity['index_sha256'],
                              'chunk':str(by_id.loc[sid,'chunk']),
                              'donor_lineage_status':'INHERITED_CACHE_CONTRACT_NOT_RECONSTRUCTED_PER_ROW'},sort_keys=True) for sid in ids]
        return wave,f6,rgb,measured,receipts

    def preflight(self,cfg,sealed,out,original_renderer):
        if self.preflight_done:return
        sources=sealed.metadata().drop(columns=['pulse_path','scalogram_path']);self.match_sources(sources)
        expected=self.contract['renderer']
        actual=original_renderer(cfg)
        R.need(expected['implementation_sha256']==actual['implementation_sha256'],'Cache renderer code differs')
        R.need(expected['parameters']==actual['parameters'],'Cache renderer parameters differ')
        # Hash-check all Validation chunks before any expensive expert training.
        val=self.index[self.index.split.eq('val')]
        chunks=val.chunk.unique()
        for i,name in enumerate(chunks):
            self.verify_chunks(val[val.chunk.eq(name)])
            if i%25==0:print(f'VAL CACHE PREFLIGHT chunks {i+1}/{len(chunks)}',flush=True)
        ids=sources[sources.split.eq('val')].sample_id.tolist();smoke=[]
        for protocol in R.PROTOCOL:
            wave,f6,rgb,measured,_=self.load(ids,(protocol,5,0))
            for j in range(3):
                generated=B.render_scalogram(wave[j],cfg)
                R.need(np.array_equal(generated,rgb[j]),'Cached RGB differs from current renderer: stop before training')
                R.need(np.allclose(B.feature6_exact(wave[j],cfg),f6[j],rtol=1e-10,atol=1e-12),'Cached F6 differs from pinned extraction')
                smoke.append({'sample_id':ids[j],'protocol':protocol,'snr_db':5,'rep':0,
                              'waveform_sha256':B.waveform_hash(wave[j]),'rgb_sha256':B.byte_hash(rgb[j].tobytes()),
                              'rerender_exact':True,'f6_close':True})
        B.atomic_json(out/'VAL_CACHE_PREFLIGHT.json',{**self.identity,'validation_rows':len(val),
            'verified_val_chunks':len(chunks),'renderer_smoke':smoke,'train_full_fit_cache_used':False,'test_access':False})
        self.preflight_done=True


def install():
    global _ADAPTER
    if _ADAPTER is not None:return _ADAPTER
    value=os.environ.get('PULSCAGNET_NOISY_ROOT','').strip()
    R.need(value,'NOISY_ROOT is required; no silent regeneration of Validation noise')
    adapter=ValidationCache(value);original_noise=R.noisy_view;original_pair=R.pair_manifest;original_renderer=R.runtime_renderer_manifest
    def renderer(cfg):return {**original_renderer(cfg),'external_validation_cache':adapter.identity}
    def pair(pulse,png,out):
        cfg,sealed,guard=original_pair(pulse,png,out)
        adapter.preflight(cfg,sealed,out,original_renderer)
        return cfg,sealed,guard
    def noisy(corpus,positions,fit,view,cfg,fold,renderer):
        split=str(corpus.df.iloc[positions[0]].split)
        if split=='train':return original_noise(corpus,positions,fit,view,cfg,fold,renderer)
        R.need(split=='val' and fold=='FULL','External cache is Validation FULL only')
        ids=corpus.df.iloc[positions].sample_id.tolist()
        values=adapter.load(ids,view)
        wave,f6,rgb,measured,receipts=values
        members=corpus.members(positions,'FULL/validation');bank=B.NoiseBank(members)
        # Verify cached waveform/noise donor lineage without repeating CWT rendering.
        for j,target in enumerate(members):
            expected,provenance=B.inject_noise(target,view[0],view[1],view[2],cfg,bank)
            R.need(np.array_equal(expected,wave[j]),'Cached waveform differs from pinned noise realization: '+target.sample_id)
            R.need(np.allclose(B.feature6_exact(wave[j],cfg),f6[j],rtol=1e-10,atol=1e-12),'Cached per-row F6 mismatch')
            prov=json.loads(receipts[j]);prov.update(provenance)
            prov['donor_lineage_status']='VERIFIED_AGAINST_PINNED_GENERATOR_WAVEFORM_EXACT'
            receipts[j]=json.dumps(prov,sort_keys=True)
        return wave,f6,rgb,measured,receipts
    R.noisy_view=noisy;R.pair_manifest=pair;R.runtime_renderer_manifest=renderer
    R.PINS['validation_cache.py']=R.sha(Path(__file__))
    _ADAPTER=adapter
    return adapter

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args()
    x=ValidationCache(a.root)
    print(json.dumps(x.identity,indent=2))
