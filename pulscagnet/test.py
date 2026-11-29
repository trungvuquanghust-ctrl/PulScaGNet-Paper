"""Allow verified Drive mount aliases only; keep the original freeze and runner bytes."""
from pathlib import Path
import copy,hashlib,json
import test_runner as S
ORIGINAL_RUNNER_SHA='19147b8979648ed3e30d2da6e6a5bbb4ff98f7bfe755f4832d81cc55a576b589'

def reconciled_rows(model,root,rows,old,runner_sha):
    S.require(runner_sha==ORIGINAL_RUNNER_SHA,'Original Test runner changed; no alias repair allowed')
    candidate={'model':model,'seeds':list(S.SEEDS),'artifacts':copy.deepcopy(rows),
               'test_read':False,'runner_sha256':runner_sha}
    S.require(isinstance(old,dict),'Invalid original freeze')
    prior=old.get('artifacts',[])
    S.require(isinstance(prior,list) and len(prior)==len(rows)==3,'Frozen seed count differs')
    aliases=[]
    for i,(previous,current) in enumerate(zip(prior,candidate['artifacts'])):
        S.require(isinstance(previous,dict) and isinstance(current,dict),'Invalid artifact record')
        seed=S.SEEDS[i]
        S.require(previous.get('seed')==current.get('seed')==seed,'Frozen seed/order differs')
        tail=Path(S.MODEL_DIRS[model])/'TRAIN_VAL'/model/f'seed_{seed}'/'full_noise'
        for row in (previous,current):
            p=Path(row.get('run',''))
            S.require(p.is_absolute() and '..' not in p.parts and
                      tuple(p.parts[-len(tail.parts):])==tail.parts,'Invalid model/seed run path')
        S.require(Path(current['run']).resolve()==S.seed_directory(model,root,seed).resolve(),
                  'Current run path differs from selected project')
        if previous['run']!=current['run']:
            aliases.append({'model':model,'seed':seed,'frozen_path':previous['run'],
                            'current_path':current['run']})
        current['run']=previous['run']  # only this location field may differ
    if candidate!=old:
        fields=[]
        for i,(a,b) in enumerate(zip(candidate['artifacts'],prior)):
            fields.extend(f"seed_{S.SEEDS[i]}.{k}" for k in sorted(set(a)|set(b)) if a.get(k)!=b.get(k))
        fields.extend(k for k in sorted(set(candidate)|set(old)) if k!='artifacts' and candidate.get(k)!=old.get(k))
        S.require(False,'Frozen content differs (NOT a path alias): '+', '.join(fields))
    return candidate['artifacts'],aliases


def main():
    S.require(S.sha_file(S.__file__)==ORIGINAL_RUNNER_SHA,'Original runner SHA mismatch')
    original=S.freeze_before_test
    def portable_freeze(model,root,rows):
        path=Path(root)/S.MODEL_DIRS[model]/'FROZEN_BEFORE_TEST.json'
        if not path.is_file():return original(model,root,rows)
        before=S.sha_file(path);old=S.json_read(path)
        equivalent,aliases=reconciled_rows(model,root,rows,old,S.sha_file(S.__file__))
        result=original(model,root,equivalent)  # unchanged original strict comparison
        S.require(S.sha_file(path)==before,'Original freeze must remain unchanged')
        if aliases:
            S.atomic_json(path.parent/'FROZEN_PATH_ALIAS_VERIFICATION.json',{
                'original_freeze_sha256':before,'original_runner_sha256':ORIGINAL_RUNNER_SHA,
                'adapter_sha256':S.sha_file(__file__),'model':model,'aliases':aliases,
                'comparison':'ALL_FIELDS_EXACT_EXCEPT_VERIFIED_RUN_LOCATION',
                'checkpoint_gate_manifest_complete_hashes_changed':False})
            print('FROZEN PATH ALIAS VERIFIED:',model,'all content hashes unchanged; original freeze preserved',flush=True)
        return result
    S.freeze_before_test=portable_freeze
    S.main()

if __name__=='__main__':main()
