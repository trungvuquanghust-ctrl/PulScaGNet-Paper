"""Train/Validation runner for registered X_C/X_E, without touching Test.

Loads the original, SHA-pinned train_runner.py unchanged, installs a reviewed
architecture extension in-process, then delegates the full 4-fold OOF, G27
Train-only fitting, FULL 1D/2D, and Validation routines to the original runner.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys
from pathlib import Path

MODELS={'DilatedTCN-ResNet18':'paired_backbones', 'CNN1D-MobileNetV3-Large': 'paired_backbones', 'InceptionTime-MobileNetV3-Large': 'paired_backbones', 'InceptionTime-ResNet18': 'paired_backbones', 'DilatedTCN-MobileNetV3-Large': 'paired_backbones', 'DilatedTCN-ResNet50': 'paired_backbones', 'CNN1D-ResNet18': 'paired_backbones'}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for c in iter(lambda:f.read(1<<20),b''):h.update(c)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=MODELS,required=True)
    p.add_argument('--seed',type=int,choices=[1001,1002,1003],required=True)
    p.add_argument('--mat-root',required=True)
    p.add_argument('--png-root',required=True)
    p.add_argument('--model-folder',required=True)
    p.add_argument('--noisy-root',required=True)
    p.add_argument('--precision',choices=['FP32','AMP'],default='FP32')
    a=p.parse_args()
    model_folder=Path(a.model_folder).resolve()
    freeze = model_folder / 'FROZEN_BEFORE_TEST.json'
    test_reference = model_folder / 'TEST_FINAL_SHARED_20261120' / 'TEST_SOURCE_REFERENCE.json'
    if freeze.exists() or test_reference.exists():
        p.error('This model directory is frozen for Test. Use a fresh output directory for training.')
    os.environ['PULSCAGNET_NOISY_ROOT']=a.noisy_root
    for part in ('train','val'):
        for root in (a.mat_root,a.png_root):
            if not (Path(root)/part/'surface').is_dir():
                raise RuntimeError('Required TRAIN/VAL data missing: '+str(Path(root)/part/'surface'))
    # No Test MAT/PNG open here. The original full-noise runner has NoTestGuard.
    src=Path(__file__).resolve().parent/'core'/MODELS[a.model]
    sys.path.insert(0,str(src))
    import train_runner as R
    from backbones import install,CHOICES
    if a.model != 'DilatedTCN-ResNet18':
        R.need(a.model in CHOICES,'Architecture not present in reviewed extension')
        install(R.B2,a.model)
        R.ARCH[a.model]=a.model
    for name in ('backbones.py','train_variant.py','train_runner.py','provenance.py'):
        R.PINS[name]=sha(src/name)
    from validation_cache import install as install_cache
    install_cache()  # mandatory, before R.main(): verify and reuse locked Validation inputs
    output=Path(a.model_folder).resolve()/'TRAIN_VAL'
    out=output/a.model/f'seed_{a.seed}'/'full_noise'
    out.mkdir(parents=True,exist_ok=True)
    info={'model':a.model,'seed':a.seed,'extension_sha256':sha(src/'backbones.py'),
          'runner_sha256':sha(src/'train_runner.py'),
          'pinned_B2_sha256':sha(src/'training_core.py'),
          'encoder_pair':list(R.B2.BACKBONES[a.model]),'fit_scope':'TRAIN_OOF_ONLY',
          'validation_only_until_frozen':True,'uses_test':False,'extension_installed':True}
    origin=out/'EXTENSION_INSTALL_PROVENANCE.json'
    if origin.is_file():
        R.need(json.loads(origin.read_text())==info,'Original X_C/X_E source changed; refuse incompatible resume')
    else:
        origin.write_text(json.dumps(info,sort_keys=True,indent=2))
    sys.argv=[str(src/'train_runner.py'),'--arch',a.model,'--seed',str(a.seed),
              '--pulse',a.mat_root,'--png',a.png_root,'--output',str(output),
              '--run-name','full_noise','--precision',a.precision]
    R.main()
    R.need((out/'COMPLETE.json').is_file(),'Train/Validation not completed')
    R.verify_complete(out)
    print('TRAIN_VAL_COMPLETE',a.model,a.seed,out,flush=True)

if __name__=='__main__':main()
