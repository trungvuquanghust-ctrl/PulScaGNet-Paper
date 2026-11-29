"""Pure-stdlib checks before skipping runs or averaging distinct seeds."""
import json
from pathlib import Path

def verify_cache_identity(manifest,active_cache):
    stored=manifest.get('renderer',{}).get('external_validation_cache')
    if stored!=active_cache:raise RuntimeError('Completed run uses a different Validation cache identity; do not skip or pool it')

def verify_seed_group(paths,active_cache=None):
    manifests=[json.loads((Path(p)/'RUN_MANIFEST.json').read_text()) for p in paths]
    if len(manifests)!=3 or {m['seed'] for m in manifests}!={1001,1002,1003}:
        raise RuntimeError('Seed group must contain exactly 1001,1002,1003')
    keys=['architecture','data_sha256','renderer','training_config','precision','runtime','source_pins']
    for m in manifests:
        if active_cache is not None:verify_cache_identity(m,active_cache)
        for key in keys:
            if m.get(key)!=manifests[0].get(key):raise RuntimeError('Three-seed manifests differ: '+key)
    return manifests
