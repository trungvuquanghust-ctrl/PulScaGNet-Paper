"""Entry point extending the original verified runner without editing B2.3."""
import sys,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
import train_runner as R
from backbones import install,CHOICES
if __name__=='__main__':
    if '--arch' not in sys.argv:raise SystemExit('--arch required')
    selected=sys.argv[sys.argv.index('--arch')+1]
    install(R.B2,selected)
    R.ARCH.update({name:name for name in CHOICES})
    for name in ('backbones.py','train_variant.py','train_runner.py','provenance.py'):
        R.PINS[name]=hashlib.sha256((HERE/name).read_bytes()).hexdigest()
    from validation_cache import install as install_cache
    install_cache()
    R.main()
