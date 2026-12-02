#!/usr/bin/env python3
"""B2.3: N2V6 branch training and group-isolated OOF on inherited Train/Val.
Dataset quality audits waived by owner; no Gate/F12/FREEZE/Test inference.

Usage: python BENCH10_N2V6_AUDITED.py --selftest --out-dir /tmp/b1-tests
Real data: --stage audit --pulse-root ROOT --scalo-root ROOT --out-dir RUN
No silent dependency fallback. TestGuard covers this pipeline, not arbitrary
Python/OS access. Historical Test exposure remains post-hoc after a new freeze.
"""
# %% Configuration (all scientific defaults are explicit)
from __future__ import annotations
import argparse
import contextlib
import csv
import hashlib
import importlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import sys
import tempfile
import threading
import time
import uuid
import warnings
from dataclasses import asdict, dataclass, field, replace
from typing import Any

CLASSES = ('surface', 'internal', 'corona', 'notpd')
EXPECTED = {'train': (309, 270, 434, 380), 'val': (58, 58, 58, 58), 'test': (62, 62, 62, 62)}
VARIANTS = {
    'N2V6-original-reference': 'Historical immutable notebook; never imported as executable pipeline',
    'N2V6-audited-legacy': 'Guided PE + regime-aware gate/guard/routing; B2/B3 pending',
    'N2V6-stackLR-independent': 'Independent 2D + 27D stack_lr; B2/B3 pending',
    'N2V6-stackLR-guided': 'Guided PE + stack_lr; B2/B3 pending',
}
HPARAMS = {
    'SS6': dict(lr=0.00250824550112021, weight_decay=0.0003057821408059244,
                batch_size=16, optimizer='AdamW', dropout=0.28413019454483807,
                branch_lr_multiplier=1.1455787804074402, gate_C=0.25),
    'DilatedTCN-ResNet18': dict(lr=0.00025, weight_decay=0.00010706265898844586,
                batch_size=32, optimizer='Adam', dropout=0.35,
                branch_lr_multiplier=1.5, gate_C=0.5),
}

@dataclass(frozen=True)
class CFG:
    pulse_root: str = ''
    scalo_root: str = ''
    out_dir: str = ''
    reuse_training_run: str = ''
    val_snrs: str = '15,5'
    backbones: str = 'SS6,DilatedTCN-ResNet18'
    branches: str = '1d,2d-independent,2d-guided'
    train_seeds: str = '1001,1002,1003'
    split_seed: int = 20261021
    device: str = 'auto'
    deterministic: bool = True
    amp: bool = True
    grad_clip: float = 5.0
    training_protocol: str = 'TIM2026_COMPOSITE_RF'
    chunk_size: int = 32
    stage: str = 'audit'
    regime: str = 'R1'
    snr_set: str = 'primary'
    snr_def: str = 'window'
    gate_engine: str = 'stack_lr'
    stem_policy: str = 'raise'
    quick: bool = False
    selftest: bool = False
    reset: bool = False
    confirm_reset: bool = False
    break_lock: bool = False
    fs: float = 200e6
    length: int = 1280
    image_size: int = 224
    time_rtol: float = 1e-5
    time_atol: float = 1e-12
    lock_stale_s: float = 1800.0
    heartbeat_s: float = 30.0
    roi_fraction: float = 0.1
    roi_min_samples: int = 64
    wavelet: str = 'cmor1.5-1.0'
    frequency_min: float = 1e6
    frequency_max: float = 16.5e6
    n_scales: int = 200
    log_gain: float = 200.0
    intermediate_size: int = 300
    colormap: str = 'inferno'
    render_candidates: tuple = (160.0, 200.0, 240.0)
    mae_median_max: float = 3.0
    mae_p95_max: float = 8.0
    pearson_median_min: float = 0.98
    near_corr_min: float = 0.99
    near_max_lag: int = 64
    near_min_overlap: float = 0.9
    phash_hamming_max: int = 6
    seeds: tuple = (1001, 1002, 1003)
    oof_folds: int = 4
    max_epochs: int = 60
    patience: int = 10
    rho0: float = 0.5
    rho_grid: tuple = (0.35, 0.5, 0.8, 1.0)
    primary_snrs: tuple = (20.0, 15.0, 10.0, 5.0)
    extended_snrs: tuple = (12.0, 7.0, 3.0, 0.0, -3.0)
    oof_snrs: tuple = (15.0, 5.0)
    r2_aug_prob: float = 0.35
    val_noise_reps: int = 3
    test_noise_reps: int = 1
    sensitivity_noise_reps: int = 3
    # B3 diagnostic schema only: no F12 calculation or automatic fallback.
    f12: dict = field(default_factory=lambda: {
        'status': 'pending_B3_definition', 'nll_abs_warning': 0.05,
        'ece15_abs_warning': 0.02, 'temperature_ratio_range': [0.8, 1.25],
        'automatic_inference_switch': False})

NOISE_CONFIG = {
    'rf_filter_order': 4, 'rf_band_hz': [1.5e6, 25e6],
    'carrier_count': [2, 3], 'carrier_hz': [3e6, 16e6],
    'carrier_amplitude': [0.5, 1.0], 'burst_count': [1, 2],
    'burst_start_fraction': [0.08, 0.82], 'burst_hz': [4e6, 14e6],
    'burst_tau_s': [0.15e-6, 0.55e-6], 'burst_amplitude': [0.6, 1.2],
    'mix_amplitudes': [0.40, 0.25, 0.25, 0.20],
    'donor_shift_margin': 64, 'donor_flip_probability': 0.5,
}
IMAGE_METRIC_CONFIG = {'luminance_weights': [0.299, 0.587, 0.114], 'lut_levels': 256, 'pixel_max': 255}
NUMERICAL_POLICY = {'zero_power': 1e-24, 'snr_tolerance_db': 0.01,
                    'ssim_window': 7, 'ssim_data_range': 255,
                    'phash_size': 32, 'phash_low_size': 8}
PROTOCOLS = ('TIM2026_COMPOSITE_RF', 'EMPIRICAL_NOTPD_MIX')
IMPLEMENTED_STAGES = ('audit','train')
DATA_SCOPE = {
    'status': 'WAIVED_BY_PROJECT_OWNER',
    'authority': 'Project owner instruction, 2026-11-02',
    'reason': 'TIM 2026 is inherited lab-standardized data; preserve all samples, labels, augmentation and splits unchanged.',
    'waived_items': ['dataset_quality', 'measurement_origin', 'augmentation_validity',
                     'split_design', 'cross_split_exact_duplicate', 'cross_split_near_duplicate',
                     'stem_collision', 'cross_split_group_overlap', 'image_duplicate_screening'],
    'retained': ['MAT_PNG_technical_mapping', 'shape_dtype_finite_time_compatibility',
                 'CWT_clean_noisy_compatibility', 'synthetic_noise_correctness',
                 'TestGuard', 'artifact_integrity'],
}

AUDIT_PURPOSES = frozenset(('validate', 'hash', 'domain_audit', 'snr_audit'))


def constants_registry(cfg: CFG) -> list[dict]:
    """Registry for scientific/config defaults; source L includes newly approved manual rules.
    Structural/IO settings have explicit non-applicable sensitivity, not fictitious sweeps.
    """
    rows = []
    excluded = {'pulse_root', 'scalo_root', 'out_dir', 'stage', 'selftest', 'quick',
                'reset', 'confirm_reset', 'break_lock'}
    tunable = {'roi_fraction', 'log_gain', 'rho0', 'lr', 'weight_decay', 'dropout',
               'branch_lr_multiplier', 'gate_C', 'r2_aug_prob'}
    for scope, values in [('CFG', asdict(cfg)), ('NOISE', NOISE_CONFIG),
                          ('NUMERICAL', NUMERICAL_POLICY), ('IMAGE_METRIC', IMAGE_METRIC_CONFIG), ('EXPECTED', EXPECTED),
                          ('SS6', HPARAMS['SS6']), ('DilatedTCN-ResNet18', HPARAMS['DilatedTCN-ResNet18'])]:
        for key, val in values.items():
            if key in excluded:
                continue
            rows.append({'name': f'{scope}.{key}', 'value': json.dumps(val), 'source': 'L',
                         'origin': ('Notebook Cell 6; original tuning provenance unknown'
                                    if scope in HPARAMS else 'Notebook / approved B1 specification; manual'),
                         'sensitivity': ('pending Val +/-20% in B3' if key in tunable or scope == 'NOISE'
                                         else 'N/A structural, protocol, integrity or numerical setting; no automatic perturbation')})
    rows.append({'name': 'CLASSES', 'value': json.dumps(CLASSES), 'source': 'L',
                 'origin': 'Notebook labels; verified against folders at runtime',
                 'sensitivity': 'N/A label definition'})
    return rows

# %% Dependencies, identities, atomic persistence
class AuditError(RuntimeError):
    """Invalid data or protocol; never silently repaired."""

class AccessDenied(AuditError):
    """Access rejected by the pipeline access layer."""

class CorruptArtifact(AuditError):
    """Quarantined artifact must be recomputed, not treated as completed."""


def require(name: str):
    try:
        return importlib.import_module(name)
    except (ImportError, OSError) as exc:
        raise AuditError(f'Missing/unusable dependency {name}; install the declared dependency; no fallback') from exc


def canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(',', ':')).encode('utf-8')


def digest(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj)).hexdigest()


def byte_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# Historical identifier embedded in the released cache contract.
RENDERER_SOURCE_SHA256 = "c4903aa8c441e887a27fe983bcd71d619fd56c1437fac6b041daecaa28e39ca4"


def code_hash() -> str:
    return byte_hash(Path(__file__).read_bytes())


def atomic_bytes(path: Path, data: bytes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise AccessDenied(f'Refuse symlink output: {path}')
    fd, tmp = tempfile.mkstemp(prefix=path.name + '.tmp.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        dirfd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dirfd)
        finally:
            os.close(dirfd)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_json(path: Path, obj: Any):
    atomic_bytes(path, canonical_json(obj))


def csv_bytes(rows: list[dict], columns=None) -> bytes:
    if not columns:
        columns = list(dict.fromkeys(k for row in rows for k in row))
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode('utf-8')


def read_json_strict(path: Path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise CorruptArtifact(f'Cannot read JSON {path}: {exc}') from exc


def inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def reject_symlink_chain(path: Path):
    for part in (path, *path.parents):
        if part.is_symlink():
            raise AccessDenied(f'Symlink path rejected: {path}')


def resolved_root(value: str) -> Path:
    if not value:
        raise AuditError('Explicit root path required')
    p = Path(value).expanduser().absolute()
    reject_symlink_chain(p)
    return p.resolve()


def prepare_output(path: str) -> Path:
    p = resolved_root(path)
    if p in (Path('/'), Path.home(), Path.cwd()):
        raise AccessDenied('Use a dedicated output subdirectory, not root/home/cwd')
    p.mkdir(parents=True, exist_ok=True)
    marker = p / 'B1_RUN_OWNER.json'
    if marker.exists():
        data = read_json_strict(marker)
        if data != {'owner': 'BENCH10_B1', 'path': str(p)}:
            raise AccessDenied('Output ownership marker mismatch')
    else:
        if any(p.iterdir()):
            raise AccessDenied('Output must be empty or owned by this B1 script')
        atomic_json(marker, {'owner': 'BENCH10_B1', 'path': str(p)})
    return p


class RunLock:
    """Atomic exclusive-create lock + heartbeat. Stale locks require explicit takeover.
    break-lock is an explicit operator action; displaced owners fail at next check.
    Shared network filesystem atomicity is dependent on the filesystem implementation.
    """
    def __init__(self, root: Path, stale_s=1800., heartbeat_s=30., break_lock=False):
        self.root, self.path = Path(root), Path(root) / 'RUN.lock'
        self.stale_s, self.interval, self.break_lock = stale_s, heartbeat_s, break_lock
        self.token = uuid.uuid4().hex
        self.stop = threading.Event()
        self.thread = None
        self.error = None

    def payload(self):
        return {'token': self.token, 'pid': os.getpid(), 'host': socket.gethostname(),
                'heartbeat': time.time()}

    def __enter__(self):
        if self.path.exists():
            old = read_json_strict(self.path)
            age = time.time() - max(float(old['heartbeat']), self.path.stat().st_mtime)
            if not self.break_lock:
                raise AuditError(f'Run locked; stale={age > self.stale_s}, age={age:.1f}s. Explicit --break-lock required')
            # No automatic silent stale takeover; preserve evidence of old owner.
            os.replace(self.path, self.root / f'RUN.lock.displaced.{uuid.uuid4().hex}')
        fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, 'wb') as f:
            f.write(canonical_json(self.payload())); f.flush(); os.fsync(f.fileno())
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)
        self.thread.start()
        return self

    def check(self):
        if self.error:
            raise AuditError(f'Lock heartbeat failed: {self.error}')
        if read_json_strict(self.path).get('token') != self.token:
            raise AccessDenied('Lock ownership lost; stop this process')

    def _heartbeat(self):
        while not self.stop.wait(self.interval):
            try:
                self.check()
                # Touch only the inode opened under our identity; do not overwrite new owner.
                with self.path.open('r+b') as f:
                    if json.loads(f.read()).get('token') != self.token:
                        raise AccessDenied('Lock replaced')
                    os.utime(f.fileno(), None)
                # mtime is used in addition to the initial timestamp for stale detection.
            except Exception as exc:
                self.error = str(exc)
                self.stop.set()

    def __exit__(self, exc_type, exc, tb):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=2.)
        if self.path.exists() and read_json_strict(self.path).get('token') == self.token:
            self.path.unlink()


def safe_reset(root: Path, confirmed: bool, lock: RunLock):
    if not confirmed:
        raise AccessDenied('--reset requires --confirm-reset; only this owned run may be cleared')
    lock.check()
    root = root.resolve()
    if read_json_strict(root / 'B1_RUN_OWNER.json') != {'owner': 'BENCH10_B1', 'path': str(root)}:
        raise AccessDenied('Reset ownership mismatch')
    entries = list(root.iterdir())
    # Refuse symlinks anywhere, before deleting anything.
    for p in root.rglob('*'):
        if p.is_symlink():
            raise AccessDenied(f'Reset refuses symlink: {p}')
    for p in entries:
        if p.name not in ('B1_RUN_OWNER.json', 'RUN.lock'):
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()

# %% Pipeline access control (not an OS sandbox)
# %% B1.1 typed S0 products and bounded-memory transactional chunks
# Internal capability is an API discipline, not a boundary against arbitrary Python code.
_S0_CAPABILITY = object()
DOMAIN_COLUMNS = ('sample_id','split','label','mae','pearson','ssim','synthetic','renderer_sha256')
SNR_COLUMNS = ('sample_id','split','partition','label','protocol','noise_rep','snr_db','snr_def',
    'condition_id','noise_config_sha256','donor_id','bank_sha256','donor_group','donor_hash',
    'shift','sign','unit_noise_sha256','scale','measured_snr','noisy_cwt_checked','noisy_cwt_sha256',
    'snr_window','snr_pulse','conversion_db','conversion_residual','signal_window','signal_pulse',
    'noise_window','noise_pulse','roi_start','roi_stop','synthetic')
S0_SCHEMAS = {'s0_domain_v1':DOMAIN_COLUMNS, 's0_snr_v1':SNR_COLUMNS}


def audit_config_digest(cfg):
    values=asdict(cfg)
    for k in ('reset','confirm_reset','break_lock','selftest'):
        values.pop(k,None)
    if cfg.quick:
        values['pulse_root']='SYNTHETIC_PULSES';values['scalo_root']='SYNTHETIC_SCALOGRAMS'
    return digest(values)


def file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def atomic_csv_stream(path, rows, columns):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    reject_symlink_chain(path.absolute())
    fd,tmp=tempfile.mkstemp(prefix=path.name+'.tmp.',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=columns);w.writeheader()
            for row in rows:
                w.writerow(row)
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
        fd=os.open(path.parent,os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def validate_s0(obj, schema, dependencies):
    if schema not in S0_SCHEMAS or not isinstance(obj,dict):
        raise AccessDenied('Unknown S0 schema')
    if set(obj) != {'schema','dependencies','sample_ids','condition_id','row_count','rows'}:
        raise AccessDenied('S0 envelope schema mismatch')
    if obj['schema'] != schema or obj['dependencies'] != dependencies:
        raise AccessDenied('S0 dependency/schema mismatch')
    deps=obj['dependencies']
    if not isinstance(deps,dict) or not {'config','sources','noise_bank','renderer','condition_id','sample_ids','split'} <= set(deps):
        raise AccessDenied('S0 producer provenance missing')
    rows=obj['rows']; ids=obj['sample_ids']
    if not isinstance(rows,list) or not rows or len(rows)!=obj['row_count'] or len(rows)!=len(ids):
        raise AccessDenied('S0 row count mismatch')
    if ids!=deps['sample_ids'] or obj['condition_id']!=deps['condition_id']:
        raise AccessDenied('S0 condition/sample provenance mismatch')
    for row,sid in zip(rows,ids):
        if not isinstance(row,dict) or set(row)!=set(S0_SCHEMAS[schema]):
            raise AccessDenied('S0 row schema mismatch; arbitrary model payload prohibited')
        if row['sample_id']!=sid or row['split']!=deps['split'] or row['label'] not in CLASSES:
            raise AccessDenied('S0 sample/split/label mismatch')
        if any(isinstance(v,(list,dict,tuple)) for v in row.values()):
            raise AccessDenied('S0 accepts scalar fields only')
        if any(isinstance(v,float) and not math.isfinite(v) for v in row.values()):
            raise AccessDenied('Nonfinite S0 field')
        if schema=='s0_domain_v1':
            if row['renderer_sha256']!=deps['renderer'] or not 0<=row['mae']<=255:
                raise AccessDenied('Invalid domain row')
        else:
            if row['protocol'] not in PROTOCOLS or row['snr_def'] not in ('window','pulse'):
                raise AccessDenied('Invalid SNR row')
            expected=condition(row['protocol'],row['snr_db'],row['noise_rep'])['condition_id']+':'+row['snr_def']
            if row['condition_id']!=obj['condition_id'] or expected!=row['condition_id']:
                raise AccessDenied('SNR fields do not match condition ID')
            if row['protocol']==PROTOCOLS[1] and row['bank_sha256']!=deps['noise_bank']:
                raise AccessDenied('SNR donor bank provenance mismatch')


class ChunkRows:
    """Reiterable, validated stream; only one result chunk is held at a time."""
    def __init__(self,store,schema,purpose):
        self.store,self.schema,self.purpose=store,schema,purpose
        self.entries=[];self.columns=S0_SCHEMAS[schema]

    def __iter__(self):
        for name,deps,count in self.entries:
            obj=self.store.get(name,self.purpose,deps)
            validate_s0(obj,self.schema,deps)
            if len(obj['rows'])!=count:
                raise CorruptArtifact('Chunk count changed')
            yield from obj['rows']

    def __len__(self):
        return sum(x[2] for x in self.entries)

    def add(self,deps,compute):
        name='chunks/'+self.schema+'/'+digest(deps)+'.json'
        obj=None
        if self.store.path(name).exists():
            try:
                obj=self.store.get(name,self.purpose,deps)
                validate_s0(obj,self.schema,deps)
            except (CorruptArtifact,AccessDenied) as exc:
                # Fixed expected S0 location only: never treat arbitrary denied artifacts as valid.
                warnings.warn('Recomputing invalid S0 chunk: '+str(exc))
        if obj is None:
            hook=getattr(self.store,'chunk_hook',None)
            if hook:
                hook('before_compute',name)
            rows=compute()
            obj={'schema':self.schema,'dependencies':deps,'sample_ids':deps['sample_ids'],
                 'condition_id':deps['condition_id'],'row_count':len(rows),'rows':rows}
            validate_s0(obj,self.schema,deps)
            self.store.put(name,obj,'json',[deps['split']],deps,
                           _capability=_S0_CAPABILITY,artifact_class=self.schema)
            if hook:
                hook('after_commit',name)
        self.entries.append((name,deps,obj['row_count']))


def domain_chunks(dataset,cfg,store,df,condition_id):
    result=ChunkRows(store,'s0_domain_v1','domain_audit')
    renderer=digest(renderer_manifest(cfg))
    for split in df.split.unique():
        subset=df[df.split==split]
        for start in range(0,len(subset),cfg.chunk_size):
            part=subset.iloc[start:start+cfg.chunk_size]
            deps={'config':audit_config_digest(cfg),'sources':part[['sample_id','mat_sha256','png_sha256']].to_dict('records'),
                  'noise_bank':'not_applicable','renderer':renderer,'condition_id':condition_id,
                  'sample_ids':list(part.sample_id),'split':split}
            def compute(part=part):
                rows=[]
                for row in part.itertuples():
                    sample=dataset.read(row.sample_id,'domain_audit')
                    rows.append({'sample_id':row.sample_id,'split':row.split,'label':row.label,
                        **image_metrics(sample['image'],render_scalogram(sample['voltage'],cfg)),
                        'synthetic':cfg.quick,'renderer_sha256':renderer})
                return rows
            result.add(deps,compute)
    return result


class TestGuard:
    def __init__(self, pulse_root: Path, scalo_root: Path, out: Path, quick=False):
        self.roots = (pulse_root.resolve(), scalo_root.resolve())
        self.out = out.resolve()
        self.quick = quick
        self.phase = 'AUDIT_ONLY'
        self._freeze = None
        self.ledger = self.out / 'TEST_ACCESS_LEDGER.csv'
        self.journal = self.out / 'TEST_ACCESS_JOURNAL'
        reject_symlink_chain(self.journal.absolute())
        if not self.journal.exists() and self.ledger.exists():
            old=list(csv.DictReader(io.StringIO(self.ledger.read_text())))
            if old:
                raise AuditError('Legacy ledger retained; use a new B1.1 output directory')
        self.journal.mkdir(parents=True, exist_ok=True)
        # Recovery validates every committed record. Temporary files are not commits.
        self._ids = {r['event_id'] for r in self.iter_events()}
        if not self.ledger.exists():
            self._flush()

    def iter_events(self):
        seen = set()
        for p in sorted(self.journal.glob('*.json')):
            reject_symlink_chain(p.absolute())
            record = read_json_strict(p)
            event = record.get('event', {})
            eid = event.get('event_id')
            if not eid or p.stem != eid or eid in seen or record.get('sha256') != digest(event):
                raise CorruptArtifact('Invalid committed Test journal event')
            seen.add(eid)
            yield event

    def _flush(self):
        # CSV is a derived export, never the authoritative journal.
        atomic_csv_stream(self.ledger, self.iter_events(),
                          ['event_id','time','phase','purpose','path','split','allowed','reason','provenance'])

    def _log(self, path, split, purpose, allowed, reason, provenance, event_id=None):
        eid = event_id or uuid.uuid4().hex
        if not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}', eid):
            raise AuditError('Invalid journal event ID')
        payload = dict(phase=self.phase, purpose=purpose, path=str(path), split=split,
                       allowed=allowed, reason=reason, provenance=json.dumps(provenance,sort_keys=True))
        target = self.journal / (eid + '.json')
        if target.exists():
            record=read_json_strict(target); old=record.get('event',{})
            if record.get('sha256')!=digest(old) or any(old.get(k)!=v for k,v in payload.items()):
                raise CorruptArtifact('Conflicting/reused journal event ID')
            return eid
        event=dict(event_id=eid,time=time.time(),**payload)
        atomic_json(target,{'event':event,'sha256':digest(event)})
        self._ids.add(eid)
        return eid

    def identify(self, path: Path) -> str | None:
        for root in self.roots:
            if inside(path, root):
                parts = path.relative_to(root).parts
                return parts[0] if parts and parts[0] in ('train','val','test') else None
        return None

    @contextlib.contextmanager
    def context(self, phase):
        if phase not in ('AUDIT_ONLY', 'TRAIN', 'SELECT', 'EVAL'):
            raise AccessDenied(f'Unknown phase: {phase}')
        old = self.phase
        self.phase = phase
        try:
            yield self
        finally:
            self.phase = old

    def authorize(self, path: Path, purpose: str, provenance: dict | None = None, *, _capability=None):
        raw = Path(path).absolute()
        p = raw.resolve()
        split = self.identify(p)
        prov = dict(provenance or {})
        artifact = inside(p, self.out)
        declared = prov.get('splits', [])
        if not isinstance(declared, list):
            raise AccessDenied('Artifact splits must be a list')
        is_test = split == 'test' or 'test' in declared
        reason = ''
        if not any(inside(p, root) for root in self.roots) and not artifact:
            reason = 'outside configured data/artifact roots'
        elif any(x.is_symlink() for x in (raw, *raw.parents)):
            reason = 'symlink access refused'
        elif artifact and not declared:
            reason = 'artifact has no split provenance'
        elif not artifact and split is None:
            reason = 'source path has no recognized split'
        elif not artifact and p.suffix.lower() not in ('.mat','.png'):
            reason = 'S0 raw source must be MAT measurement or PNG, not a model artifact'
        elif is_test and self.quick:
            reason = 'quick mode never reads Test'
        elif is_test and artifact and (_capability is not _S0_CAPABILITY or
                prov.get('artifact_class') not in S0_SCHEMAS or prov.get('kind') != 'json'):
            reason = 'Test artifact is not an approved schema-validated S0 product'
        elif is_test:
            permitted = ((self.phase == 'AUDIT_ONLY' and purpose in AUDIT_PURPOSES)
                         or (self.phase == 'EVAL' and self._freeze is not None
                             and purpose in ('inference','evaluate')))
            if not permitted:
                reason = 'Test access requires approved audit purpose or verified freeze'
        elif self.phase == 'AUDIT_ONLY' and purpose not in AUDIT_PURPOSES and purpose != 'renderer_select':
            reason = 'audit phase cannot train or infer'
        if is_test or (artifact and reason):
            self._log(p, split or ','.join(declared), purpose, not reason, reason or 'approved', prov)
        if reason:
            raise AccessDenied(f'{reason}: {p}')
        return p

    def read_source(self, path, purpose):
        p = self.authorize(Path(path), purpose, {'kind':'source', 'path':str(Path(path).resolve())})
        data = p.read_bytes()
        if self.identify(p) == 'test':
            self._log(p, 'test', purpose, True, 'read completed', {'sha256':byte_hash(data), 'bytes':len(data)})
        return data

    def require_inference(self, split):
        if split == 'test':
            self.authorize(self.roots[0] / 'test', 'inference', {'splits':['test']})

    def accept_freeze(self, manifest, expected_signature):
        # B1 deliberately cannot issue a scientific freeze. B3 will implement verification.
        raise AccessDenied('Freeze verification and issuance belong to B3; unavailable in B1')


class ArtifactStore:
    """All cached scientific data read through integrity + provenance checks.
    Two-file commit: data then metadata; interrupted writes are invalidated on read.
    .pt uses weights_only=True; arbitrary pickle execution is forbidden.
    """
    def __init__(self, root: Path, signature: str, guard: TestGuard, lock=None):
        self.root, self.signature, self.guard, self.lock = root.resolve(), signature, guard, lock

    def path(self, name):
        p = self.root / name
        reject_symlink_chain(p.absolute())
        p = p.resolve()
        if not inside(p, self.root) or p == self.root:
            raise AccessDenied('Artifact escaped output root')
        return p

    def put(self, name, obj, kind, splits, dependencies=None, *, _capability=None, artifact_class='unclassified'):
        if self.lock:
            self.lock.check()
        p = self.path(name)
        if not splits or not set(splits) <= {'train','val','test','synthetic'}:
            raise AuditError('Explicit artifact split provenance required')
        if artifact_class != 'unclassified':
            if _capability is not _S0_CAPABILITY or kind != 'json':
                raise AccessDenied('Only registered S0 producer may declare an S0 artifact')
            validate_s0(obj, artifact_class, dependencies)
        if kind == 'json':
            blob = canonical_json(obj)
        elif kind == 'csv':
            if isinstance(obj, ChunkRows):
                atomic_csv_stream(p, obj, obj.columns)
                meta={'sha256':file_hash(p),'run_signature':self.signature,'kind':kind,
                      'splits':sorted(set(splits)),'dependencies':dependencies or {},
                      'artifact_class':'unclassified','synthetic':self.guard.quick}
                atomic_json(Path(str(p)+'.integrity.json'),meta)
                return meta
            blob = csv_bytes(obj)
        elif kind == 'npz':
            np = require('numpy'); stream = io.BytesIO()
            if any(np.asarray(v).dtype.hasobject for v in obj.values()):
                raise AuditError('Object arrays forbidden')
            np.savez_compressed(stream, **obj); blob = stream.getvalue()
        elif kind == 'pt':
            torch = require('torch'); stream = io.BytesIO(); torch.save(obj, stream); blob = stream.getvalue()
        else:
            raise AuditError(f'Unsupported format: {kind}')
        meta = {'sha256':byte_hash(blob), 'run_signature':self.signature,
                'kind':kind, 'splits':sorted(set(splits)), 'dependencies':dependencies or {},
                'synthetic':self.guard.quick, 'artifact_class':artifact_class}
        atomic_bytes(p, blob)
        atomic_json(Path(str(p)+'.integrity.json'), meta)
        return meta

    def get(self, name, purpose, dependencies=None):
        p = self.path(name)
        mp = Path(str(p)+'.integrity.json')
        # Direct Test paths are denied before cache decoding; renamed caches rely on provenance.
        try:
            meta = read_json_strict(mp)
            if meta.get('run_signature') != self.signature:
                raise AccessDenied('Artifact from different run/config/data provenance')
            if dependencies is not None and meta.get('dependencies') != dependencies:
                raise AccessDenied('Artifact dependency signature mismatch')
            approved = meta.get('artifact_class') in S0_SCHEMAS and meta.get('kind')=='json'
            self.guard.authorize(p, purpose, meta, _capability=_S0_CAPABILITY if approved else None)
            data = p.read_bytes()
            if byte_hash(data) != meta['sha256']:
                raise ValueError('content hash mismatch')
            if meta['kind'] == 'json':
                obj=json.loads(data)
                if approved:
                    validate_s0(obj, meta['artifact_class'], meta.get('dependencies'))
                return obj
            if meta['kind'] == 'csv':
                return list(csv.DictReader(io.StringIO(data.decode('utf-8'))))
            if meta['kind'] == 'npz':
                np = require('numpy')
                with np.load(io.BytesIO(data), allow_pickle=False) as z:
                    return {k:z[k].copy() for k in z.files}
            if meta['kind'] == 'pt':
                return require('torch').load(io.BytesIO(data), map_location='cpu', weights_only=True)
            raise ValueError('unknown artifact kind')
        except AccessDenied:
            raise
        except Exception as exc:
            tag = '.corrupt.' + uuid.uuid4().hex
            for q in (p, mp):
                if q.exists():
                    os.replace(q, Path(str(q)+tag))
            raise CorruptArtifact(f'Quarantined {name}; explicitly recompute: {exc}') from exc

    def event(self, stage, detail):
        name = 'PROGRESS_LEDGER.json'
        if self.path(name).exists():
            ledger = self.get(name, 'validate')
        else:
            ledger = {'events': []}
        ledger['events'].append({'time':time.time(), 'stage':stage, 'detail':detail})
        self.put(name, ledger, 'json', ['synthetic' if self.guard.quick else 'train'])

# %% Strict source validation and groups

def normalize_stem(stem: str) -> str:
    out = str(stem)
    while True:
        new = re.sub(r'(?i)_aug(?:ment(?:ed)?)?(?:[_-]?\d+)?$', '', out)
        if new == out:
            break
        out = new
    if not out:
        raise AuditError(f'Empty normalized stem: {stem}')
    return out


def load_waveform(data: bytes, cfg: CFG):
    np, sio = require('numpy'), require('scipy.io')
    try:
        m = sio.loadmat(io.BytesIO(data))
    except Exception as exc:
        raise AuditError(f'MAT unreadable/unsupported (v7.3 requires explicit conversion): {exc}') from exc
    pairs = [('Trace_3_VOLT','Time_s'), ('Voltage','Time')]
    found = [p for p in pairs if p[0] in m]
    if len(found) != 1 or found[0][1] not in m:
        raise AuditError('Exactly one recognized voltage/time pair is required')
    vk, tk = found[0]
    v, t = np.asarray(m[vk]), np.asarray(m[tk])
    for a in (v, t):
        if a.ndim > 2 or (a.ndim == 2 and min(a.shape) != 1) or np.iscomplexobj(a):
            raise AuditError('Voltage/Time must be real vectors')
    v, t = v.astype(np.float64).ravel(), t.astype(np.float64).ravel()
    if len(v) != cfg.length or len(t) != cfg.length:
        raise AuditError(f'Length must be {cfg.length}; resampling is forbidden')
    if not np.isfinite(v).all() or not np.isfinite(t).all():
        raise AuditError('NaN/Inf in measured data; no nan_to_num repair')
    dt = np.diff(t)
    if not np.all(dt > 0) or not np.allclose(dt, 1/cfg.fs, rtol=cfg.time_rtol, atol=cfg.time_atol):
        raise AuditError('Time must be increasing, uniformly sampled at declared Fs')
    return v, t


def load_png(data: bytes, cfg: CFG):
    image, np = require('PIL.Image'), require('numpy')
    try:
        with image.open(io.BytesIO(data)) as im:
            if im.format != 'PNG' or im.mode != 'RGB' or im.size != (cfg.image_size, cfg.image_size):
                raise AuditError('Expected original PNG RGB 224x224; no conversion/resize')
            return np.asarray(im).copy()
    except AuditError:
        raise
    except Exception as exc:
        raise AuditError(f'Invalid PNG: {exc}') from exc


def waveform_hash(v):
    return byte_hash(require('numpy').asarray(v, dtype='<f8').tobytes())


def group_keys_from_df(df):
    """Split-local donor bookkeeping; not a dataset provenance assertion."""
    return [digest([r.split, r.label, normalize_stem(r.stem)]) for r in df.itertuples()]


class SealedSplit:
    def __init__(self, df, guard: TestGuard, cfg: CFG):
        self._df, self.guard, self.cfg = df.copy(), guard, cfg

    def read(self, sample_id, purpose='inference'):
        matches = self._df[self._df.sample_id == sample_id]
        if len(matches) != 1:
            raise AuditError('Unknown/nonunique sample_id')
        row = matches.iloc[0]
        v,t = load_waveform(self.guard.read_source(Path(row.pulse_path), purpose), self.cfg)
        rgb = load_png(self.guard.read_source(Path(row.scalogram_path), purpose), self.cfg)
        return {'voltage':v, 'time':t, 'image':rgb, 'label':row.label,
                'sample_id':sample_id, 'group_key':row.group_key}

    def metadata(self, purpose='validate'):
        for row in self._df.itertuples():
            self.guard.authorize(Path(row.pulse_path), purpose, {'kind':'metadata'})
        return self._df.copy()


def load_dataset(cfg: CFG, guard: TestGuard, splits=None):
    pd = require('pandas')
    roots = (resolved_root(cfg.pulse_root), resolved_root(cfg.scalo_root))
    splits = splits if splits is not None else (('train','val') if cfg.quick else ('train','val','test'))
    rows = []
    for split in splits:
        for root in roots:
            base = root/split
            if not base.is_dir():
                raise AuditError(f'Missing split directory: {base}')
            actual = {x.name for x in base.iterdir() if x.is_dir()}
            if actual != set(CLASSES):
                raise AuditError(f'Label folders mismatch in {base}: {sorted(actual)}')
        for ci,label in enumerate(CLASSES):
            a,b = roots[0]/split/label, roots[1]/split/label
            mats = sorted(a.iterdir()); pngs = sorted(b.iterdir())
            if any(p.suffix.lower() != '.mat' or not p.is_file() for p in mats):
                raise AuditError(f'Unexpected file in pulse folder {a}')
            if any(p.suffix.lower() != '.png' or not p.is_file() for p in pngs):
                raise AuditError(f'Unexpected file in image folder {b}')
            ma,im = {p.stem:p for p in mats}, {p.stem:p for p in pngs}
            if len(ma)!=len(mats) or len(im)!=len(pngs) or ma.keys()!=im.keys():
                raise AuditError(f'MAT/PNG mapping not one-to-one: {split}/{label}')
            if not mats or (not cfg.quick and len(mats)!=EXPECTED[split][ci]):
                raise AuditError(f'Count mismatch {split}/{label}: {len(mats)}')
            for stem,p in ma.items():
                raw = guard.read_source(p,'validate'); picture = guard.read_source(im[stem],'validate')
                v,t = load_waveform(raw,cfg); load_png(picture,cfg)
                rows.append({'sample_id':f'{split}/{label}/{stem}', 'split':split, 'label':label,
                             'label_index':ci, 'stem':stem, 'normalized_stem':normalize_stem(stem),
                             'pulse_path':str(p.resolve()), 'scalogram_path':str(im[stem].resolve()),
                             'waveform_sha256':waveform_hash(v), 'mat_sha256':byte_hash(raw),
                             'png_sha256':byte_hash(picture),
                             'length':len(v), 'resampled':False, 'synthetic':cfg.quick})
    df = pd.DataFrame(rows)
    # Operational donor grouping only; never infer cross-split provenance or remove samples.
    df['group_key'] = group_keys_from_df(df)
    return SealedSplit(df,guard,cfg)


def audit_cross_split_leakage(dataset: SealedSplit, cfg: CFG):
    """Explicitly waived; no dataset metadata or bytes are accessed."""
    return dict(DATA_SCOPE)

# %% Renderer: one explicitly required backend, no alternate implementation

def renderer_manifest(cfg: CFG):
    modules=('numpy','scipy','pywt','cv2','PIL','matplotlib','skimage')
    versions={n:str(getattr(require(n),'__version__','unknown')) for n in modules}
    require('cv2').setNumThreads(0)
    fields=('fs','length','image_size','wavelet','frequency_min','frequency_max','n_scales',
            'log_gain','intermediate_size','colormap')
    distributions={n:importlib.metadata.version(n) for n in ('numpy','scipy','PyWavelets','opencv-python-headless','Pillow','matplotlib','scikit-image')}
    return {'distribution_versions':distributions,'backend':'pywt.cwt + scipy.interp1d + cv2.LINEAR/AREA + matplotlib LUT',
            'versions':versions,'parameters':{k:getattr(cfg,k) for k in fields},
            'dtype':'float64 CWT -> uint8 RGB','normalization':'per-image log1p then min-max',
            'implementation_sha256':RENDERER_SOURCE_SHA256}


def render_scalogram(voltage,cfg: CFG):
    np,pywt,cv2 = require('numpy'),require('pywt'),require('cv2')
    interp=require('scipy.interpolate').interp1d
    mpl=require('matplotlib'); cv2.setNumThreads(0)
    v=np.asarray(voltage,dtype=np.float64)
    if v.shape!=(cfg.length,) or not np.isfinite(v).all():
        raise AuditError('Renderer needs finite waveform of declared length')
    cf=float(pywt.central_frequency(cfg.wavelet))
    scales=np.logspace(np.log10(cf*cfg.fs/cfg.frequency_max),np.log10(cf*cfg.fs/cfg.frequency_min),cfg.n_scales)
    coeff,freq=pywt.cwt(v,scales,cfg.wavelet,sampling_period=1/cfg.fs)
    compressed=np.log1p(cfg.log_gain*np.abs(coeff)); lo,hi=compressed.min(),compressed.max()
    norm=(compressed-lo)/(hi-lo) if hi>lo else np.zeros_like(compressed)
    order=np.argsort(freq)
    grid=np.linspace(freq[order][0],freq[order][-1],cfg.intermediate_size)
    pixels=np.clip(interp(freq[order],norm[order],axis=0,kind='linear')(grid)[::-1],0,1)
    lut=(mpl.colormaps[cfg.colormap](np.linspace(0,1,256))[:,:3]*255).round().astype(np.uint8)
    rgb=lut[(pixels*255).round().astype(np.int32)]
    mid=cv2.resize(rgb,(cfg.intermediate_size,cfg.intermediate_size),interpolation=cv2.INTER_LINEAR)
    return cv2.resize(mid,(cfg.image_size,cfg.image_size),interpolation=cv2.INTER_AREA)


def image_metrics(a,b):
    np=require('numpy'); metrics=require('skimage.metrics')
    a,b=np.asarray(a),np.asarray(b)
    if a.shape!=b.shape or a.ndim!=3 or a.shape[2]!=3:
        raise AuditError('Domain metric image shape mismatch')
    af,bf=a.astype(float),b.astype(float)
    x=(af@np.array(IMAGE_METRIC_CONFIG['luminance_weights'])).ravel(); y=(bf@np.array(IMAGE_METRIC_CONFIG['luminance_weights'])).ravel()
    x-=x.mean();y-=y.mean();den=float(np.linalg.norm(x)*np.linalg.norm(y))
    # Undefined correlation is explicit, not fabricated as a perfect match.
    pearson=float(x@y/den) if den>NUMERICAL_POLICY['zero_power'] else None
    return {'mae':float(np.abs(af-bf).mean()), 'pearson':pearson,
            'ssim':float(metrics.structural_similarity(a,b,channel_axis=2,
                  data_range=NUMERICAL_POLICY['ssim_data_range'],win_size=NUMERICAL_POLICY['ssim_window']))}


def summarize_domain(rows,cfg):
    np=require('numpy');valid=[r['pearson'] for r in rows if r['pearson'] is not None]
    med=float(np.median([r['mae'] for r in rows]));p95=float(np.percentile([r['mae'] for r in rows],95))
    corr=float(np.median(valid)) if len(valid)==len(rows) else None
    return {'n':len(rows),'median_mae':med,'p95_mae':p95,'median_pearson':corr,
            'mean_ssim':float(np.mean([r['ssim'] for r in rows])),
            'pass':bool(med<=cfg.mae_median_max and p95<=cfg.mae_p95_max and corr is not None and corr>=cfg.pearson_median_min)}


def audit_scalogram_domain(dataset,cfg,store):
    df=dataset.metadata('domain_audit');candidate_scores=[]
    for gain in cfg.render_candidates:
        c=replace(cfg,log_gain=float(gain))
        rows=domain_chunks(dataset,c,store,df[df.split=='train'],'TRAIN_CANDIDATE:'+str(gain))
        score={'log_gain':gain,**summarize_domain(list(rows),c)}
        candidate_scores.append(score)
    winner=min(candidate_scores,key=lambda r:(not r['pass'],r['median_mae'],r['log_gain']))
    selected=replace(cfg,log_gain=float(winner['log_gain']));manifest=renderer_manifest(selected)
    rows=domain_chunks(dataset,selected,store,df,'FINAL_DOMAIN')
    summary=[];aggregates={}
    for r in rows:
        metrics={k:r[k] for k in ('mae','pearson','ssim')}
        for label in (r['label'],'ALL'):
            aggregates.setdefault((r['split'],label),[]).append(metrics)
    for split in df.split.unique():
        for label in (*CLASSES,'ALL'):
            summary.append({'split':split,'label':label,
                **summarize_domain(aggregates[(split,label)],selected),'synthetic':cfg.quick})
    dev_pass=all(r['pass'] for r in summary if r['split'] in ('train','val'))
    return rows,summary,{'CLEAN_IMAGE_SOURCE':'png' if dev_pass else 'rerender','renderer_manifest':manifest,
        'train_search':candidate_scores,'decision_splits':['train','val'],
        'test_used_for_selection':False,'Clean_PNG_sensitivity':'pending_B4'},selected

# %% Deterministic nested noise with donor provenance

def pulse_roi(v,cfg):
    np,signal=require('numpy'),require('scipy.signal')
    x=np.asarray(v,float)-np.median(v)
    if not np.isfinite(x).all() or float(np.mean(x*x))<=NUMERICAL_POLICY['zero_power']:
        raise AuditError('Undefined pulse ROI: zero/nonfinite signal')
    envelope=np.abs(signal.hilbert(x));peak=int(np.argmax(envelope));threshold=cfg.roi_fraction*float(envelope[peak])
    lo,hi=peak,peak+1
    while lo>0 and envelope[lo-1]>threshold:
        lo-=1
    while hi<len(x) and envelope[hi]>threshold:
        hi+=1
    if hi-lo<cfg.roi_min_samples:
        extra=cfg.roi_min_samples-(hi-lo);lo-=extra//2;hi+=extra-extra//2
        if lo<0:
            hi-=lo;lo=0
        if hi>len(x):
            lo-=hi-len(x);hi=len(x)
        lo=max(0,lo)
    return lo,hi


def powers(signal,noise,cfg):
    np=require('numpy');x=np.asarray(signal,float)-np.median(signal);n=np.asarray(noise,float)
    lo,hi=pulse_roi(signal,cfg)
    return {'signal_window':float(np.mean(x*x)),'signal_pulse':float(np.mean(x[lo:hi]**2)),
            'noise_window':float(np.mean(n*n)),'noise_pulse':float(np.mean(n[lo:hi]**2)),
            'roi_start':lo,'roi_stop':hi}


def measured_snr(signal,noise,cfg,definition):
    p=powers(signal,noise,cfg);a,b=p['signal_'+definition],p['noise_'+definition]
    if min(a,b)<=NUMERICAL_POLICY['zero_power']:
        raise AuditError('SNR undefined: zero signal/noise power')
    return 10*math.log10(a/b)


@dataclass(frozen=True)
class NoiseMember:
    sample_id: str
    split: str
    partition: str
    normalized_stem: str
    group_key: str
    waveform_sha256: str
    label: str
    voltage: Any = field(repr=False,compare=False)


class NoiseBank:
    def __init__(self,members):
        self.members=tuple(members)
        self._eligible_cache={}
        if len({x.sample_id for x in self.members})!=len(self.members):
            raise AuditError('Duplicate donor IDs')
        for x in self.members:
            if waveform_hash(x.voltage)!=x.waveform_sha256:
                raise AuditError('Donor waveform hash mismatch')
        self.signature=digest([{k:getattr(x,k) for k in ('sample_id','split','partition','normalized_stem','group_key','waveform_sha256','label')}
                               for x in sorted(self.members,key=lambda x:x.sample_id)])

    def eligible(self,target,cfg=None):
        cfg=cfg or CFG()
        key=digest({'target':{k:getattr(target,k) for k in ('sample_id','split','partition','normalized_stem','group_key','waveform_sha256')},
                    'threshold':cfg.near_corr_min,'lag':cfg.near_max_lag,'overlap':cfg.near_min_overlap})
        if key not in self._eligible_cache:
            candidates=[x for x in self.members if x.label=='notpd' and x.split==target.split
                        and x.partition==target.partition and x.sample_id!=target.sample_id
                        and x.normalized_stem!=target.normalized_stem and x.group_key!=target.group_key
                        and x.waveform_sha256!=target.waveform_sha256]
            self._eligible_cache[key]=tuple(sorted(candidates,key=lambda x:x.sample_id))
        return self._eligible_cache[key]


def unit_noise(target: NoiseMember,protocol: str,rep: int,cfg: CFG,bank: NoiseBank | None=None):
    np,signal=require('numpy'),require('scipy.signal')
    if protocol not in PROTOCOLS or not isinstance(rep,int) or rep<0:
        raise AuditError('Invalid protocol/noise_rep')
    seed=int.from_bytes(hashlib.sha256(canonical_json([target.sample_id,protocol,rep])).digest()[:8],'little')
    rng=np.random.default_rng(seed);n=cfg.length;t=np.arange(n)/cfg.fs
    provenance={'sample_id':target.sample_id,'protocol':protocol,'noise_rep':rep,
                'split':target.split,'partition':target.partition,'noise_config_sha256':digest(NOISE_CONFIG),
                'donor_id':None,'bank_sha256':None}
    def norm(a):
        power=float(np.mean(a*a))
        if power<=NUMERICAL_POLICY['zero_power'] or not np.isfinite(a).all():
            raise AuditError('Degenerate unit noise')
        return a/math.sqrt(power)
    def component_norm(a):
        std=float(np.std(a))
        if std<=math.sqrt(NUMERICAL_POLICY['zero_power']) or not np.isfinite(a).all():
            raise AuditError('Degenerate RF component')
        return a/std
    if protocol=='TIM2026_COMPOSITE_RF':
        c=NOISE_CONFIG
        sos=signal.butter(c['rf_filter_order'],c['rf_band_hz'],btype='bandpass',fs=cfg.fs,output='sos')
        band=component_norm(signal.sosfiltfilt(sos,rng.standard_normal(n)))
        carriers=np.zeros(n)
        for _ in range(int(rng.integers(c['carrier_count'][0],c['carrier_count'][1]+1))):
            carriers+=rng.uniform(*c['carrier_amplitude'])*np.cos(2*math.pi*rng.uniform(*c['carrier_hz'])*t+rng.uniform(0,2*math.pi))
        bursts=np.zeros(n)
        for _ in range(int(rng.integers(c['burst_count'][0],c['burst_count'][1]+1))):
            start=int(rng.integers(int(c['burst_start_fraction'][0]*n),int(c['burst_start_fraction'][1]*n)))
            dt=np.maximum(t-t[start],0);freq=rng.uniform(*c['burst_hz']);tau=rng.uniform(*c['burst_tau_s'])
            bursts+=rng.uniform(*c['burst_amplitude'])*np.exp(-dt/tau)*np.sin(2*math.pi*freq*dt)*(t>=t[start])
        parts=(band,component_norm(carriers),component_norm(bursts),component_norm(rng.standard_normal(n)))
        noise=sum(w*a for w,a in zip(c['mix_amplitudes'],parts));noise-=noise.mean()
    else:
        if bank is None:
            raise AuditError('Empirical protocol requires explicit bank')
        candidates=bank.eligible(target,cfg)
        if not candidates:
            raise AuditError('No eligible Not-PD donor; never substitute clean waveform')
        donor=candidates[int(rng.integers(len(candidates)))];margin=NOISE_CONFIG['donor_shift_margin']
        noise=np.asarray(donor.voltage,float).copy()
        if noise.shape!=(n,) or not np.isfinite(noise).all():
            raise AuditError('Invalid donor voltage')
        shift=int(rng.integers(margin,n-margin));sign=-1 if rng.random()<NOISE_CONFIG['donor_flip_probability'] else 1
        noise=sign*np.roll(noise,shift);noise-=np.median(noise)
        provenance.update(donor_id=donor.sample_id,donor_group=donor.group_key,donor_hash=donor.waveform_sha256,
                          shift=shift,sign=sign,bank_sha256=bank.signature)
    noise=norm(noise);provenance['unit_noise_sha256']=waveform_hash(noise)
    return noise,provenance


def inject_noise(target,protocol,snr_db,rep,cfg,bank=None,definition=None):
    np=require('numpy');definition=definition or cfg.snr_def
    if definition not in ('window','pulse') or not math.isfinite(float(snr_db)):
        raise AuditError('Invalid SNR definition/value')
    unit,provenance=unit_noise(target,protocol,rep,cfg,bank)
    p=powers(target.voltage,unit,cfg);ps,pn=p['signal_'+definition],p['noise_'+definition]
    if min(ps,pn)<=NUMERICAL_POLICY['zero_power']:
        raise AuditError('Cannot inject requested SNR with zero power')
    scale=math.sqrt(ps/pn*10**(-float(snr_db)/10));added=unit*scale
    noisy=np.asarray(target.voltage,float)+added
    # Measure actual floating-point difference, not just the intended noise.
    actual=noisy-target.voltage
    measured=measured_snr(target.voltage,actual,cfg,definition)
    if abs(measured-float(snr_db))>=NUMERICAL_POLICY['snr_tolerance_db']:
        raise AuditError('Injected SNR failed numerical tolerance')
    provenance.update(snr_db=float(snr_db),snr_def=definition,scale=scale,measured_snr=measured)
    return noisy,provenance


def condition(protocol=None,snr_db=None,rep=0):
    if snr_db is None:
        return {'condition_id':'CLEAN','protocol':'CLEAN','snr_db':None,'noise_rep':None,'snr_regime':'seen'}
    s=float(snr_db)
    if protocol not in PROTOCOLS or not math.isfinite(s):
        raise AuditError('Invalid noise condition')
    regime='seen' if s in (5.,15.) else ('interpolated' if s in (7.,10.,12.,20.) else 'extrapolated')
    return {'condition_id':f'{protocol}:{s:g}:rep{rep}','protocol':protocol,'snr_db':s,'noise_rep':rep,'snr_regime':regime}


def audit_snr_effective(dataset,cfg,store):
    np=require('numpy');df=dataset.metadata('snr_audit');members=[]
    for row in df.itertuples():
        v,_=load_waveform(dataset.guard.read_source(Path(row.pulse_path),'snr_audit'),cfg)
        members.append(NoiseMember(row.sample_id,row.split,row.split,row.normalized_stem,row.group_key,row.waveform_sha256,row.label,v))
    bank=NoiseBank(members)
    result=ChunkRows(store,'s0_snr_v1','snr_audit')
    levels=cfg.primary_snrs+(cfg.extended_snrs if cfg.snr_set=='extended' else ())
    renderer=digest(renderer_manifest(cfg))
    sources={r.sample_id:{'sample_id':r.sample_id,'mat_sha256':r.mat_sha256,'png_sha256':r.png_sha256} for r in df.itertuples()}
    def compute(part,protocol,rep,definition,snr,cid):
        rows=[]
        for target in part:
            noisy,prov=inject_noise(target,protocol,snr,rep,cfg,bank,definition)
            noise=noisy-target.voltage;p=powers(target.voltage,noise,cfg)
            sw=measured_snr(target.voltage,noise,cfg,'window');sp=measured_snr(target.voltage,noise,cfg,'pulse')
            conversion=10*np.log10(p['signal_pulse']/p['signal_window'])-10*np.log10(p['noise_pulse']/p['noise_window'])
            rendered = None
            if rep == 0 and definition == 'window' and snr == levels[0]:
                rendered = render_scalogram(noisy,cfg)
                if rendered.shape != (224,224,3) or rendered.dtype != np.uint8:
                    raise AuditError('Noisy CWT renderer incompatible with 2D input')
            rows.append({'condition_id':cid, 'donor_group':None,'donor_hash':None,'shift':None,'sign':None, 'noisy_cwt_checked':rendered is not None,
                         'noisy_cwt_sha256':byte_hash(rendered.tobytes()) if rendered is not None else '', **prov, 'label':target.label,'snr_window':sw,'snr_pulse':sp,
                         'conversion_db':float(conversion),'conversion_residual':float((sp-sw)-conversion),
                         **p,'synthetic':cfg.quick})
        return rows
    for split in df.split.unique():
        subset=[m for m in members if m.split==split]
        reps=cfg.val_noise_reps if split=='val' else cfg.test_noise_reps
        for protocol in PROTOCOLS:
            for rep in range(reps):
                for definition in ('window','pulse'):
                    for snr in levels:
                        cid=condition(protocol,snr,rep)['condition_id']+':'+definition
                        for start in range(0,len(subset),cfg.chunk_size):
                            part=subset[start:start+cfg.chunk_size]
                            deps={'config':audit_config_digest(cfg),'sources':[sources[m.sample_id] for m in part],
                                  'noise_bank':bank.signature,'renderer':renderer,'condition_id':cid,
                                  'sample_ids':[m.sample_id for m in part],'split':split}
                            result.add(deps,lambda:compute(part,protocol,rep,definition,snr,cid))
    return result

# %% B1 pipeline and CLI

def validate_cfg(cfg):
    if cfg.stage=='train':experiment_registry(cfg);full_val_conditions(cfg)
    if cfg.stage not in IMPLEMENTED_STAGES:
        raise AuditError(f'Stage {cfg.stage!r} is not implemented in B1; no success result produced')
    if cfg.length!=1280 or cfg.image_size!=224 or cfg.fs!=200e6:
        raise AuditError('B1 scientific dimensions fixed at approved 1280 / 224 / 200MS/s')
    if not 0<cfg.roi_fraction<1 or not 1<=cfg.roi_min_samples<=cfg.length:
        raise AuditError('Invalid ROI policy')
    if cfg.max_epochs<1 or cfg.patience<1 or cfg.grad_clip<=0:
        raise AuditError('Invalid training budget/patience/gradient clip')
    if cfg.chunk_size < 1:
        raise AuditError('chunk_size must be positive')
    if not cfg.out_dir:
        raise AuditError('--out-dir is required')


def config_signature(cfg,inventory,renderer):
    config=asdict(cfg)
    for k in ('stage','reset','confirm_reset','break_lock','selftest'):
        config.pop(k,None)
    if cfg.quick:
        config['pulse_root']='SYNTHETIC_PULSES'
        config['scalo_root']='SYNTHETIC_SCALOGRAMS'
    return digest({'cfg':config,'data':inventory,'renderer':renderer,'code':code_hash(),
                   'hparams':HPARAMS,'noise':NOISE_CONFIG,'numerical':NUMERICAL_POLICY,'image_metrics':IMAGE_METRIC_CONFIG,'classes':CLASSES})


def run_audit(cfg):
    validate_cfg(cfg)
    if cfg.quick:
        # No supplied real roots are inspected at all in quick mode.
        base=prepare_output(cfg.out_dir)
        target=base/'SYNTHETIC_ONLY'
        with tempfile.TemporaryDirectory(prefix='bench10_quick_') as d:
            pr,sr=make_fixture(Path(d),cfg,count=3)
            return _run_audit(replace(cfg,pulse_root=str(pr),scalo_root=str(sr),out_dir=str(target)),synthetic=True)
    return _run_audit(cfg,synthetic=False)


def _run_audit(cfg,synthetic=False):
    pr,sr=resolved_root(cfg.pulse_root),resolved_root(cfg.scalo_root)
    out=resolved_root(cfg.out_dir)
    for a,b in ((pr,sr),(pr,out),(sr,out)):
        if inside(a,b) or inside(b,a):
            raise AccessDenied('Pulse/scalogram/output roots must be disjoint')
    out=prepare_output(str(out))
    with RunLock(out,cfg.lock_stale_s,cfg.heartbeat_s,cfg.break_lock) as lock:
        if cfg.reset:
            safe_reset(out,cfg.confirm_reset,lock)
        guard=TestGuard(pr,sr,out,quick=synthetic)
        manifest=renderer_manifest(cfg)
        data=load_dataset(cfg,guard);df=data.metadata('hash')
        inventory=df[['sample_id','mat_sha256','png_sha256']].to_dict('records')
        sig=config_signature(cfg,inventory,manifest)
        meta_path=out/'RUN_METADATA.json'
        if meta_path.exists():
            existing=read_json_strict(meta_path)
            if existing.get('signature')!=sig:
                raise AccessDenied('Run signature changed; choose new output or explicit safe reset')
        atomic_json(meta_path,{'signature':sig,'stage':'B1','synthetic':synthetic,'post_hoc_test_history':True,
                              'cfg':asdict(cfg),'renderer':manifest,'variants':VARIANTS,'implemented':['audit'],
                              'dataset_scope':DATA_SCOPE,'f12_status':'pending_B3','guard_scope':'pipeline only, not OS sandbox'})
        store=ArtifactStore(out,sig,guard,lock)
        store.put('CONSTANTS_REGISTRY.json',constants_registry(cfg),'json',['synthetic' if synthetic else 'train'])
        store.event('source_validation_complete',{'samples':len(df),'signature':sig})
        prefix='SYNTHETIC_' if synthetic else ''
        store.put(prefix+'SAMPLE_INDEX.csv',df.to_dict('records'),'csv',sorted(df.split.unique()))
        store.put('AUDIT_SCOPE.json', DATA_SCOPE, 'json', ['train'])
        counts=[]
        for (split,label),g in df.groupby(['split','label'],sort=False):
            counts.append({'split':split,'label':label,'n':len(g),'resampled':0,
                           'technical_compatibility':'PASS',
                           'dataset_audit_status':DATA_SCOPE['status'],
                           'waiver_reason':DATA_SCOPE['reason'],'synthetic':synthetic})
        store.put(prefix+'T0_DATA_AUDIT.csv',counts,'csv',sorted(df.split.unique()))
        store.event('dataset_audit_waived',DATA_SCOPE)
        rows,summary,choice,selected=audit_scalogram_domain(data,cfg,store)
        store.put(prefix+'T0_SCALOGRAM_DOMAIN_AUDIT.csv',rows,'csv',sorted(df.split.unique()))
        store.put(prefix+'T0_SCALOGRAM_DOMAIN_SUMMARY.csv',summary,'csv',sorted(df.split.unique()))
        store.put('RENDERER_SELECTION.json',choice,'json',['train','val'])
        store.event('renderer_selected_dev_only',{'source':choice['CLEAN_IMAGE_SOURCE'],'renderer':digest(choice['renderer_manifest'])})
        snr=audit_snr_effective(data,selected,store)
        store.put(prefix+'T0_SNR_EFFECTIVE_AUDIT.csv',snr,'csv',sorted(df.split.unique()))
        store.put('CHANGELOG.json',{'scope':'B1 only','changes':[
            'Explicit paths; no old artifacts; strict measured data validation',
            'AUDIT_ONLY with access ledger; no B1 freeze/inference',
            'Fixed renderer dependencies; Train selection and Val verification, Test diagnostic only',
            'Nested noise, explicit SNR ROI and partition donor provenance',
            'Synthetic quick output explicitly separated; no ML result claims'],
            'remaining':['B2 training/OOF','B3 gates/selection/freeze/F12','B4 test metrics/statistics/report']},'json',['train'])
        store.event('B1_audit_complete',{'synthetic':synthetic,'samples':len(df)})
        guard._flush()
        print(f'B1.1 AUDIT COMPLETE | synthetic={synthetic} | {out}')
        return {'signature':sig,'out_dir':str(out),'synthetic':synthetic,'samples':len(df)}


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reuse-training-run',default='')
    p.add_argument('--val-snrs',default='15,5')
    p.add_argument('--val-noise-reps',type=int,default=3)
    p.add_argument('--backbones',default='SS6,DilatedTCN-ResNet18')
    p.add_argument('--branches',default='1d,2d-independent,2d-guided')
    p.add_argument('--train-seeds',default='1001,1002,1003')
    p.add_argument('--no-amp',dest='amp',action='store_false',default=True)
    p.add_argument('--grad-clip',type=float,default=5.0)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--max-epochs',type=int,default=60)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--training-protocol',choices=list(PROTOCOLS),default=PROTOCOLS[0])
    p.add_argument('--chunk-size',type=int,default=32)
    p.add_argument('--stage',choices=['audit','train','freeze','eval_clean','eval_noisy','report','all'],default='audit')
    p.add_argument('--regime',choices=['R1','R2'],default='R1')
    p.add_argument('--snr-set',choices=['primary','extended'],default='primary')
    p.add_argument('--snr-def',choices=['window','pulse'],default='window')
    p.add_argument('--gate-engine',choices=['stack_lr','legacy_v6'],default='stack_lr')
    p.add_argument('--stem-policy',choices=['raise','warn'],default='raise')
    for k in ('break-lock','reset','confirm-reset','quick','selftest'):
        p.add_argument('--'+k,action='store_true')
    for k in ('pulse-root','scalo-root','out-dir'):
        p.add_argument('--'+k,default='')
    return p

# %% Synthetic fixtures and executable B1 acceptance tests

def make_fixture(root: Path,cfg: CFG,count=3):
    """Explicit synthetic data only; deterministic, never creates research Test data."""
    np,sio,image=require('numpy'),require('scipy.io'),require('PIL.Image')
    pr,sr=root/'pulses',root/'images';rng=np.random.default_rng(4219)
    for split in ('train','val'):
        for ci,label in enumerate(CLASSES):
            for i in range(count):
                # Distinct random waveform avoids near-duplicates from a shared pulse template.
                v=rng.standard_normal(cfg.length)*0.01
                if label!='notpd':
                    center=int(rng.integers(100,cfg.length-100));width=float(rng.uniform(8,30))
                    v+=0.03*np.exp(-((np.arange(cfg.length)-center)/width)**2)*rng.standard_normal(cfg.length)
                stem=f'{split}_{label}_{i}'
                mp=pr/split/label/(stem+'.mat');ip=sr/split/label/(stem+'.png')
                mp.parent.mkdir(parents=True,exist_ok=True);ip.parent.mkdir(parents=True,exist_ok=True)
                # Fixed MAT header avoids timestamps changing synthetic fixture hashes on resume.
                stream=io.BytesIO();sio.savemat(stream,{'Voltage':v,'Time':np.arange(cfg.length)/cfg.fs})
                payload=bytearray(stream.getvalue());payload[:116]=b'B1 SYNTHETIC MAT FIXTURE'.ljust(116,b' ')
                mp.write_bytes(payload);image.fromarray(render_scalogram(v,cfg)).save(ip)
    return pr,sr


def selftests(out_dir):
    import subprocess
    import unittest.mock as mock
    import ast
    np,sio,image=require('numpy'),require('scipy.io'),require('PIL.Image')
    out=prepare_output(out_dir)
    results=[]
    def test(name,fn):
        start=time.monotonic()
        try:
            detail=fn()
            results.append({'test':name,'status':'PASS','detail':str(detail or 'Assertions passed'),
                            'seconds':time.monotonic()-start})
        except Exception as exc:
            import traceback
            results.append({'test':name,'status':'FAIL','detail':f'{type(exc).__name__}: {exc}',
                            'traceback':traceback.format_exc(),'seconds':time.monotonic()-start})
        print(f"{results[-1]['status']} | {name} | {results[-1]['detail']}",flush=True)
    def must_raise(error,fn):
        try:
            fn()
        except error:
            return
        raise AssertionError(f'Expected {error.__name__}')
    cfg=CFG(quick=True)
    with tempfile.TemporaryDirectory(prefix='B1_SYNTHETIC_SELFTEST_') as temp:
        tmp=Path(temp);pr,sr=make_fixture(tmp/'fixture',cfg,count=3)
        run=prepare_output(str(tmp/'guard_run'));guard=TestGuard(pr,sr,run)
        ds=load_dataset(replace(cfg,pulse_root=str(pr),scalo_root=str(sr)),guard)
        df=ds.metadata();base_v=ds.read(df.iloc[0].sample_id,'validate')['voltage']
        store=ArtifactStore(run,'selftest-signature',guard)
        def import_test():
            script=str(Path(__file__).resolve())
            code=("import importlib.util,sys,pathlib; before=set(pathlib.Path('.').iterdir());"
                  f"s=importlib.util.spec_from_file_location('b1', {script!r});"
                  "m=importlib.util.module_from_spec(s);sys.modules['b1']=m;s.loader.exec_module(m);"
                  "assert set(pathlib.Path('.').iterdir())==before;assert 'torch' not in sys.modules")
            subprocess.run([sys.executable,'-c',code],cwd=tmp,check=True,capture_output=True,text=True)
            ast.parse(Path(__file__).read_text())
            return 'Fresh subprocess import: no files created, no pipeline or torch import'
        test('01 import_without_execution',import_test)
        def cli_test():
            c=CFG(**vars(parser().parse_args(['--stage','audit','--regime','R2','--snr-def','pulse','--out-dir',str(run)])))
            validate_cfg(c);assert c.regime=='R2' and c.snr_def=='pulse'
            for stage in ('freeze','eval_clean','eval_noisy','report','all'):
                must_raise(AuditError,lambda stage=stage:validate_cfg(replace(c,stage=stage)))
            assert {r['name'] for r in constants_registry(c)} >= {'CFG.fs','SS6.lr','NOISE.rf_filter_order'}
            return 'CLI parsed; all 5 stages beyond B2 rejected; registry contains required defaults'
        test('02 cli_and_pending_stages',cli_test)
        def io_test():
            store.put('a.json',{'a':3},'json',['train']);assert store.get('a.json','validate')=={'a':3}
            store.put('a.csv',[{'a':3}],'csv',['train']);assert store.get('a.csv','validate')[0]['a']=='3'
            store.put('a.npz',{'x':np.arange(5)},'npz',['train']);assert np.array_equal(store.get('a.npz','validate')['x'],np.arange(5))
            torch=require('torch');store.put('a.pt',{'x':torch.arange(5)},'pt',['train'])
            assert torch.equal(store.get('a.pt','validate')['x'],torch.arange(5))
            for name in ('a.json','a.csv','a.npz','a.pt'):
                store.path(name).write_bytes(b'broken')
                must_raise(CorruptArtifact,lambda name=name:store.get(name,'validate'))
                assert not store.path(name).exists()
            store.put('repaired.json',{'ok':True},'json',['train']);assert store.get('repaired.json','validate')['ok']
            p=run/'atomic_target';atomic_bytes(p,b'old')
            with mock.patch('os.replace',side_effect=OSError('injected interruption')):
                must_raise(OSError,lambda:atomic_bytes(p,b'new'))
            assert p.read_bytes()==b'old';assert not list(run.glob('atomic_target.tmp.*'))
            (run/'ignored.json.tmp.partial').write_bytes(b'partial')
            assert not store.path('ignored.json').exists()
            return 'JSON/CSV/NPZ/PT roundtrip; corrupt files quarantined; interrupted replace preserves prior commit'
        test('03 atomic_io_corruption_and_recovery',io_test)
        def lock_test():
            r=prepare_output(str(tmp/'locks'))
            with RunLock(r,heartbeat_s=.02) as first:
                must_raise(AuditError,lambda:RunLock(r).__enter__())
                first.check()
                with RunLock(r,break_lock=True,heartbeat_s=.02) as second:
                    must_raise(AccessDenied,first.check);second.check()
            atomic_json(r/'RUN.lock',{'token':'old','heartbeat':0})
            os.utime(r/'RUN.lock',(0,0))
            try:
                RunLock(r).__enter__()
            except AuditError as exc:
                assert 'stale=True' in str(exc)
            else:
                raise AssertionError('Stale lock not detected')
            with RunLock(r,break_lock=True) as owner:
                (r/'disposable').write_text('x')
                must_raise(AccessDenied,lambda:safe_reset(r,False,owner))
                outside=tmp/'outside';outside.write_text('KEEP')
                (r/'alias').symlink_to(outside)
                must_raise(AccessDenied,lambda:safe_reset(r,True,owner))
                assert outside.read_text()=='KEEP';(r/'alias').unlink()
                safe_reset(r,True,owner);assert not (r/'disposable').exists();owner.check()
            return 'Concurrent lock/stale detection/takeover/reset confirmation/symlink containment'
        test('04_lock_and_safe_reset',lock_test)
        def mapping_test():
            local=replace(cfg,pulse_root=str(pr),scalo_root=str(sr))
            assert len(load_dataset(local,guard).metadata())==24
            first=Path(df.iloc[0].scalogram_path);saved=first.read_bytes();first.unlink()
            try:
                must_raise(AuditError,lambda:load_dataset(local,guard))
            finally:
                first.write_bytes(saved)
            a=io.BytesIO();image.fromarray(np.zeros((224,224),dtype=np.uint8)).save(a,format='PNG')
            must_raise(AuditError,lambda:load_png(a.getvalue(),cfg))
            a=io.BytesIO();image.fromarray(np.zeros((100,100,3),dtype=np.uint8)).save(a,format='PNG')
            must_raise(AuditError,lambda:load_png(a.getvalue(),cfg))
            must_raise(AuditError,lambda:load_dataset(replace(local,quick=False),guard))
            return 'One-to-one mapping, RGB/size checks and production EXPECTED count mismatch rejected'
        test('05_mapping_shape_counts',mapping_test)
        def waveform_test():
            def make(v,t):
                b=io.BytesIO();sio.savemat(b,{'Voltage':v,'Time':t});return b.getvalue()
            t=np.arange(cfg.length)/cfg.fs;v=base_v.copy()
            assert len(load_waveform(make(v,t),cfg)[0])==1280
            invalids=[(v[:-1],t[:-1]),(np.where(np.arange(1280)==1,np.nan,v),t),
                      (v,t[::-1]),(v,t*2),(v.reshape(32,40),t)]
            for x,y in invalids:
                must_raise(AuditError,lambda x=x,y=y:load_waveform(make(x,y),cfg))
            b=io.BytesIO();sio.savemat(b,{'Voltage':v});must_raise(AuditError,lambda:load_waveform(b.getvalue(),cfg))
            return 'Finite/length/time monotonicity/Fs/vector shape and recognized pair enforced'
        test('06_strict_waveform_and_time',waveform_test)
        def waived_test():
            class NoAccess:
                def metadata(self,*args):
                    raise AssertionError('Waived audit must not read dataset')
            result=audit_cross_split_leakage(NoAccess(),cfg)
            assert result['status']=='WAIVED_BY_PROJECT_OWNER' and result['reason']
            assert 'cross_split_near_duplicate' in result['waived_items']
            return 'Waiver status/reason explicit; no dataset access and no quality PASS claim'
        test('07_owner_waiver_no_dataset_access',waived_test)
        def preserve_test():
            assert normalize_stem('pulse_aug_1_aug-2')=='pulse'
            original=df[['sample_id','split','label','stem']].to_dict('records')
            again=load_dataset(replace(cfg,pulse_root=str(pr),scalo_root=str(sr)),guard)
            assert again.metadata()[['sample_id','split','label','stem']].to_dict('records')==original
            assert len(df)==len(again.metadata())
            return 'All fixture IDs/splits/labels/stems preserved; grouping is split-local donor bookkeeping'
        test('08_dataset_preserved',preserve_test)
        def guard_test():
            target=pr/'test'/'notpd'/'sentinel.mat';target.parent.mkdir(parents=True);target.write_bytes(b'SYNTHETIC_SENTINEL')
            with guard.context('TRAIN'):
                must_raise(AccessDenied,lambda:guard.read_source(target,'inference'))
                alias=pr/'train'/'surface'/'alias.mat';alias.symlink_to(target)
                try:
                    must_raise(AccessDenied,lambda:guard.read_source(alias,'validate'))
                finally:
                    alias.unlink()
                must_raise(AccessDenied,lambda:guard.read_source(pr/'train'/'..'/'test'/'notpd'/'sentinel.mat','hash'))
                store.put('renamed_cache.npz',{'x':np.ones(2)},'npz',['test'])
                must_raise(AccessDenied,lambda:store.get('renamed_cache.npz','validate'))
                must_raise(AccessDenied,lambda:guard.authorize(run/'unknown.npz','validate'))
                must_raise(AccessDenied,lambda:guard.require_inference('test'))
            assert guard.read_source(target,'hash')==b'SYNTHETIC_SENTINEL'
            with guard.context('EVAL'):
                must_raise(AccessDenied,lambda:guard.read_source(target,'inference'))
            must_raise(AccessDenied,lambda:guard.accept_freeze({},'sig'))
            # SealedSplit defaults to inference; it must not expose Test arrays pre-freeze.
            testrow=df.iloc[[0]].copy();testrow.loc[testrow.index[0],'pulse_path']=str(target)
            testrow.loc[testrow.index[0],'split']='test'
            must_raise(AccessDenied,lambda:SealedSplit(testrow,guard,cfg).read(testrow.iloc[0].sample_id))
            quickguard=TestGuard(pr,sr,prepare_output(str(tmp/'quick_guard')),quick=True)
            must_raise(AccessDenied,lambda:quickguard.read_source(target,'hash'))
            guard._flush()
            events=list(csv.DictReader(io.StringIO(guard.ledger.read_text())))
            assert any(r['allowed']=='False' for r in events) and any(r['allowed']=='True' for r in events)
            return 'Direct Test/../symlink/cache/unknown provenance/sealed read denied; audit reads logged; no B1 freeze'
        test('09_testguard_source_cache_aliases',guard_test)
        def render_test():
            a=render_scalogram(base_v,cfg);b=render_scalogram(base_v,cfg)
            assert np.array_equal(a,b) and a.shape==(224,224,3) and a.dtype==np.uint8
            original=importlib.import_module
            def missing(name,*args,**kwargs):
                if name in ('pywt','cv2'):
                    raise ImportError('synthetic missing dependency')
                return original(name,*args,**kwargs)
            with mock.patch('importlib.import_module',side_effect=missing):
                must_raise(AuditError,lambda:render_scalogram(base_v,cfg))
            return 'Repeated renderer pixels identical; dependency failure is explicit, no fallback'
        test('10_renderer_determinism_and_dependency_failure',render_test)
        def metrics_test():
            x=np.tile(np.arange(224,dtype=np.uint8)[None,:,None],(224,1,3));m=image_metrics(x,x)
            assert m['mae']==0 and abs(m['pearson']-1)<1e-12 and abs(m['ssim']-1)<1e-12
            y=x+np.uint8(1);m=image_metrics(x,y);assert m['mae']==1 and abs(m['pearson']-1)<1e-12
            z=image_metrics(np.zeros_like(x),np.zeros_like(x));assert z['pearson'] is None
            assert not summarize_domain([z],cfg)['pass']
            assert summarize_domain([image_metrics(x,x)],cfg)['pass']
            return 'Identical and +1 fixtures check MAE/Pearson/SSIM; constant-image correlation undefined and fails'
        test('11_domain_metrics_and_thresholds',metrics_test)
        members=[]
        for r in df.itertuples():
            v=ds.read(r.sample_id,'validate')['voltage']
            members.append(NoiseMember(r.sample_id,r.split,'fold0-fit',r.normalized_stem,r.group_key,r.waveform_sha256,r.label,v))
        bank=NoiseBank(members);target=members[0]
        def snr_test():
            count=0
            for sample in members[:20]:
                for protocol in PROTOCOLS:
                    for definition in ('window','pulse'):
                        for snr in (20,15,10,5,0,-3):
                            noisy,prov=inject_noise(sample,protocol,snr,0,cfg,bank,definition)
                            assert abs(measured_snr(sample.voltage,noisy-sample.voltage,cfg,definition)-snr)<.01
                            p=powers(sample.voltage,noisy-sample.voltage,cfg)
                            delta=10*np.log10(p['signal_pulse']/p['signal_window'])-10*np.log10(p['noise_pulse']/p['noise_window'])
                            assert abs(measured_snr(sample.voltage,noisy-sample.voltage,cfg,'pulse')-measured_snr(sample.voltage,noisy-sample.voltage,cfg,'window')-delta)<1e-10
                            assert prov['partition']==sample.partition;count+=1
            return f'{count} injections: 20 fixtures x 2 protocols x 2 definitions x 6 SNR; conversion verified'
        test('12_snr_window_pulse_numerics',snr_test)
        def nested_test():
            for protocol in PROTOCOLS:
                a,pa=inject_noise(target,protocol,20,0,cfg,bank);b,pb=inject_noise(target,protocol,5,0,cfg,bank)
                na,nb=a-target.voltage,b-target.voltage
                assert np.allclose(nb,na*10**(15/20),rtol=1e-10,atol=1e-12)
                assert pa['unit_noise_sha256']==pb['unit_noise_sha256']
                c,pc=inject_noise(target,protocol,5,1,cfg,bank)
                assert pc['unit_noise_sha256']!=pb['unit_noise_sha256'] and not np.array_equal(c,b)
            return 'Same direction across SNR, different replicas; no monotonic F1 claim'
        test('13_nested_noise_and_replica_identity',nested_test)
        def donor_test():
            donor=next(x for x in members if x.label=='notpd' and x.split=='train')
            invalid=[replace(donor,partition='fold0-hold'),replace(donor,split='val'),
                     replace(donor,normalized_stem=target.normalized_stem),replace(donor,group_key=target.group_key),
                     replace(donor,voltage=target.voltage,waveform_sha256=target.waveform_sha256)]
            for d in invalid:
                must_raise(AuditError,lambda d=d:inject_noise(target,PROTOCOLS[1],5,0,cfg,NoiseBank([d])))
            must_raise(AuditError,lambda:inject_noise(donor,PROTOCOLS[1],5,0,cfg,NoiseBank([donor])))
            must_raise(AuditError,lambda:inject_noise(target,PROTOCOLS[1],5,0,cfg,NoiseBank([])))
            zero=np.zeros(1280);bad=replace(donor,voltage=zero,waveform_sha256=waveform_hash(zero))
            must_raise(AuditError,lambda:inject_noise(target,PROTOCOLS[1],5,0,cfg,NoiseBank([bad])))
            valid=bank.eligible(target);assert valid and all(x.split==target.split and x.partition==target.partition for x in valid)
            return 'Wrong split/partition/stem/group/hash/self/empty/zero-power bank rejected'
        test('14_donor_partition_and_no_fake_noisy',donor_test)
        def roi_test():
            for pos in (0,1,640,1279):
                x=np.zeros(1280);x[pos]=1
                lo,hi=pulse_roi(x,cfg)
                assert 0<=lo<=pos<hi<=1280 and hi-lo>=64
            must_raise(AuditError,lambda:pulse_roi(np.zeros(1280),cfg))
            return 'Boundary shifts preserve >=64 samples and peak; zero waveform rejected'
        test('15_roi_edges_and_undefined',roi_test)
        def digest_test():
            m=renderer_manifest(cfg);base=config_signature(cfg,[{'hash':'a'}],m)
            assert base!=config_signature(cfg,[{'hash':'b'}],m)
            assert base!=config_signature(replace(cfg,max_epochs=61),[{'hash':'a'}],m)
            assert base!=config_signature(cfg,[{'hash':'a'}],{**m,'versions':{'pywt':'changed'}})
            assert base!=config_signature(replace(cfg,log_gain=201),[{'hash':'a'}],m)
            assert bank.signature!=NoiseBank(members[:-1]).signature
            store.put('dep.json',{},'json',['train'],{'fold':0})
            must_raise(AccessDenied,lambda:store.get('dep.json','validate',{'fold':1}))
            foreign=ArtifactStore(run,'foreign-run',guard)
            must_raise(AccessDenied,lambda:foreign.get('dep.json','validate'))
            return 'Data/budget/backend/renderer/donor/fold/run changes invalidate signatures'
        test('16_cache_dependency_signatures',digest_test)
        def condition_test():
            assert condition(PROTOCOLS[0],None)==condition(PROTOCOLS[1],None)
            assert condition()['condition_id']=='CLEAN' and condition()['snr_db'] is None
            assert condition(PROTOCOLS[0],15)['snr_regime']=='seen'
            assert condition(PROTOCOLS[0],5)['snr_regime']=='seen'
            assert condition(PROTOCOLS[0],25)['snr_regime']!='seen'
            assert condition(PROTOCOLS[0],-3)['snr_regime']=='extrapolated'
            assert condition(PROTOCOLS[0],20)['snr_regime']=='interpolated'
            return 'Single CLEAN identity, no fake 30dB, numeric SNR classification'
        test('17_clean_identity_and_snr_labels',condition_test)
        def quick_test():
            qr=tmp/'quick_cli'
            args=[sys.executable,str(Path(__file__).resolve()),'--quick','--out-dir',str(qr),
                  '--pulse-root','/DO_NOT_READ_REAL_TEST','--scalo-root','/DO_NOT_READ_REAL_IMAGES']
            result=subprocess.run(args,capture_output=True,text=True,timeout=240)
            assert result.returncode==0,result.stderr+result.stdout
            generated=qr/'SYNTHETIC_ONLY'
            assert not list(generated.glob('T0_*.csv'))
            files=list(generated.glob('SYNTHETIC_T0_*.csv'));assert len(files)>=3
            for f in files:
                for row in csv.DictReader(io.StringIO(f.read_text())):
                    assert row['synthetic']=='True'
            assert read_json_strict(generated/'AUDIT_SCOPE.json')['status']=='WAIVED_BY_PROJECT_OWNER'
            assert not list(generated.glob('*PAIR*'))
            assert not (generated/'FREEZE_MANIFEST.json').exists()
            ledger=list(csv.DictReader(io.StringIO((generated/'TEST_ACCESS_LEDGER.csv').read_text())))
            assert not ledger
            # Resume identical deterministic fixture into same run.
            again=subprocess.run(args,capture_output=True,text=True,timeout=240)
            assert again.returncode==0,again.stderr+again.stdout
            meta=read_json_strict(generated/'RUN_METADATA.json');assert meta['synthetic']
            selection=read_json_strict(generated/'RENDERER_SELECTION.json')
            assert selection['test_used_for_selection'] is False
            return 'CLI quick audit ran twice/resumed, ignored real roots; synthetic-only T0 outputs, no Test reads/freeze'
        test('18_quick_end_to_end_and_no_research_outputs',quick_test)
        def domain_selection_test():
            # Tiny in-memory facade to establish that Test pixels cannot change renderer choice.
            class FixtureDataset:
                def __init__(self,alter_test):
                    self.alter_test=alter_test
                    pd=require('pandas')
                    self.frame=pd.DataFrame([{'sample_id':split+'/'+label,'split':split,'label':label,
                                              'mat_sha256':'v','png_sha256':split+str(alter_test if split=='test' else False)}
                                             for split in ('train','val','test') for label in CLASSES])
                def metadata(self,purpose):
                    return self.frame.copy()
                def read(self,sample_id,purpose):
                    rgb=render_scalogram(base_v,cfg)
                    if sample_id.startswith('test/') and self.alter_test:
                        rgb=np.zeros_like(rgb)
                    return {'voltage':base_v,'image':rgb}
            outputs=[]
            for alter in (False,True):
                r=prepare_output(str(tmp/('domain_'+str(alter))));g=TestGuard(pr,sr,r)
                st=ArtifactStore(r,'domain-fixture',g)
                _,summary,choice,selected=audit_scalogram_domain(FixtureDataset(alter),replace(cfg,render_candidates=(200.,)),st)
                outputs.append((choice['CLEAN_IMAGE_SOURCE'],selected.log_gain))
                assert choice['decision_splits']==['train','val']
                if alter:
                    assert not all(x['pass'] for x in summary if x['split']=='test')
            assert outputs[0]==outputs[1]
            return 'Changing only synthetic Test images changes audit result but not renderer/source decision'
        test('19_domain_selection_test_independence',domain_selection_test)
    env={'python':sys.version.split()[0], 'platform':sys.platform,
         'packages':{n:str(getattr(require(n),'__version__','unknown')) for n in ('numpy','scipy','pandas','PIL','pywt','cv2','matplotlib','skimage','torch')}}
    env['distribution_versions']={n:importlib.metadata.version(n) for n in ('numpy','scipy','pandas','Pillow','PyWavelets','opencv-python-headless','matplotlib','scikit-image','torch')}
    failed=sum(r['status']=='FAIL' for r in results)
    report=['# B1_SELFTEST_REPORT — Kết quả kiểm thử tự động', '',
            'Báo cáo được sinh từ các kiểm thử thực thi. Tất cả fixture là dữ liệu tổng hợp; không có kết quả nghiên cứu thật.', '', f'Script SHA-256: `{code_hash()}`', '',
            f'Executed: {len(results)} tests; PASS: {len(results)-failed}; FAIL: {failed}.', '',
            'All fixtures are synthetic. No original research Test, training, GPU, OOF, gate or F12 was executed.', '',
            '## Môi trường','', '```json',json.dumps(env,indent=2),'```','',
            '| Test | Status | Seconds | Evidence |','|---|---|---:|---|']
    for r in results:
        report.append(f"| {r['test']} | {r['status']} | {r['seconds']:.3f} | {r['detail'].replace('|','/').replace(chr(10),' ')} |")
    report+=['','## Giới hạn kiểm thử','',
             '- Tests validate B1 behavior only. They do not establish scientific accuracy or real-data audit PASS.',
             '- No OS sandbox: arbitrary external code can bypass the Python layer; pipeline reads are tested.',
             '- Local filesystem fault injection and locks tested; Google Drive/FUSE crash semantics not validated.',
             '- Dataset quality/split/augmentation/provenance audits: WAIVED_BY_PROJECT_OWNER (2026-11-02), not PASS.',
             '- No model inference or real FREEZE in B1. Future-stage CLI calls intentionally fail.',
             '- F12 schema is pending B3; no calibration diagnosis or inference switching implemented.',
             '- Historical Test exposure remains post-hoc.']
    for r in results:
        if 'traceback' in r:
            report+=['',f"## Failure: {r['test']}",'','```text',r['traceback'],'```']
    atomic_bytes(out/'B1_SELFTEST_REPORT.md','\n'.join(report).encode())
    atomic_json(out/'B1_SELFTEST_RESULTS.json',{'environment':env,'results':results,'failed':failed,'code_hash':code_hash()})
    return 1 if failed else 0


# %% B2 architectures: notebook Cell 4, lazily constructed (import has no Torch side effects)
_MODEL_TYPES = None
BACKBONES = {'SS6':('cnn1d','mobilenet_v3_large'), 'DilatedTCN-ResNet18':('tcn','resnet18')}
BRANCHES = ('1d','2d-independent','2d-guided')


def model_types():
    global _MODEL_TYPES
    if _MODEL_TYPES is not None:
        return _MODEL_TYPES
    torch=require('torch');nn=require('torch.nn');F=require('torch.nn.functional')
    models=require('torchvision.models');np=require('numpy')
    class RawCNN1D(nn.Module):
        def __init__(self):
            super().__init__()
            c = [1, 32, 64, 128, 128]
            k = [15, 9, 7, 5]
            layers = []
            for i, key in enumerate(k):
                layers += [
                    nn.Conv1d(c[i], c[i+1], key, stride=2, padding=key//2, bias=False),
                    nn.BatchNorm1d(c[i+1]),
                    nn.ReLU(inplace=True),
                ]
            self.net = nn.Sequential(*layers)
            self.pool = nn.AdaptiveAvgPool1d(1)
    
        def forward(self, x):
            return self.pool(self.net(x)).squeeze(-1)
    
    class TCNBlock(nn.Module):
        def __init__(self, cin, cout, dilation, k=5, drop=0.1):
            super().__init__()
            p = dilation * (k - 1) // 2
            self.main = nn.Sequential(
                nn.Conv1d(cin, cout, k, padding=p, dilation=dilation, bias=False),
                nn.BatchNorm1d(cout),
                nn.ReLU(inplace=True),
                nn.Dropout(drop),
                nn.Conv1d(cout, cout, k, padding=p, dilation=dilation, bias=False),
                nn.BatchNorm1d(cout),
                nn.ReLU(inplace=True),
                nn.Dropout(drop),
            )
            self.skip = nn.Sequential(
                nn.Conv1d(cin, cout, 1, bias=False),
                nn.BatchNorm1d(cout),
            ) if cin != cout else nn.Identity()
    
        def forward(self, x):
            return torch.relu(self.main(x) + self.skip(x))
    
    class TCNRaw1D(nn.Module):
        def __init__(self, drop=0.1):
            super().__init__()
            self.net = nn.Sequential(
                TCNBlock(1, 32, 1, drop=drop),
                TCNBlock(32, 64, 2, drop=drop),
                TCNBlock(64, 128, 4, drop=drop),
                TCNBlock(128, 128, 8, drop=drop),
            )
            self.pool = nn.AdaptiveAvgPool1d(1)
    
        def forward(self, x):
            return self.pool(self.net(x)).squeeze(-1)
    
    class FeatureMLP(nn.Module):
        def __init__(self, n_features=6):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_features, 64),
                nn.ReLU(inplace=True),
                nn.Linear(64, 128),
                nn.ReLU(inplace=True),
            )
    
        def forward(self, x):
            return self.net(x)
    
    class Encoder1DFeatures(nn.Module):
        def __init__(self, raw, dropout=0.30):
            super().__init__()
            self.raw = raw
            self.features = FeatureMLP(6)
            self.fusion = nn.Sequential(
                nn.Linear(256, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )
    
        def forward(self, x, f):
            return self.fusion(torch.cat([self.raw(x), self.features(f)], dim=1))
    
    class CrossModalPartialEvidencePool2d(nn.Module):
        r"""
        [FIXED AUDIT #4 & #5] 1D-Guided Pure Partial-Evidence Token Pooling:
        - Loại bỏ hoàn toàn `res_mix` với Global Average Pooling: 100% đầu ra `z_pe` chỉ tổng hợp từ top-k token được giữ lại
          theo ngân sách bằng chứng `rho0` (các token ngoài top-k bị gán mask = -inf trước softmax nên có trọng số đúng bằng 0.0!).
        - Bổ sung Cross-Modal Guidance từ thông tin nhánh 1D (`x1d` + `features` F6): một mạng chiếu nhẹ (`guidance_1d_proj`)
          tạo vector truy vấn kênh $q_{1D} \in \mathbb{R}^{B \times d_{mid}}$ từ đặc trưng vật lý 1D để tính độ tương thích
          Cosine với từng token không gian-tần số $(i, j)$ trên bản đồ 2D CWT, kết hợp với bộ chấm điểm không gian 2D (`spatial_scorer`).
        - Nhờ được huấn luyện kèm Multi-SNR Noise Augmentation, bộ `spatial_scorer` và `guidance_1d_proj` học cách bỏ qua các token
          nhiễu băng rộng năng lượng cao và chỉ giữ lại các token khớp với đặc trưng phóng điện cục bộ.
        """
        def __init__(self, in_channels: int, rho0: float = 0.50, init_temp: float = 0.25):
            super().__init__()
            self.in_channels = in_channels
            self.rho0 = float(np.clip(rho0, 0.10, 1.00))
            d_mid = max(64, in_channels // 8)
    
            self.token_key_proj = nn.Sequential(
                nn.Conv2d(in_channels, d_mid, kernel_size=1, bias=False),
                nn.BatchNorm2d(d_mid),
                nn.SiLU(inplace=True),
            )
            self.spatial_scorer = nn.Conv2d(d_mid, 1, kernel_size=1, bias=True)
    
            # Cross-modal 1D physical guidance query (nhận 6 đặc trưng F6 + 4 thống kê biên độ/năng lượng nhanh từ x1d -> 10 chiều)
            self.guidance_1d_proj = nn.Sequential(
                nn.Linear(10, 64),
                nn.SiLU(inplace=True),
                nn.Linear(64, d_mid),
            )
            self.log_temp = nn.Parameter(torch.tensor(math.log(max(init_temp, 0.05))))
    
        @staticmethod
        def _extract_1d_guidance_vec(x1d: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
            # x1d: (B, 1, 1280), features: (B, 6)
            x = x1d.squeeze(1)
            # Chia 4 đoạn thời gian (320 điểm/đoạn) tính tỷ lệ năng lượng đỉnh cục bộ để định vị vùng thời gian có xung
            seg = x.reshape(x.size(0), 4, -1)
            seg_e = torch.mean(seg ** 2, dim=-1)
            seg_e = seg_e / (torch.sum(seg_e, dim=-1, keepdim=True) + 1e-6)
            return torch.cat([features, seg_e], dim=-1)  # (B, 10)
    
        def forward(
            self,
            fmap: torch.Tensor,
            x1d: torch.Tensor = None,
            features: torch.Tensor = None,
            rho0_override: float = None,
            return_spatial_map: bool = False,
        ):
            assert fmap.ndim == 4
            B, C, H, W = fmap.shape
            assert C == self.in_channels and H == 7 and W == 7
            N = H * W
            tokens = fmap.flatten(2)  # (B, C, N)
            k_map = self.token_key_proj(fmap)  # (B, d_mid, H, W)
            k_tokens = F.normalize(k_map.flatten(2), dim=1)  # (B, d_mid, N)
    
            # Điểm bằng chứng nội tại từ cấu trúc 2D
            s_spatial = self.spatial_scorer(k_map).flatten(2)  # (B, 1, N)
    
            # Điểm dẫn đường chéo từ nhánh 1D (Cross-Modal 1D Guidance)
            if x1d is not None and features is not None:
                g_in = self._extract_1d_guidance_vec(x1d.detach(), features.detach())
                q_1d = F.normalize(self.guidance_1d_proj(g_in), dim=-1).unsqueeze(-1)  # (B, d_mid, 1)
                s_cross = torch.sum(k_tokens * q_1d, dim=1, keepdim=True)  # (B, 1, N) in [-1, 1]
                raw_evidence = torch.sigmoid(s_spatial) * (0.5 + 0.5 * s_cross)
            else:
                raw_evidence = torch.sigmoid(s_spatial)
    
            rho = float(self.rho0 if rho0_override is None else np.clip(rho0_override, 0.10, 1.00))
            k_keep = max(1, min(N, int(round(rho * N))))
    
            temp = self.log_temp.exp().clamp(0.05, 2.0)
            logits_ev = raw_evidence / temp
    
            if k_keep < N:
                _, topk_idx = torch.topk(raw_evidence, k=k_keep, dim=-1)
                hard_mask = torch.zeros_like(raw_evidence, dtype=torch.bool)
                hard_mask.scatter_(-1, topk_idx, True)
                masked_logits = logits_ev.masked_fill(~hard_mask, float('-inf'))
                attn_weights = torch.softmax(masked_logits, dim=-1)  # Đúng bằng 0.0 ở mọi token ngoài top-k!
            else:
                attn_weights = torch.softmax(logits_ev, dim=-1)
    
            # 100% Pure Partial-Evidence Pooling (không pha trộn với Global Mean!)
            z_pe = torch.sum(tokens * attn_weights, dim=-1)  # (B, C)
    
            if return_spatial_map:
                return z_pe, attn_weights.view(B, H, W), raw_evidence.view(B, H, W)
            return z_pe
    
    class N2V6_Torchvision2DEncoder(nn.Module):
        def __init__(self, name: str, rho0: float = 0.5):
            super().__init__()
            self.backbone_name = name
            if name == 'mobilenet_v3_large':
                b = models.mobilenet_v3_large(weights=None)
                self.features = b.features
                d = 960
            elif name == 'resnet18':
                b = models.resnet18(weights=None)
                self.features = nn.Sequential(
                    b.conv1, b.bn1, b.relu, b.maxpool,
                    b.layer1, b.layer2, b.layer3, b.layer4
                )
                d = 512
            else:
                raise ValueError(f'Unsupported 2D backbone for N2-V6: {name}')
    
            self.pe_pool = CrossModalPartialEvidencePool2d(in_channels=d, rho0=rho0)
            self.proj = nn.Sequential(
                nn.Linear(d, 128),
                nn.ReLU(inplace=True),
            )
    
        def forward(self, x: torch.Tensor, x1d: torch.Tensor = None, features: torch.Tensor = None, rho0_override: float = None, return_spatial_map: bool = False):
            fmap = self.features(x)  # (B, C, 7, 7)
            if return_spatial_map:
                pooled, attn_map, ev_map = self.pe_pool(fmap, x1d=x1d, features=features, rho0_override=rho0_override, return_spatial_map=True)
                return self.proj(pooled), attn_map, ev_map
            pooled = self.pe_pool(fmap, x1d=x1d, features=features, rho0_override=rho0_override, return_spatial_map=False)
            return self.proj(pooled)
    
    class CosinePrototypeHead(nn.Module):
        def __init__(self, dim=128, n_classes=4):
            super().__init__()
            self.prototypes = nn.Parameter(torch.randn(n_classes, dim) * 0.02)
            self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))
    
        def forward(self, z):
            v = F.normalize(z, dim=1)
            p = F.normalize(self.prototypes, dim=1)
            return self.log_scale.exp().clamp(1.0, 100.0) * (v @ p.t())
    
    class Branch1D(nn.Module):
        def __init__(self, arch_1d='cnn1d', d=0.3):
            super().__init__()
            raw = RawCNN1D() if arch_1d == 'cnn1d' else TCNRaw1D(drop=float(d))
            self.encoder = Encoder1DFeatures(raw, dropout=float(d))
            self.post = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Dropout(float(d)))
            self.head = CosinePrototypeHead()
    
        def forward(self, b):
            z = self.post(self.encoder(b['x1d'], b['features']))
            return self.head(z), z
    
    class Branch2D_N2V6(nn.Module):
        def __init__(self, arch_2d='mobilenet_v3_large', d=0.3, rho0=0.5, use_guidance: bool = True):
            super().__init__()
            # [PATCH v2] use_guidance=False -> nhánh 2D THUẦN (không nhận x1d/F6), dùng cho ô ablation "không dẫn đường"
            self.use_guidance = bool(use_guidance)
            self.encoder = N2V6_Torchvision2DEncoder(arch_2d, rho0=rho0)
            self.post = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Dropout(float(d)))
            self.head = CosinePrototypeHead()
    
        def forward(self, b, rho0_override: float = None, return_spatial_map: bool = False):
            x1d = b.get('x1d', None) if self.use_guidance else None
            feat = b.get('features', None) if self.use_guidance else None
            if return_spatial_map:
                e, attn_map, ev_map = self.encoder(b['x2d'], x1d=x1d, features=feat, rho0_override=rho0_override, return_spatial_map=True)
                z = self.post(e)
                return self.head(z), z, attn_map, ev_map
            z = self.post(self.encoder(b['x2d'], x1d=x1d, features=feat, rho0_override=rho0_override, return_spatial_map=False))
            return self.head(z), z
    

    class CheckedBranch(nn.Module):
        def __init__(self,branch,backbone,cfg):
            super().__init__()
            if branch not in BRANCHES or backbone not in BACKBONES:
                raise AuditError('Unknown N2V6 branch/backbone')
            self.branch=branch;self.backbone=backbone
            arch1,arch2=BACKBONES[backbone];drop=HPARAMS[backbone]['dropout']
            self.core=(Branch1D(arch1,drop) if branch=='1d' else
                       Branch2D_N2V6(arch2,drop,cfg.rho0,use_guidance=branch=='2d-guided'))
        def forward(self,b):
            if self.branch in ('1d','2d-guided'):
                assert b['x1d'].ndim==3 and b['x1d'].shape[1:]==(1,1280)
                assert b['features'].shape==(b['x1d'].shape[0],6)
            if self.branch=='1d':
                logits,z=self.core(b);out={'logits':logits,'embedding':z}
                batch=b['x1d'].shape[0]
            else:
                assert b['x2d'].ndim==4 and b['x2d'].shape[1:]==(3,224,224)
                # Independent path never reads b['x1d'] or b['features'].
                logits,z,attention,evidence=self.core(b,return_spatial_map=True)
                batch=b['x2d'].shape[0]
                assert attention.shape==evidence.shape==(batch,7,7)
                out={'logits':logits,'embedding':z,'attention':attention,'evidence':evidence}
            assert logits.shape==(batch,4) and z.shape==(batch,128)
            if any(not torch.isfinite(v).all() for v in out.values()):
                raise AuditError('Nonfinite model output')
            return out
    _MODEL_TYPES={'Branch':CheckedBranch,'PEPool':CrossModalPartialEvidencePool2d}
    return _MODEL_TYPES


def build_model(branch,backbone,cfg):
    return model_types()['Branch'](branch,backbone,cfg)

# %% B2 fold-local features, partition-safe views, deterministic training

def feature6_exact(raw,cfg):
    np,signal,stats=require('numpy'),require('scipy.signal'),require('scipy.stats')
    x=np.asarray(raw,dtype=np.float64)-np.median(raw);eps=1e-12
    if x.shape!=(1280,) or not np.isfinite(x).all():
        raise AuditError('F6 input incompatible')
    hist,_=np.histogram(x,bins=32);hp=hist/(hist.sum()+eps)
    env=np.maximum(signal.savgol_filter(np.abs(signal.hilbert(x)),11,2),0)
    peaks=len(signal.find_peaks(env,prominence=max(.15*env.max(),eps),distance=5)[0])
    freq=np.fft.rfftfreq(len(x),1/cfg.fs);power=np.abs(np.fft.rfft(x))**2;power[0]=0
    prob=power/(power.sum()+eps);pos=power[1:]
    result=np.array([np.abs(x).mean(),np.exp(np.log(pos+eps).mean())/(pos.mean()+eps),
        prob[(freq>=0)&(freq<10e6)].sum(),stats.entropy(hp+eps),
        stats.skew(x,bias=False) if x.std()>eps else 0.,peaks],dtype=np.float64)
    if not np.isfinite(result).all():
        raise AuditError('Nonfinite F6; silent nan_to_num forbidden')
    return result


@dataclass
class FoldScaler:
    mean: list
    scale: list
    fit_ids: list
    fold: str
    source_digest: str

    @classmethod
    def fit(cls,corpus,indices,fold):
        indices=list(indices)
        if not indices or any(corpus.df.iloc[i].split!='train' for i in indices):
            raise AccessDenied('Scaler may fit only declared Train-fit indices')
        values=corpus.f6[indices];scale=values.std(axis=0);scale[scale==0]=1.
        ids=corpus.df.iloc[indices].sample_id.tolist()
        if len(set(ids))!=len(ids):
            raise AuditError('Scaler fit IDs not unique')
        return cls(values.mean(axis=0).tolist(),scale.tolist(),ids,str(fold),
                   digest(corpus.df.iloc[indices][['sample_id','mat_sha256']].to_dict('records')))

    def transform(self,values):
        np=require('numpy');out=np.clip((np.asarray(values)-self.mean)/self.scale,-5,5).astype(np.float32)
        if out.shape[-1]!=6 or not np.isfinite(out).all():
            raise AuditError('Scaler output incompatible')
        return out

    @property
    def signature(self):
        return digest(asdict(self))


class TrainingCorpus:
    def __init__(self,sealed,cfg):
        np=require('numpy');self.sealed,self.cfg=sealed,cfg
        self.df=sealed.metadata('validate').reset_index(drop=True)
        if not set(self.df.split)<= {'train','val'}:
            raise AccessDenied('B2 corpus must not contain Test provenance')
        self.raw=[]
        for row in self.df.itertuples():
            v,_=load_waveform(sealed.guard.read_source(Path(row.pulse_path),'validate'),cfg)
            self.raw.append(v)
        self.raw=np.asarray(self.raw);self.f6=np.asarray([feature6_exact(v,cfg) for v in self.raw])
        self.y=np.asarray([CLASSES.index(x) for x in self.df.label],dtype=np.int64)

    def members(self,indices,partition):
        return [NoiseMember(r.sample_id,r.split,partition,r.normalized_stem,r.group_key,
                            r.waveform_sha256,r.label,self.raw[i]) for i in indices
                for r in [self.df.iloc[i]]]


class PartitionDataset:
    def __init__(self,corpus,indices,scaler,cfg,branch,partition,store,seed=0,
                 augment=False,view=None,clean_source='rerender'):
        if clean_source not in ('png','rerender'):raise AccessDenied('Invalid clean_source')
        self.corpus,self.indices,self.scaler,self.cfg=corpus,list(indices),scaler,cfg
        self.branch,self.partition,self.store,self.seed=branch,partition,store,int(seed)
        self.augment,self.view,self.clean_source=augment,view,clean_source;self.epoch=0
        if not self.indices or branch not in BRANCHES:
            raise AuditError('Invalid partition/branch')
        self.ids=corpus.df.iloc[self.indices].sample_id.tolist()
        self.splits=sorted(set(corpus.df.iloc[self.indices].split))
        if 'test' in self.splits or len(self.splits)!=1:
            raise AccessDenied('B2 partition must belong to exactly one Train/Val split')
        self.members=corpus.members(self.indices,partition);self.bank=NoiseBank(self.members)
        self.y=corpus.y[self.indices]
        self.provenance={'sample_ids':self.ids,'split':self.splits[0],'partition':partition,
            'sources':corpus.df.iloc[self.indices][['sample_id','mat_sha256','png_sha256']].to_dict('records'),
            'scaler':asdict(scaler),'bank_sha256':self.bank.signature,'branch':branch,
            'augment':augment,'view':list(view) if view is not None else None,'clean_source':clean_source,
            'renderer':renderer_manifest(cfg)}

    def __len__(self):
        return len(self.indices)

    def __getitem__(self,j):
        torch,np=require('torch'),require('numpy');idx=self.indices[j];row=self.corpus.df.iloc[idx]
        selected=self.view
        if selected is None and self.augment:
            rng=np.random.default_rng(int(digest([self.seed,self.epoch,row.sample_id])[:16],16))
            if rng.random()<self.cfg.r2_aug_prob:
                selected=(self.cfg.training_protocol,float(rng.choice(self.cfg.oof_snrs)),0)
        v=self.corpus.raw[idx];image=None;f6=self.corpus.f6[idx]
        if selected is not None:
            protocol,snr,rep=selected
            deps={'source':row.mat_sha256,'sample_id':row.sample_id,'partition':self.partition,
                  'bank':self.bank.signature,'protocol':protocol,'snr_db':snr,'rep':rep,
                  'snr_def':self.cfg.snr_def,'noise':NOISE_CONFIG,'renderer':self.provenance['renderer']}
            name='VIEWS/'+digest(deps)+'.npz'
            cached=None
            if self.store.path(name).exists():
                try:cached=self.store.get(name,'validate',deps)
                except CorruptArtifact as exc:warnings.warn(str(exc))
            if cached is None:
                v,prov=inject_noise(self.members[j],protocol,snr,rep,self.cfg,self.bank)
                f6=feature6_exact(v,self.cfg)
                cached={'voltage':v,'f6':f6,'sample_id':np.asarray(row.sample_id),
                        'donor_provenance':np.asarray(json.dumps(prov,sort_keys=True))}
                self.store.put(name,cached,'npz',self.splits,deps)
            if str(cached['sample_id'])!=row.sample_id:
                raise CorruptArtifact('View sample ID mismatch')
            v,f6=cached['voltage'],cached['f6']
            if self.branch!='1d':
                image=render_scalogram(v,self.cfg)
        elif self.branch!='1d':
            image=(load_png(self.corpus.sealed.guard.read_source(Path(row.scalogram_path),'validate'),self.cfg)
                   if self.clean_source=='png' else render_scalogram(v,self.cfg))
        batch={'y':torch.tensor(int(self.y[j]),dtype=torch.long),'sample_id':row.sample_id}
        if self.branch!='2d-independent':
            x=v-np.median(v);x=(x/(np.abs(x).max()+1e-8)).astype(np.float32)
            batch.update(x1d=torch.from_numpy(x.copy()).unsqueeze(0),features=torch.from_numpy(self.scaler.transform(f6)))
        if self.branch!='1d':
            batch['x2d']=torch.from_numpy(image.copy()).permute(2,0,1).float()/255.
        return batch


def seed_training(seed,cfg):
    import random
    torch,np=require('torch'),require('numpy')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(cfg.deterministic)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=cfg.deterministic


def capture_rng():
    import random
    torch,np=require('torch'),require('numpy');state=np.random.get_state()
    return {'python':random.getstate(),'numpy':[state[0],state[1].tolist(),state[2],state[3],state[4]],
            'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    import random
    torch,np=require('torch'),require('numpy');ns=state['numpy']
    random.setstate(state['python']);np.random.set_state((ns[0],np.array(ns[1],dtype=np.uint32),ns[2],ns[3],ns[4]))
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        if not torch.cuda.is_available():raise AuditError('CUDA RNG checkpoint requires CUDA runtime')
        torch.cuda.set_rng_state_all(state['cuda'])


def cpu_copy(value):
    torch=require('torch')
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu_copy(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_copy(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_copy(v) for v in value)
    return value


def make_training_loader(dataset,batch_size,seed,epoch,shuffle=True):
    torch=require('torch')
    if batch_size<2 or len(dataset)<2:raise AuditError('BN-safe fit requires at least two samples and batch_size >=2')
    dataset.epoch=epoch
    g=torch.Generator().manual_seed(int(seed)+int(epoch)*1009)
    indices=torch.randperm(len(dataset),generator=g).tolist() if shuffle else list(range(len(dataset)))
    batches=[indices[i:i+batch_size] for i in range(0,len(indices),batch_size)]
    if len(batches[-1])==1:
        batches[-2].extend(batches.pop())
    assert sorted(i for b in batches for i in b)==list(range(len(dataset))) and min(map(len,batches))>=2
    return torch.utils.data.DataLoader(dataset,batch_sampler=batches,num_workers=0,generator=g)


def move_training_batch(batch,device):
    torch=require('torch')
    return {k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}


def predict_model(model,dataset,device,batch_size=32):
    torch,np=require('torch'),require('numpy')
    if 'test' in dataset.splits:raise AccessDenied('B2 refuses Test inference')
    dataset.store.guard.phase='TRAIN'
    model.eval();logits=[];embeddings=[];ids=[]
    with torch.no_grad():
        for batch in torch.utils.data.DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0):
            outputs=model(move_training_batch(batch,device))
            logits.append(outputs['logits'].cpu().numpy());embeddings.append(outputs['embedding'].cpu().numpy())
            ids.extend(batch['sample_id'])
    if ids!=dataset.ids or len(set(ids))!=len(ids):raise AuditError('Prediction IDs not one-to-one')
    return {'sample_ids':np.asarray(ids),'logits':np.concatenate(logits),'embeddings':np.concatenate(embeddings)}


# %% B2.1 protocol-only extension: no architecture/training algorithm change
B2_APPROVED_SOURCE_SHA256 = 'aec559f5f986b928d7f59cabf8f8b4053fcbefa4d5072061c67aab2fbd314511'
TRAIN_CONFIG_KEYS = ('fs','length','image_size','time_rtol','time_atol','regime','snr_def',
    'max_epochs','patience','grad_clip','amp','deterministic','device','rho0','r2_aug_prob',
    'training_protocol','oof_snrs','oof_folds','split_seed','quick','roi_fraction','roi_min_samples',
    'wavelet','frequency_min','frequency_max','n_scales','log_gain','intermediate_size','colormap')
B3_CONTRACT = {
    'full_gradient_fit':'100% inherited Train; Full early-stop uses inherited Validation',
    'oof_gradient_fit_nominal_fraction':0.75*0.875,
    'actual_counts_authority':'per-fold fit/es/hold sample IDs, not nominal fractions',
    'f12':'diagnostic only; no automatic Full-to-ensemble switch',
    'distinct_distributions':['single-fold OOF logits','four-fold ensemble Validation logits','Full Validation logits'],
    'validation_reuse':'Val selected Full epochs; later calibration/Gate/Winner reuse may be optimistic',
    'b3_design':'grouped meta-CV on Train OOF, grouping all conditions/repeats of an augmentation group; '
                'fit meta preprocessing/calibration on meta-fit only, score on meta-hold; '
                'predeclare Val grid and search budget; disclose Val selection cost',
    'limitation':'meta-CV does not make Full Validation independent again; no independent Val performance claim',
    'implemented_here':False,
    'real_data_validation':'PENDING_REAL_DATA_VALIDATION'}


def training_config(cfg):
    values=asdict(cfg) if isinstance(cfg,CFG) else cfg
    return json.loads(canonical_json({k:values[k] for k in TRAIN_CONFIG_KEYS}))


def compatible_training_identity(identity,old_cfg=None):
    value=json.loads(canonical_json(identity))
    if old_cfg is not None:
        actual=dict(old_cfg)
        actual.update(identity['fit']['renderer']['parameters'])
        legacy=dict(actual)
        for key in ('reset','confirm_reset','break_lock','selftest'):legacy.pop(key,None)
        if legacy['quick']:
            legacy['pulse_root']='SYNTHETIC_PULSES';legacy['scalo_root']='SYNTHETIC_SCALOGRAMS'
        if identity['config']!=digest(legacy):
            raise AccessDenied('Legacy checkpoint config cannot be reconstructed exactly')
        value['config']=training_config(actual)
    # Only permitted for the exact reviewed B2 source or current B2.1 source.
    if value.pop('code') not in (B2_APPROVED_SOURCE_SHA256,B21_APPROVED_SOURCE_SHA256,B22_APPROVED_SOURCE_SHA256,code_hash()):
        raise AccessDenied('Unapproved source revision for checkpoint migration')
    for role in ('fit','early_stop'):
        value[role]['renderer'].pop('implementation_sha256',None)
    return value


def reuse_complete_checkpoint(cfg,identity,signature,complete,store):
    """Explicit source-run migration, never a filesystem-wide checkpoint search."""
    if not cfg.reuse_training_run:return False
    root=resolved_root(cfg.reuse_training_run)
    if root==store.root:raise AccessDenied('Reuse source must differ from destination run')
    reject_symlink_chain(root.absolute())
    meta=read_json_strict(root/'B2_RUN_METADATA.json')
    foreign_guard=TestGuard(store.guard.roots[0],store.guard.roots[1],root,quick=store.guard.quick)
    foreign_guard.phase='TRAIN'
    foreign=ArtifactStore(root,meta['signature'],foreign_guard)
    index=foreign.get('B2_OOF_PROVENANCE.json','validate')
    validate_experiment_index(index)
    candidates=[]
    for exp in index['experiments']:
        candidates.extend(f['training'] for f in exp['folds'])
        if 'full' in exp:candidates.append(exp['full']['training'])
    matches=[x for x in candidates if all(x['identity'][k]==identity[k] for k in ('branch','backbone','seed','fold'))]
    if len(matches)!=1:raise AccessDenied('Explicit reuse requires exactly one matching completed training identity')
    item=matches[0];blob=foreign.get(item['checkpoint'],'validate',{'signature':item['signature']})
    if blob['status']!='complete' or blob['signature']!=digest(blob['identity']) or blob['signature']!=item['signature']:
        raise CorruptArtifact('Legacy/current COMPLETE identity signature invalid')
    oldcfg=meta['cfg'] if isinstance(blob['identity']['config'],str) else None
    if compatible_training_identity(blob['identity'],oldcfg)!=compatible_training_identity(identity):
        raise AccessDenied('Checkpoint training/data/scaler/renderer/seed/budget compatibility mismatch')
    receipt={'source_run_signature':meta['signature'],'source_checkpoint':item['checkpoint'],
             'source_checkpoint_sha256':file_hash(foreign.path(item['checkpoint'])),
             'source_identity':blob['identity'],'destination_identity':identity,
             'method':'exact approved-source + projected training identity equality; checksum verified; no fitting'}
    converted=dict(blob,identity=identity,signature=signature,migration_receipt=receipt)
    store.put(complete,converted,'pt',sorted(set(identity['fit']['split'] for _ in [0])|{identity['early_stop']['split']}),{'signature':signature})
    store.get(complete,'validate',{'signature':signature})
    store.put('MIGRATIONS/'+signature+'.json',receipt,'json',['train','val'])
    return True


def full_val_conditions(cfg):
    levels=[float(x) for x in cfg.val_snrs.split(',')]
    if cfg.val_noise_reps<1 or not levels or len(set(levels))!=len(levels) or not all(math.isfinite(x) for x in levels):
        raise AuditError('Declare finite unique Validation SNRs and positive repeat count')
    return [('CLEAN',None)]+[(condition(p,s,r)['condition_id'],(p,s,r))
        for p in PROTOCOLS for s in levels for r in range(cfg.val_noise_reps)]


class PredictionSlice:
    """Slice prediction targets only; donor pool remains the WHOLE allowed Val partition."""
    def __init__(self,parent,start,stop):
        self.parent,self.start,self.stop=parent,start,stop
        self.ids=parent.ids[start:stop];self.y=parent.y[start:stop]
        self.splits,self.store=parent.splits,parent.store
        self.provenance={**parent.provenance,'sample_ids':self.ids,
                         'sources':parent.provenance['sources'][start:stop]}
    def __len__(self):return self.stop-self.start
    def __getitem__(self,i):return self.parent[self.start+i]


def full_validation_predictions(model,dataset,cfg,trained,seed,cid,store,role='full_validation',fold='FULL'):
    if dataset.splits!=['val'] or role not in ('full_validation','fold_validation'):raise AccessDenied('Val API requires Validation provenance')
    if (role=='full_validation')!=(str(fold)=='FULL'):raise AccessDenied('Validation role/fold mismatch')
    np=require('numpy');parts=[];chunk_refs=[]
    for start in range(0,len(dataset),cfg.chunk_size):
        piece=PredictionSlice(dataset,start,min(start+cfg.chunk_size,len(dataset)))
        result,meta=cached_predictions(model,piece,cfg,trained,seed,fold,cid,store,role)
        parts.append(result);chunk_refs.append(meta)
        hook=getattr(store,'validation_hook',None)
        if hook:hook(meta)
    ids=[s for part in parts for s in part['sample_ids'].tolist()]
    if ids!=dataset.ids or len(ids)!=len(set(ids)):raise CorruptArtifact('Validation chunk coverage mismatch')
    view=dataset.view;protocol,snr,rep=('CLEAN',None,None) if view is None else view
    n=len(ids);cp_sha=file_hash(store.path(trained['checkpoint']))
    pairing=digest({'ids':ids,'sources':dataset.provenance['sources'],'view':dataset.provenance['view'],'bank':dataset.bank.signature})
    payload={'fold':np.full(n,str(fold)),'pairing_signature':np.full(n,pairing),'sample_ids':np.asarray(ids),'label':dataset.y,'logits':np.concatenate([p['logits'] for p in parts]),
        'embeddings':np.concatenate([p['embeddings'] for p in parts]),'condition_id':np.full(n,cid),
        'noise_rep':np.full(n,-1 if rep is None else rep),'snr_db':np.full(n,np.nan if snr is None else snr),
        'seed':np.full(n,seed),'split':np.full(n,'val'),'protocol':np.full(n,protocol),
        'branch':np.full(n,trained['identity']['branch']),'backbone':np.full(n,trained['identity']['backbone']),
        'checkpoint_sha256':np.full(n,cp_sha),'renderer_signature':np.full(n,digest(dataset.provenance['renderer'])),
        'donor_bank_signature':np.full(n,dataset.bank.signature)}
    deps={'role':role,'fold':str(fold),'condition_id':cid,'noise_rep':rep,'snr_db':snr,'sample_ids':ids,
          'seed':seed,'checkpoint_sha256':cp_sha,'chunks':chunk_refs,'config':audit_config_digest(cfg),
          'training_state':'complete','clean_rep_encoding':'-1 means no noise replicate; NaN SNR means Clean'}
    name='VAL_PREDICTIONS/'+digest(deps)+'.npz'
    store.put(name,payload,'npz',['val'],deps)
    checked=store.get(name,'validate',deps)
    if checked['sample_ids'].tolist()!=ids or checked['logits'].shape!=(n,4):raise CorruptArtifact('Val export invalid')
    meta={'path':name,'dependencies':deps}
    hook=getattr(store,'aggregate_hook',None)
    if hook:hook(role,meta)
    return meta


def profile_model_only(model,branch,device='cpu',batch_size=1,warmup=3,repeats=10):
    """Forward-only adapter. Independent 2D receives images only; preprocessing excluded."""
    torch=require('torch');device=torch.device(device);model=model.to(device).eval()
    batch={}
    if branch!='1d':batch['x2d']=torch.zeros(batch_size,3,224,224,device=device)
    if branch!='2d-independent':
        batch.update(x1d=torch.zeros(batch_size,1,1280,device=device),features=torch.zeros(batch_size,6,device=device))
    def sync():
        if device.type=='cuda':torch.cuda.synchronize(device)
    times=[]
    with torch.no_grad():
        for _ in range(warmup):model(batch)
        sync()
        for _ in range(repeats):
            sync();tick=time.perf_counter();model(batch);sync();times.append((time.perf_counter()-tick)*1000)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as prof:
            model(batch);sync()
    return {'scope':'model-forward-only','branch':branch,'input_keys':sorted(batch),'device':str(device),
        'batch_size':batch_size,'latency_ms_per_batch':times,'median_ms_per_sample':float(require('numpy').median(times))/batch_size,
        'reported_operator_FLOPs':sum(e.flops for e in prof.key_averages()),
        'FLOPs_coverage':'partial: PyTorch supported operators only; not a complete FLOP count',
        'preprocessing_included':False,'synthetic_input':True}


def profile_renderer_cache(voltage,cfg,store):
    """Isolated cache experiment, not an automatic production preprocessing change."""
    np=require('numpy');key={'waveform':waveform_hash(voltage),'renderer':renderer_manifest(cfg)}
    t=time.perf_counter();fresh=render_scalogram(voltage,cfg);render_s=time.perf_counter()-t
    name='PROFILING/'+digest(key)+'.npz';t=time.perf_counter();store.put(name,{'image':fresh},'npz',['synthetic'],key)
    write_s=time.perf_counter()-t;t=time.perf_counter();warm=store.get(name,'validate',key)['image'];read_s=time.perf_counter()-t
    if not np.array_equal(fresh,warm):raise CorruptArtifact('Renderer cache roundtrip differs')
    return {'render_seconds':render_s,'cache_write_seconds':write_s,'cache_read_seconds':read_s,
        'serialized_bytes':store.path(name).stat().st_size,'CWT_render_calls':1,'cache_read_calls':1,
        'byte_identical':True,'scope':'local synthetic profiling; production/Drive/FUSE pending'}

def fit_model(factory,fit_ds,es_ds,cfg,backbone,branch,seed,fold,store,hook=None):
    """Only returns a complete, validated model; failed staged restore never leaks a partial model."""
    torch,np=require('torch'),require('numpy');metrics=require('sklearn.metrics')
    if fit_ds.splits!=['train'] or 'test' in es_ds.splits:
        raise AccessDenied('Training/ES provenance is not permitted')
    if set(fit_ds.ids)&set(es_ds.ids):raise AuditError('Fit and ES sample IDs overlap')
    if set(fit_ds.scaler.fit_ids)!=set(fit_ds.ids) or fit_ds.scaler.signature!=es_ds.scaler.signature:
        raise AccessDenied('Training requires the same fold-fit-only scaler on fit and ES')
    if es_ds.splits==['train']:
        groups=lambda ds:{r.label+'::'+normalize_stem(r.stem) for r in ds.corpus.df.iloc[ds.indices].itertuples()}
        if groups(fit_ds)&groups(es_ds):raise AccessDenied('Fit and ES augmentation groups overlap')
    hp=HPARAMS[backbone];device=torch.device(cfg.device if cfg.device!='auto' else ('cuda' if torch.cuda.is_available() else 'cpu'))
    if device.type=='cuda' and not torch.cuda.is_available():raise AuditError('Requested CUDA is unavailable')
    amp=bool(cfg.amp and device.type=='cuda' and torch.cuda.get_device_capability(device)[0]>=7)
    identity={'config':training_config(cfg),'code':code_hash(),'backbone':backbone,'branch':branch,
        'seed':int(seed),'fold':str(fold),'hparams':hp,'fit':fit_ds.provenance,'early_stop':es_ds.provenance,
        'device':str(device),'amp':amp,'versions':{n:importlib.metadata.version(n) for n in ('torch','torchvision','scikit-learn')}}
    signature=digest(identity);prefix='CHECKPOINTS/'+signature
    wip=prefix+'/WIP.pt';complete=prefix+'/COMPLETE.pt'
    store.guard.phase='TRAIN'
    if not store.path(complete).exists() and not store.path(wip).exists():
        reuse_complete_checkpoint(cfg,identity,signature,complete,store)
    previous_rng=capture_rng()
    seed_training(seed,cfg)
    model=factory().to(device)
    lr=hp['lr']*(hp['branch_lr_multiplier'] if branch!='1d' else 1.)
    optimizer=getattr(torch.optim,hp['optimizer'])(model.parameters(),lr=lr,weight_decay=hp['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=cfg.max_epochs)
    amp_scaler=torch.amp.GradScaler('cuda',enabled=amp)
    state={'epoch':0,'best_score':[-1.,-1e12],'best_epoch':0,'best_state':None,'wait':0,'history':[],'status':'training'}
    chosen=complete if store.path(complete).exists() else (wip if store.path(wip).exists() else None)
    if chosen:
        try:
            blob=store.get(chosen,'validate',{'signature':signature})
            if blob['signature']!=signature or blob['identity']!=identity:
                raise AccessDenied('Checkpoint identity mismatch')
            if not 1<=blob['epoch']<=cfg.max_epochs or len(blob['history'])!=blob['epoch']:
                raise CorruptArtifact('Invalid checkpoint epoch/history')
            # Restore only into newly constructed local objects. Validate best weights separately.
            model.load_state_dict(blob['model'],strict=True)
            optimizer.load_state_dict(blob['optimizer']);scheduler.load_state_dict(blob['scheduler'])
            amp_scaler.load_state_dict(blob['amp_scaler'])
            verifier=factory();verifier.load_state_dict(blob['best_state'],strict=True);del verifier
            restore_rng(blob['rng'])
            state={k:blob[k] for k in state}
            if chosen==complete and state['status']!='complete':raise CorruptArtifact('Incomplete final checkpoint')
        except Exception:
            restore_rng(previous_rng)
            # Never reuse these partially restored local objects or silently restart.
            raise
    def emit(stage):
        if hook:hook(stage,{'signature':signature,'epoch':state['epoch'],'wip':wip,'complete':complete,'store':store})
    counts=np.bincount(fit_ds.y,minlength=4)
    if (counts==0).any():raise AuditError('Fit partition lacks a class; explicit fold policy required')
    criterion=torch.nn.CrossEntropyLoss(weight=torch.tensor(counts.sum()/(4.*counts),dtype=torch.float32,device=device))
    if state['status']!='complete':
        for epoch in range(state['epoch']+1,cfg.max_epochs+1):
            if state['wait']>=cfg.patience:break
            model.train();total=0.;seen=0
            for raw in make_training_loader(fit_ds,hp['batch_size'],seed,epoch):
                batch=move_training_batch(raw,device);optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
                    output=model(batch);loss=criterion(output['logits'].float(),batch['y'])
                if not torch.isfinite(loss):raise AuditError('Nonfinite training loss')
                amp_scaler.scale(loss).backward();amp_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.grad_clip,error_if_nonfinite=True)
                amp_scaler.step(optimizer);amp_scaler.update();total+=float(loss.detach())*len(batch['y']);seen+=len(batch['y'])
            scheduler.step()
            pred=predict_model(model,es_ds,device,hp['batch_size']);z=pred['logits'].astype(float)
            prob=require('scipy.special').softmax(z,axis=1)
            f1=float(metrics.f1_score(es_ds.y,z.argmax(1),labels=list(range(4)),average='macro',zero_division=0))
            nll=float(metrics.log_loss(es_ds.y,prob,labels=list(range(4))))
            score=[f1,-nll]
            state['epoch']=epoch;state['history'].append({'epoch':epoch,'train_loss':total/seen,'es_f1':f1,'es_nll':nll})
            if tuple(score)>tuple(state['best_score']):
                state.update(best_score=score,best_epoch=epoch,best_state=cpu_copy(model.state_dict()),wait=0)
            else:state['wait']+=1
            blob={**state,'signature':signature,'identity':identity,'model':cpu_copy(model.state_dict()),
                  'optimizer':cpu_copy(optimizer.state_dict()),'scheduler':scheduler.state_dict(),
                  'amp_scaler':amp_scaler.state_dict(),'rng':capture_rng()}
            store.put(wip,blob,'pt',sorted(set(fit_ds.splits+es_ds.splits)),{'signature':signature})
            verified=store.get(wip,'validate',{'signature':signature})
            if verified['epoch']!=epoch:raise CorruptArtifact('WIP verification failed')
            emit('epoch_committed')
        # WIP remains until COMPLETE bytes + metadata are committed AND verified.
        state['status']='complete';blob={**state,'signature':signature,'identity':identity,
            'model':cpu_copy(model.state_dict()),'optimizer':cpu_copy(optimizer.state_dict()),
            'scheduler':scheduler.state_dict(),'amp_scaler':amp_scaler.state_dict(),'rng':capture_rng()}
        emit('before_complete_commit')
        store.put(complete,blob,'pt',sorted(set(fit_ds.splits+es_ds.splits)),{'signature':signature})
        verified=store.get(complete,'validate',{'signature':signature})
        if verified['status']!='complete' or verified['signature']!=signature:raise CorruptArtifact('Final commit not verified')
        emit('complete_verified')
    for name in (wip,wip+'.integrity.json'):
        if store.path(name).exists():store.path(name).unlink()
    fd=os.open(store.path(complete).parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
    model.load_state_dict(state['best_state']);model.eval()
    return model,{**{k:v for k,v in state.items() if k!='best_state'},'signature':signature,
                  'checkpoint':complete,'identity':identity,'device':str(device),'amp':amp}
# %% B2 OOF orchestration: inherited Train/Val/Test split remains immutable

def make_oof_plan(corpus,seed,cfg):
    np=require('numpy');SGKF=require('sklearn.model_selection').StratifiedGroupKFold
    train=np.flatnonzero(corpus.df.split.to_numpy()=='train')
    y=corpus.y[train]
    groups=np.asarray([str(corpus.df.iloc[i].label)+'::'+normalize_stem(corpus.df.iloc[i].stem) for i in train])
    if cfg.oof_folds!=4:raise AuditError('N2V6 B2 requires four OOF folds')
    plans=[];coverage=np.zeros(len(train),dtype=int)
    for fold,(development,hold) in enumerate(SGKF(n_splits=4,shuffle=True,random_state=cfg.split_seed).split(train,y,groups)):
        selected=None
        inner=SGKF(n_splits=8,shuffle=True,random_state=int(seed)+fold*101)
        if any(len(set(groups[development][y[development]==c]))<8 for c in range(4)):
            raise AuditError('Fold has fewer than eight groups/class for declared inner 8-fold ES policy')
        for inner_id,(fit,es) in enumerate(inner.split(development,y[development],groups[development])):
            if len(set(y[development[fit]]))==4 and len(set(y[development[es]]))==4:
                selected=(development[fit],development[es],inner_id);break
        if selected is None:raise AuditError('No class-complete inner ES fold; no silent policy fallback')
        fit,es,inner_id=selected
        sets=[set(groups[x]) for x in (fit,es,hold)]
        if any(sets[i]&sets[j] for i in range(3) for j in range(i)):
            raise AuditError('Group isolation violated within Train OOF')
        coverage[hold]+=1
        plans.append({'fold':fold,'fit':train[fit].tolist(),'es':train[es].tolist(),'hold':train[hold].tolist(),
                      'inner_es_fold':inner_id,'split_seed':cfg.split_seed,'inner_seed':int(seed)+fold*101,
                      'group_policy':'label + repeated-augmentation-normalized stem; Train only'})
    if not np.all(coverage==1):raise AuditError('OOF coverage must be exactly one')
    return plans


def cached_predictions(model,dataset,cfg,training,seed,fold,condition_id,store,role):
    np=require('numpy')
    if role not in ('oof_hold','full_validation','fold_validation') or 'test' in dataset.splits:
        raise AccessDenied('Only OOF hold and Full Validation predictions are implemented in B2')
    deps={'config':audit_config_digest(cfg),'sample_ids':dataset.ids,'seed':int(seed),'fold':str(fold),
          'data':dataset.provenance,'condition_id':condition_id,'role':role,
          'checkpoint':training['signature'],'checkpoint_sha256':file_hash(store.path(training['checkpoint'])),
          'training_state':training['status']}
    name='LOGITS_CACHE/'+digest(deps)+'.npz';result=None
    if store.path(name).exists():
        try:result=store.get(name,'validate',deps)
        except CorruptArtifact as exc:warnings.warn(str(exc))
    if result is None:
        result=predict_model(model,dataset,training['device'],HPARAMS[training['identity']['backbone']]['batch_size'])
        result['fold']=np.full(len(dataset),str(fold));result['condition_id']=np.asarray(condition_id)
        store.put(name,result,'npz',dataset.splits,deps)
    if result['sample_ids'].tolist()!=dataset.ids or result['logits'].shape!=(len(dataset),4) or result['embeddings'].shape!=(len(dataset),128):
        raise CorruptArtifact('Logits coverage/shape invalid')
    if not np.all(result['fold']==str(fold)) or str(result['condition_id'])!=condition_id:
        raise CorruptArtifact('Logits fold/condition metadata mismatch')
    if not np.isfinite(result['logits']).all() or not np.isfinite(result['embeddings']).all():
        raise CorruptArtifact('Nonfinite predictions')
    return result,{'path':name,'dependencies':deps}


# %% B2.2 strict registry, resource estimates and B3 input contracts
B21_APPROVED_SOURCE_SHA256 = '1a32d5f9a4a0de05b53e61b0ecb693ebbe0749bc2b4d34131e5191b51de0f32f'
META_DATA_CONTRACT = {
    'version':'B2.3', 'training_role':'oof_hold', 'training_split':'train',
    'required_fields':['sample_id','augmentation_group','condition_id','noise_rep','protocol','snr_db','label','class_index','split','source_role'],
    'independent_unit':'augmentation_group (proxy; noise repeats are not independent observations)',
    'partition_rule':'all conditions/repeats of sample and augmentation group stay together',
    'fitting':'meta-preprocessing/calibration fit only on meta-fit; never meta-hold',
    'forbidden_training_source':'Full Train in-sample logits',
    'statistics':'cluster by original sample/group; never treat repeats as independent for CI/tests',
    'validation_limit':'Full Validation already selected epoch; reuse for selection remains optimistic',
    'F12':'diagnostic only; no automatic Full-to-ensemble replacement',
    'ensemble_definition':'arithmetic mean of four aligned uncalibrated logits; no embedding averaging',
    'gate_implemented':False}


def experiment_registry(cfg):
    def parse(value,name,allowed=None,numeric=False):
        parts=[x.strip() for x in value.split(',')]
        if not parts or any(not x for x in parts):raise AuditError(name+': empty selection/element')
        try:items=[int(x) for x in parts] if numeric else parts
        except ValueError as exc:raise AuditError(name+': seeds must be integers') from exc
        if len(items)!=len(set(items)):raise AuditError(name+': duplicate selection')
        if allowed is not None and any(x not in allowed for x in items):raise AuditError(name+': invalid choice')
        if numeric and any(x<0 or x>2**32-1-100 for x in items):raise AuditError(name+': seed out of range')
        return sorted(items)
    branches=parse(cfg.branches,'branches',BRANCHES);backs=parse(cfg.backbones,'backbones',BACKBONES)
    seeds=parse(cfg.train_seeds,'train-seeds',numeric=True)
    normalized=replace(cfg,branches=','.join(branches),backbones=','.join(backs),train_seeds=','.join(map(str,seeds)))
    return normalized,[{'seed':s,'backbone':b,'branch':r} for s in seeds for b in backs for r in branches]


def validate_experiment_index(index):
    keys=[]
    for e in index['experiments']:
        key=(int(e['seed']),e['backbone'],e['branch'])
        if key in keys:raise AccessDenied('Duplicate experiment identity in provenance')
        keys.append(key)
        folds=[str(f['fold']) for f in e['folds']]
        if len(folds)!=len(set(folds)):raise AccessDenied('Duplicate fold identity in provenance')
    return keys



# %% B2.3 verified contracts (no model fitting)
B22_APPROVED_SOURCE_SHA256='757db55bdec11b0c482e859b4a66f4fd765059cf70b8a3ad135e4b4a56be7770'

def clean_source_policy(cfg,store,source,create=False):
    if source not in ('png','rerender'):raise AccessDenied('clean_source must be png or rerender')
    policy={'clean_source':source,'renderer':renderer_manifest(cfg),'policy':'standard; Clean_PNG sensitivity requires a separate B4 experiment identity'}
    if store.path('B2_RENDERER_SELECTION.json').exists():
        selection=store.get('B2_RENDERER_SELECTION.json','validate')
        if selection['CLEAN_IMAGE_SOURCE']!=source or selection['renderer_manifest']!=policy['renderer']:
            raise AccessDenied('Run renderer/source selection mismatch')
    elif not cfg.quick:raise AccessDenied('Missing verified renderer/source selection for research run')
    name='B2_3_CLEAN_SOURCE_POLICY.json'
    if store.path(name).exists():
        if store.get(name,'validate')!=policy:raise AccessDenied('Locked run clean source policy mismatch')
    elif create:store.put(name,policy,'json',['train','val'])
    else:raise AccessDenied('Missing locked clean source policy')
    return policy


def verified_experiment(store,experiment):
    index=store.get('B2_OOF_PROVENANCE.json','validate');validate_experiment_index(index)
    key=lambda x:(x['seed'],x['backbone'],x['branch'])
    matches=[x for x in index['experiments'] if key(x)==key(experiment)]
    if len(matches)!=1 or canonical_json(matches[0])!=canonical_json(experiment):
        raise AccessDenied('B2_OOF_PROVENANCE.json: caller experiment differs from verified index')
    return matches[0]


def verify_clean_ensemble(corpus,cfg,store,experiment,source):
    policy=clean_source_policy(cfg,store,source)
    experiment=verified_experiment(store,experiment)
    if len(experiment['folds'])!=4:raise AccessDenied('Four fold sources required')
    for entry in [f['training'] for f in experiment['folds']]+[experiment['full']['training']]:
        identity=entry['identity'];blob=store.get(entry['checkpoint'],'validate',{'signature':entry['signature']})
        if blob['identity']!=identity or blob['signature']!=entry['signature'] or digest(identity)!=entry['signature'] or blob['status']!='complete':
            raise AccessDenied(entry['checkpoint']+': checkpoint identity conflict')
        for role in ('fit','early_stop'):
            if identity[role]['clean_source']!=source or identity[role]['renderer']!=policy['renderer']:
                raise AccessDenied(entry['checkpoint']+': '+role+' clean source/renderer mismatch')
    return policy


def validate_meta_row(r):
    required=META_DATA_CONTRACT['required_fields']
    if not all(k in r for k in required):raise AuditError('Missing meta schema fields: '+str(sorted(set(required)-set(r))))
    if r['source_role']!='oof_hold' or r['split']!='train':raise AccessDenied('Meta-training requires Train OOF only')
    if any(not isinstance(r[k],str) or not r[k] for k in ('sample_id','augmentation_group','condition_id')):raise AuditError('Invalid meta identifier')
    if type(r['class_index']) is not int or not 0<=r['class_index']<4 or r['label']!=CLASSES[r['class_index']]:raise AuditError('Invalid label/class_index')
    rep=r['noise_rep']
    if type(rep) is not int:raise AuditError('noise_rep must be integer')
    if r['condition_id']=='CLEAN':
        if rep!=-1 or r['protocol']!='CLEAN' or r['snr_db'] is not None:raise AuditError('CLEAN requires rep=-1, protocol=CLEAN, snr_db=null')
    else:
        if rep<0 or r['protocol'] not in PROTOCOLS or type(r['snr_db']) not in (int,float) or not math.isfinite(r['snr_db']):raise AuditError('Invalid noisy metadata')
        if condition(r['protocol'],r['snr_db'],rep)['condition_id']!=r['condition_id']:raise AuditError('Condition/protocol/SNR/repeat conflict')


def grouped_meta_partitions(rows,n_splits=4):
    if type(n_splits) is not int or n_splits<2:raise AuditError('Meta CV needs >=2 folds')
    groups={};sample_meta={};group_labels={};seen=set()
    for i,r in enumerate(rows):
        validate_meta_row(r);sid,g=r['sample_id'],r['augmentation_group'];label=r['class_index']
        if sid in sample_meta and sample_meta[sid]!=(g,label):raise AuditError('Sample group/label conflict')
        if g in group_labels and group_labels[g]!=label:raise AuditError('Augmentation group has conflicting classes')
        sample_meta[sid]=(g,label);group_labels[g]=label
        key=(sid,r['condition_id'],r['noise_rep'])
        if key in seen:raise AuditError('Duplicate meta observation')
        seen.add(key);groups.setdefault(g,[]).append(i)
    assignment={};counts=[[0]*4 for _ in range(n_splits)]
    for label in range(4):
        gg=[g for g in groups if group_labels[g]==label]
        if len(gg)<n_splits:raise AuditError(f'Class {CLASSES[label]} has {len(gg)} groups; requires {n_splits}')
        # Balance independent sample counts per class, never noise-row counts.
        size=lambda g:sum(v[0]==g for v in sample_meta.values())
        for g in sorted(gg,key=lambda g:(-size(g),digest(g))):
            f=min(range(n_splits),key=lambda f:(counts[f][label],f));assignment[g]=f;counts[f][label]+=size(g)
    parts=[{'fold':f,'fit':[i for g,ii in groups.items() if assignment[g]!=f for i in ii],
            'hold':[i for g,ii in groups.items() if assignment[g]==f for i in ii]} for f in range(n_splits)]
    for p in parts:
        for role in ('fit','hold'):
            if {rows[i]['class_index'] for i in p[role]}!=set(range(4)):raise AuditError('Class-complete meta partition impossible')
    return parts


def build_verified_meta_rows(store,corpus,provenance,*,experiment_keys=None,manifest_name=None):
    """Read-only verified joins of existing OOF artifacts; returns rows + manifest.
    Features from arms are keyed by seed/backbone/branch, not concatenated by array order.
    Trust boundary: canonical loader corpus + ArtifactStore integrity, not an OS sandbox.
    """
    np=require('numpy');index=store.get('B2_OOF_PROVENANCE.json','validate')
    if canonical_json(index)!=canonical_json(provenance):raise AccessDenied('B2_OOF_PROVENANCE.json: unverified caller provenance')
    validate_experiment_index(index)
    canonical=corpus.sealed.metadata('validate');canonical=canonical[canonical.split=='train'].copy()
    columns=['sample_id','label','group_key','mat_sha256','png_sha256']
    actual=corpus.df[corpus.df.split=='train']
    def records(df):return df[columns].sort_values('sample_id').to_dict('records')
    if records(canonical)!=records(actual) or canonical.sample_id.duplicated().any():raise AccessDenied('Canonical Train index/group/label mismatch')
    train=canonical.set_index('sample_id');ids=sorted(train.index);joined={};sources=[];selected=[]
    allowed_codes=(B2_APPROVED_SOURCE_SHA256,B21_APPROVED_SOURCE_SHA256,B22_APPROVED_SOURCE_SHA256,code_hash())
    expected_conditions={'CLEAN':{'protocol':'CLEAN','snr_db':None,'noise_rep':-1}}
    for protocol in PROTOCOLS:
        for snr in corpus.cfg.oof_snrs:
            c=condition(protocol,snr,0);expected_conditions[c['condition_id']]={k:c[k] for k in ('protocol','snr_db','noise_rep')}
    def get(item):
        try:
            result=store.get(item['path'],'validate',item['dependencies'])
            meta=read_json_strict(store.path(item['path']+'.integrity.json'))
            if meta['splits']!=['train']:raise AccessDenied('OOF artifact must have Train-only provenance')
            required={'sample_ids','logits','embeddings','fold'}
            required.add('coverage' if item['dependencies'].get('source')=='fold_hold_only' else 'condition_id')
            if not isinstance(result,dict) or not required<=set(result):
                raise AccessDenied('Missing prediction fields: '+str(sorted(required-set(result) if isinstance(result,dict) else required)))
            return result
        except Exception as exc:raise AccessDenied(item['path']+': '+str(exc)) from exc
    for exp in index['experiments']:
        arm=f"{exp['seed']}/{exp['backbone']}/{exp['branch']}"
        if experiment_keys is not None and arm not in experiment_keys:continue
        selected.append(arm)
        if exp['branch'] not in BRANCHES or exp['backbone'] not in BACKBONES:raise AccessDenied(arm+': invalid branch/backbone')
        folds=exp['folds']
        if sorted(f['fold'] for f in folds)!=[0,1,2,3]:raise AccessDenied(arm+': missing/duplicate fold')
        hold_map={};fold_arrays={};checkpoint_hashes=[]
        for f in folds:
            t=f['training'];identity=t['identity'];fold=f['fold'];path=t['checkpoint']
            blob=store.get(path,'validate',{'signature':t['signature']})
            if blob['identity']!=identity or blob['signature']!=t['signature'] or digest(identity)!=t['signature'] or blob['status']!='complete':raise AccessDenied(path+': identity mismatch')
            if identity['code'] not in allowed_codes or identity['branch']!=exp['branch'] or identity['backbone']!=exp['backbone'] or identity['seed']!=exp['seed']+fold*13 or identity['fold']!=str(fold):raise AccessDenied(path+': experiment identity conflict')
            if not isinstance(identity['config'],dict) or identity['config']!=training_config(corpus.cfg):raise AccessDenied(path+': incompatible training config (migrate legacy B2 first)')
            scaler=FoldScaler(**f['scaler'])
            if scaler.signature!=f['scaler_sha256'] or identity['fit']['scaler']!=asdict(scaler) or scaler.fit_ids!=f['ids']['fit']:raise AccessDenied(path+': scaler conflict')
            for role in ('fit','early_stop'):
                data=identity[role]
                if data['split']!='train':raise AccessDenied(path+': non-Train fold source')
                for row in data['sources']:
                    if row['sample_id'] not in train.index or any(row[k]!=train.loc[row['sample_id'],k] for k in ('mat_sha256','png_sha256')):raise AccessDenied(path+': source mismatch')
            renderer=dict(identity['fit']['renderer']);current=dict(renderer_manifest(corpus.cfg))
            renderer.pop('implementation_sha256',None);current.pop('implementation_sha256',None)
            if renderer!=current or identity['early_stop']['renderer']!=identity['fit']['renderer']:raise AccessDenied(path+': renderer conflict')
            fit,es,hold=[set(f['ids'][r]) for r in ('fit','es','hold')]
            if fit&es or fit&hold or es&hold or fit|es|hold!=set(ids):raise AccessDenied(path+': invalid fit/ES/hold partition')
            groups=[set(train.loc[list(ss),'group_key']) for ss in (fit,es,hold)]
            if any(groups[i]&groups[j] for i in range(3) for j in range(i)):raise AccessDenied(path+': group leakage')
            for sid in hold:
                if sid in hold_map:raise AccessDenied(path+': duplicate OOF hold ID')
                hold_map[sid]=fold
            cp_hash=file_hash(store.path(path));checkpoint_hashes.append(cp_hash);condition_seen=set()
            for ref in f['predictions']:
                d=ref['dependencies'];cid=d['condition_id'];a=get(ref);name=ref['path']
                if cid not in expected_conditions or cid in condition_seen:raise AccessDenied(name+': invalid/duplicate OOF condition')
                condition_seen.add(cid);data=d['data']
                if d['role']!='oof_hold' or data['split']!='train' or d['fold']!=str(fold) or d['seed']!=identity['seed'] or d['checkpoint']!=t['signature'] or d['checkpoint_sha256']!=cp_hash or d['training_state']!='complete':raise AccessDenied(name+': not verified OOF hold')
                expected_view=None if cid=='CLEAN' else [expected_conditions[cid][k] for k in ('protocol','snr_db','noise_rep')]
                if data['view']!=expected_view or data['scaler']!=asdict(scaler) or data['renderer']!=identity['fit']['renderer'] or data['branch']!=exp['branch'] or data['clean_source']!=identity['fit']['clean_source']:raise AccessDenied(name+': view/scaler/renderer/source mismatch')
                idxs=corpus.df.index[corpus.df.sample_id.isin(hold)].tolist()
                bank=NoiseBank(corpus.members(idxs,data['partition']))
                if bank.signature!=data['bank_sha256']:raise AccessDenied(name+': donor bank mismatch')
                for row in data['sources']:
                    if row['sample_id'] not in hold or any(row[k]!=train.loc[row['sample_id'],k] for k in ('mat_sha256','png_sha256')):raise AccessDenied(name+': hold source mismatch')
                aa=a['sample_ids'].tolist()
                if len(aa)!=len(set(aa)) or set(aa)!=hold or set(d['sample_ids'])!=hold or set(data['sample_ids'])!=hold:raise AccessDenied(name+': hold coverage mismatch')
                if a['logits'].shape!=(len(aa),4) or a['embeddings'].shape!=(len(aa),128) or not np.isfinite(a['logits']).all() or not np.isfinite(a['embeddings']).all() or not np.all(a['fold']==str(fold)) or str(a['condition_id'])!=cid:raise AccessDenied(name+': prediction schema mismatch')
                fold_arrays[(fold,cid)]={sid:(a['logits'][i],a['embeddings'][i]) for i,sid in enumerate(aa)}
                sources.append({'path':name,'sha256':file_hash(store.path(name)),'role':'oof_hold','rows':len(aa)})
            if condition_seen!=set(expected_conditions):raise AccessDenied(path+': incomplete fold conditions')
        if set(hold_map)!=set(ids):raise AccessDenied(arm+': missing OOF coverage')
        seen=set()
        for ref in exp['oof_artifacts']:
            name=ref['path'];d=ref['dependencies'];cid=d['condition_id'];a=get(ref)
            if cid not in expected_conditions or cid in seen:raise AccessDenied(name+': aggregate condition conflict')
            seen.add(cid)
            if d['source']!='fold_hold_only' or d['seed']!=exp['seed'] or d['backbone']!=exp['backbone'] or d['branch']!=exp['branch'] or d['training_state']!='complete' or d['checkpoints']!=[f['training']['signature'] for f in folds] or d['scalers']!=[f['scaler_sha256'] for f in folds]:raise AccessDenied(name+': aggregate provenance conflict')
            expected_sources=canonical[['sample_id','mat_sha256','png_sha256']].sort_values('sample_id').to_dict('records')
            if sorted(d['data_sources'],key=lambda x:x['sample_id'])!=expected_sources:raise AccessDenied(name+': aggregate source inventory mismatch')
            aa=a['sample_ids'].tolist()
            if len(aa)!=len(ids) or set(aa)!=set(ids) or len(set(aa))!=len(aa) or set(d['sample_ids'])!=set(ids):raise AccessDenied(name+': duplicate/missing/non-Train IDs')
            if a['coverage'].shape!=(len(ids),) or not np.all(a['coverage']==1) or a['fold'].shape!=(len(ids),):raise AccessDenied(name+': coverage/fold shape invalid')
            if a['logits'].shape!=(len(ids),4) or a['embeddings'].shape!=(len(ids),128):raise AccessDenied(name+': invalid output shape')
            for i,sid in enumerate(aa):
                fold=hold_map[sid];expected=fold_arrays[(fold,cid)][sid]
                if a['fold'][i]!=fold or not np.array_equal(a['logits'][i],expected[0]) or not np.array_equal(a['embeddings'][i],expected[1]):raise AccessDenied(name+': aggregate differs from verified fold hold at '+sid)
                row=train.loc[sid];key=(sid,cid);group=row.group_key;label=row.label
                base={'sample_id':sid,'augmentation_group':group,'label':label,'class_index':CLASSES.index(label),
                      'condition_id':cid,**expected_conditions[cid],'split':'train','source_role':'oof_hold','features':{}}
                target=joined.setdefault(key,base);target['features'][arm]={'fold':fold,'logits':a['logits'][i].tolist(),'embedding':a['embeddings'][i].tolist()}
                validate_meta_row(target)
            sources.append({'path':name,'sha256':file_hash(store.path(name)),'role':'verified_oof_aggregate','rows':len(aa),'checkpoint_sha256':checkpoint_hashes})
        if seen!=set(expected_conditions):raise AccessDenied(arm+': missing OOF conditions')
    if not selected or (experiment_keys is not None and set(selected)!=set(experiment_keys)):raise AccessDenied('Missing requested experiment identity')
    rows=[joined[k] for k in sorted(joined)]
    if any(set(r['features'])!=set(selected) for r in rows):raise AccessDenied('Incomplete cross-arm join')
    manifest={'schema':'B2.3','join_key':['sample_id','condition_id','noise_rep'],'arms':selected,'rows':len(rows),
              'sample_ids_count':len(ids),'independence_note':'sample IDs include augmentations; augmentation groups are a clustering proxy, not proof of physical independence','groups':int(train.group_key.nunique()),'class_distribution_samples':train.label.value_counts().to_dict(),
              'group_distribution':train.groupby('label').group_key.nunique().to_dict(),'sources':sources,
              'provenance_sha256':file_hash(store.path('B2_OOF_PROVENANCE.json')),'canonical_train_index_sha256':digest(records(canonical)),
              'rows_sha256':digest(rows),'fit_performed':False,'real_data_validation':'PENDING_REAL_DATA_VALIDATION'}
    if manifest_name is not None:store.put(manifest_name,manifest,'json',['train'])
    return rows,manifest



def resource_preflight(corpus,cfg,clean_source,include_fold_val=False):
    cfg,registry=experiment_registry(cfg);nt=int((corpus.df.split=='train').sum());nv=int((corpus.df.split=='val').sum())
    cv=len(full_val_conditions(cfg));co=1+len(PROTOCOLS)*len(cfg.oof_snrs);nexp=len(registry)
    plans={s:make_oof_plan(corpus,s,cfg) for s in sorted({e['seed'] for e in registry})}
    cv_chunks=math.ceil(nv/cfg.chunk_size)*cv*nexp
    oof_caches=sum(len(plans[e['seed']])*co for e in registry)
    # No persistent image cache in training; count Dataset accesses, not FFT/operator FLOPs.
    render_inference=0;render_training_max=0
    for e in registry:
        if e['branch']=='1d':continue
        render_inference+=nt*(co-(clean_source=='png'))+nv*(cv-(clean_source=='png'))*(5 if include_fold_val else 1)
        epochsamples=sum(len(p['fit'])+len(p['es']) for p in plans[e['seed']])+nt+nv
        render_training_max+=cfg.max_epochs*epochsamples if clean_source!='png' or cfg.regime=='R2' else 0
    predictions=nexp*(nt*co+nv*cv*(5 if include_fold_val else 1))
    return {'scope':'estimate only; no budget reduction','experiments':nexp,'training_checkpoints':nexp*(cfg.oof_folds+1),
        'Full_Val_rows':nexp*nv*cv,'Val_conditions':cv,'OOF_rows':nexp*nt*co,
        'fold_Val_rows_if_requested':nexp*nv*cv*4,'fold_Val_execution':'PENDING_B3_EXECUTION' if not include_fold_val else 'requested',
        'CWT_inference_calls_cold_cache':render_inference,'CWT_training_calls_upper_bound':render_training_max,
        'CWT_note':'prediction cache hits avoid render; early stopping reduces upper bound; R2 PNG upper bound assumes all accesses noisy',
        'prediction_chunk_artifacts':cv_chunks*(5 if include_fold_val else 1),
        'OOF_fold_prediction_artifacts':oof_caches,'aggregate_prediction_artifacts':nexp*(co+cv*(6 if include_fold_val else 1)),
        'artifact_note':'counts exclude VIEWS, checkpoint history/sidecars/journal; each prediction artifact also has integrity metadata',
        'logits_embeddings_float32_payload_bytes':predictions*(4+128)*4,
        'payload_note':'logical numeric payload only, not compressed disk estimate; IDs/metadata/chunk+aggregate duplication/checkpoints excluded',
        'real_data_validation':'PENDING_REAL_DATA_VALIDATION'}


def fold_validation_ensemble(corpus,cfg,store,experiment,clean_source):
    """Opt-in B3 interface: 4 fold checkpoints -> per-fold Val logits -> mean logits.
    No fitting. Call only with completed B2.2 checkpoints in this store (migrate first).
    Default run_oof_training does not run this extra inference. Test is forbidden.
    """
    verify_clean_ensemble(corpus,cfg,store,experiment,clean_source)
    np=require('numpy')
    validate_experiment_index({'experiments':[experiment]})
    folds=experiment['folds']
    if len(folds)!=4 or sorted(int(f['fold']) for f in folds)!=[0,1,2,3]:raise AuditError('Exactly four distinct OOF folds required')
    val_idx=corpus.df.index[corpus.df.split=='val'].tolist()
    by_condition={cid:[] for cid,_ in full_val_conditions(cfg)}
    for f in sorted(folds,key=lambda x:int(x['fold'])):
        trained=f['training'];identity=trained['identity'];scaler=FoldScaler(**f['scaler'])
        if identity['fold']!=str(f['fold']) or identity['branch']!=experiment['branch'] or identity['backbone']!=experiment['backbone']:
            raise AccessDenied('Fold checkpoint identity mismatch')
        if identity['seed']!=int(experiment['seed'])+int(f['fold'])*13:raise AccessDenied('Fold training seed mismatch')
        if identity['code']!=code_hash() or identity['config']!=training_config(cfg):raise AccessDenied('Migrate verified checkpoint to this run first')
        if scaler.signature!=f['scaler_sha256'] or identity['fit']['scaler']!=asdict(scaler) or scaler.fit_ids!=f['ids']['fit']:
            raise AccessDenied('Fold scaler provenance mismatch')
        if identity['fit']['renderer']!=renderer_manifest(cfg):raise AccessDenied('Fold renderer mismatch')
        sources=corpus.df.set_index('sample_id')
        for role in ('fit','early_stop'):
            if identity[role]['split']!='train':raise AccessDenied('Fold training provenance must be Train')
            for row in identity[role]['sources']:
                if row['sample_id'] not in sources.index:raise AccessDenied('Fold source absent')
                actual=sources.loc[row['sample_id']]
                if actual.split!='train' or any(row[k]!=actual[k] for k in ('mat_sha256','png_sha256')):raise AccessDenied('Fold source changed')
        blob=store.get(trained['checkpoint'],'validate',{'signature':trained['signature']})
        if blob['status']!='complete' or blob['identity']!=identity or blob['signature']!=digest(identity):raise CorruptArtifact('Fold COMPLETE invalid')
        model=build_model(experiment['branch'],experiment['backbone'],cfg).to(trained['device'])
        model.load_state_dict(blob['best_state'],strict=True)
        for cid,view in full_val_conditions(cfg):
            # Same bank/partition and sample order as Full Val; scaler differs by fold.
            ds=PartitionDataset(corpus,val_idx,scaler,cfg,experiment['branch'],'FULL/validation',store,view=view,clean_source=clean_source)
            meta=full_validation_predictions(model,ds,cfg,trained,experiment['seed'],cid,store,role='fold_validation',fold=f['fold'])
            by_condition[cid].append(meta)
        del model,blob
    result={'definition':META_DATA_CONTRACT['ensemble_definition'],'execution':'COMPLETE',
            'synthetic':cfg.quick,'source_role':'four_fold_validation','conditions':[],
            'comparison':'less gradient-fit data per fold than Full; not interchangeable with single-fold OOF',
            'automatic_replacement':False}
    for cid,items in by_condition.items():
        arrays=[store.get(x['path'],'validate',x['dependencies']) for x in items]
        ref=arrays[0]
        for a in arrays[1:]:
            for key in ('sample_ids','condition_id','noise_rep','seed','label','pairing_signature'):
                if not np.array_equal(a[key],ref[key]):raise CorruptArtifact('Unpaired fold Validation '+key)
        if len({str(a['fold'][0]) for a in arrays})!=4:raise CorruptArtifact('Fold duplication')
        deps={'role':'four_fold_validation','definition':'mean_logits','condition_id':cid,'members':items,
              'member_sha256':[file_hash(store.path(x['path'])) for x in items],'sample_ids':ref['sample_ids'].tolist()}
        name='VAL_ENSEMBLE/'+digest(deps)+'.npz'
        payload={k:ref[k] for k in ('sample_ids','label','condition_id','noise_rep','snr_db','seed','split','protocol','pairing_signature')}
        payload['logits']=np.stack([a['logits'] for a in arrays]).mean(axis=0)
        store.put(name,payload,'npz',['val'],deps);store.get(name,'validate',deps)
        meta={'path':name,'dependencies':deps};result['conditions'].append(meta)
        hook=getattr(store,'aggregate_hook',None)
        if hook:hook('ensemble',meta)
    return result


def run_oof_training(corpus,cfg,store,clean_source):
    clean_source_policy(cfg,store,clean_source,create=True)
    cfg,registry=experiment_registry(cfg)
    np=require('numpy');branches=cfg.branches.split(',');backbones=cfg.backbones.split(',')
    seeds=[int(x) for x in cfg.train_seeds.split(',')]
    store.put('B2_2_PREFLIGHT.json',resource_preflight(corpus,cfg,clean_source),'json',['train','val'])
    store.put('B3_META_DATA_CONTRACT.json',META_DATA_CONTRACT,'json',['train'])
    train_ids=corpus.df[corpus.df.split=='train'].sample_id.tolist()
    index_by_id={sid:i for i,sid in enumerate(train_ids)}
    oof_conditions=[('CLEAN',None)]+[(condition(protocol,snr,0)['condition_id'],(protocol,float(snr),0))
                       for protocol in PROTOCOLS for snr in cfg.oof_snrs]
    report={'stage':'B2','synthetic':cfg.quick,'dataset_audit':DATA_SCOPE,
            'real_data_validation':'PENDING_REAL_DATA_VALIDATION','experiments':[],
            'full_policy':'all Train fit/scaler; inherited Validation early stop; no Full Train logits in OOF',
            'gate_fit':False,'test_inference':False,'B3_contract':B3_CONTRACT,
            'fold_validation_ensemble':{'status':'PENDING_B3_EXECUTION','api':'fold_validation_ensemble','definition':'mean_logits'},
            'val_condition_manifest':[{'condition_id':c,'view':v} for c,v in full_val_conditions(cfg)]}
    for seed in seeds:
        plans=make_oof_plan(corpus,seed,cfg)
        for backbone in backbones:
            for branch in branches:
                accum={cid:{'logits':np.zeros((len(train_ids),4),dtype=np.float32),
                            'embeddings':np.zeros((len(train_ids),128),dtype=np.float32),
                            'coverage':np.zeros(len(train_ids),dtype=int),'fold':np.full(len(train_ids),-1)} for cid,_ in oof_conditions}
                exp={'seed':seed,'backbone':backbone,'branch':branch,'folds':[],'oof_artifacts':[]}
                for plan in plans:
                    fold=plan['fold'];scaler=FoldScaler.fit(corpus,plan['fit'],fold)
                    provenance={k:corpus.df.iloc[plan[k]].sample_id.tolist() for k in ('fit','es','hold')}
                    partition=lambda role:f'seed{seed}/fold{fold}/{role}'
                    trainseed=seed+fold*13  # same seed and budget across matched branches
                    fit=PartitionDataset(corpus,plan['fit'],scaler,cfg,branch,partition('fit'),store,trainseed,
                                         cfg.regime=='R2',clean_source=clean_source)
                    es=PartitionDataset(corpus,plan['es'],scaler,cfg,branch,partition('es'),store,clean_source=clean_source)
                    model,trained=fit_model(lambda:build_model(branch,backbone,cfg),fit,es,cfg,backbone,branch,trainseed,fold,store)
                    fmeta={'fold':fold,'counts':{k:len(v) for k,v in provenance.items()},
                           'fit_fraction_of_train':len(plan['fit'])/len(train_ids),'ids':provenance,'scaler':asdict(scaler),'scaler_sha256':scaler.signature,
                           'partition_plan':plan,'training':trained,'predictions':[]}
                    for cid,view in oof_conditions:
                        hold=PartitionDataset(corpus,plan['hold'],scaler,cfg,branch,partition('hold'),store,view=view,clean_source=clean_source)
                        pred,meta=cached_predictions(model,hold,cfg,trained,trainseed,fold,cid,store,'oof_hold')
                        pos=np.array([index_by_id[s] for s in hold.ids]);a=accum[cid]
                        if np.any(a['coverage'][pos]):raise AuditError('OOF duplicate prediction')
                        a['logits'][pos]=pred['logits'];a['embeddings'][pos]=pred['embeddings'];a['coverage'][pos]+=1;a['fold'][pos]=fold
                        fmeta['predictions'].append(meta)
                    exp['folds'].append(fmeta)
                    store.put(f'PROVENANCE/{seed}_{backbone}_{branch}_fold{fold}.json',fmeta,'json',['train'])
                    del model
                    if require('torch').cuda.is_available():require('torch').cuda.empty_cache()
                for cid,a in accum.items():
                    if not np.all(a['coverage']==1):raise AuditError('Incomplete OOF predictions')
                    name=f'OOF/{seed}_{backbone}_{branch}_{digest(cid)}.npz'
                    deps={'config':audit_config_digest(cfg),'seed':seed,'backbone':backbone,'branch':branch,'condition_id':cid,
                          'sample_ids':train_ids,'training_state':'complete','source':'fold_hold_only',
                          'data_sources':corpus.df[corpus.df.split=='train'][['sample_id','mat_sha256','png_sha256']].to_dict('records'),
                          'checkpoints':[x['training']['signature'] for x in exp['folds']],
                          'scalers':[x['scaler_sha256'] for x in exp['folds']]}
                    store.put(name,{**a,'sample_ids':np.asarray(train_ids)},'npz',['train'],deps)
                    exp['oof_artifacts'].append({'path':name,'dependencies':deps})
                train_idx=np.flatnonzero(corpus.df.split.to_numpy()=='train').tolist()
                val_idx=np.flatnonzero(corpus.df.split.to_numpy()=='val').tolist()
                full_scaler=FoldScaler.fit(corpus,train_idx,'FULL')
                fit=PartitionDataset(corpus,train_idx,full_scaler,cfg,branch,'FULL/fit',store,seed,cfg.regime=='R2',clean_source=clean_source)
                es=PartitionDataset(corpus,val_idx,full_scaler,cfg,branch,'FULL/validation',store,clean_source=clean_source)
                model,trained=fit_model(lambda:build_model(branch,backbone,cfg),fit,es,cfg,backbone,branch,seed,'FULL',store)
                full={'counts':{'fit':len(train_idx),'early_stop':len(val_idx)},'fit_fraction_of_train':1.0,'scaler':asdict(full_scaler),'training':trained,'validation_predictions':[]}
                for cid,view in full_val_conditions(cfg):
                    ds=PartitionDataset(corpus,val_idx,full_scaler,cfg,branch,'FULL/validation',store,view=view,clean_source=clean_source)
                    meta=full_validation_predictions(model,ds,cfg,trained,seed,cid,store)
                    full['validation_predictions'].append(meta)
                exp['full']=full;report['experiments'].append(exp)
                store.put('B2_OOF_PROVENANCE.json',report,'json',['train','val'])
                del model
    return report


def run_training(cfg):
    cfg,_=experiment_registry(cfg)
    validate_cfg(cfg)
    if cfg.quick:
        base=prepare_output(cfg.out_dir)
        with tempfile.TemporaryDirectory(prefix='B2_SYNTHETIC_') as temp:
            pr,sr=make_fixture(Path(temp),cfg,count=16)
            return _run_training(replace(cfg,pulse_root=str(pr),scalo_root=str(sr),
                out_dir=str(base/'SYNTHETIC_ONLY'),max_epochs=min(cfg.max_epochs,2),oof_snrs=(5.,),
                render_candidates=(200.,)))
    return _run_training(cfg)


def _run_training(cfg):
    pr,sr,out=resolved_root(cfg.pulse_root),resolved_root(cfg.scalo_root),resolved_root(cfg.out_dir)
    if any(inside(a,b) or inside(b,a) for a,b in ((pr,sr),(pr,out),(sr,out))):
        raise AccessDenied('B2 source/output roots must be disjoint')
    out=prepare_output(str(out))
    with RunLock(out,cfg.lock_stale_s,cfg.heartbeat_s,cfg.break_lock) as lock:
        if cfg.reset:safe_reset(out,cfg.confirm_reset,lock)
        guard=TestGuard(pr,sr,out,quick=cfg.quick);guard.phase='TRAIN'
        # No enumeration or reads of Test directories, even during B2 startup.
        sealed=load_dataset(cfg,guard,splits=('train','val'))
        df=sealed.metadata('validate');inventory=df[['sample_id','mat_sha256','png_sha256']].to_dict('records')
        sig=config_signature(cfg,inventory,renderer_manifest(cfg))
        mp=out/'B2_RUN_METADATA.json'
        if mp.exists() and read_json_strict(mp).get('signature')!=sig:
            raise AccessDenied('B2 signature changed; choose new output')
        atomic_json(mp,{'signature':sig,'stage':'B2','cfg':asdict(cfg),'variants':VARIANTS,
                       'synthetic':cfg.quick,'dataset_scope':DATA_SCOPE,'real_data_validation':'PENDING_REAL_DATA_VALIDATION'})
        store=ArtifactStore(out,sig,guard,lock)
        # Technical renderer choice sees Train/Val only; no Test-tainted B1 artifacts reused.
        rows,summary,choice,selected=audit_scalogram_domain(sealed,cfg,store)
        store.put('B2_RENDERER_SELECTION.json',choice,'json',['train','val'])
        corpus=TrainingCorpus(sealed,selected)
        result=run_oof_training(corpus,selected,store,choice['CLEAN_IMAGE_SOURCE'])
        store.event('B2_complete',{'synthetic':cfg.quick,'experiments':len(result['experiments']),'test_inference':False})
        guard._flush()
        print('B2 COMPLETE; synthetic='+str(cfg.quick)+'; B3/F12/Gate/Test not executed',flush=True)
        return result

def main(argv=None):
    cfg=CFG(**vars(parser().parse_args(argv)))
    try:
        validate_cfg(cfg)
        if cfg.selftest:
            return selftests(cfg.out_dir)
        if cfg.stage=='train':run_training(cfg)
        else:run_audit(cfg)
        return 0
    except (AuditError,OSError,ValueError) as exc:
        print(f'B1 ERROR: {exc}',file=sys.stderr)
        return 2


if __name__=='__main__':
    raise SystemExit(main())
