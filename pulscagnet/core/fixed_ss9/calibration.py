"""N2V6 SS6 Noisy Evaluation & Multi-SNR Gate Orchestrator (N2V6_NOISY_ORCH_V1).

Evaluates completed Clean SS6 3-seed runs (1001, 1002, 1003) on the pre-generated
noisy dataset cache N2V6_NOISY_CACHE_V1 (DATA_7979fbfba6f1b800: 0, 5, 10, 15, 20 dB
across TIM2026_COMPOSITE_RF and EMPIRICAL_NOTPD_MIX).

Hard guarantees:
- 100% Read-Only on N2V6_NOISY_CACHE_V1 and all existing Clean SS6 run folders.
- Zero backbone retraining: loads and SHA-verifies the 10 completed B2.3 checkpoints
  (OOF_F0..F3 x {1d, 2d-guided} + FULL x {1d, 2d-guided}) per seed.
- Strict TestGuard / split check: only 'train' and 'val' splits are ever read;
  no 'test' split access, no FREEZE.
- Single-pass chunk streaming across active seeds with atomic per-(seed, split,
  protocol, snr_db, rep) NPZ + JSON receipt caching on Drive for instant resume.
- Evaluates and compares in FP64:
  1. 1D-only
  2. 2D-guided-only
  3. Uniform (0.5 * p1 + 0.5 * p2)
  4. G15_clean (fitted on Clean Train OOF only — zero-shot transfer to noise)
  5. G27_clean (fitted on Clean Train OOF only — zero-shot transfer to noise)
  6. G15_oof15_5 (fitted on Clean + 15dB + 5dB Train OOF, group-isolated)
  7. G27_oof15_5 (fitted on Clean + 15dB + 5dB Train OOF, group-isolated)
  8. G27_two_regime (B3.2-C predeclared RegimePolicy on Clean + 15dB + 5dB Train OOF)
  9. G27_two_regime_guard (B3.2-C predeclared RegimePolicy + 1D-dominance margin guard)
  10. G15_oof_all & G27_oof_all (fitted on Clean + 0/5/10/15/20 dB Train OOF when all 5 SNRs are enabled)
"""
from __future__ import annotations
import dataclasses, hashlib, importlib.util, json, math, os, re, shutil, sys, time, uuid
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, softmax
try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False


def _fit_std_logreg(X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray, C: float, balanced: bool, seed: int) -> dict:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    w = np.asarray(sample_weight, dtype=np.float64).copy()
    if _HAS_SKLEARN:
        cw = "balanced" if balanced else None
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=float(C), class_weight=cw, max_iter=1500, random_state=int(seed)),
        )
        pipe.fit(X, y, logisticregression__sample_weight=w)
        sc, lr = pipe.steps[0][1], pipe.steps[1][1]
        return {
            "scaler_mean": sc.mean_.tolist(),
            "scaler_scale": sc.scale_.tolist(),
            "weights": lr.coef_.tolist(),
            "intercept": lr.intercept_.tolist(),
            "classes": lr.classes_.tolist(),
        }
    # Pure SciPy L-BFGS-B fallback when sklearn is absent in CPU test sandbox
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale == 0] = 1.0
    Xs = (X - mean) / scale
    if balanced:
        counts = np.bincount(y, minlength=2).astype(np.float64)
        cw_vec = len(y) / (2.0 * np.maximum(counts, 1.0))
        w = w * cw_vec[y]
    d = Xs.shape[1]
    def obj(params):
        coef = params[:d]
        b = params[d]
        z = Xs @ coef + b
        p = expit(np.clip(z, -30.0, 30.0))
        nll = -np.sum(w * (y * np.log(np.maximum(p, 1e-15)) + (1 - y) * np.log(np.maximum(1 - p, 1e-15))))
        reg = 0.5 / float(C) * np.sum(coef ** 2)
        grad_z = w * (p - y)
        grad_coef = Xs.T @ grad_z + coef / float(C)
        grad_b = np.sum(grad_z)
        return float(nll + reg), np.append(grad_coef, grad_b)
    res = minimize(obj, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B")
    return {
        "scaler_mean": mean.tolist(),
        "scaler_scale": scale.tolist(),
        "weights": [res.x[:d].tolist()],
        "intercept": [float(res.x[d])],
        "classes": [0, 1],
    }

ORCH_VERSION = 'N2V6_NOISY_ORCH_V1'
PINNED_B2_SHA = 'c4903aa8c441e887a27fe983bcd71d619fd56c1437fac6b041daecaa28e39ca4'
PINNED_G27_SHA = '693fd1425c2906f46900442a243e271e669edc6ce71f6a458060373b7e6a1117'
EXPECTED_CACHE_SIGNATURE = '7979fbfba6f1b800bd71a4b9c5fae8c4df78e54bed6c603cf491b2d380e024e7'
PROTOCOLS = ('TIM2026_COMPOSITE_RF', 'EMPIRICAL_NOTPD_MIX')
SNRS_DB = (20, 15, 10, 5, 0)
VAL_REPS = (0, 1, 2)
OOF_FOLDS = (0, 1, 2, 3)

# Exact pinned checkpoint signatures from the verified Clean SS6 runs (1001, 1002, 1003)
PINNED_SS6_CKPTS = {
    1001: {
        'OOF_F0_1d': ('4a4071fdc1406de90c8072dd039b3b2b21094ed66efc23822df7a4b17ef63232', 'ddaa632416396c1b9d1f85bdff65b8519a79cd0995eda827542f67a228f8105f'),
        'OOF_F0_2d_guided': ('544577fa55a2493b971ddb18feaae40d2b6eaa0b1a432e374853369a6dc6d268', '0ac0c2575cfaf268f7ca24879ed7a2e1acfbff001ca0d776cdf8c3500a598a56'),
        'OOF_F1_1d': ('3c3655dc4478cb4ed396919d38a860cd903fe7a893792f67522df19c17914263', '52e94d5f1b4e93aab0a89232589d1f9c80a827a71892cdfd914b8417e5f9df1c'),
        'OOF_F1_2d_guided': ('7f04cac4481a1d57ac181badd70cf70b2e4793eb1be734792b9cb4a509b39151', 'c28ba2114e66ebc99c7149120ec2b98d6f6d83446e93dc93dba3e5f1400fbb9a'),
        'OOF_F2_1d': ('5cc98a6453c6d4d1e208b3eebe0972e8d43d76570bba4508d691bbb2d21b05d5', 'd4033af2ea163f2dc7b9e897fee47a88690497a0e0980dff5c222a8e354b573e'),
        'OOF_F2_2d_guided': ('9269c112c01eef18e6c913a97f15077977d1063a315e8f2403236a28f788bffc', '5260388293f2c46b2a7f4d7b68b7a6351d69a8a3be5b3d4f67ac7759429e3849'),
        'OOF_F3_1d': ('857c571dd9a8be3635c9b544b4b8d9261fdcb9df97e4c6a50414a9e25024fb52', 'fc84a219b1bc4da5be6ae861e0b58946b9fbd908de9da8b4ae65b469ade8711b'),
        'OOF_F3_2d_guided': ('0207d6b979d87b4feb8fcb53af65854aaec91bc3868c8974384eca30f1430325', 'e73607de32520bb9da5c8258196ba700e3af3277136e1ab1d777fb7404fdf4c4'),
        'FULL_1d': ('96436dafbf28fcba4761f3b2f4509a43e4d24f464a3fad6b002f90559ae0275c', 'a19d09966076b86c0ba09859ae017dc2a42c3466741f7109ea45008a36623450'),
        'FULL_2d_guided': ('ffad59ed55b0bb5b54c76ba54406d824dca4207aa687c11edf9ca884892f9da0', '3c8d2eab19bac6579f156e51c0ac39d146948caec6e5b1a6fdc012fc41df5116'),
    },
    1002: {
        'OOF_F0_1d': ('90bb79dd1e95b277a14a0219d81428339680772e96743a2beb30a91e2d29e80b', 'e03dea23a6e6e1b8cdfdb479454c9082b54f1a38c0e7d7d6724e4946f8fe2d37'),
        'OOF_F0_2d_guided': ('a4068c0b4830fa887ead3f5746db4c94ae7a253ee12b675b47fd8a522596363b', '1e55cb4e2859b30263bd6ab6d98c18e0bb14daa52dacf441e373ecada45150f7'),
        'OOF_F1_1d': ('894386b26d4037cd1830cbfa35a59f31467432a93ec949dac73780e5b69c56d6', 'f3ed8c12d6c31c1384579548e768f937fbbc90da564a128658ca4a9f492fc1db'),
        'OOF_F1_2d_guided': ('afa0fcb2ea1bb6ea45a3a6e7890e64f4932e50fd6201e3c33b9a20ab290810a8', 'ed5b92fb69f63387de2e92aa379f623d3aafa943a1f341d603f58d0f897be3a1'),
        'OOF_F2_1d': ('51f95070a502d73b3e2a5fa3ce94db5ec1562061f1aeddda94f1ebe9365fede8', 'b794865d59df172c98d3c6262cd8573df5cfb2ca303f05fda21f277e0436d40c'),
        'OOF_F2_2d_guided': ('501a93143f4d455344ebe5b9f45130439b74b604b54d1b639d90caaf3f0a3453', '752f1d559c9ab13734ee133e5e4eb811523a5062b6855d67a972174744d806e1'),
        'OOF_F3_1d': ('e9e6ac2c0f780c9be9fbd60c7c8631d26d7f39907663d276d1b3a73f9450c6b7', '977291a3991beefef23173c0cda05cfe80270c2695ab9e6be226717f2e14f542'),
        'OOF_F3_2d_guided': ('17f1b06d035907a9000169589f4c2b5ef8ccf797babd5f878f5356b34b3fa0db', '9e1b1ff276f6d4dc05fb000b483bfe15879bb7061bf3b3356f2e3e700111af11'),
        'FULL_1d': ('d8e69392623512622c8d8e6d986195679c46baa272cf306fd1258fb7d2b23706', '5eca5877d8e03fb6625e549426099a5ab6f3463a80483e935884d3992fccbd91'),
        'FULL_2d_guided': ('776ca83bdb470b52c0fd7752a69940f8b14fa3d7590f280872c9891193409916', '73f9e5ebd61dcdba72f04c5db41ce7dca6ded7a85f714bf4019642665eb839cc'),
    },
    1003: {
        'OOF_F0_1d': ('163e23047d303ff4b908bec07924406bcf1c15652f11eb87e1126da78e56785d', 'adb66236badfa5917a0dda8bdbe2ec1b9edbb073707f74d6b807aaf97d4ddbec'),
        'OOF_F0_2d_guided': ('cefe39098602a88ee4cfbf0996780abaf6ba5f08a8406fd8a7062483ef7d9e70', 'e2819d51c1d4db9286986f55aae3af308b5f5bebf6859d132b44f5681ffeb2fa'),
        'OOF_F1_1d': ('4a34640351f7814cb26b2bd63e350a4e37019568ed54ce2a8f5694351f78ed54', '2062fb3ab753b84aa7c8580ccc38a1c0625ea944f9845ec450ce6ca60d746e75'),
        'OOF_F1_2d_guided': ('1f54250cef7a13da87abd7e31a28810752a5f684aeb4f18ae8acda1a51257603', '2161561fb1aaaae4a223779a606cd742d984a1bdada5f678838f65a92ba62c96'),
        'OOF_F2_1d': ('f6118405452d5436f35bf5daf78d2661be54322ab1895e28e029d2b2ab44af83', 'e85aa35168903d6494ad3a1cda58db997c17f4f0573cbe7fb44f0f4f90324d03'),
        'OOF_F2_2d_guided': ('a739ddebc5cca761afb309eacff8cb571301710039d142fc40d91b2943765229', 'd158e11174ff679b41ce27bbd6fd2d178e4246e94ef43a967f1126efa1f78540'),
        'OOF_F3_1d': ('10005ee96704f9d9e799cd23c34b035c4734e82cbd29b949e57c25103d2a2fdd', 'd2e91813573e123c5fc1d800c62e3793155041f04ce62c006d48376d2b1627ad'),
        'OOF_F3_2d_guided': ('7815e6dee0f7d2c719dc2bd41c17f6f2b2c5adb44ba24e3266938c59dc7d840e', '4c101c92b825cc4ddff40052cf2bc4b387aad404a199bd1bd52a35dd6987c57a'),
        'FULL_1d': ('a6b376389c8f6f4242248ad72942e35c069e4ea70f642dc42fd0b94be5b15709', '7e32862fe61c79a0bda3686e90b8a25838d3c2705de72d84e3b3e98fdb33623b'),
        'FULL_2d_guided': ('a0dd55d355b55710add3c3c077a5e09df24fe7540f01318ba4980a5962b42451', 'e1fee88a776258bde3d33aaee3ca3167beb5361acd49fcd907b60d9be0f3eac0'),
    },
}


@dataclasses.dataclass(frozen=True)
class RegimePolicy:
    """Predeclared B3.2-C Two-Regime + 1D-Dominance Guard constants."""
    high_ref_snr: float = 15.0
    low_ref_snr: float = 5.0
    high_clean_weight: float = 2.5
    high_15_weight: float = 2.0
    high_5_weak_weight: float = 0.35
    high_5_strong_weight: float = 0.75
    low_clean_weight: float = 0.5
    low_15_weight: float = 0.75
    low_5_weight: float = 1.75
    regime_width: float = 0.30
    extreme_width: float = 0.22
    regime_delta_floor: float = 0.15
    extreme_quantile: float = 20.0
    extreme_offset: float = 0.10
    guard_delta: float = 0.06
    low_win_threshold: float = 0.36
    damping_weak: float = 5.5
    damping_strong: float = 3.0
    extreme_lock: float = 0.15
    extreme_gate_threshold: float = 0.50
    extreme_margin_floor: float = 0.08
    low_strength_extreme: float = 0.75
    gate_cap: float = 0.96
    min_informed_groups_per_target_per_regime: int = 5


POLICY = RegimePolicy()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _sanitize_json(x):
    if isinstance(x, dict):
        return {str(k): _sanitize_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_sanitize_json(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        val = float(x)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(x, np.ndarray):
        return _sanitize_json(x.tolist())
    return x


def write_json_atomic(path: Path, obj: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_obj = _sanitize_json(obj)
    tmp = path.with_name(path.name + '.tmp.' + uuid.uuid4().hex)
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(clean_obj, f, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_pinned_module(path: str | Path, name: str, expected_sha: str):
    p = Path(path)
    if not p.is_file() or sha_file(p) != expected_sha:
        raise RuntimeError(f'Pinned module {name} SHA mismatch at {p}')
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def normalize_stem_from_sample_id(sample_id: str) -> str:
    parts = str(sample_id).split('/')
    if len(parts) != 3:
        raise RuntimeError(f'Invalid sample_id format: {sample_id}')
    split, label, stem = parts
    if split not in ('train', 'val'):
        raise RuntimeError(f'Forbidden split in sample_id: {sample_id}')
    base_stem = re.sub(r'_aug[0-9]+$', '', stem)
    return f'{label}::{base_stem}'


def find_noisy_cache_dir(candidates: list[str | Path], search_roots: list[str | Path] | None = None) -> Path:
    for c in candidates:
        if not c:
            continue
        p = Path(c)
        if (p / 'CACHE_CONTRACT.json').is_file() and (p / 'INDEX.csv').is_file():
            return p
        sub = p / 'DATA_7979fbfba6f1b800'
        if (sub / 'CACHE_CONTRACT.json').is_file() and (sub / 'INDEX.csv').is_file():
            return sub
    for root in (search_roots or []):
        r = Path(root)
        if not r.is_dir():
            continue
        for hit in r.rglob('CACHE_CONTRACT.json'):
            parent = hit.parent
            if parent.name == 'DATA_7979fbfba6f1b800' and (parent / 'INDEX.csv').is_file():
                return parent
    raise FileNotFoundError(
        'Cannot find N2V6_NOISY_CACHE_V1/DATA_7979fbfba6f1b800 on Drive. '
        'Provide the approved cache path explicitly.'
    )


def audit_noisy_cache(cache_dir: str | Path, snrs_to_eval=SNRS_DB, run_train_oof: bool = True) -> dict:
    cache_dir = Path(cache_dir)
    contract_p = cache_dir / 'CACHE_CONTRACT.json'
    status_p = cache_dir / 'CACHE_STATUS.json'
    index_p = cache_dir / 'INDEX.csv'
    for p in (contract_p, status_p, index_p):
        if not p.is_file():
            raise RuntimeError(f'Noisy cache missing required file: {p}')
    contract = json.loads(contract_p.read_text(encoding='utf-8'))
    status = json.loads(status_p.read_text(encoding='utf-8'))
    if status.get('status') != 'COMPLETE' or status.get('complete') is not True:
        raise RuntimeError(f'Noisy cache is not COMPLETE: {status}')
    if status.get('no_test') is not True or status.get('not_freeze') is not True:
        raise RuntimeError('Noisy cache status violates no_test/not_freeze guard')
    if contract.get('schema') != 'N2V6_NOISY_PAIRED_CWT_V1':
        raise RuntimeError(f'Unexpected noisy cache schema: {contract.get("schema")}')
    if contract.get('source_sha256') != PINNED_B2_SHA:
        raise RuntimeError(f'Noisy cache B2 source SHA mismatch: {contract.get("source_sha256")}')
    if contract.get('signature') != EXPECTED_CACHE_SIGNATURE or status.get('signature') != EXPECTED_CACHE_SIGNATURE:
        raise RuntimeError('Noisy cache signature mismatch')

    df = pd.read_csv(index_p)
    required_cols = {'sample_id', 'split', 'label', 'protocol', 'snr_db', 'noise_rep',
                     'chunk', 'offset', 'mat_sha256', 'png_sha256', 'chunk_sha256'}
    if not required_cols.issubset(set(df.columns)):
        raise RuntimeError(f'INDEX.csv missing columns: {required_cols - set(df.columns)}')
    if not set(df['split'].unique()) <= {'train', 'val'}:
        raise RuntimeError(f'Forbidden split in INDEX.csv: {df["split"].unique()}')
    if any(str(s).startswith('test/') for s in df['sample_id']):
        raise RuntimeError('Forbidden test/ sample_id in INDEX.csv')

    for snr in snrs_to_eval:
        for proto in PROTOCOLS:
            for rep in VAL_REPS:
                sub = df[(df['split'] == 'val') & (df['protocol'] == proto) &
                         (df['snr_db'] == snr) & (df['noise_rep'] == rep)]
                if len(sub) != 232 or sub['sample_id'].nunique() != 232:
                    raise RuntimeError(f'Incomplete val slice ({proto}, {snr}dB, rep={rep}): {len(sub)}')
            if run_train_oof:
                sub_tr = df[(df['split'] == 'train') & (df['protocol'] == proto) &
                            (df['snr_db'] == snr) & (df['noise_rep'] == 0)]
                if len(sub_tr) != 1393 or sub_tr['sample_id'].nunique() != 1393:
                    raise RuntimeError(f'Incomplete train slice ({proto}, {snr}dB, rep=0): {len(sub_tr)}')

    return {
        'cache_dir': str(cache_dir),
        'signature': contract['signature'],
        'contract': contract,
        'status': status,
        'index_df': df,
        'index_sha256': sha_file(index_p),
    }


def load_and_verify_noisy_slice(cache_dir: str | Path, index_df: pd.DataFrame,
                                split: str, protocol: str, snr_db: int, noise_rep: int,
                                target_sample_ids: list[str], g27_mod) -> dict:
    """Read all chunks for (split, protocol, snr_db, noise_rep), verify chunk SHA-256 and
    receipt, and align arrays strictly to target_sample_ids."""
    cache_dir = Path(cache_dir)
    sub = index_df[(index_df['split'] == split) &
                   (index_df['protocol'] == protocol) &
                   (index_df['snr_db'] == int(snr_db)) &
                   (index_df['noise_rep'] == int(noise_rep))]
    expected_n = len(target_sample_ids)
    if len(sub) != expected_n:
        raise RuntimeError(f'Slice row count {len(sub)} != expected {expected_n} for {(split, protocol, snr_db, noise_rep)}')

    sample_to_pos = {sid: idx for idx, sid in enumerate(target_sample_ids)}
    if len(sample_to_pos) != expected_n:
        raise RuntimeError('Duplicate sample_id in target_sample_ids')
    if set(sub['sample_id'].tolist()) != set(target_sample_ids):
        raise RuntimeError(f'Slice sample_id set mismatch for {(split, protocol, snr_db, noise_rep)}')

    voltage = np.empty((expected_n, 1280), dtype=np.float64)
    f6 = np.empty((expected_n, 6), dtype=np.float64)
    rgb = np.empty((expected_n, 224, 224, 3), dtype=np.uint8)
    measured_snr = np.empty(expected_n, dtype=np.float64)
    covered = np.zeros(expected_n, dtype=int)

    for chunk_rel, grp in sub.groupby('chunk', sort=False):
        chunk_path = cache_dir / chunk_rel
        receipt_path = Path(str(chunk_path) + '.receipt.json')
        if not chunk_path.is_file():
            raise FileNotFoundError(f'Missing noisy chunk file: {chunk_path}')
        expected_shas = grp['chunk_sha256'].unique()
        if len(expected_shas) != 1:
            raise RuntimeError(f'Inconsistent chunk_sha256 in INDEX.csv for {chunk_rel}')
        actual_sha = sha_file(chunk_path)
        if actual_sha != expected_shas[0]:
            raise RuntimeError(f'Chunk SHA-256 mismatch for {chunk_path}: {actual_sha} != {expected_shas[0]}')
        if receipt_path.is_file():
            rec = json.loads(receipt_path.read_text(encoding='utf-8'))
            if rec.get('sha256') != actual_sha or rec.get('split') != split or int(rec.get('snr_db')) != int(snr_db):
                raise RuntimeError(f'Chunk receipt mismatch: {receipt_path}')

        with np.load(chunk_path, allow_pickle=False) as nz:
            c_ids = nz['sample_ids'].tolist()
            c_v = nz['voltage']
            c_f6 = nz['f6']
            c_rgb = nz['rgb']
            c_snr = nz['measured_snr_db']
            for row in grp.itertuples():
                off = int(row.offset)
                if c_ids[off] != row.sample_id:
                    raise RuntimeError(f'Chunk sample_id mismatch at {chunk_rel}[{off}]: {c_ids[off]} != {row.sample_id}')
                dst = sample_to_pos[row.sample_id]
                voltage[dst] = c_v[off]
                f6[dst] = c_f6[off]
                rgb[dst] = c_rgb[off]
                measured_snr[dst] = float(c_snr[off])
                covered[dst] += 1

    if not np.all(covered == 1):
        raise RuntimeError(f'Incomplete or duplicate sample coverage in {(split, protocol, snr_db, noise_rep)}')
    cwt5 = g27_mod.cwt5_from_rgb(rgb)
    if cwt5.shape != (expected_n, 5) or not np.isfinite(cwt5).all():
        raise RuntimeError('Non-finite cwt5 computed on noisy slice')
    return {
        'sample_ids': list(target_sample_ids),
        'voltage': voltage,
        'f6': f6,
        'rgb': rgb,
        'cwt5': cwt5,
        'measured_snr_db': measured_snr,
    }


def verify_and_audit_clean_seed(seed: int, stage_dirs: list[str | Path], gate_dirs: list[str | Path],
                                require_oof: bool = True) -> dict:
    """Locate and strictly verify a completed Clean SS6 seed (stage predictions,
    checkpoints, and Clean Gate results)."""
    tags = ['FULL_1d', 'FULL_2d_guided']
    if require_oof:
        for f in OOF_FOLDS:
            tags.extend([f'OOF_F{f}_1d', f'OOF_F{f}_2d_guided'])

    chosen_stage_dir = None
    stage_meta = {}
    stage_errors = []
    for cand in stage_dirs:
        if not cand:
            continue
        d = Path(cand)
        if not d.is_dir():
            continue
        ok_all = True
        cur_meta = {}
        for tag in tags:
            npz_p = d / 'PREDICTIONS' / f'{tag}.npz'
            json_p = d / 'PREDICTIONS' / f'{tag}.json'
            if not (npz_p.is_file() and json_p.is_file()):
                ok_all = False
                stage_errors.append(f'{d}: missing PREDICTIONS/{tag}.npz or .json')
                break
            m = json.loads(json_p.read_text(encoding='utf-8'))
            if m.get('tag') != tag or sha_file(npz_p) != m.get('sha256'):
                ok_all = False
                stage_errors.append(f'{d}: checksum mismatch on PREDICTIONS/{tag}.npz')
                break
            ck = m.get('checkpoint', {})
            sig = ck.get('signature')
            rel = ck.get('path')
            ck_p = d / str(rel)
            sc_p = Path(str(ck_p) + '.integrity.json')
            if not (ck_p.is_file() and sc_p.is_file()):
                ok_all = False
                stage_errors.append(f'{d}: missing checkpoint {rel} or sidecar')
                break
            sc = json.loads(sc_p.read_text(encoding='utf-8'))
            ck_sha = sha_file(ck_p)
            if ck_sha != ck.get('sha256') or ck_sha != sc.get('sha256'):
                ok_all = False
                stage_errors.append(f'{d}: checkpoint SHA mismatch on {rel}')
                break
            if seed in PINNED_SS6_CKPTS and tag in PINNED_SS6_CKPTS[seed]:
                want_sig, want_sha = PINNED_SS6_CKPTS[seed][tag]
                if sig != want_sig or ck_sha != want_sha:
                    ok_all = False
                    stage_errors.append(f'{d}: pinned checkpoint identity mismatch on {tag}')
                    break
            cur_meta[tag] = {
                'npz_path': str(npz_p),
                'json_path': str(json_p),
                'ckpt_path': str(ck_p),
                'ckpt_sha256': ck_sha,
                'ckpt_signature': sig,
                'contract_sha256': m.get('extra', {}).get('contract_sha256'),
            }
        if ok_all:
            chosen_stage_dir = d
            stage_meta = cur_meta
            break

    if chosen_stage_dir is None:
        return {
            'seed': seed,
            'ok': False,
            'status': 'CLEAN_STAGE_OR_CKPT_NOT_FOUND',
            'errors': stage_errors or [f'No valid stage/checkpoint directory found for seed {seed}'],
        }

    chosen_gate_dir = None
    gate_res = None
    train_cv_npz = None
    val_clean_npz = None
    for cand in list(gate_dirs) + [chosen_stage_dir]:
        if not cand:
            continue
        gd = Path(cand)
        res_p = gd / 'G15_G27_RESULTS.json'
        man_p = gd / 'COMPLETE_MANIFEST.json'
        if not (res_p.is_file() and man_p.is_file()):
            continue
        man = json.loads(man_p.read_text(encoding='utf-8'))
        if man.get('status') != 'COMPLETE' or man.get('no_test') is not True:
            continue
        if (man.get('no_freeze') is not True) and (man.get('not_freeze') is not True):
            continue
        files_ok = True
        for fn, want_h in man.get('files', {}).items():
            fp = gd / fn
            if not fp.is_file() or sha_file(fp) != want_h:
                files_ok = False
                break
        if not files_ok:
            continue
        tr_p = gd / 'G15_G27_TRAIN_META_CV.npz'
        if not tr_p.is_file():
            tr_p = gd / 'TRAIN_OOF_META_CV_G15_G27_PREDICTIONS.npz'
        vl_p = gd / 'G15_G27_VALIDATION.npz'
        if not vl_p.is_file():
            vl_p = gd / 'VAL_CLEAN_G15_G27_PREDICTIONS.npz'
        if not (tr_p.is_file() and vl_p.is_file()):
            continue
        chosen_gate_dir = gd
        gate_res = json.loads(res_p.read_text(encoding='utf-8'))
        train_cv_npz = str(tr_p)
        val_clean_npz = str(vl_p)
        break

    if chosen_gate_dir is None:
        return {
            'seed': seed,
            'ok': False,
            'status': 'CLEAN_GATE_RESULTS_NOT_FOUND',
            'errors': [f'No verified G15_G27_RESULTS.json + COMPLETE_MANIFEST.json found for seed {seed}'],
        }

    # Load Clean OOF and Clean Val arrays
    with np.load(train_cv_npz, allow_pickle=False) as tr_z:
        train_ids = (tr_z['ids'] if 'ids' in tr_z else tr_z['sample_id']).tolist()
        y_train = (tr_z['label'] if 'label' in tr_z else tr_z['y_true']).astype(np.int64).copy()
        # Replay FP64 V3 writes `fold`; current Multi-Seed writes `oof_fold`.
        fold_key = 'oof_fold' if 'oof_fold' in tr_z.files else 'fold' if 'fold' in tr_z.files else None
        if fold_key is None:
            raise RuntimeError(f'Seed {seed} clean meta NPZ missing both oof_fold and fold')
        oof_fold = tr_z[fold_key].astype(np.int64).copy()
        if oof_fold.shape != (len(train_ids),) or not np.all(np.isin(oof_fold, OOF_FOLDS)):
            raise RuntimeError(f'Seed {seed} invalid OOF fold mapping')
    with np.load(val_clean_npz, allow_pickle=False) as vl_z:
        val_ids = (vl_z['ids'] if 'ids' in vl_z else vl_z['sample_id']).tolist()
        y_val = (vl_z['label'] if 'label' in vl_z else vl_z['y_true']).astype(np.int64).copy()

    # Load Clean FULL logits & f6_std
    with np.load(stage_meta['FULL_1d']['npz_path'], allow_pickle=False) as f1:
        assert f1['ids'].tolist() == val_ids, 'FULL_1d ids mismatch'
        clean_val_z1 = f1['logits'].astype(np.float64).copy()
        clean_val_f6 = f1['f6_std'].astype(np.float64).copy()
    with np.load(stage_meta['FULL_2d_guided']['npz_path'], allow_pickle=False) as f2:
        assert f2['ids'].tolist() == val_ids, 'FULL_2d_guided ids mismatch'
        clean_val_z2 = f2['logits'].astype(np.float64).copy()

    clean_oof_z1 = np.full((len(train_ids), 4), np.nan, dtype=np.float64)
    clean_oof_z2 = np.full((len(train_ids), 4), np.nan, dtype=np.float64)
    clean_oof_f6 = np.full((len(train_ids), 6), np.nan, dtype=np.float64)
    fold_hold_ids = {}
    if require_oof:
        pos_map = {sid: idx for idx, sid in enumerate(train_ids)}
        for f in OOF_FOLDS:
            t1 = f'OOF_F{f}_1d'
            t2 = f'OOF_F{f}_2d_guided'
            with np.load(stage_meta[t1]['npz_path'], allow_pickle=False) as zf1, \
                 np.load(stage_meta[t2]['npz_path'], allow_pickle=False) as zf2:
                ids1 = zf1['ids'].tolist()
                ids2 = zf2['ids'].tolist()
                if ids1 != ids2:
                    raise RuntimeError(f'Seed {seed} fold F{f} 1D/2D hold IDs differ')
                fold_hold_ids[f] = ids1
                pos = np.asarray([pos_map[s] for s in ids1], dtype=int)
                if not np.all(oof_fold[pos] == f):
                    raise RuntimeError(f'Seed {seed} fold F{f} index mismatch against oof_fold')
                clean_oof_z1[pos] = zf1['logits'].astype(np.float64)
                clean_oof_z2[pos] = zf2['logits'].astype(np.float64)
                clean_oof_f6[pos] = zf1['f6_std'].astype(np.float64)
        if not (np.isfinite(clean_oof_z1).all() and np.isfinite(clean_oof_z2).all() and np.isfinite(clean_oof_f6).all()):
            raise RuntimeError(f'Seed {seed} Clean OOF logits/f6 incomplete')

    temps = gate_res.get('temperature') or gate_res.get('temperatures')
    if not (isinstance(temps, list) and len(temps) == 2):
        raise RuntimeError(f'Seed {seed} missing temperatures in G15_G27_RESULTS.json')

    return {
        'seed': seed,
        'ok': True,
        'status': 'CLEAN_SEED_VERIFIED',
        'stage_dir': str(chosen_stage_dir),
        'gate_dir': str(chosen_gate_dir),
        'stage_meta': stage_meta,
        'gate_res': gate_res,
        'clean_temperatures': [float(temps[0]), float(temps[1])],
        'clean_G15': gate_res['G15'],
        'clean_G27': gate_res['G27'],
        'train_ids': train_ids,
        'y_train': y_train,
        'oof_fold': oof_fold,
        'fold_hold_ids': fold_hold_ids,
        'clean_oof_z1': clean_oof_z1,
        'clean_oof_z2': clean_oof_z2,
        'clean_oof_f6': clean_oof_f6,
        'val_ids': val_ids,
        'y_val': y_val,
        'clean_val_z1': clean_val_z1,
        'clean_val_z2': clean_val_z2,
        'clean_val_f6': clean_val_f6,
    }


def forward_1d_2d_pair(model_1d, model_2d, scaler_dict: dict,
                       voltage: np.ndarray, f6: np.ndarray, rgb: np.ndarray,
                       device: str = 'cuda', batch_size: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact B2.3 preprocessing and forward pass for a (1d, 2d-guided) model pair."""
    import torch
    n = len(voltage)
    mean = np.asarray(scaler_dict['mean'], dtype=np.float64)
    scale = np.asarray(scaler_dict['scale'], dtype=np.float64)
    f6_std_f32 = np.clip((np.asarray(f6, dtype=np.float64) - mean) / scale, -5.0, 5.0).astype(np.float32)
    f6_std_f64 = f6_std_f32.astype(np.float64)

    med = np.median(voltage, axis=1, keepdims=True)
    vc = voltage - med
    x1d_all = (vc / (np.abs(vc).max(axis=1, keepdims=True) + 1e-8)).astype(np.float32)

    z1_list, z2_list = [], []
    dev = torch.device(device)
    model_1d.eval()
    model_2d.eval()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            t_x1d = torch.from_numpy(x1d_all[start:stop]).unsqueeze(1).to(dev)
            t_feat = torch.from_numpy(f6_std_f32[start:stop]).to(dev)
            t_x2d = torch.from_numpy(rgb[start:stop]).permute(0, 3, 1, 2).float().div_(255.0).to(dev)
            b = {'x1d': t_x1d, 'features': t_feat, 'x2d': t_x2d}
            out1 = model_1d(b)['logits'].detach().cpu().numpy().astype(np.float64)
            out2 = model_2d(b)['logits'].detach().cpu().numpy().astype(np.float64)
            z1_list.append(out1)
            z2_list.append(out2)
    z1 = np.concatenate(z1_list, axis=0)
    z2 = np.concatenate(z2_list, axis=0)
    if z1.shape != (n, 4) or z2.shape != (n, 4) or not (np.isfinite(z1).all() and np.isfinite(z2).all()):
        raise RuntimeError('Non-finite logits from forward_1d_2d_pair')
    return z1, z2, f6_std_f64


def load_seed_models_for_inference(seed_info: dict, b2_mod, device: str = 'cuda', load_oof: bool = True) -> dict:
    """Load verified COMPLETE.pt checkpoints into B2.build_model instances on device."""
    import torch
    cfg = b2_mod.CFG(backbones='SS6', branches='1d,2d-guided', device=device, amp=False, deterministic=True)
    tags = ['FULL_1d', 'FULL_2d_guided']
    if load_oof:
        for f in OOF_FOLDS:
            tags.extend([f'OOF_F{f}_1d', f'OOF_F{f}_2d_guided'])
    loaded = {}
    for tag in tags:
        meta = seed_info['stage_meta'][tag]
        ck_p = Path(meta['ckpt_path'])
        if sha_file(ck_p) != meta['ckpt_sha256']:
            raise RuntimeError(f'Checkpoint SHA changed before load: {ck_p}')
        blob = torch.load(ck_p, map_location='cpu', weights_only=True)
        if blob.get('status') != 'complete' or blob.get('signature') != meta['ckpt_signature']:
            raise RuntimeError(f'Invalid checkpoint status/signature in {ck_p}')
        idty = blob['identity']
        if b2_mod.digest(idty) != meta['ckpt_signature']:
            raise RuntimeError(f'Checkpoint identity digest mismatch in {ck_p}')
        branch = '1d' if tag.endswith('_1d') else '2d-guided'
        if idty.get('backbone') != 'SS6' or idty.get('branch') != branch:
            raise RuntimeError(f'Checkpoint backbone/branch mismatch in {ck_p}')
        model = b2_mod.build_model(branch, 'SS6', cfg).to(device).eval()
        model.load_state_dict(blob['best_state'], strict=True)
        loaded[tag] = {
            'model': model,
            'scaler': idty['fit']['scaler'],
            'signature': meta['ckpt_signature'],
            'sha256': meta['ckpt_sha256'],
        }
    return loaded


def slice_cache_paths(out_root: Path, seed: int, split: str, protocol: str, snr_db: int, rep: int) -> tuple[Path, Path]:
    tag = f'{split}_{protocol}_snr{int(snr_db):02d}_rep{int(rep):02d}'
    base = Path(out_root) / f'SS6_S{seed}_NOISY_EVAL' / 'PREDICTIONS' / tag
    return base.with_suffix('.npz'), base.with_suffix('.json')


def load_cached_slice_pred(out_root: Path, seed: int, split: str, protocol: str, snr_db: int, rep: int,
                           expected_ids: list[str], cache_signature: str) -> dict | None:
    npz_p, json_p = slice_cache_paths(out_root, seed, split, protocol, snr_db, rep)
    if not (npz_p.is_file() and json_p.is_file()):
        return None
    try:
        meta = json.loads(json_p.read_text(encoding='utf-8'))
        if meta.get('seed') != seed or meta.get('split') != split or meta.get('protocol') != protocol:
            return None
        if int(meta.get('snr_db', -1)) != int(snr_db) or int(meta.get('noise_rep', -1)) != int(rep):
            return None
        if meta.get('noisy_cache_signature') != cache_signature:
            return None
        if sha_file(npz_p) != meta.get('sha256'):
            return None
        with np.load(npz_p, allow_pickle=False) as nz:
            ids = nz['ids'].tolist()
            if ids != list(expected_ids):
                return None
            z1 = nz['logits_1d'].astype(np.float64).copy()
            z2 = nz['logits_2d'].astype(np.float64).copy()
            f6_std = nz['f6_std'].astype(np.float64).copy()
            cwt5 = nz['cwt5'].astype(np.float64).copy()
            msnr = nz['measured_snr_db'].astype(np.float64).copy()
        n = len(expected_ids)
        if z1.shape != (n, 4) or z2.shape != (n, 4) or f6_std.shape != (n, 6) or cwt5.shape != (n, 5):
            return None
        if not (np.isfinite(z1).all() and np.isfinite(z2).all() and np.isfinite(f6_std).all() and np.isfinite(cwt5).all()):
            return None
        return {'ids': ids, 'logits_1d': z1, 'logits_2d': z2, 'f6_std': f6_std, 'cwt5': cwt5, 'measured_snr_db': msnr, 'reused': True}
    except Exception:
        return None


def save_cached_slice_pred(out_root: Path, seed: int, split: str, protocol: str, snr_db: int, rep: int,
                           ids: list[str], z1: np.ndarray, z2: np.ndarray, f6_std: np.ndarray,
                           cwt5: np.ndarray, measured_snr_db: np.ndarray,
                           cache_signature: str, ckpt_shas: dict):
    npz_p, json_p = slice_cache_paths(out_root, seed, split, protocol, snr_db, rep)
    npz_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = npz_p.with_name(npz_p.name + '.tmp.' + uuid.uuid4().hex)
    with tmp_npz.open('wb') as fh:
        np.savez_compressed(
            fh,
            ids=np.asarray(ids),
            logits_1d=np.asarray(z1, dtype=np.float64),
            logits_2d=np.asarray(z2, dtype=np.float64),
            f6_std=np.asarray(f6_std, dtype=np.float64),
            cwt5=np.asarray(cwt5, dtype=np.float64),
            measured_snr_db=np.asarray(measured_snr_db, dtype=np.float64),
        )
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_npz, npz_p)
    digest = sha_file(npz_p)
    meta = {
        'orch_version': ORCH_VERSION,
        'seed': int(seed),
        'split': split,
        'protocol': protocol,
        'snr_db': int(snr_db),
        'noise_rep': int(rep),
        'n': len(ids),
        'sha256': digest,
        'noisy_cache_signature': cache_signature,
        'checkpoint_sha256s': ckpt_shas,
    }
    write_json_atomic(json_p, meta)


def fit_temperature(z: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    w = np.asarray(w, dtype=np.float64)
    def objective(logt):
        p = softmax(z / np.exp(logt), axis=1)
        return float(np.average(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-12)), weights=w))
    r = minimize_scalar(objective, bounds=(np.log(0.5), np.log(8.0)), method='bounded', options={'xatol': 1e-5})
    if not r.success:
        raise RuntimeError('Temperature optimizer failed')
    return float(np.exp(r.x))


def group_weights_from_keys(groups: np.ndarray | list[str]) -> np.ndarray:
    c = Counter(groups)
    return np.array([1.0 / c[g] for g in groups], dtype=np.float64)


def fit_gate_logistic(x: np.ndarray, y: np.ndarray, w: np.ndarray, C: float, seed: int) -> dict:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    w = np.asarray(w, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] not in (15, 27):
        raise RuntimeError(f'Invalid gate feature shape: {x.shape}')
    ix1 = x[:, 7:11].argmax(1)
    ix2 = x[:, 11:15].argmax(1)
    informed = (y == ix1) ^ (y == ix2)
    target = (y == ix2).astype(np.int64)
    count = np.bincount(target[informed], minlength=2)
    if int(count.min()) < 5:
        return {
            'kind': 'FIXED_UNIFORM_INSUFFICIENT_INFORMED',
            'informed': int(informed.sum()),
            'target_counts': count.tolist(),
            'C': float(C),
        }
    fitted = _fit_std_logreg(x[informed], target[informed], w[informed], float(C), balanced=True, seed=int(seed))
    return {
        'kind': 'LOGISTIC_INFORMED',
        'informed': int(informed.sum()),
        'target_counts': count.tolist(),
        'C': float(C),
        **fitted,
    }


def apply_serialized_gate(g: dict, x: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    if g.get('kind') != 'LOGISTIC_INFORMED' or 'scaler_mean' not in g:
        alpha = np.full(len(p1), 0.5, dtype=np.float64)
        return 0.5 * (p1 + p2), alpha
    mean = np.asarray(g['scaler_mean'], dtype=np.float64)
    scale = np.asarray(g['scaler_scale'], dtype=np.float64)
    weights = np.asarray(g['weights'], dtype=np.float64)
    intercept = np.asarray(g['intercept'], dtype=np.float64)
    logits = ((np.asarray(x, dtype=np.float64) - mean) / scale) @ weights.T + intercept
    alpha = expit(logits)[:, 0]
    probs = (1.0 - alpha[:, None]) * p1 + alpha[:, None] * p2
    return probs, alpha


def fit_two_regime_gate(z1: np.ndarray, z2: np.ndarray, f6: np.ndarray, cwt5: np.ndarray,
                        y: np.ndarray, groups: np.ndarray, cond_tags: list[tuple[str, float | None]],
                        g27_mod, C: float = 0.25, seed: int = 1001, p: RegimePolicy = POLICY) -> dict:
    """Fit B3.2-C Two-Regime + 1D-Dominance Guard model on CLEAN + 15dB + 5dB OOF rows."""
    n = len(y)
    high = np.zeros(n, dtype=bool)
    low = np.zeros(n, dtype=bool)
    clean = np.zeros(n, dtype=bool)
    fifteen = np.zeros(n, dtype=bool)
    for idx, (proto, snr) in enumerate(cond_tags):
        if proto == 'CLEAN' or snr is None:
            clean[idx] = True
            high[idx] = True
        elif float(snr) == p.high_ref_snr:
            fifteen[idx] = True
            high[idx] = True
        elif float(snr) == p.low_ref_snr:
            low[idx] = True
        else:
            raise RuntimeError(f'Unsupported SNR {snr} in fit_two_regime_gate; only CLEAN/15/5 allowed')

    has_clean = bool(clean.any())
    w_grp = group_weights_from_keys(groups)
    t1 = fit_temperature(z1, y, w_grp)
    t2 = fit_temperature(z2, y, w_grp)
    p1 = softmax(z1 / t1, axis=1)
    p2 = softmax(z2 / t2, axis=1)
    x27 = g27_mod.g27_matrix(p1, p2, f6, cwt5)
    informed = (p1.argmax(1) == y) ^ (p2.argmax(1) == y)
    target = ((p1.argmax(1) != y) & (p2.argmax(1) == y)).astype(np.int64)

    for regime_name, mask in (('high', high), ('low', low)):
        ii = np.flatnonzero(informed & mask)
        for cls in (0, 1):
            u_grps = {groups[i] for i in ii if target[i] == cls}
            if len(u_grps) < p.min_informed_groups_per_target_per_regime:
                return {
                    'status': 'NOT_EVALUABLE',
                    'reason': f'INSUFFICIENT_INFORMED_GROUPS_{regime_name.upper()}_TARGET{cls}={len(u_grps)}',
                    'temperatures': [t1, t2],
                }

    r15 = cwt5[fifteen, 4]
    r5 = cwt5[low, 4]
    if len(r15) == 0 or len(r5) == 0:
        return {'status': 'NOT_EVALUABLE', 'reason': 'MISSING_15_OR_5_REFERENCE_ROWS', 'temperatures': [t1, t2]}
    r15mean = float(np.mean(r15))
    r5mean = float(np.mean(r5))
    q20 = float(np.percentile(r5, p.extreme_quantile))
    if r15mean <= r5mean:
        return {
            'status': 'NOT_EVALUABLE',
            'reason': f'CWT_CONCENTRATION_PROXY_NOT_ORDERED_15_ABOVE_5 ({r15mean:.4f} <= {r5mean:.4f})',
            'temperatures': [t1, t2],
        }

    low_i = np.flatnonzero(informed & low)
    lowwins = float(np.average(target[low_i], weights=w_grp[low_i]))
    wh = np.empty(n, dtype=np.float64)
    wl = np.empty(n, dtype=np.float64)
    if has_clean:
        wh[clean] = p.high_clean_weight
        wl[clean] = p.low_clean_weight
    wh[fifteen] = p.high_15_weight
    wl[fifteen] = p.low_15_weight
    wh[low] = p.high_5_weak_weight if lowwins < p.low_win_threshold else p.high_5_strong_weight
    wl[low] = p.low_5_weight

    m_high = _fit_std_logreg(x27[informed], target[informed], w_grp[informed] * wh[informed], float(C), balanced=False, seed=int(seed))
    m_low = _fit_std_logreg(x27[informed], target[informed], w_grp[informed] * wl[informed], min(float(C), 0.25), balanced=False, seed=int(seed))
    return {
        'status': 'FITTED',
        'has_clean_in_fit': has_clean,
        'temperatures': [t1, t2],
        'r15_mean': r15mean,
        'r5_mean': r5mean,
        'r5_q20': q20,
        'low_2d_win_rate': lowwins,
        'n_informed': int(informed.sum()),
        'model_high': m_high,
        'model_low': m_low,
    }


def apply_two_regime_gate(state: dict, z1: np.ndarray, z2: np.ndarray, f6: np.ndarray, cwt5: np.ndarray,
                          g27_mod, guard: bool = False, p: RegimePolicy = POLICY) -> tuple[np.ndarray, np.ndarray]:
    t1, t2 = state['temperatures']
    p1 = softmax(np.asarray(z1, dtype=np.float64) / float(t1), axis=1)
    p2 = softmax(np.asarray(z2, dtype=np.float64) / float(t2), axis=1)
    if state.get('status') != 'FITTED':
        alpha = np.full(len(p1), 0.5, dtype=np.float64)
        return 0.5 * (p1 + p2), alpha

    x27 = g27_mod.g27_matrix(p1, p2, f6, cwt5)
    r = np.asarray(cwt5, dtype=np.float64)[:, 4]
    delta = max(state['r15_mean'] - state['r5_mean'], p.regime_delta_floor)
    mid = 0.5 * (state['r15_mean'] + state['r5_mean'])
    alpha_high = expit(np.clip((r - mid) / (p.regime_width * delta), -20.0, 20.0))
    threshold = state['r5_q20'] - p.extreme_offset * delta
    alpha_ext = expit(np.clip((threshold - r) / (p.extreme_width * delta), -20.0, 20.0))

    def _pred_p(m_dict):
        mean = np.asarray(m_dict['scaler_mean'], dtype=np.float64)
        scale = np.asarray(m_dict['scaler_scale'], dtype=np.float64)
        w = np.asarray(m_dict['weights'], dtype=np.float64)
        b = np.asarray(m_dict['intercept'], dtype=np.float64)
        return expit(((x27 - mean) / scale) @ w.T + b)[:, 0]

    phi = _pred_p(state['model_high'])
    plo = _pred_p(state['model_low'])
    raw = alpha_high * phi + (1.0 - alpha_high) * plo
    before = np.clip(raw, 0.0, p.gate_cap)
    after = before.copy()
    if guard:
        s1 = np.sort(p1, axis=1)
        s2 = np.sort(p2, axis=1)
        m1 = s1[:, -1] - s1[:, -2]
        m2 = s2[:, -1] - s2[:, -2]
        disagree = p1.argmax(1) != p2.argmax(1)
        deficit = np.maximum(0.0, m1 + p.guard_delta - m2)
        strength = (1.0 - alpha_high) + p.low_strength_extreme * alpha_ext
        kappa = p.damping_weak if state['low_2d_win_rate'] < p.low_win_threshold else p.damping_strong
        after *= np.exp(-kappa * strength * deficit * disagree)
        if state['low_2d_win_rate'] < p.low_win_threshold:
            lock = (alpha_ext > p.extreme_gate_threshold) & disagree & (m2 < m1 + max(p.guard_delta, p.extreme_margin_floor))
            after *= np.where(lock, p.extreme_lock, 1.0)
        after = np.clip(after, 0.0, p.gate_cap)
    probs = (1.0 - after[:, None]) * p1 + after[:, None] * p2
    return probs, after


def compute_metrics(y: np.ndarray, p: np.ndarray, alpha_2d: np.ndarray | None = None) -> dict:
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    if p.shape != (len(y), 4) or not np.isfinite(p).all() or p.min() < -1e-12 or np.max(np.abs(p.sum(axis=1) - 1.0)) > 1e-6:
        raise RuntimeError('Invalid probability matrix in compute_metrics')
    p = np.clip(p, 0.0, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    yp = p.argmax(1)
    conf = p.max(1)
    hit = (yp == y)
    bins = np.minimum((conf * 15).astype(int), 14)
    ece = sum(float((bins == b).mean() * abs(conf[bins == b].mean() - hit[bins == b].mean()))
              for b in range(15) if (bins == b).any())
    cm = np.zeros((4, 4), dtype=np.int64)
    for yt, ypr in zip(y, yp):
        cm[int(yt), int(ypr)] += 1
    precs, recs, f1s = [], [], []
    for c in range(4):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        pr_c = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rc_c = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_c = (2.0 * pr_c * rc_c / (pr_c + rc_c)) if (pr_c + rc_c) > 0 else 0.0
        precs.append(pr_c); recs.append(rc_c); f1s.append(f1_c)
    p_clip = np.clip(p, 1e-15, 1.0 - 1e-15)
    p_clip = p_clip / p_clip.sum(axis=1, keepdims=True)
    nll_val = float(-np.mean(np.log(p_clip[np.arange(len(y)), y])))
    res = {
        'accuracy': float(np.mean(yp == y)),
        'macro_f1': float(np.mean(f1s)),
        'macro_precision': float(np.mean(precs)),
        'macro_recall': float(np.mean(recs)),
        'nll': nll_val,
        'brier': float(np.mean(np.sum((p - np.eye(4)[y]) ** 2, axis=1))),
        'ece15': float(ece),
        'confusion_matrix': cm.tolist(),
        'internal_as_corona': int(cm[1, 2]),
        'corona_as_internal': int(cm[2, 1]),
        'mean_alpha_2d': float(np.mean(alpha_2d)) if alpha_2d is not None else float('nan'),
    }
    return res


def load_or_compute_clean_cwt5(scalo_root: str | Path | None, out_root: Path,
                               train_ids: list[str], val_ids: list[str],
                               b2_mod, g27_mod) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Load or compute CWT5 luminance proxies on the 1,625 original Clean PNGs."""
    cache_p = Path(out_root) / '_SHARED_CACHE' / 'CLEAN_ORIGINAL_PNG_CWT5.npz'
    cache_j = cache_p.with_suffix('.json')
    if cache_p.is_file() and cache_j.is_file():
        try:
            meta = json.loads(cache_j.read_text(encoding='utf-8'))
            if sha_file(cache_p) == meta.get('sha256'):
                with np.load(cache_p, allow_pickle=False) as nz:
                    if nz['train_ids'].tolist() == list(train_ids) and nz['val_ids'].tolist() == list(val_ids):
                        return nz['train_cwt5'].astype(np.float64).copy(), nz['val_cwt5'].astype(np.float64).copy()
        except Exception:
            pass
    if not scalo_root or not Path(scalo_root).is_dir():
        return None, None
    scalo_dir = Path(scalo_root)
    cfg = b2_mod.CFG(backbones='SS6', branches='1d,2d-guided')

    def _read_cwt5_for_ids(sids: list[str]) -> np.ndarray:
        imgs = []
        for sid in sids:
            sp, lbl, stem = sid.split('/')
            if sp not in ('train', 'val'):
                raise RuntimeError(f'Forbidden split {sp}')
            png_p = scalo_dir / sp / lbl / f'{stem}.png'
            if not png_p.is_file():
                raise FileNotFoundError(f'Missing clean scalogram PNG: {png_p}')
            imgs.append(b2_mod.load_png(png_p.read_bytes(), cfg))
        return g27_mod.cwt5_from_rgb(np.stack(imgs, axis=0))

    tr_cwt5 = _read_cwt5_for_ids(train_ids)
    vl_cwt5 = _read_cwt5_for_ids(val_ids)
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_p.with_name(cache_p.name + '.tmp.' + uuid.uuid4().hex)
    with tmp.open('wb') as fh:
        np.savez_compressed(fh, train_ids=np.asarray(train_ids), val_ids=np.asarray(val_ids),
                            train_cwt5=tr_cwt5, val_cwt5=vl_cwt5)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, cache_p)
    write_json_atomic(cache_j, {'sha256': sha_file(cache_p), 'n_train': len(train_ids), 'n_val': len(val_ids)})
    return tr_cwt5, vl_cwt5


def evaluate_seed_all_methods(seed_info: dict, val_slices: dict, train_slices: dict,
                              clean_tr_cwt5: np.ndarray | None, clean_vl_cwt5: np.ndarray | None,
                              g27_mod, snrs_to_eval=SNRS_DB, gate_C: float = 0.25) -> dict:
    """Evaluate all baseline and Gate methods for a single seed across all noisy slices."""
    seed = int(seed_info['seed'])
    y_train = seed_info['y_train']
    y_val = seed_info['y_val']
    train_ids = seed_info['train_ids']
    groups_single = np.asarray([normalize_stem_from_sample_id(s) for s in train_ids])

    # 1. Clean-OOF fitted Gate (already verified from Clean run)
    T_clean = seed_info['clean_temperatures']
    g15_clean = seed_info['clean_G15']
    g27_clean = seed_info['clean_G27']

    # 2. Fit Multi-SNR OOF Gates (15+5 dB reference & All-SNR) if train_slices present
    oof_15_5_state = None
    two_regime_state = None
    oof_all_state = None

    if train_slices:
        # Assemble 15+5 dB (+ Clean if clean_tr_cwt5 is available)
        blocks_z1, blocks_z2, blocks_f6, blocks_cwt5, blocks_y, blocks_grp, cond_tags = [], [], [], [], [], [], []
        if clean_tr_cwt5 is not None:
            blocks_z1.append(seed_info['clean_oof_z1'])
            blocks_z2.append(seed_info['clean_oof_z2'])
            blocks_f6.append(seed_info['clean_oof_f6'])
            blocks_cwt5.append(clean_tr_cwt5)
            blocks_y.append(y_train)
            blocks_grp.append(groups_single)
            cond_tags.extend([('CLEAN', None)] * len(y_train))

        for snr in (15, 5):
            for proto in PROTOCOLS:
                if (proto, snr, 0) in train_slices:
                    sl = train_slices[(proto, snr, 0)]
                    blocks_z1.append(sl['logits_1d'])
                    blocks_z2.append(sl['logits_2d'])
                    blocks_f6.append(sl['f6_std'])
                    blocks_cwt5.append(sl['cwt5'])
                    blocks_y.append(y_train)
                    blocks_grp.append(groups_single)
                    cond_tags.extend([(proto, float(snr))] * len(y_train))

        if blocks_z1:
            Z1_15_5 = np.concatenate(blocks_z1, axis=0)
            Z2_15_5 = np.concatenate(blocks_z2, axis=0)
            F6_15_5 = np.concatenate(blocks_f6, axis=0)
            CWT_15_5 = np.concatenate(blocks_cwt5, axis=0)
            Y_15_5 = np.concatenate(blocks_y, axis=0)
            GRP_15_5 = np.concatenate(blocks_grp, axis=0)
            W_15_5 = group_weights_from_keys(GRP_15_5)
            T1_15_5 = fit_temperature(Z1_15_5, Y_15_5, W_15_5)
            T2_15_5 = fit_temperature(Z2_15_5, Y_15_5, W_15_5)
            P1_15_5 = softmax(Z1_15_5 / T1_15_5, axis=1)
            P2_15_5 = softmax(Z2_15_5 / T2_15_5, axis=1)
            X27_15_5 = g27_mod.g27_matrix(P1_15_5, P2_15_5, F6_15_5, CWT_15_5)
            X15_15_5 = X27_15_5[:, :15].copy()
            oof_15_5_state = {
                'temperatures': [T1_15_5, T2_15_5],
                'G15': fit_gate_logistic(X15_15_5, Y_15_5, W_15_5, gate_C, seed),
                'G27': fit_gate_logistic(X27_15_5, Y_15_5, W_15_5, gate_C, seed),
                'n_rows': len(Y_15_5),
                'includes_clean': clean_tr_cwt5 is not None,
            }
            if all((proto, s, 0) in train_slices for proto in PROTOCOLS for s in (15, 5)):
                two_regime_state = fit_two_regime_gate(
                    Z1_15_5, Z2_15_5, F6_15_5, CWT_15_5, Y_15_5, GRP_15_5,
                    cond_tags, g27_mod, C=gate_C, seed=seed
                )

        # Assemble All-SNR OOF (Clean + all available noisy train SNRs)
        all_z1, all_z2, all_f6, all_cwt5, all_y, all_grp = [], [], [], [], [], []
        if clean_tr_cwt5 is not None:
            all_z1.append(seed_info['clean_oof_z1'])
            all_z2.append(seed_info['clean_oof_z2'])
            all_f6.append(seed_info['clean_oof_f6'])
            all_cwt5.append(clean_tr_cwt5)
            all_y.append(y_train)
            all_grp.append(groups_single)
        for snr in snrs_to_eval:
            for proto in PROTOCOLS:
                if (proto, snr, 0) in train_slices:
                    sl = train_slices[(proto, snr, 0)]
                    all_z1.append(sl['logits_1d'])
                    all_z2.append(sl['logits_2d'])
                    all_f6.append(sl['f6_std'])
                    all_cwt5.append(sl['cwt5'])
                    all_y.append(y_train)
                    all_grp.append(groups_single)
        if all_z1:
            Z1_all = np.concatenate(all_z1, axis=0)
            Z2_all = np.concatenate(all_z2, axis=0)
            F6_all = np.concatenate(all_f6, axis=0)
            CWT_all = np.concatenate(all_cwt5, axis=0)
            Y_all = np.concatenate(all_y, axis=0)
            GRP_all = np.concatenate(all_grp, axis=0)
            W_all = group_weights_from_keys(GRP_all)
            T1_all = fit_temperature(Z1_all, Y_all, W_all)
            T2_all = fit_temperature(Z2_all, Y_all, W_all)
            P1_all = softmax(Z1_all / T1_all, axis=1)
            P2_all = softmax(Z2_all / T2_all, axis=1)
            X27_all = g27_mod.g27_matrix(P1_all, P2_all, F6_all, CWT_all)
            X15_all = X27_all[:, :15].copy()
            oof_all_state = {
                'temperatures': [T1_all, T2_all],
                'G15': fit_gate_logistic(X15_all, Y_all, W_all, gate_C, seed),
                'G27': fit_gate_logistic(X27_all, Y_all, W_all, gate_C, seed),
                'n_rows': len(Y_all),
                'includes_clean': clean_tr_cwt5 is not None,
            }

    def _eval_slice(z1: np.ndarray, z2: np.ndarray, f6: np.ndarray, cwt5: np.ndarray | None, y: np.ndarray) -> dict[str, dict]:
        out = {}
        p1_c = softmax(z1 / T_clean[0], axis=1)
        p2_c = softmax(z2 / T_clean[1], axis=1)
        out['1D'] = compute_metrics(y, p1_c, np.zeros(len(y)))
        out['2D-guided'] = compute_metrics(y, p2_c, np.ones(len(y)))
        out['Uniform'] = compute_metrics(y, 0.5 * (p1_c + p2_c), np.full(len(y), 0.5))

        cwt_use = cwt5 if cwt5 is not None else np.full((len(y), 5), 0.3, dtype=np.float64)
        x27_c = g27_mod.g27_matrix(p1_c, p2_c, f6, cwt_use)
        x15_c = x27_c[:, :15].copy()
        pr_g15c, a_g15c = apply_serialized_gate(g15_clean, x15_c, p1_c, p2_c)
        out['G15 (Clean-OOF)'] = compute_metrics(y, pr_g15c, a_g15c)
        if cwt5 is not None:
            pr_g27c, a_g27c = apply_serialized_gate(g27_clean, x27_c, p1_c, p2_c)
            out['G27 (Clean-OOF)'] = compute_metrics(y, pr_g27c, a_g27c)

        if oof_15_5_state is not None and cwt5 is not None:
            t1_m, t2_m = oof_15_5_state['temperatures']
            p1_m = softmax(z1 / t1_m, axis=1)
            p2_m = softmax(z2 / t2_m, axis=1)
            x27_m = g27_mod.g27_matrix(p1_m, p2_m, f6, cwt5)
            x15_m = x27_m[:, :15].copy()
            pr_g15m, a_g15m = apply_serialized_gate(oof_15_5_state['G15'], x15_m, p1_m, p2_m)
            pr_g27m, a_g27m = apply_serialized_gate(oof_15_5_state['G27'], x27_m, p1_m, p2_m)
            out['G15 (OOF 15+5dB)'] = compute_metrics(y, pr_g15m, a_g15m)
            out['G27 (OOF 15+5dB)'] = compute_metrics(y, pr_g27m, a_g27m)

        if two_regime_state is not None and two_regime_state.get('status') == 'FITTED' and cwt5 is not None:
            pr_tr, a_tr = apply_two_regime_gate(two_regime_state, z1, z2, f6, cwt5, g27_mod, guard=False)
            pr_trg, a_trg = apply_two_regime_gate(two_regime_state, z1, z2, f6, cwt5, g27_mod, guard=True)
            out['G27 Two-Regime'] = compute_metrics(y, pr_tr, a_tr)
            out['G27 Two-Regime+Guard'] = compute_metrics(y, pr_trg, a_trg)

        if oof_all_state is not None and cwt5 is not None:
            t1_a, t2_a = oof_all_state['temperatures']
            p1_a = softmax(z1 / t1_a, axis=1)
            p2_a = softmax(z2 / t2_a, axis=1)
            x27_a = g27_mod.g27_matrix(p1_a, p2_a, f6, cwt5)
            x15_a = x27_a[:, :15].copy()
            pr_g15a, a_g15a = apply_serialized_gate(oof_all_state['G15'], x15_a, p1_a, p2_a)
            pr_g27a, a_g27a = apply_serialized_gate(oof_all_state['G27'], x27_a, p1_a, p2_a)
            out['G15 (OOF All-SNR)'] = compute_metrics(y, pr_g15a, a_g15a)
            out['G27 (OOF All-SNR)'] = compute_metrics(y, pr_g27a, a_g27a)

        return out

    slice_rows = []
    # Evaluate CLEAN validation
    clean_metrics = _eval_slice(seed_info['clean_val_z1'], seed_info['clean_val_z2'],
                                seed_info['clean_val_f6'], clean_vl_cwt5, y_val)
    for m_name, met in clean_metrics.items():
        slice_rows.append({
            'backbone': 'SS6', 'seed': seed, 'protocol': 'CLEAN', 'snr_db': 999,
            'snr_label': 'CLEAN', 'noise_rep': -1, 'method': m_name, **met
        })

    # Evaluate all Noisy Validation slices (protocol x snr_db x rep)
    for snr in snrs_to_eval:
        for proto in PROTOCOLS:
            for rep in VAL_REPS:
                if (proto, snr, rep) not in val_slices:
                    continue
                sl = val_slices[(proto, snr, rep)]
                s_metrics = _eval_slice(sl['logits_1d'], sl['logits_2d'], sl['f6_std'], sl['cwt5'], y_val)
                for m_name, met in s_metrics.items():
                    slice_rows.append({
                        'backbone': 'SS6', 'seed': seed, 'protocol': proto, 'snr_db': int(snr),
                        'snr_label': f'{int(snr)}dB', 'noise_rep': int(rep), 'method': m_name, **met
                    })

    return {
        'seed': seed,
        'clean_temperatures': T_clean,
        'oof_15_5_state': oof_15_5_state,
        'two_regime_state': two_regime_state,
        'oof_all_state': oof_all_state,
        'slice_rows': slice_rows,
    }


def summarize_noisy_results(all_seed_results: list[dict]) -> dict:
    """Aggregate per-seed and Mean +- SD (sample SD, ddof=1) tables across SNR levels and protocols."""
    raw_rows = []
    for sr in all_seed_results:
        raw_rows.extend(sr['slice_rows'])
    if not raw_rows:
        return {'per_seed_snr': [], 'mean_sd_by_snr': [], 'mean_sd_by_protocol_snr': [], 'pooled_noisy_mean_sd': []}

    df = pd.DataFrame(raw_rows)
    metric_cols = ['accuracy', 'macro_f1', 'nll', 'brier', 'ece15',
                   'internal_as_corona', 'corona_as_internal', 'mean_alpha_2d']

    # 1. Average over the 3 noise replicates (rep 0, 1, 2) within each (seed, protocol, snr_db, method)
    per_seed_proto_snr = (
        df.groupby(['backbone', 'seed', 'protocol', 'snr_db', 'snr_label', 'method'], as_index=False)[metric_cols]
        .mean()
    )

    # 2. Average across the 2 protocols within each (seed, snr_db, method) for Pooled-Protocol SNR table
    per_seed_snr = (
        df.groupby(['backbone', 'seed', 'snr_db', 'snr_label', 'method'], as_index=False)[metric_cols]
        .mean()
    )

    # 3. Average across all 30 noisy slices (snr_db < 999) per (seed, method) for Overall Pooled Noisy summary
    noisy_only = df[df['snr_db'] < 999]
    per_seed_pooled_noisy = (
        noisy_only.groupby(['backbone', 'seed', 'method'], as_index=False)[metric_cols]
        .mean()
    )

    def _agg_mean_sd(grouped_df: pd.DataFrame, group_keys: list[str]) -> list[dict]:
        out = []
        for keys, g in grouped_df.groupby(group_keys, sort=False):
            if not isinstance(keys, tuple):
                keys = (keys,)
            row = dict(zip(group_keys, keys))
            seeds = sorted(g['seed'].unique().tolist())
            row['n_seeds'] = len(seeds)
            row['seeds'] = seeds
            for m in metric_cols:
                vals = g[m].dropna().to_numpy(dtype=np.float64)
                if len(vals) == 0:
                    row[f'{m}_mean'] = float('nan')
                    row[f'{m}_sd'] = float('nan')
                else:
                    row[f'{m}_mean'] = float(np.mean(vals))
                    row[f'{m}_sd'] = float(np.std(vals, ddof=1)) if len(vals) >= 2 else float('nan')
            out.append(row)
        return out

    mean_sd_by_snr = _agg_mean_sd(
        per_seed_snr.sort_values(['snr_db', 'method'], ascending=[False, True]),
        ['snr_db', 'snr_label', 'method']
    )
    mean_sd_by_proto_snr = _agg_mean_sd(
        per_seed_proto_snr.sort_values(['protocol', 'snr_db', 'method'], ascending=[True, False, True]),
        ['protocol', 'snr_db', 'snr_label', 'method']
    )
    pooled_noisy_mean_sd = _agg_mean_sd(
        per_seed_pooled_noisy.sort_values('method'),
        ['method']
    )

    return {
        'per_seed_proto_snr': per_seed_proto_snr.to_dict('records'),
        'per_seed_snr': per_seed_snr.to_dict('records'),
        'per_seed_pooled_noisy': per_seed_pooled_noisy.to_dict('records'),
        'mean_sd_by_snr': mean_sd_by_snr,
        'mean_sd_by_protocol_snr': mean_sd_by_proto_snr,
        'pooled_noisy_mean_sd': pooled_noisy_mean_sd,
    }


def run_noisy_evaluation(cfg: dict, forward_fn=None, log=print) -> dict:
    """End-to-end resumable noisy evaluation for SS6 across seeds (1001, 1002, 1003)."""
    out_root = Path(cfg['output_root'])
    out_root.mkdir(parents=True, exist_ok=True)
    snrs_to_eval = tuple(cfg.get('snrs_db', SNRS_DB))
    run_train_oof = bool(cfg.get('run_train_oof', True))
    device = cfg.get('device', 'cuda')
    batch_size = int(cfg.get('batch_size', 64))

    b2_mod = load_pinned_module(cfg['b2_source'], 'n2v6_b2_noisy_eval', PINNED_B2_SHA)
    g27_mod = load_pinned_module(cfg['g27_source'], 'n2v6_g27_noisy_eval', PINNED_G27_SHA)

    cache_dir = find_noisy_cache_dir(cfg['noisy_cache_candidates'], cfg.get('search_roots', []))
    cache_audit = audit_noisy_cache(cache_dir, snrs_to_eval=snrs_to_eval, run_train_oof=run_train_oof)
    log(f'[NOISY CACHE VERIFIED] {cache_dir} | signature={cache_audit["signature"][:16]}... | rows={len(cache_audit["index_df"])}')

    # Verify each requested seed (per-seed isolation: unmounted seed does not block others)
    verified_seeds = {}
    excluded_seeds = {}
    def _expand_dirs(cands, target_names):
        out = list(cands)
        for r in cfg.get('search_roots', []):
            rp = Path(r)
            if not rp.is_dir():
                continue
            for tname in target_names:
                for hit in rp.glob(f'*/{tname}'):
                    if hit.is_dir() and str(hit) not in out:
                        out.append(str(hit))
                for hit in rp.glob(f'*/*/{tname}'):
                    if hit.is_dir() and str(hit) not in out:
                        out.append(str(hit))
        return out

    seed_folder_names = {
        1001: ('N2V6_GATE15_GATE27_CLEAN_SS6_S1001_V1', 'SS6_S1001_GUIDED_CLEAN_G15_G27', 'N2V6_GATE15_GATE27_CLEAN_SS6_S1001_GATE_REPLAY_FP64_V3'),
        1002: ('SS6_S1002_GUIDED_CLEAN_G15_G27',),
        1003: ('SS6_S1003_GUIDED_CLEAN_G15_G27',),
    }
    for seed in cfg['seeds']:
        st_cands = _expand_dirs(cfg['clean_stage_dirs'].get(seed, []), seed_folder_names.get(seed, ()))
        gt_cands = _expand_dirs(cfg['clean_gate_dirs'].get(seed, []), seed_folder_names.get(seed, ()))
        s_info = verify_and_audit_clean_seed(
            seed, st_cands, gt_cands, require_oof=run_train_oof,
        )
        audit_p = out_root / '_AUDIT' / f'SS6_S{seed}_CLEAN_SOURCE_AUDIT.json'
        write_json_atomic(audit_p, {
            'seed': seed, 'ok': s_info['ok'], 'status': s_info['status'],
            'stage_dir': s_info.get('stage_dir'), 'gate_dir': s_info.get('gate_dir'),
            'errors': s_info.get('errors', []),
        })
        if s_info['ok']:
            verified_seeds[seed] = s_info
            log(f'[SEED {seed} VERIFIED] stage_dir={s_info["stage_dir"]} | gate_dir={s_info["gate_dir"]}')
        else:
            excluded_seeds[seed] = s_info
            log(f'[SEED {seed} EXCLUDED] {s_info["status"]}: {s_info.get("errors")}')

    if not verified_seeds:
        raise RuntimeError(f'No verified Clean SS6 seeds available to evaluate. Excluded: {excluded_seeds}')

    any_seed = next(iter(verified_seeds.values()))
    # Validation and Train slice arrays are aligned to one shared canonical order.
    # Fail before inference rather than silently binding another seed's labels to rows.
    for _seed, _info in verified_seeds.items():
        if (_info['val_ids'] != any_seed['val_ids'] or _info['train_ids'] != any_seed['train_ids'] or
            not np.array_equal(_info['y_val'], any_seed['y_val']) or
            not np.array_equal(_info['y_train'], any_seed['y_train'])):
            raise RuntimeError(f'Cross-seed sample ID/order/label mismatch for seed {_seed}; refusing shared-slice reuse')
    clean_tr_cwt5, clean_vl_cwt5 = load_or_compute_clean_cwt5(
        cfg.get('scalo_root'), out_root, any_seed['train_ids'], any_seed['val_ids'], b2_mod, g27_mod
    )
    if forward_fn is None and (clean_tr_cwt5 is None or clean_vl_cwt5 is None):
        raise RuntimeError('Original CLEAN scalogram PNG root is not mounted; G27 Clean/OOF comparison would be incomplete. Mount PD_scalogram_new or supply an existing verified CLEAN CWT5 cache.')
    log(f'[CLEAN CWT5] available={clean_vl_cwt5 is not None}')

    run_forward = forward_fn or forward_1d_2d_pair
    loaded_models = {}

    def _ensure_models_loaded(seed: int):
        if seed not in loaded_models:
            if forward_fn is not None:
                loaded_models[seed] = {'mock': True, 'stage_meta': verified_seeds[seed]['stage_meta']}
            else:
                log(f'[LOADING CUDA MODELS] Seed {seed} (10 checkpoints)...')
                loaded_models[seed] = load_seed_models_for_inference(
                    verified_seeds[seed], b2_mod, device=device, load_oof=run_train_oof
                )
        return loaded_models[seed]

    # Single-pass streaming over Validation slices (30 slices)
    val_slices_by_seed = {s: {} for s in verified_seeds}
    for snr in snrs_to_eval:
        for proto in PROTOCOLS:
            for rep in VAL_REPS:
                need_seeds = []
                for s, s_info in verified_seeds.items():
                    cached = load_cached_slice_pred(
                        out_root, s, 'val', proto, snr, rep, s_info['val_ids'], cache_audit['signature']
                    )
                    if cached is not None:
                        val_slices_by_seed[s][(proto, snr, rep)] = cached
                    else:
                        need_seeds.append(s)
                if not need_seeds:
                    continue
                slice_data = load_and_verify_noisy_slice(
                    cache_dir, cache_audit['index_df'], 'val', proto, snr, rep, any_seed['val_ids'], g27_mod
                )
                for s in need_seeds:
                    s_info = verified_seeds[s]
                    m_bundle = _ensure_models_loaded(s)
                    if forward_fn is not None:
                        z1, z2, f6_std = run_forward(s, 'FULL', slice_data)
                        ck_shas = {
                            'FULL_1d': s_info['stage_meta']['FULL_1d']['ckpt_sha256'],
                            'FULL_2d_guided': s_info['stage_meta']['FULL_2d_guided']['ckpt_sha256'],
                        }
                    else:
                        m1 = m_bundle['FULL_1d']
                        m2 = m_bundle['FULL_2d_guided']
                        z1, z2, f6_std = run_forward(
                            m1['model'], m2['model'], m1['scaler'],
                            slice_data['voltage'], slice_data['f6'], slice_data['rgb'],
                            device=device, batch_size=batch_size
                        )
                        ck_shas = {'FULL_1d': m1['sha256'], 'FULL_2d_guided': m2['sha256']}
                    save_cached_slice_pred(
                        out_root, s, 'val', proto, snr, rep, s_info['val_ids'],
                        z1, z2, f6_std, slice_data['cwt5'], slice_data['measured_snr_db'],
                        cache_audit['signature'], ck_shas
                    )
                    val_slices_by_seed[s][(proto, snr, rep)] = {
                        'ids': s_info['val_ids'], 'logits_1d': z1, 'logits_2d': z2,
                        'f6_std': f6_std, 'cwt5': slice_data['cwt5'],
                        'measured_snr_db': slice_data['measured_snr_db'], 'reused': False,
                    }
                log(f'[VAL INFERENCE DONE] {proto} | SNR={snr}dB | rep={rep} | seeds={need_seeds}')

    # Single-pass streaming over Train OOF slices (10 slices)
    train_slices_by_seed = {s: {} for s in verified_seeds}
    if run_train_oof:
        for snr in snrs_to_eval:
            for proto in PROTOCOLS:
                need_seeds = []
                for s, s_info in verified_seeds.items():
                    cached = load_cached_slice_pred(
                        out_root, s, 'train', proto, snr, 0, s_info['train_ids'], cache_audit['signature']
                    )
                    if cached is not None:
                        train_slices_by_seed[s][(proto, snr, 0)] = cached
                    else:
                        need_seeds.append(s)
                if not need_seeds:
                    continue
                slice_data = load_and_verify_noisy_slice(
                    cache_dir, cache_audit['index_df'], 'train', proto, snr, 0, any_seed['train_ids'], g27_mod
                )
                for s in need_seeds:
                    s_info = verified_seeds[s]
                    m_bundle = _ensure_models_loaded(s)
                    n_tr = len(s_info['train_ids'])
                    oof_z1 = np.full((n_tr, 4), np.nan, dtype=np.float64)
                    oof_z2 = np.full((n_tr, 4), np.nan, dtype=np.float64)
                    oof_f6 = np.full((n_tr, 6), np.nan, dtype=np.float64)
                    ck_shas = {}
                    for f in OOF_FOLDS:
                        pos = np.flatnonzero(s_info['oof_fold'] == f)
                        t1_tag = f'OOF_F{f}_1d'
                        t2_tag = f'OOF_F{f}_2d_guided'
                        if forward_fn is not None:
                            sub_slice = {
                                'voltage': slice_data['voltage'][pos],
                                'f6': slice_data['f6'][pos],
                                'rgb': slice_data['rgb'][pos],
                            }
                            fz1, fz2, ff6 = run_forward(s, f'F{f}', sub_slice)
                            ck_shas[t1_tag] = s_info['stage_meta'][t1_tag]['ckpt_sha256']
                            ck_shas[t2_tag] = s_info['stage_meta'][t2_tag]['ckpt_sha256']
                        else:
                            m1 = m_bundle[t1_tag]
                            m2 = m_bundle[t2_tag]
                            fz1, fz2, ff6 = run_forward(
                                m1['model'], m2['model'], m1['scaler'],
                                slice_data['voltage'][pos], slice_data['f6'][pos], slice_data['rgb'][pos],
                                device=device, batch_size=batch_size
                            )
                            ck_shas[t1_tag] = m1['sha256']
                            ck_shas[t2_tag] = m2['sha256']
                        oof_z1[pos] = fz1
                        oof_z2[pos] = fz2
                        oof_f6[pos] = ff6
                    if not (np.isfinite(oof_z1).all() and np.isfinite(oof_z2).all() and np.isfinite(oof_f6).all()):
                        raise RuntimeError(f'Incomplete noisy OOF inference for seed {s} {(proto, snr)}')
                    save_cached_slice_pred(
                        out_root, s, 'train', proto, snr, 0, s_info['train_ids'],
                        oof_z1, oof_z2, oof_f6, slice_data['cwt5'], slice_data['measured_snr_db'],
                        cache_audit['signature'], ck_shas
                    )
                    train_slices_by_seed[s][(proto, snr, 0)] = {
                        'ids': s_info['train_ids'], 'logits_1d': oof_z1, 'logits_2d': oof_z2,
                        'f6_std': oof_f6, 'cwt5': slice_data['cwt5'],
                        'measured_snr_db': slice_data['measured_snr_db'], 'reused': False,
                    }
                log(f'[TRAIN OOF INFERENCE DONE] {proto} | SNR={snr}dB | rep=0 | seeds={need_seeds}')

    # Free GPU models before CPU FP64 Gate fitting & evaluation
    if loaded_models and forward_fn is None:
        import torch
        loaded_models.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    all_seed_results = []
    for s, s_info in sorted(verified_seeds.items()):
        s_eval = evaluate_seed_all_methods(
            s_info, val_slices_by_seed[s], train_slices_by_seed[s],
            clean_tr_cwt5, clean_vl_cwt5, g27_mod, snrs_to_eval=snrs_to_eval, gate_C=0.25
        )
        seed_out_dir = out_root / f'SS6_S{s}_NOISY_EVAL'
        write_json_atomic(seed_out_dir / 'NOISY_EVAL_RESULTS.json', s_eval)
        pd.DataFrame(s_eval['slice_rows']).to_csv(seed_out_dir / 'NOISY_SLICE_METRICS.csv', index=False)
        write_json_atomic(seed_out_dir / 'COMPLETE_NOISY_MANIFEST.json', {
            'orch_version': ORCH_VERSION,
            'status': 'COMPLETE',
            'seed': int(s),
            'backbone': 'SS6',
            'no_test': True,
            'no_freeze': True,
            'noisy_cache_signature': cache_audit['signature'],
            'files': {
                'NOISY_EVAL_RESULTS.json': sha_file(seed_out_dir / 'NOISY_EVAL_RESULTS.json'),
                'NOISY_SLICE_METRICS.csv': sha_file(seed_out_dir / 'NOISY_SLICE_METRICS.csv'),
            },
        })
        all_seed_results.append(s_eval)
        log(f'[SEED {s} NOISY EVALUATION COMPLETE] -> {seed_out_dir / "NOISY_EVAL_RESULTS.json"}')

    summary = summarize_noisy_results(all_seed_results)
    summary['orch_version'] = ORCH_VERSION
    summary['noisy_cache_signature'] = cache_audit['signature']
    summary['verified_seeds'] = sorted(verified_seeds.keys())
    summary['excluded_seeds'] = {str(k): v['status'] for k, v in excluded_seeds.items()}
    summary['no_test'] = True
    summary['no_freeze'] = True

    sum_dir = out_root / '_SUMMARY'
    sum_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(sum_dir / 'SS6_NOISY_FULL_REPORT.json', summary)
    pd.DataFrame(summary['mean_sd_by_snr']).to_csv(sum_dir / 'SS6_NOISY_MEAN_SD_BY_SNR.csv', index=False)
    pd.DataFrame(summary['mean_sd_by_protocol_snr']).to_csv(sum_dir / 'SS6_NOISY_MEAN_SD_BY_PROTOCOL_SNR.csv', index=False)
    pd.DataFrame(summary['pooled_noisy_mean_sd']).to_csv(sum_dir / 'SS6_NOISY_POOLED_MEAN_SD.csv', index=False)
    pd.DataFrame(summary['per_seed_snr']).to_csv(sum_dir / 'SS6_NOISY_PER_SEED_BY_SNR.csv', index=False)
    log(f'[SUMMARY SAVED] {sum_dir / "SS6_NOISY_MEAN_SD_BY_SNR.csv"}')
    return summary
