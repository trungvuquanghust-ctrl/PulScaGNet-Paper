"""One architecture and seed, from Train/Val sources to Full Noise metrics."""
import argparse
import hashlib
import itertools
import json
import os
import re
import importlib.metadata as metadata
import sys
import tempfile
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

PINS = {
    "training_core.py": "a7712cb93525221216659ead69f2686077d0d5737197d38c1bc8566bfe8036d6",
    "fusion_features.py": "693fd1425c2906f46900442a243e271e669edc6ce71f6a458060373b7e6a1117",
    "resnet12.py": "b592e677a6a1e75f2f3e31453622a71f2e324fbb917535cebe6a904e747b0276",
    "calibration.py": "184e90b5cca8e8cb1789a654ef7ffd691b774199c5ff51625a51edc9a53adc7e",
}
HERE = Path(__file__).resolve().parent
ARCH = {"BASELINE_RESNET12": "RESNET12", "SS6": "SS6", "DilatedTCN-ResNet18": "DilatedTCN-ResNet18"}
SEEDS = (1001, 1002, 1003)
SNR = (0, 5, 10, 15, 20)
PROTOCOL = ("TIM2026_COMPOSITE_RF", "EMPIRICAL_NOTPD_MIX")
SPLITS = {"train", "val"}
CLASSES = ("surface", "internal", "corona", "notpd")
VARIANTS = {"R3T_5_15_REFIT": (5, 15), "FULLSNR_0_5_10_15_20": SNR}
KEY = ["sample_id", "protocol", "snr_db", "noise_rep"]
FORBIDDEN = re.compile(r"^(?:test(?:$|[_-])|90_(?:real_)?test(?:$|[_-]))", re.I)


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


for name, digest in PINS.items():
    need(sha(HERE / name) == digest, f"BLOCKED_SOURCE_SHA {name}")

import training_core as B2
import fusion_features as G
from metrics_report import metrics as replay_metrics


def guard_parts(parts):
    if any(p == ".." or FORBIDDEN.search(p) for p in parts):
        raise B2.AccessDenied("NO_TRUE_TEST: denied path")


def strict_child(root, relative, first):
    relative = Path(relative)
    need(not relative.is_absolute() and relative.parts and relative.parts[0] == first,
         "Invalid path prefix")
    guard_parts(relative.parts)
    root = Path(root).resolve()
    path = root / relative
    B2.reject_symlink_chain(path.absolute())
    need(path.resolve().is_relative_to(root), "Path escaped source")
    return path


class NoTestGuard(B2.TestGuard):
    def authorize(self, path, purpose, provenance=None, **kwargs):
        raw = Path(path).absolute()
        declared = (provenance or {}).get("splits", [])
        try:
            guard_parts(raw.parts)
            guard_parts(raw.resolve().parts)
            if declared and (not isinstance(declared, list) or set(declared) - SPLITS):
                raise B2.AccessDenied("NO_TRUE_TEST: denied provenance")
        except B2.AccessDenied:
            self._log(raw, "blocked", purpose, False, "NO_TRUE_TEST", {})
            self._flush()
            raise
        return super().authorize(path, purpose, provenance, **kwargs)


class NoTestStore(B2.ArtifactStore):
    def put(self, name, obj, kind, splits, dependencies=None, **kwargs):
        self.guard.authorize(self.path(name), "validate", {"splits": list(splits)})
        return super().put(name, obj, kind, splits, dependencies, **kwargs)


def write_csv(path, frame):
    B2.atomic_bytes(path, frame.to_csv(index=False).encode())


def pair_manifest(pulse, png, output):
    cfg = B2.CFG(pulse_root=str(pulse), scalo_root=str(png), out_dir=str(output),
                 log_gain=160.0, device="cuda", regime="R1")
    guard = NoTestGuard(Path(pulse), Path(png), output, quick=False)
    for source in (pulse, png):
        base = Path(source).resolve()
        guard_parts(base.parts)
        for split, label in itertools.product(("train", "val"), CLASSES):
            B2.reject_symlink_chain(base / split / label)
    sealed = B2.load_dataset(cfg, guard, splits=("train", "val"))
    return cfg, sealed, guard


def conditions(split):
    yield "CLEAN", -1, 0
    yield from itertools.product(PROTOCOL, SNR, range(1 if split == "train" else 3))


def load_clean(corpus, ids):
    return np.stack([corpus.sealed.read(s, "validate")["image"] for s in ids])


def fit_meta(oof, seed, expected_ids):
    need(set(oof.split) == {"train"} and set(oof.sample_id) == set(expected_ids)
         and len(oof) == 15323 and not oof.duplicated(KEY).any()
         and (oof.groupby("group").fold.nunique() == 1).all()
         and set(oof.fold) == set(range(4)), "OOF identity/coverage mismatch")
    actual = oof.groupby(["protocol", "snr_db", "noise_rep"]).size()
    need(set(actual.index) == set(conditions("train")) and (actual == len(expected_ids)).all(),
         "OOF condition coverage mismatch")
    return fit_meta_partition(oof, seed)


def fit_meta_partition(oof, seed):
    import calibration as O
    states = {}
    for variant, scope in VARIANTS.items():
        sub = oof[oof.snr_db.isin((-1, *scope))]
        y = sub.label_index.to_numpy(dtype=int)
        w = O.group_weights_from_keys(sub.group.tolist())
        z1, z2 = arrays(sub, "z1", 4), arrays(sub, "z2", 4)
        ts = [O.fit_temperature(z, y, w) for z in (z1, z2)]
        p1, p2 = (softmax(z / t, axis=1) for z, t in zip((z1, z2), ts))
        x = G.g27_matrix(p1, p2, arrays(sub, "f6", 6), arrays(sub, "cwt", 5))
        gate = O.fit_gate_logistic(x, y, w, 0.25, seed)
        need(gate["kind"] == "LOGISTIC_INFORMED", "Gate fit blocked: insufficient informed rows")
        states[variant] = {"variant": variant, "temperatures": ts, "G27": gate,
                           "weighting": "inverse group count across fit conditions", "n_rows": len(sub),
                           "columns_sha256": G.COLUMNS_SHA256, "scope": "train_oof_only",
                           "recipe_status": "CONTROLLED_REFIT_FROM_ARCHIVED_B3_IMPLEMENTATION"}
    return states


def train_meta_cv(oof, seed):
    from sklearn.model_selection import StratifiedGroupKFold
    import calibration as O
    clean = oof[oof.protocol.eq("CLEAN")]
    cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=20261109)
    rows, paired = [], []
    for fold, (fit, hold) in enumerate(cv.split(clean, clean.label_index, clean.group)):
        fit_groups, hold_groups = set(clean.iloc[fit].group), set(clean.iloc[hold].group)
        need(not (fit_groups & hold_groups), "Meta split group leakage")
        states = fit_meta_partition(oof[oof.group.isin(fit_groups)], seed)
        for (protocol, snr), block in oof[oof.group.isin(hold_groups)].groupby(["protocol", "snr_db"]):
            z1, z2 = arrays(block, "z1", 4), arrays(block, "z2", 4)
            y = block.label_index.to_numpy()
            predictions = []
            for variant, state in states.items():
                p1, p2 = (softmax(z / t, axis=1) for z, t in zip((z1, z2), state["temperatures"]))
                x = G.g27_matrix(p1, p2, arrays(block, "f6", 6), arrays(block, "cwt", 5))
                pf, _ = O.apply_serialized_gate(state["G27"], x, p1, p2)
                predictions.append(pf)
                rows.append({"scope": "GROUPED_META_CV_FIXED_EXPERT_OOF", "meta_fold": fold,
                             "variant": variant, "protocol": protocol, "snr_db": snr,
                             **replay_metrics(pf, y)})
            groups, point, lo, hi = boot_deltas(y, block.group, *predictions)
            for j, metric in enumerate(("accuracy", "macro_f1")):
                paired.append({"meta_fold": fold, "protocol": protocol, "snr_db": snr,
                               "baseline": tuple(VARIANTS)[0], "candidate": tuple(VARIANTS)[1],
                               "metric": metric, "n": len(y), "groups": groups,
                               "point_pp": 100 * point[j], "ci95_lo_pp": 100 * lo[j],
                               "ci95_hi_pp": 100 * hi[j], "draws": 2000, "rng_seed": 20261109})
    return pd.DataFrame(rows), pd.DataFrame(paired)


def arrays(frame, prefix, n):
    value = frame[[f"{prefix}_{j}" for j in range(n)]].to_numpy(dtype=float)
    need(np.isfinite(value).all(), f"Nonfinite {prefix}")
    return value


def colset(frame, prefix, matrix):
    for j in range(matrix.shape[1]):
        frame[f"{prefix}_{j}"] = matrix[:, j]


def runtime_renderer_manifest(cfg):
    # B2's training identity calls renderer_manifest even for CLEAN PNG.
    # Record the imported renderer independently of the name of its cv2 wheel.
    modules = ("numpy", "scipy", "pywt", "cv2", "PIL", "matplotlib", "skimage")
    versions = {name: str(B2.require(name).__version__) for name in modules}
    cv2 = B2.require("cv2")
    cv2.setNumThreads(0)
    fields = ("fs", "length", "image_size", "wavelet", "frequency_min", "frequency_max",
              "n_scales", "log_gain", "intermediate_size", "colormap")
    providers = {"opencv-python", "opencv-python-headless", "opencv-contrib-python", "opencv-contrib-python-headless"}
    installed = sorted((d.metadata["Name"].lower(), d.version) for d in metadata.distributions()
                       if d.metadata.get("Name", "").lower() in providers)
    native = getattr(getattr(cv2, "_native", None), "__file__", None)
    native_sha = sha(native) if native and Path(native).is_file() else None
    return {"implementation_sha256": B2.RENDERER_SOURCE_SHA256, "versions": versions,
            "parameters": {k: getattr(cfg, k) for k in fields},
            "opencv_distributions": [list(item) for item in installed], "cv2_native_sha256": native_sha,
            "cv2_build_sha256": B2.byte_hash(cv2.getBuildInformation().encode())}


def noisy_view(corpus, positions, fit, view, cfg, fold, renderer):
    protocol, snr, rep = view
    split = str(corpus.df.iloc[positions[0]].split)
    if split == "train":
        need(fold in range(4) and rep == 0, "Invalid Train noisy slice")
        partition, donors = f"fold{fold}/donor_fit", fit
    else:
        need(split == "val" and fold == "FULL" and rep in range(3), "Invalid Val noisy slice")
        partition, donors = "FULL/validation", positions
    members = corpus.members(donors, partition)
    targets = corpus.members(positions, partition)
    need(all(x.split == split for x in members + targets), "Donor or target split mismatch")
    if split == "train":
        need(not ({x.group_key for x in members} & {x.group_key for x in targets}),
             "Train donor groups overlap fold hold")
    bank = B2.NoiseBank(members)
    allowed = {member.sample_id: member for member in members if member.label == "notpd"}
    waves, features, images, measured, receipts = [], [], [], [], []
    for target in targets:
        wave, receipt = B2.inject_noise(target, protocol, snr, rep, cfg, bank)
        if protocol == "EMPIRICAL_NOTPD_MIX":
            donor = allowed.get(receipt["donor_id"])
            need(donor is not None and donor.group_key != target.group_key
                 and donor.waveform_sha256 == receipt["donor_hash"], "Invalid empirical donor lineage")
        waves.append(wave)
        features.append(B2.feature6_exact(wave, cfg))
        images.append(B2.render_scalogram(wave, cfg))
        measured.append(receipt["measured_snr"])
        receipts.append(json.dumps({**receipt, "fold": fold, "renderer_sha256": renderer,
                                    "cwt_source_version": "DIRECT_FULL_NOISE_V1"}, sort_keys=True))
    return np.stack(waves), np.stack(features), np.stack(images), np.asarray(measured), receipts


def stage_clean_sources(sealed, local, out, cfg):
    """Copy only previously inventoried Train/Val MAT/PNG to runtime storage."""
    pulse, png = local / "mat", local / "png"
    df = sealed.metadata()
    for row in df.itertuples():
        for source, base, expected, suffix in (
            (row.pulse_path, pulse, row.mat_sha256, ".mat"),
            (row.scalogram_path, png, row.png_sha256, ".png"),
        ):
            path = base / row.split / row.label / (row.stem + suffix)
            data = sealed.guard.read_source(Path(source), "validate")
            need(B2.byte_hash(data) == expected, f"Source changed while reading {row.sample_id}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    return B2.SealedSplit(
        df.assign(pulse_path=[str(pulse / x) + ".mat" for x in df.sample_id],
                  scalogram_path=[str(png / x) + ".png" for x in df.sample_id]),
        NoTestGuard(pulse, png, out), cfg)


def slice_predictions(models, scaler, corpus, positions, fit, view, cfg,
                      store, fold, ckpts, renderer, arch, seed):
    import calibration as O
    protocol, snr, rep = view
    frame = corpus.df.iloc[positions]
    split = frame.split.iloc[0]
    ids = frame.sample_id.tolist()
    role = f"fold_{fold}" if fold != "FULL" else "FULL"
    name = f"{'OOF_PREDICTIONS' if split == 'train' else ('VAL_CLEAN' if protocol == 'CLEAN' else 'VAL_NOISY_0_5_10_15_20')}/{role}/{protocol}_{snr}_{rep}.npz"
    deps = {"ids_sha": B2.digest(ids), "fold": str(fold), "checkpoints": ckpts, "scaler": scaler.signature,
            "renderer": renderer, "donor_fit_ids_sha": B2.digest(corpus.df.iloc[fit].sample_id.tolist()),
            "view": list(view), "split": split}
    path = store.path(name)
    if path.exists() and store.path(name + ".integrity.json").exists():
        cached = store.get(name, "validate", deps)
        need(cached["sample_id"].tolist() == ids, "Resume slice ID mismatch")
        return pd.DataFrame(cached)
    print(f"  {split} fold={fold} {protocol} {snr} dB rep={rep}", flush=True)
    if protocol == "CLEAN":
        wave, f6, rgb = corpus.raw[positions], corpus.f6[positions], load_clean(corpus, ids)
        measured = np.full(len(ids), np.nan)
        receipts = [""] * len(ids)
    else:
        wave, f6, rgb, measured, receipts = noisy_view(corpus, positions, fit, view, cfg, fold, renderer)
    z1, z2, f6_std = O.forward_1d_2d_pair(*models, asdict(scaler), wave, f6, rgb,
                                         device="cuda", batch_size=B2.HPARAMS[ARCH[arch]]["batch_size"])
    df = pd.DataFrame({"sample_id": ids, "architecture": arch, "seed": seed,
                       "split": split, "fold": fold, "group": frame.label + "::" + frame.normalized_stem,
                       "label_index": frame.label_index, "protocol": protocol, "snr_db": snr, "noise_rep": rep,
                       "mat_sha256": frame.mat_sha256, "png_sha256": frame.png_sha256,
                       "renderer_sha256": renderer, "ckpt1_sha": ckpts[0], "ckpt2_sha": ckpts[1],
                       "input_waveform_sha256": [B2.waveform_hash(v) for v in wave],
                       "input_rgb_sha256": [hashlib.sha256(v.tobytes()).hexdigest() for v in rgb],
                       "measured_snr_db": measured, "noise_receipt": receipts})
    for pre, mat in (("z1", z1), ("z2", z2), ("f6", f6_std), ("cwt", G.cwt5_from_rgb(rgb))):
        colset(df, pre, mat)
    payload = {k: np.asarray(df[k].tolist()) for k in df}
    store.put(name, payload, "npz", [split], deps)
    return df


def bench_predictions(val, states):
    import calibration as O
    need(len(val) == 7192 and val.sample_id.nunique() == 232 and not val.duplicated(KEY).any(), "Val key count")
    coverage = val.groupby(["protocol", "snr_db", "noise_rep"]).size()
    need(set(coverage.index) == set(conditions("val")) and (coverage == 232).all(), "Val grid coverage")
    y = val.label_index.to_numpy()
    z1, z2 = arrays(val, "z1", 4), arrays(val, "z2", 4)
    result, all_probs = [], {}
    for variant, state in states.items():
        p1, p2 = (softmax(z / t, axis=1) for z, t in zip((z1, z2), state["temperatures"]))
        x = G.g27_matrix(p1, p2, arrays(val, "f6", 6), arrays(val, "cwt", 5))
        pf, alpha = O.apply_serialized_gate(state["G27"], x, p1, p2)
        need(np.isfinite(pf).all() and np.allclose(pf.sum(1), 1), "Invalid fusion probabilities")
        result_frame = val.copy()
        result_frame["gate_variant"] = variant
        result_frame["guided_by_waveform_F6"] = True
        result_frame["alpha2d"] = alpha
        for p, pre in ((p1, "p1"), (p2, "p2"), (pf, "pfusion")):
            colset(result_frame, pre, p)
        preds = [p.argmax(1) for p in (p1, p2, pf)]
        c1, c2, cf = [pred == y for pred in preds]
        for j, (p, c) in enumerate(zip(preds, (c1, c2, cf)), 1):
            result_frame[f"pred{j}"] = p
            result_frame[f"correct{j}"] = c
        result_frame["case"] = ["".join("D" if c else "S" for c in row) for row in zip(c1, c2, cf)]
        rivals = np.where(cf, np.argsort(pf, axis=1)[:, -2], preds[2])
        for tag, p in (("1", p1), ("2", p2), ("fusion", pf)):
            sorted_p = np.sort(p, axis=1)
            result_frame[f"top2_margin_{tag}"] = sorted_p[:, -1] - sorted_p[:, -2]
            result_frame[f"true_vs_rival_margin_{tag}"] = p[np.arange(len(y)), y] - p[np.arange(len(y)), rivals]
        a = p1[np.arange(len(y)), y, None] - p1
        b = p2[np.arange(len(y)), y, None] - p2
        d = b - a
        t = np.divide(-a, d, where=d != 0, out=np.zeros_like(d))
        lo, hi = np.maximum(0, np.where(d > 0, t, -np.inf).max(1)), np.minimum(1, np.where(d < 0, t, np.inf).min(1))
        feasible = (lo <= hi) & ~((d == 0) & (a < 0)).any(1)
        result_frame["alpha_correct_lower"] = np.where(feasible, lo, np.nan)
        result_frame["alpha_correct_upper"] = np.where(feasible, hi, np.nan)
        result_frame["harm_vs_1d"], result_frame["harm_vs_2d"] = c1 & ~cf, c2 & ~cf
        result.append(result_frame)
        all_probs[variant] = {"1D": p1, "2D_GUIDED": p2, "UNIFORM": (p1 + p2) / 2, "FUSION": pf}
    return pd.concat(result, ignore_index=True), all_probs


def confusion_stats(y, p):
    pred = p.argmax(1)
    c = np.zeros((4, 4), dtype=int)
    np.add.at(c, (y, pred), 1)
    tp = c.diagonal()
    div = lambda denom: np.divide(tp, denom, out=np.zeros(4), where=denom != 0)
    return {**replay_metrics(p, y), "macro_precision": div(c.sum(0)).mean(),
            "macro_recall": div(c.sum(1)).mean(), "cm4": json.dumps(c.tolist())}


def boot_deltas(y, groups, a, b, repetitions=2000):
    _, gi = np.unique(groups, return_inverse=True)
    n = gi.max() + 1
    rng = np.random.default_rng(20261109)
    cm = np.zeros((n, 2, 4, 4), dtype=int)
    for k, p in enumerate((a, b)):
        np.add.at(cm[:, k], (gi, y, p.argmax(1)), 1)
    def calc(q):
        tp = q.diagonal(axis1=-2, axis2=-1)
        den = q.sum(-2) + q.sum(-1)
        return np.stack((tp.sum(-1) / q.sum(axis=(-2, -1)),
                         np.divide(2 * tp, den, out=np.zeros_like(tp, dtype=float), where=den > 0).mean(-1)), -1)
    point = np.diff(calc(cm.sum(0)), axis=0)[0]
    draws = rng.multinomial(n, np.full(n, 1/n), size=repetitions)
    values = np.diff(calc((draws @ cm.reshape(n, -1)).reshape(-1, 2, 4, 4)), axis=1)[:, 0]
    lo, hi = np.quantile(values, [.025, .975], axis=0)
    return n, point, lo, hi


def tables(val, prediction, probs):
    metric, pairs = [], []
    v = val.reset_index(drop=True)
    slices = []
    for dims in (["protocol", "snr_db", "noise_rep"], ["protocol", "snr_db"], ["snr_db"]):
        for keys, sub in v.groupby(dims, sort=True):
            keys = keys if isinstance(keys, tuple) else (keys,)
            slices.append(({**dict.fromkeys(["protocol", "snr_db", "noise_rep"], "ALL"), **dict(zip(dims, keys))}, sub))
    slices.append(({"protocol": "ALL_NOISY", "snr_db": "ALL", "noise_rep": "ALL"}, v[v.snr_db.ge(0)]))
    a, b = VARIANTS
    for cond, sub in slices:
        pos, y = sub.index, sub.label_index.to_numpy()
        for variant, methods in probs.items():
            for method, p in methods.items():
                metric.append({**cond, "variant": variant, "method": method, **confusion_stats(y, p[pos])})
        comps = [(a, "FUSION", b, "FUSION")]
        comps.extend((variant, m, variant, "FUSION") for variant in probs for m in ("1D", "2D_GUIDED", "UNIFORM"))
        for ref, ref_m, cand, cand_m in comps:
            groups, point, lo, hi = boot_deltas(y, sub.group, probs[ref][ref_m][pos], probs[cand][cand_m][pos])
            for j, metric_name in enumerate(("accuracy", "macro_f1")):
                pairs.append({**cond, "baseline_variant": ref, "baseline_method": ref_m,
                              "candidate_variant": cand, "candidate_method": cand_m, "metric": metric_name,
                              "point_pp": 100 * point[j], "ci95_lo_pp": 100 * lo[j], "ci95_hi_pp": 100 * hi[j],
                              "n": len(y), "groups": groups, "draws": 2000, "rng_seed": 20261109})
    dims = ["gate_variant", "protocol", "snr_db", "noise_rep", "label_index"]
    prediction["donor_id"] = prediction.noise_receipt.map(lambda s: json.loads(s).get("donor_id") if s else None)
    cases = prediction.groupby(dims + ["case"]).agg(
        events=("case", "size"), unique_ids=("sample_id", "nunique"), unique_groups=("group", "nunique"),
        unique_donors=("donor_id", "nunique"))
    complete = prediction[dims].drop_duplicates().assign(key=1).merge(
        pd.DataFrame({"case": ["".join(x) for x in itertools.product("DS", repeat=3)], "key": 1}), on="key")
    cases = complete.drop(columns="key").join(cases, on=dims + ["case"]).fillna(0)
    return pd.DataFrame(metric), pd.DataFrame(pairs), cases


def train_pair(cfg, corpus, backbone, seed, fold, fit, es, store, lineage):
    scaler = B2.FoldScaler.fit(corpus, fit, fold)
    models, hashes = [], []
    for branch in ("1d", "2d-guided"):
        fit_ds = B2.PartitionDataset(corpus, fit, scaler, cfg, branch, f"{fold}/fit", store, clean_source="png")
        es_ds = B2.PartitionDataset(corpus, es, scaler, cfg, branch, f"{fold}/es", store, clean_source="png")
        train_seed = seed if fold == "FULL" else seed + fold * 13
        print(f"CLEAN training or resume: {backbone} / {branch} / fold {fold}", flush=True)

        def report_epoch(stage, state):
            if stage == "epoch_committed":
                print(f"  Epoch {state['epoch']} checkpoint saved", flush=True)

        model, checkpoint = B2.fit_model(lambda: B2.build_model(branch, backbone, cfg), fit_ds, es_ds,
                                         cfg, backbone, branch, train_seed, fold, store, hook=report_epoch)
        path = store.path(checkpoint["checkpoint"])
        ckpt_hash = sha(path)
        lineage.append({"fold": fold, "branch": branch, "experiment_seed": seed, "checkpoint_seed": train_seed,
                        "sha256": ckpt_hash, "checkpoint": checkpoint["checkpoint"],
                        "signature": checkpoint["signature"], "scaler_sha256": scaler.signature,
                        "best_epoch": checkpoint["best_epoch"], "selection_split": es_ds.splits[0]})
        models.append(model)
        hashes.append(ckpt_hash)
    return models, scaler, hashes


def execute(args, out, lock, local):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import torchvision
    need(torch.cuda.is_available(), "Chọn GPU runtime trong Colab rồi chạy lại.")
    need((torch.ones(1, device="cuda") + 1).item() == 2, "CUDA operation failed")
    print(f"GPU: {torch.cuda.get_device_name(0)} | {args.arch} seed {args.seed} | {args.precision}", flush=True)
    if args.precision == "AMP":
        need(torch.cuda.get_device_capability(0)[0] >= 7, "AMP requires CUDA capability 7 or newer")
    torch.cuda.reset_peak_memory_stats()
    B2.renderer_manifest = runtime_renderer_manifest  # provenance adapter only
    cfg, sealed, _ = pair_manifest(args.pulse, args.png, out)
    cfg = replace(cfg, amp=args.precision == "AMP")
    backbone = ARCH[args.arch]
    if backbone == "RESNET12":
        from resnet12 import install
        install(B2, backbone, source_sha=PINS["resnet12.py"])
        original_builder = B2.build_model

        def build_fixed_pool(branch, selected_backbone, configuration, _builder=original_builder):
            model = _builder(branch, selected_backbone, configuration)
            if selected_backbone == "RESNET12" and branch in ("2d-guided", "2d-independent"):
                need(configuration.image_size == 224, "Fixed ResNet12 pooling expects 224 RGB")
                def check_shape(module, inputs):
                    need(tuple(inputs[0].shape[1:]) == (640, 14, 14),
                         "Fixed ResNet12 pooling requires 640x14x14 feature map")
                pool = torch.nn.AvgPool2d(2, 2)
                pool.register_forward_pre_hook(check_shape)
                model.core.encoder.features[-1] = pool
            return model

        B2.build_model = build_fixed_pool
        adaptive = torch.nn.AdaptiveAvgPool2d((7, 7))
        fixed = torch.nn.AvgPool2d(2, 2)
        x = torch.arange(2 * 3 * 14 * 14, dtype=torch.float32).reshape(2, 3, 14, 14) / 1000
        a, b = x.clone().requires_grad_(), x.clone().requires_grad_()
        ya, yb = adaptive(a), fixed(b)
        torch.testing.assert_close(ya, yb)
        ya.square().sum().backward()
        yb.square().sum().backward()
        torch.testing.assert_close(a.grad, b.grad)
        torch.use_deterministic_algorithms(True)
        device_input = x.to("cuda").requires_grad_()
        fixed(device_input).square().sum().backward()
        need(torch.isfinite(device_input.grad).all().item(), "ResNet12 pooling CUDA gradient failed")
        B2.atomic_json(out / "POOLING_ADAPTER_PROBE.json", {
            "scope": "synthetic numerical equivalence and CUDA backward",
            "adapter": "RESNET12_FIXED_AVGPOOL2D_14_TO_7",
            "cpu_forward_gradient_close": True, "cuda_deterministic_backward": True})

    # Fail closed before training; uses synthetic inputs only, no checkpoint writes.
    # fork_rng prevents this probe from changing the training RNG stream.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        torch.use_deterministic_algorithms(True)
        smoke_rows = []
        for smoke_branch in ("1d", "2d-guided"):
            smoke_model = B2.build_model(smoke_branch, backbone, cfg).cuda().train()
            smoke_batch = {
                "x1d": torch.randn(2, 1, 1280, device="cuda"),
                "features": torch.randn(2, 6, device="cuda"),
                "x2d": torch.randn(2, 3, 224, 224, device="cuda"),
            }
            smoke_output = smoke_model(smoke_batch)
            loss = torch.nn.functional.cross_entropy(
                smoke_output["logits"], torch.tensor([0, 1], device="cuda"))
            loss.backward()
            gradients = [v.grad for v in smoke_model.parameters() if v.grad is not None]
            need(gradients and all(torch.isfinite(v).all().item() for v in gradients),
                 f"CUDA deterministic end-to-end backward failed: {smoke_branch}")
            if smoke_branch == "2d-guided":
                need(tuple(smoke_output["attention"].shape) == (2, 7, 7), "Invalid PE-Pool shape")
            smoke_rows.append({"branch": smoke_branch, "finite_backward": True})
            del smoke_model, smoke_batch, smoke_output, loss, gradients
        torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    B2.atomic_json(out / "MODEL_CUDA_SMOKE.json", {
        "scope": "SYNTHETIC_GPU_MODEL_SMOKE_ONLY", "architecture": args.arch,
        "strict_deterministic": True, "branches": smoke_rows,
        "real_data_validation": "PENDING"})

    sources = sealed.metadata().drop(columns=["pulse_path", "scalogram_path"])
    manifest = runtime_renderer_manifest(cfg)
    runtime = {"python": ".".join(map(str, sys.version_info[:3])), "torch": str(torch.__version__),
               "torchvision": str(torchvision.__version__), "cuda": torch.version.cuda,
               "gpu": torch.cuda.get_device_name(0), "scikit_learn": metadata.version("scikit-learn"),
               "pandas": metadata.version("pandas")}
    ident = {"architecture": args.arch, "seed": args.seed, "test_access": False,
             "pooling_adapter": "RESNET12_FIXED_AVGPOOL2D_14_TO_7" if backbone == "RESNET12" else "NONE",
             "source_pins": PINS, "runner_sha256": sha(__file__), "runtime": runtime,
             "data_sha256": B2.digest(sources.to_dict("records")), "renderer": manifest,
             "training_config": B2.training_config(cfg), "precision": args.precision,
             "gate_fit": "TRAIN_OOF_ONLY", "donor_policy": "FOLD_FIT_EXCLUDES_HOLD_AND_ES",
             "full_selection": "INHERITED_VALIDATION_EARLY_STOP",
             "primary_metric": "macro-F1 averaged equally over noisy protocol/SNR/rep conditions",
             "variants": list(VARIANTS), "gate_C": 0.25}
    manifest_file = out / "RUN_MANIFEST.json"
    if manifest_file.exists():
        need(json.loads(manifest_file.read_bytes()) == ident,
             "Resume không khớp dữ liệu, GPU, thư viện hoặc cấu hình. Khôi phục runtime cũ hoặc đổi RUN_NAME.")
    else:
        B2.atomic_json(manifest_file, ident)
    if (out / "COMPLETE.json").is_file():
        verify_complete(out)
        print(f"RESULTS: {out}", flush=True)
        return
    write_csv(out / "DATASET_MANIFEST_TRAIN_VAL.csv", sources)
    print("Staging verified Train/Val files in Colab runtime…", flush=True)
    corpus = B2.TrainingCorpus(stage_clean_sources(sealed, local, out, cfg), cfg)
    plan = B2.make_oof_plan(corpus, args.seed, cfg)
    need(corpus.df.loc[corpus.df.split.eq("train"), "group_key"].nunique() == 1289,
         "Unexpected Train augmentation group count")
    # This checks the actual CWT implementation on source waveforms before training.
    probes = []
    for pos in np.flatnonzero(corpus.df.split.eq("val"))[:3]:
        wave = corpus.raw[pos]
        first = B2.render_scalogram(wave, cfg)
        second = B2.render_scalogram(wave, cfg)
        need(first.shape == (224, 224, 3) and first.dtype == np.uint8
             and np.array_equal(first, second), "CWT smoke failed")
        probes.append({"sample_id": corpus.df.iloc[pos].sample_id,
                       "rgb_sha256": B2.byte_hash(first.tobytes())})
    need(len(probes) == 3, "CWT smoke needs three Val waveforms")
    renderer = B2.digest({"manifest": manifest, "smoke": probes})
    receipt = {"renderer_sha256": renderer, "smoke": probes, "plan_sha256": B2.digest(plan)}
    receipt_path = out / "INPUT_PREFLIGHT.json"
    if receipt_path.exists():
        need(json.loads(receipt_path.read_bytes()) == receipt, "Resume CWT or fold plan mismatch")
    else:
        B2.atomic_json(receipt_path, receipt)
    store = NoTestStore(out, B2.digest(ident), corpus.sealed.guard, lock)
    lineage, oof = [], []
    for p in plan:
        fold, fit, es, hold = (p[x] for x in ("fold", "fit", "es", "hold"))
        models, scaler, ckpts = train_pair(cfg, corpus, backbone, args.seed, fold, fit, es, store, lineage)
        for view in conditions("train"):
            oof.append(slice_predictions(models, scaler, corpus, hold, fit, view, cfg,
                                         store, fold, ckpts, renderer, args.arch, args.seed))
        del models
    train = np.flatnonzero(corpus.df.split.eq("train")).tolist()
    val = np.flatnonzero(corpus.df.split.eq("val")).tolist()
    oof = pd.concat(oof, ignore_index=True)
    print("Fit G27 and grouped meta-CV on Train OOF…", flush=True)
    states = fit_meta(oof, args.seed, corpus.df.iloc[train].sample_id.tolist())
    oof_receipt = write_table_receipt(out, "OOF_PREDICTIONS/TRAIN_OOF.csv", oof)
    meta, paired_meta = train_meta_cv(oof, args.seed)
    meta_receipt = write_table_receipt(out, "GATES/TRAIN_GROUPED_META_CV.csv", meta)
    paired_meta_receipt = write_table_receipt(out, "GATES/TRAIN_GROUPED_META_CV_CI95.csv", paired_meta)
    for variant, state in states.items():
        state.update(architecture=args.arch, seed=args.seed, input_oof=oof_receipt, run_id=out.name)
        name = f"GATES/{variant}/GATE_STATE.json"
        store.put(name, state, "json", ["train"], {"oof": oof_receipt["sha256"]})
        need(store.get(name, "validate", {"oof": oof_receipt["sha256"]}) == state, "Gate state roundtrip failed")
    models, scaler, ckpts = train_pair(cfg, corpus, backbone, args.seed, "FULL", train, val, store, lineage)
    val_frame = pd.concat([slice_predictions(models, scaler, corpus, val, train, view, cfg,
                                             store, "FULL", ckpts, renderer, args.arch, args.seed)
                           for view in conditions("val")], ignore_index=True)
    prediction, probs = bench_predictions(val_frame, states)
    prediction.insert(0, "run_id", out.name)
    metric, pairs, cases = tables(val_frame, prediction, probs)
    for frame in (metric, pairs, cases):
        frame.insert(0, "seed", args.seed)
        frame.insert(0, "architecture", args.arch)
        frame.insert(0, "run_id", out.name)
    main_table = pd.DataFrame([{"architecture": args.arch, "seed": args.seed, "run_id": out.name,
                                "variant": variant, "mean_noisy_condition_macro_f1": group.macro_f1.mean()}
                               for variant, group in metric[metric.method.eq("FUSION") & metric.protocol.isin(PROTOCOL)
                                                            & metric.noise_rep.isin((0, 1, 2))].groupby("variant")])
    files = [oof_receipt, meta_receipt, paired_meta_receipt]
    evidence_names = ["DATASET_MANIFEST_TRAIN_VAL.csv", "INPUT_PREFLIGHT.json", "MODEL_CUDA_SMOKE.json", "VAL_CACHE_PREFLIGHT.json"]
    if backbone == "RESNET12":
        evidence_names.append("POOLING_ADAPTER_PROBE.json")
    for name in evidence_names:
        files.append({"file": name, "sha256": sha(out / name)})
    for path, frame in {
        "PER_SAMPLE_RESCUE/VAL_PREDICTIONS.csv": prediction, "VAL_METRICS.csv": metric,
        "PAIRED_GROUP_CI95.csv": pairs, "RESCUE_HARM_BY_CLASS_SNR.csv": cases,
        "CLEAN_CHECKPOINTS/CHECKPOINT_LINEAGE.csv": pd.DataFrame(lineage),
        "PRIMARY_COMPARISON.csv": main_table,
    }.items():
        files.append(write_table_receipt(out, path, frame))
    for row in lineage:
        files.append({"file": row["checkpoint"], "sha256": row["sha256"]})
    for variant in VARIANTS:
        gate_path = f"GATES/{variant}/GATE_STATE.json"
        files.append({"file": gate_path, "sha256": sha(out / gate_path)})
    B2.atomic_json(out / "RUNTIME_SUMMARY.json", {"gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                   "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(), "precision": args.precision})
    files.append({"file": "RUNTIME_SUMMARY.json", "sha256": sha(out / "RUNTIME_SUMMARY.json")})
    B2.atomic_json(out / "COMPLETE.json", {"status": "EXECUTED_REAL_PASS_CONTROLLED_REFIT",
                   "run_id": out.name, "run_manifest_sha256": sha(out / "RUN_MANIFEST.json"),
                   "files": files, "train_oof": 15323, "val_keys": 7192, "test_access": False})
    verify_complete(out)
    print(f"RESULTS: {out}", flush=True)


def write_table_receipt(root, name, data):
    path = root / name
    path.parent.mkdir(exist_ok=True, parents=True)
    write_csv(path, data)
    return {"file": name, "rows": len(data), "sha256": sha(path)}


def verify_complete(path):
    manifest = json.loads((path / "RUN_MANIFEST.json").read_bytes())
    rec = json.loads((path / "COMPLETE.json").read_bytes())
    need(rec["status"] == "EXECUTED_REAL_PASS_CONTROLLED_REFIT" and rec["run_id"] == path.name
         and manifest["test_access"] is False and rec["test_access"] is False
         and rec["run_manifest_sha256"] == sha(path / "RUN_MANIFEST.json"), "Invalid COMPLETE receipt")
    for entry in rec["files"]:
        f = strict_child(path, entry["file"], Path(entry["file"]).parts[0])
        need(sha(f) == entry["sha256"], f"Completed output failed SHA: {f.name}")
    return manifest, rec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=ARCH, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=1002)
    parser.add_argument("--pulse", required=True)
    parser.add_argument("--png", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--run-name", default="full_noise")
    parser.add_argument("--precision", choices=("FP32", "AMP"), default="FP32")
    args = parser.parse_args()
    need(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.run_name), "Invalid RUN_NAME")
    root = Path(args.output).expanduser().absolute()
    sources = [Path(p).expanduser().resolve() for p in (args.pulse, args.png)]
    guard_parts(root.parts)
    B2.reject_symlink_chain(root)
    out = root / args.arch / f"seed_{args.seed}" / args.run_name
    guard_parts(out.parts)
    B2.reject_symlink_chain(out)
    need(all(not out.is_relative_to(source) for source in sources), "Use output outside source directories")
    out.mkdir(parents=True, exist_ok=True)
    print(f"RUN: {out}", flush=True)
    lockfile = out / "RUN.lock"
    B2.reject_symlink_chain(lockfile)
    takeover = False
    if lockfile.exists():
        state = json.loads(lockfile.read_bytes())
        takeover = time.time() - max(float(state["heartbeat"]), lockfile.stat().st_mtime) > B2.CFG.lock_stale_s
    with B2.RunLock(out, B2.CFG.lock_stale_s, B2.CFG.heartbeat_s, takeover) as lock:
        with tempfile.TemporaryDirectory(prefix="pulscagnet_trainval_") as directory:
            execute(args, out, lock, Path(directory))


if __name__ == "__main__":
    main()
