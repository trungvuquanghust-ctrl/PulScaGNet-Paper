#!/usr/bin/env python3
"""N2V6 G27 strict, stateless reference primitives (2026-11-03).

Reference: original N2V6.4 notebook, Cell 3 lines 169-193 and
Cell 4 lines 327-371. This module does NOT implement training, physical
provenance reconstruction, a Gate/Guard fit, FREEZE or Test inference.
All parameters, data and source hashes must be verified by the caller.
"""
from __future__ import annotations
import hashlib
import json
import numpy as np

CLASSES = ('surface', 'internal', 'corona', 'notpd')
COLUMNS = (
    'p1_max', 'p2_max', 'p1_margin', 'p2_margin', 'p1_entropy_norm',
    'p2_entropy_norm', 'argmax_agree',
    'p1_argmax_surface', 'p1_argmax_internal', 'p1_argmax_corona', 'p1_argmax_notpd',
    'p2_argmax_surface', 'p2_argmax_internal', 'p2_argmax_corona', 'p2_argmax_notpd',
    'f6_mean_abs_bounded', 'f6_spectral_flatness_bounded', 'f6_band_low_bounded',
    'f6_entropy_bounded', 'f6_skewness_bounded', 'f6_peak_count_bounded',
    'cwt_top20_luminance_fraction', 'cwt_bg50_luminance_fraction',
    'cwt_spatial_entropy_norm', 'cwt_peak_to_mean_luminance',
    'cwt_log_top20_bg50_ratio', 'prob_jsd_norm',
)
COLUMNS_SHA256 = hashlib.sha256(json.dumps(COLUMNS, separators=(',', ':')).encode()).hexdigest()

class G27ContractError(ValueError):
    pass


def _array(a, shape_tail, name):
    z = np.asarray(a, dtype=np.float64)
    if z.ndim != len(shape_tail)+1 or tuple(z.shape[1:]) != shape_tail or z.shape[0]<1:
        raise G27ContractError(f'{name}: expected [N,{",".join(map(str,shape_tail))}], got {z.shape}')
    if not np.isfinite(z).all():
        raise G27ContractError(f'{name}: nonfinite values (no nan_to_num fallback)')
    return z


def cwt5_from_rgb(images):
    """Exact grayscale-luminance CWT proxy formulas of original Cell 3.

    This is NOT calibrated physical spectral energy. Images are expected
    to be the exact source presented to the matching 2D branch.
    """
    arr=np.asarray(images)
    if arr.ndim!=4 or arr.shape[1:]!=(224,224,3) or arr.shape[0]<1:
        raise G27ContractError('CWT expects [N,224,224,3] RGB images')
    if arr.dtype!=np.uint8:
        raise G27ContractError('CWT images must be uint8 RGB, no implicit range conversion')
    out=np.empty((len(arr),5), dtype=np.float64)
    for i,rgb in enumerate(arr):
        a=rgb.astype(np.float32)/255.0
        inten=0.299*a[:,:,0]+0.587*a[:,:,1]+0.114*a[:,:,2]
        flat=np.sort(inten.reshape(-1))
        total=float(np.sum(flat)+1e-12)
        top=float(np.sum(flat[int(.80*len(flat)):])/total)
        bg=float(np.sum(flat[:int(.50*len(flat))])/total)
        h8=inten.reshape(8,28,8,28).mean(axis=(1,3)).reshape(-1)
        p8=h8/(np.sum(h8)+1e-12)
        spatial=float(-np.sum(p8*np.log(np.maximum(p8,1e-12)))/np.log(64.0))
        ratio=float(flat[-1]/(np.mean(flat)+1e-6))
        r=float(np.log((top+1e-4)/(bg+1e-4)))
        out[i]=[top,bg,spatial,ratio,r]
    if not np.isfinite(out).all():
        raise G27ContractError('Nonfinite CWT descriptors')
    return out


def g27_matrix(p1,p2,f6_fold_standardized,cwt5_raw,*,f6_scale=1.0):
    """G27 column ordering exactly mirrors notebook Cell 4 lines 327-371.

    Inputs p1/p2 are ALREADY calibrated with temperatures fitted only on
    the meta-fit partition. f6_fold_standardized must be transformed with
    the scaler belonging to the producing OOF checkpoint/fold; never the
    full-Train scaler. cwt5_raw is derived from the exact 2D input image.
    """
    a=_array(p1,(4,),'p1');b=_array(p2,(4,),'p2')
    f=_array(f6_fold_standardized,(6,),'f6');c=_array(cwt5_raw,(5,),'cwt5')
    if not(a.shape[0]==b.shape[0]==f.shape[0]==c.shape[0]):
        raise G27ContractError('Row count mismatch')
    if np.min(a)<0 or np.min(b)<0 or np.max(np.abs(a.sum(1)-1))>1e-7 or np.max(np.abs(b.sum(1)-1))>1e-7:
        raise G27ContractError('Probabilities invalid; softmax/temperature must be fitted upstream')
    if not isinstance(f6_scale,(int,float)) or not np.isfinite(f6_scale) or f6_scale<=0:
        raise G27ContractError('f6_scale must be a finite positive pre-registered value')
    sa,sb=np.sort(a,axis=1),np.sort(b,axis=1)
    h1=-(a*np.log(np.maximum(a,1e-12))).sum(axis=1)/np.log(4)
    h2=-(b*np.log(np.maximum(b,1e-12))).sum(axis=1)/np.log(4)
    ix,iy=a.argmax(1),b.argmax(1)
    p15=np.column_stack((sa[:,-1],sb[:,-1],sa[:,-1]-sa[:,-2],sb[:,-1]-sb[:,-2],
                        h1,h2,(ix==iy).astype(np.float64),np.eye(4)[ix],np.eye(4)[iy]))
    mix=(a+b)/2
    kl1=np.sum(a*np.log(np.maximum(a,1e-12)/np.maximum(mix,1e-12)),axis=1)
    kl2=np.sum(b*np.log(np.maximum(b,1e-12)/np.maximum(mix,1e-12)),axis=1)
    jsd=.5*(kl1+kl2)/np.log(2)
    fbounded=2.5*np.tanh(f/2.5)*float(f6_scale)
    result=np.column_stack((p15,fbounded,c,jsd))
    if result.shape!=(len(a),27) or not np.isfinite(result).all():
        raise G27ContractError('G27 output invalid')
    if not np.all((-1e-8<=jsd)&(jsd<=1+1e-8)):
        raise G27ContractError('JSD violates [0,1]')
    return result


def manifest():
    return {'schema':'N2V6_G27_PRIMITIVES_V1','n_columns':27,
            'columns':list(COLUMNS),'columns_sha256':COLUMNS_SHA256,
            'status':'REFERENCE_FORMULAS_ONLY_NOT_VERIFIED_OOF_OR_FULL_GATE',
            'cwt_meaning':'RGB inferno luminance proxy, not calibrated physical energy',
            'f6_source':'fold-fit scaler required; caller must validate artifact provenance',
            'forbidden':['unverified caller rows','Full Train in-sample OOF substitution',
                         'Test-tuned parameters','silent NaN replacement']}
