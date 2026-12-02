"""N2V6 CLEAN experimental backbone extension: CNN2D / RESNET12.

Installs two NEW in-memory alternatives to the 2D feature extractor, while
leaving B2.3 on disk, F6, PE-Pool, cosine head, 1D CNN and G15/G27 untouched.

This is a N2V6 *2D backbone ablation*, NOT a standalone image-only ResNet12/CNN
baseline; 2d-guided consumes x1d and F6 by design. Independent 2D is a
separate study, not produced here.
"""
from __future__ import annotations
from copy import deepcopy
import hashlib
from pathlib import Path


class _NetFactory:
    def __init__(self):
        import torch
        import torch.nn as nn
        self.torch = torch
        self.nn = nn

    def cnn2d(self):
        nn=self.nn
        channels=(3,32,64,128,256,256)
        blocks=[]
        for i in range(5):
            blocks.extend((nn.Conv2d(channels[i],channels[i+1],3,padding=1,bias=False),
                           nn.BatchNorm2d(channels[i+1]),nn.ReLU(inplace=True),nn.MaxPool2d(2)))
        return nn.Sequential(*blocks),256

    def resnet12(self):
        nn=self.nn
        class Residual3(nn.Module):
            def __init__(self,cin,cout):
                super().__init__()
                self.conv1=nn.Conv2d(cin,cout,3,padding=1,bias=False)
                self.bn1=nn.BatchNorm2d(cout)
                self.conv2=nn.Conv2d(cout,cout,3,padding=1,bias=False)
                self.bn2=nn.BatchNorm2d(cout)
                self.conv3=nn.Conv2d(cout,cout,3,padding=1,bias=False)
                self.bn3=nn.BatchNorm2d(cout)
                self.short=nn.Sequential(nn.Conv2d(cin,cout,1,bias=False),nn.BatchNorm2d(cout))
                self.activation=nn.LeakyReLU(0.1,inplace=True)
                self.down=nn.MaxPool2d(2)
            def forward(self,x):
                s=self.short(x)
                y=self.activation(self.bn1(self.conv1(x)))
                y=self.activation(self.bn2(self.conv2(y)))
                y=self.bn3(self.conv3(y))
                return self.down(self.activation(y+s))
        channels=(3,64,160,320,640)
        layers=[Residual3(channels[i],channels[i+1]) for i in range(4)]
        # Contract of B2.3 PE pooling: 7x7 spatial map. 224->14 after 4 blocks.
        return nn.Sequential(*layers,nn.AdaptiveAvgPool2d((7,7))),640


def install(B2, selected: str, *, source_sha: str):
    """In-memory install, idempotent, fail-closed on unexpected source/API.

    The SOURCE hash of B2.3 remains unchanged. New model architecture identity
    is recorded in B2.HPARAMS[selected] and runner contract, so stages cannot
    be silently reused across backbones or code changes.
    """
    import torch
    from torch import nn
    selected=str(selected).upper()
    if selected not in ('CNN2D','RESNET12'):
        raise ValueError('Baseline must be CNN2D or RESNET12')
    if getattr(B2,'_n2v6_baseline_installed',False):
        if B2._n2v6_baseline_selected != selected or B2._n2v6_baseline_sha != source_sha:
            raise RuntimeError('Different baseline already installed in this process')
        return
    if B2.BACKBONES.get('SS6') != ('cnn1d','mobilenet_v3_large'):
        raise RuntimeError('Unexpected B2.3 architecture registry; refuse baseline install')
    if 'SS6' not in B2.HPARAMS or 'PEPool' not in B2.model_types():
        raise RuntimeError('B2.3 model API incompatible')
    net=_NetFactory()
    original_build=B2.build_model
    pe_pool=B2.model_types()['PEPool']
    # Model-specific hyperparameters; clearly distinct from locked SS6/DilatedTCN-ResNet18 arms.
    for name,batch,lr in (('CNN2D',16,5e-4),('RESNET12',8,3e-4)):
        hp=deepcopy(B2.HPARAMS['SS6'])
        hp.update(lr=lr,batch_size=batch,optimizer='AdamW',weight_decay=3e-4,
                  branch_lr_multiplier=1.0,gate_C=0.25,
                  baseline_architecture=name,baseline_plugin_sha256=source_sha)
        B2.HPARAMS[name]=hp
        B2.BACKBONES[name]=('cnn1d',name.lower())

    def patched_build(branch,backbone,cfg):
        if backbone not in ('CNN2D','RESNET12'):
            return original_build(branch,backbone,cfg)
        # Original B2.3 1D CNN + F6 encoder and original PE-pool, post-MLP,
        # cosine prototype head and output contract are all preserved.
        model=original_build(branch,'SS6',cfg)
        if branch in ('2d-guided','2d-independent'):
            features,channels=(net.cnn2d() if backbone=='CNN2D' else net.resnet12())
            model.core.encoder.features=features
            model.core.encoder.pe_pool=pe_pool(in_channels=channels,rho0=cfg.rho0)
            model.core.encoder.proj[0]=nn.Linear(channels,128)
            model.core.encoder.backbone_name=backbone.lower()
        model.backbone=backbone
        return model

    B2.build_model=patched_build
    B2._n2v6_baseline_installed=True
    B2._n2v6_baseline_selected=selected
    B2._n2v6_baseline_sha=source_sha
