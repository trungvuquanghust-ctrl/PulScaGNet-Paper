"""Controlled additional pairs; DilatedTCN-ResNet18 hyperparameters; scratch initialization."""
from copy import deepcopy
from pathlib import Path
import hashlib
import torch
from torch import nn
from torch.nn import functional as F

class InceptionModule(nn.Module):
    def __init__(self, cin):
        super().__init__()
        self.bottleneck = nn.Conv1d(cin,32,1,bias=False) if cin>1 else nn.Identity()
        d=32 if cin>1 else cin
        self.paths=nn.ModuleList([nn.Conv1d(d,32,k,bias=False) for k in (40,20,10)])
        self.pool=nn.MaxPool1d(3,stride=1,padding=1)
        self.pool_proj=nn.Conv1d(cin,32,1,bias=False)
        self.bn=nn.BatchNorm1d(128,eps=1e-3,momentum=.01)
    def forward(self,x):
        b=self.bottleneck(x)
        # Explicit asymmetric SAME padding for even kernels, as in Keras.
        parts=[conv(F.pad(b,((conv.kernel_size[0]-1)//2,conv.kernel_size[0]//2))) for conv in self.paths]
        return F.relu(self.bn(torch.cat(parts+[self.pool_proj(self.pool(x))],dim=1)))

class InceptionRaw(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.ModuleList([InceptionModule(1 if i==0 else 128) for i in range(6)])
        self.shortcuts=nn.ModuleList([nn.Sequential(nn.Conv1d(c,128,1,bias=False),nn.BatchNorm1d(128,eps=1e-3,momentum=.01)) for c in (1,128)])
    def forward(self,x):
        residual=x
        for i,layer in enumerate(self.layers):
            x=layer(x)
            if i%3==2:
                x=F.relu(x+self.shortcuts[i//3](residual));residual=x
        return x.mean(-1)

CHOICES={'CNN1D-MobileNetV3-Large': ('cnn1d', 'mobilenet_v3_large'), 'InceptionTime-MobileNetV3-Large': ('inception_single', 'mobilenet_v3_large'), 'InceptionTime-ResNet18': ('inception_single', 'resnet18'), 'DilatedTCN-MobileNetV3-Large': ('tcn', 'mobilenet_v3_large'), 'DilatedTCN-ResNet50': ('tcn', 'resnet50'), 'CNN1D-ResNet18': ('cnn1d', 'resnet18')}

def install(B2,selected):
 import torch
 from torch import nn
 from torchvision import models
 if selected not in CHOICES:raise ValueError(selected)
 if getattr(B2,'_trial_installed',None):raise RuntimeError('Install only once per process')
 original=B2.build_model;pe=B2.model_types()['PEPool']
 hp=deepcopy(B2.HPARAMS['DilatedTCN-ResNet18'])
 hp.update(gate_C=0.25,experiment='Paired_Backbone_Training',encoder_pair=list(CHOICES[selected]),pretrained=False,extension_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 B2.HPARAMS[selected]=hp;B2.BACKBONES[selected]=CHOICES[selected]
 def build(branch,backbone,cfg):
  if backbone!=selected:return original(branch,backbone,cfg)
  model=original(branch,'DilatedTCN-ResNet18',cfg)
  if branch=='1d' and CHOICES[selected][0]=='cnn1d':model.core.encoder.raw=original(branch,'SS6',cfg).core.encoder.raw
  if branch=='1d' and CHOICES[selected][0]=='inception_single':model.core.encoder.raw=InceptionRaw()
  if branch in ('2d-guided','2d-independent'):
   if CHOICES[selected][1]=='mobilenet_v3_large':
    b=models.mobilenet_v3_large(weights=None);features=b.features;d=960
   elif selected=='DilatedTCN-ResNet50':
    b=models.resnet50(weights=None);features=nn.Sequential(b.conv1,b.bn1,b.relu,b.maxpool,b.layer1,b.layer2,b.layer3,b.layer4);d=2048
   else:features=None
   if features is not None:
    model.core.encoder.features=features
    model.core.encoder.pe_pool=pe(in_channels=d,rho0=cfg.rho0)
    model.core.encoder.proj[0]=nn.Linear(d,128)
    model.core.encoder.backbone_name=CHOICES[selected][1]
  model.backbone=backbone
  return model
 B2.build_model=build;B2._trial_installed=selected
