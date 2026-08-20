#!/usr/bin/env python3
"""Deterministic fake-quant fine tuning for quantization-sensitive models."""
import argparse,random,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from mnist import load_split
from model_io import load_npz,save_npz

def main():
 p=argparse.ArgumentParser();p.add_argument("--model-dir",type=Path,required=True);p.add_argument("--data",type=Path,required=True);p.add_argument("--epochs",type=int,default=5);p.add_argument("--seed",type=int,default=2026);a=p.parse_args()
 source=a.model_dir if (a.model_dir/"model.py").is_file() else a.model_dir/"src";sys.path.insert(0,str(source.resolve()));from model import build_model
 import torch
 from torch import nn
 from torch.utils.data import DataLoader,TensorDataset
 random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.use_deterministic_algorithms(True);torch.set_num_threads(1)
 images,labels=load_split(a.data,True);x=torch.from_numpy(images.copy()).float().unsqueeze(1)/255;y=torch.from_numpy(labels.astype(np.int64));generator=torch.Generator().manual_seed(a.seed);loader=DataLoader(TensorDataset(x,y),batch_size=128,shuffle=True,generator=generator,num_workers=0)
 path=a.model_dir/"params/float_model.npz";model=load_npz(build_model(),path)
 if not hasattr(model,"enable_fake_quant"):raise SystemExit("model has no fake-quant training path")
 model.enable_fake_quant();optimizer=torch.optim.Adam(model.parameters(),lr=1e-4);loss_fn=nn.CrossEntropyLoss()
 for epoch in range(a.epochs):
  model.train();total=0
  for value,target in loader:
   optimizer.zero_grad(set_to_none=True)
   model.enable_fake_quant(True);quant_loss=loss_fn(model(value),target)
   model.enable_fake_quant(False);float_loss=loss_fn(model(value),target)
   loss=quant_loss*.7+float_loss*.3;loss.backward();optimizer.step();total+=float(loss.detach())*len(target)
  model.enable_fake_quant(True)
  print(f"qat_epoch={epoch+1} loss={total/len(y):.6f}",flush=True)
 model.enable_fake_quant(False);save_npz(model,path);print(f"saved QAT parameters to {path}")
if __name__=="__main__":main()
