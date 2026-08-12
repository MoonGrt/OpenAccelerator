#!/usr/bin/env python3
"""Deterministically train one test network on repository MNIST."""

import argparse, random, sys
from pathlib import Path
import numpy as np

FRAMEWORK = Path(__file__).resolve().parent
sys.path.insert(0, str(FRAMEWORK))
from mnist import load_split
from model_io import save_npz


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--model-dir",type=Path,required=True)
    parser.add_argument("--data",type=Path,required=True);parser.add_argument("--output",type=Path)
    parser.add_argument("--epochs",type=int,default=20);parser.add_argument("--threshold",type=float,required=True)
    parser.add_argument("--seed",type=int,default=2026);args=parser.parse_args()
    model_source=args.model_dir if (args.model_dir/"model.py").is_file() else args.model_dir/"src"
    sys.path.insert(0,str(model_source.resolve()));import model as model_definition
    import torch
    from torch import nn
    from torch.utils.data import DataLoader,TensorDataset
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True);torch.set_num_threads(1)
    train_images,train_labels=load_split(args.data,True);test_images,test_labels=load_split(args.data,False)
    train_x=torch.from_numpy(train_images.copy()).float().unsqueeze(1)/255.0
    train_y=torch.from_numpy(train_labels.astype(np.int64));test_x=torch.from_numpy(test_images.copy()).float().unsqueeze(1)/255.0
    test_y=torch.from_numpy(test_labels.astype(np.int64));generator=torch.Generator().manual_seed(args.seed)
    loader=DataLoader(TensorDataset(train_x,train_y),batch_size=128,shuffle=True,generator=generator,num_workers=0)
    model=model_definition.build_model();optimizer=torch.optim.Adam(model.parameters(),lr=getattr(model_definition,"LEARNING_RATE",1e-3));criterion=nn.CrossEntropyLoss();accuracy=0.0
    for epoch in range(args.epochs):
      model.train();total=0.0
      for images,labels in loader:
        optimizer.zero_grad(set_to_none=True);loss=criterion(model(images),labels);loss.backward();optimizer.step();total+=float(loss.detach())*len(labels)
      model.eval();correct=0
      with torch.no_grad():
        for start in range(0,len(test_x),256):correct+=int((model(test_x[start:start+256]).argmax(1)==test_y[start:start+256]).sum())
      accuracy=correct/len(test_y);print(f"epoch={epoch+1} loss={total/len(train_y):.6f} test_accuracy={accuracy:.4%}",flush=True)
      if accuracy>=args.threshold+0.005 and epoch>=4:break
    if accuracy<args.threshold:raise SystemExit(f"float accuracy {accuracy:.4%} is below {args.threshold:.2%}")
    output=args.output or args.model_dir/"params/float_model.npz";save_npz(model,output);print(f"saved {output}")


if __name__=="__main__":main()
