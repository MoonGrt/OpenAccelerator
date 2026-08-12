#!/usr/bin/env python3
"""Verify committed float and integer artifacts on all 10,000 MNIST tests."""
import argparse,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from fixed import infer,quantize_images
from mnist import load_split
from model_io import load_npz
def main():
 p=argparse.ArgumentParser();p.add_argument("--model-dir",type=Path,required=True);p.add_argument("--data",type=Path,required=True);p.add_argument("--float-threshold",type=float,required=True);p.add_argument("--quant-threshold",type=float,required=True);a=p.parse_args()
 model_source=a.model_dir if (a.model_dir/"model.py").is_file() else a.model_dir/"src"
 sys.path.insert(0,str(model_source.resolve()));from model import build_model
 import torch
 images,labels=load_split(a.data,False);model=load_npz(build_model(),a.model_dir/"params/float_model.npz").eval();pred=[]
 with torch.no_grad():
  for start in range(0,len(images),256):pred.append(model(torch.from_numpy(images[start:start+256].copy()).float().unsqueeze(1)/255.0).argmax(1).numpy())
 float_accuracy=float(np.mean(np.concatenate(pred)==labels));logits=infer(quantize_images(images)[:,None],a.model_dir/"network.json",a.model_dir/"params")
 quant_accuracy=float(np.mean(logits.argmax(1)==labels));manifest=json.loads((a.model_dir/"params/manifest.json").read_text())
 if abs(manifest["float_test_accuracy"]-float_accuracy)>1e-12 or abs(manifest["int8_test_accuracy"]-quant_accuracy)>1e-12:raise SystemExit("manifest accuracy is stale")
 if float_accuracy<a.float_threshold or quant_accuracy<a.quant_threshold:raise SystemExit("accuracy gate failed")
 print(f"{a.model_dir.name}: verify PASS float={float_accuracy:.4%} int8={quant_accuracy:.4%}")
if __name__=="__main__":main()
