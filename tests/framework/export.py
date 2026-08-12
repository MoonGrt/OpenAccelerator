#!/usr/bin/env python3
"""Export power-of-two int8/int32 artifacts for any schema-v1 test network."""

import argparse, hashlib, json, math, sys
from pathlib import Path
import numpy as np

FRAMEWORK=Path(__file__).resolve().parent;REPO_ROOT=FRAMEWORK.parents[1]
sys.path.insert(0,str(FRAMEWORK));sys.path.insert(0,str(REPO_ROOT/"sw/runtime"))
from config import load_json,network_sha,parameter_counts,validate_network
from fixed import infer,load_parameters,quantize_images
from mnist import first_index_per_class,load_split
from model_io import load_npz


def frac_bits(maximum):
    return 7 if maximum<=0 else max(0,min(15,int(math.floor(math.log2(127.0/maximum)))))


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument("--model-dir",type=Path,required=True);p.add_argument("--data",type=Path,required=True)
    p.add_argument("--network",type=Path);p.add_argument("--model",type=Path);p.add_argument("--output",type=Path)
    p.add_argument("--float-threshold",type=float,required=True);p.add_argument("--quant-threshold",type=float,required=True);a=p.parse_args()
    model_dir=a.model_dir.resolve();network_path=a.network or model_dir/"network.json";model_path=a.model or model_dir/"params/float_model.npz";output=a.output or model_dir/"params"
    model_source=model_dir if (model_dir/"model.py").is_file() else model_dir/"src"
    sys.path.insert(0,str(model_source));from model import MODEL_NAME,build_model
    import torch
    config=validate_network(load_json(network_path));model=load_npz(build_model(),model_path).eval();modules=dict(model.named_modules())
    kernel_parts=[];weight_parts=[];bias_parts=[];shifts=[];weight_fracs=[];shapes={};weighted_index=0
    for layer in config["layers"]:
      if "parameters" not in layer:continue
      module=modules[layer["name"]];weight=module.weight.detach().cpu().numpy();bias=module.bias.detach().cpu().numpy()
      bits=frac_bits(float(np.abs(weight).max()));quant=np.clip(np.rint(weight*(1<<bits)),-127,127).astype(np.int8)
      input_frac=7 if weighted_index==0 else 4;bias_quant=np.rint(bias*(1<<(input_frac+bits))).astype(np.int64)
      if np.any(bias_quant<np.iinfo(np.int32).min) or np.any(bias_quant>np.iinfo(np.int32).max):raise OverflowError(f"{layer['name']} bias exceeds int32")
      (kernel_parts if layer["op"] in {"conv2d","depthwise_conv2d","pointwise_conv2d"} else weight_parts).append(quant.reshape(-1))
      bias_parts.append(bias_quant.astype("<i4"));weight_fracs.append(bits);shapes[layer["name"]+".weight"]=list(weight.shape)
      if "requantize" in layer:
        shift=input_frac+bits-4
        if shift<0 or shift>63:raise ValueError(f"unsupported shift {shift} for {layer['name']}")
        shifts.append(shift)
      weighted_index+=1
    output.mkdir(parents=True,exist_ok=True)
    np.concatenate(kernel_parts).astype(np.int8).tofile(output/"kernels.bin") if kernel_parts else (output/"kernels.bin").write_bytes(b"")
    np.concatenate(weight_parts).astype(np.int8).tofile(output/"weights.bin") if weight_parts else (output/"weights.bin").write_bytes(b"")
    np.concatenate(bias_parts).astype("<i4").tofile(output/"biases.bin");np.asarray(shifts,dtype=np.uint8).tofile(output/"shifts.bin")
    images,labels=load_split(a.data,False);quant_images=quantize_images(images)[:,None,:,:];params=load_parameters(config,output)
    logits=infer(quant_images,config,params);quant_accuracy=float(np.mean(logits.argmax(1)==labels))
    float_predictions=[]
    with torch.no_grad():
      for start in range(0,len(images),256):
        tensor=torch.from_numpy(images[start:start+256].copy()).float().unsqueeze(1)/255.0
        float_predictions.append(model(tensor).argmax(1).cpu().numpy())
    float_accuracy=float(np.mean(np.concatenate(float_predictions)==labels));counts=parameter_counts(config)
    files=("float_model.npz","kernels.bin","weights.bin","biases.bin","shifts.bin")
    manifest={"architecture":MODEL_NAME,"network_sha256":network_sha(config),"seed":2026,
      "quantization":{"input_fraction_bits":7,"activation_fraction_bits":4,"weight_fraction_bits":weight_fracs,
        "round":"nearest_away","gelu":"signed-int8-q4-lut"},"shifts":shifts,"counts":counts,"shapes":shapes,
      "storage":{"kernels.bin":"signed int8; convolution layers in graph order; O,I,H,W",
        "weights.bin":"signed int8; linear layers in graph order; output,input","biases.bin":"little-endian signed int32; weighted graph order",
        "shifts.bin":"unsigned 6-bit values stored as bytes; non-final weighted graph order","input":"round(pixel*127/255), CHW"},
      "test_indices":first_index_per_class(labels),"float_test_accuracy":float_accuracy,"int8_test_accuracy":quant_accuracy,
      "sha256":{name:digest(output/name) for name in files}}
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    print(f"{MODEL_NAME}: float={float_accuracy:.4%} int8={quant_accuracy:.4%}")
    if float_accuracy<a.float_threshold:raise SystemExit(f"float accuracy below {a.float_threshold:.2%}")
    if quant_accuracy<a.quant_threshold:raise SystemExit(f"PTQ accuracy below {a.quant_threshold:.2%}; QAT is required")


if __name__=="__main__":main()
