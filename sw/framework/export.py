#!/usr/bin/env python3
"""Export one schema-v2 model as an aligned, self-describing parameter blob."""
import argparse,hashlib,json,math,sys
from pathlib import Path
import numpy as np
FRAMEWORK=Path(__file__).resolve().parent;ROOT=FRAMEWORK.parents[1]
sys.path[:0]=[str(FRAMEWORK),str(ROOT/"sw/runtime")]
from config import load_json,network_sha,validate_network,validate_artifacts
from fixed import infer,load_parameters,quantize_images
from mnist import first_index_per_class,load_split
from model_io import load_npz

def frac_bits(maximum):return 7 if maximum<=0 else max(0,min(15,int(math.floor(math.log2(127/maximum)))))
def digest_bytes(value):return hashlib.sha256(value).hexdigest()
def round_quant(value,bits):return np.clip(np.rint(value*(1<<bits)),-127,127).astype(np.int8)

def main():
 p=argparse.ArgumentParser();p.add_argument("--model-dir",type=Path,required=True);p.add_argument("--data",type=Path,required=True);p.add_argument("--network",type=Path);p.add_argument("--model",type=Path);p.add_argument("--output",type=Path);p.add_argument("--float-threshold",type=float,required=True);p.add_argument("--quant-threshold",type=float,required=True);a=p.parse_args()
 model_dir=a.model_dir.resolve();network_path=a.network or model_dir/"network.json";model_path=a.model or model_dir/"params/float_model.npz";output=a.output or model_dir/"params"
 source=model_dir if (model_dir/"model.py").is_file() else model_dir/"src";sys.path.insert(0,str(source));from model import MODEL_NAME,build_model
 import torch
 config=validate_network(load_json(network_path))
 if config["schema_version"]!=2:raise SystemExit("export requires a schema-v2 network configuration")
 model=load_npz(build_model(),model_path).eval();state={name:value.detach().cpu().numpy() for name,value in model.state_dict().items()}
 specs={item["id"]:item for item in config["parameter_tensors"]};tensor_frac={"input":7};values={};weight_bits={};node_by_parameter={}
 for node in config["nodes"]:
  for role,ident in node.get("parameters",{}).items():node_by_parameter[ident]=(node,role)
  if "shift" in node.get("requantize",{}):node_by_parameter[node["requantize"]["shift"]]=(node,"shift")
  tensor_frac[node["output"]]=node.get("output_frac_bits")
 # Weights establish the scale used by their matching bias and shift.
 for ident,spec in specs.items():
  owner=node_by_parameter.get(ident)
  if owner and owner[1]=="weight":
   raw=state[spec["name"]];bits=frac_bits(float(np.abs(raw).max()));values[ident]=round_quant(raw,bits);weight_bits[owner[0]["name"]]=bits
 for ident,spec in specs.items():
  if ident in values:continue
  owner=node_by_parameter.get(ident);name=spec["name"]
  if owner and owner[1]=="bias" and owner[0]["op"] in {"conv2d","depthwise_conv2d","pointwise_conv2d","linear"}:
   node=owner[0];bits=weight_bits[node["name"]];input_bits=tensor_frac[node["inputs"][0]];raw=state[name];q=np.rint(raw*(1<<(input_bits+bits))).astype(np.int64)
   if np.any(q<np.iinfo(np.int32).min) or np.any(q>np.iinfo(np.int32).max):raise OverflowError(f"{name} exceeds int32")
   values[ident]=q.astype("<i4")
  elif owner and owner[1]=="shift":
   node=owner[0];shift=tensor_frac[node["inputs"][0]]+weight_bits[node["name"]]-node["output_frac_bits"]
   if not 0<=shift<=63:raise ValueError(f"unsupported shift {shift} for {node['name']}")
   values[ident]=np.asarray([shift],dtype=np.uint8)
  elif owner and owner[1]=="gamma":values[ident]=round_quant(state[name],6)
  elif owner and owner[1]=="beta":values[ident]=np.clip(np.rint(state[name]*16),-128,127).astype(np.int8)
  elif owner and owner[1]=="value":values[ident]=np.clip(np.rint(state[name]*16),-128,127).astype(np.int8)
  elif spec["dtype"]=="uint8":raise ValueError(f"unbound uint8 tensor {name}")
  elif spec["dtype"]=="int32-le":values[ident]=np.rint(state[name]).astype("<i4")
  else:values[ident]=round_quant(state[name],4)
  values[ident]=values[ident].reshape(spec["shape"])
 output.mkdir(parents=True,exist_ok=True);blob=bytearray();records=[]
 for ident in range(len(specs)):
  spec=specs[ident]
  while len(blob)%4:blob.append(0)
  offset=len(blob);dtype={"int8":np.int8,"uint8":np.uint8,"int32-le":np.dtype("<i4")}[spec["dtype"]];payload=np.asarray(values[ident],dtype=dtype).reshape(-1).tobytes();blob.extend(payload)
  records.append({**spec,"offset_bytes":offset,"byte_size":len(payload)})
 (output/"parameters.bin").write_bytes(blob)
 images,labels=load_split(a.data,False);quant_images=quantize_images(images)[:,None,:,:]
 # Write a provisional manifest so the common loader can consume the blob.
 manifest={"artifact_schema":2,"schema_version":2,"architecture":MODEL_NAME,"network_sha256":network_sha(config),"seed":2026,"file":"parameters.bin","byte_size":len(blob),"sha256":{"parameters.bin":digest_bytes(blob),"float_model.npz":hashlib.sha256(model_path.read_bytes()).hexdigest()},"tensors":records,"test_indices":first_index_per_class(labels),"quantization":{"input_fraction_bits":7,"activation_fraction_bits":4,"round":"nearest_away","softmax":"q0.7-exp-lut","layer_norm_gamma_fraction_bits":6}}
 (output/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
 params=load_parameters(config,output);logits=infer(quant_images,config,params);quant_accuracy=float(np.mean(logits.argmax(1)==labels))
 predictions=[]
 with torch.no_grad():
  for start in range(0,len(images),256):predictions.append(model(torch.from_numpy(images[start:start+256].copy()).float().unsqueeze(1)/255).argmax(1).cpu().numpy())
 float_accuracy=float(np.mean(np.concatenate(predictions)==labels));manifest["float_test_accuracy"]=float_accuracy;manifest["int8_test_accuracy"]=quant_accuracy
 (output/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n");validate_artifacts(network_path,output)
 print(f"{MODEL_NAME}: float={float_accuracy:.4%} int8={quant_accuracy:.4%} blob={len(blob)} bytes")
 if float_accuracy<a.float_threshold:raise SystemExit(f"float accuracy below {a.float_threshold:.2%}")
 if quant_accuracy<a.quant_threshold:raise SystemExit(f"PTQ accuracy below {a.quant_threshold:.2%}; QAT is required")
if __name__=="__main__":main()
