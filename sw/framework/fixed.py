#!/usr/bin/env python3
"""Bit-exact NumPy interpreter for OpenAccel schema-v1 and schema-v2 graphs."""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/"sw/runtime"))
from config import load_json,validate_network
from ir import gelu_q4_lut
GELU_Q4_LUT=np.asarray(gelu_q4_lut(),dtype=np.int8)
SOFTMAX_Q7_LUT=np.asarray([int(math.floor(math.exp(-d/16)*32767+.5)) for d in range(256)],dtype=np.int64)

def quantize_images(images):return ((images.astype(np.uint16)*127+127)//255).astype(np.int8)
def div_nearest_away(value,divisor):
 s=np.asarray(value,dtype=np.int64);m=(np.abs(s)+divisor//2)//divisor;r=np.where(s<0,-m,m)
 return int(r) if r.ndim==0 else r
def shift_nearest_away(value,shift):return div_nearest_away(value,1<<int(shift)) if shift else value
def saturate_i8(value):return np.clip(value,-128,127).astype(np.int8)

def load_parameters(config_or_path,root):
 c=validate_network(load_json(Path(config_or_path))) if isinstance(config_or_path,(str,Path)) else validate_network(config_or_path);root=Path(root)
 if c["schema_version"]==1:
  return {"kernels":np.fromfile(root/"kernels.bin",dtype="i1"),"weights":np.fromfile(root/"weights.bin",dtype="i1"),
          "biases":np.fromfile(root/"biases.bin",dtype="<i4"),"shifts":np.fromfile(root/"shifts.bin",dtype="u1")}
 manifest=json.loads((root/"manifest.json").read_text());blob=(root/"parameters.bin").read_bytes();records={x["id"]:x for x in manifest["tensors"]};result={}
 for spec in c["parameter_tensors"]:
  rec=records[spec["id"]];dtype={"int8":"i1","uint8":"u1","int32-le":"<i4"}[spec["dtype"]];width=np.dtype(dtype).itemsize;start=rec["offset_bytes"]
  result[spec["id"]]=np.frombuffer(blob[start:start+spec["count"]*width],dtype=dtype).copy().reshape(spec["shape"])
 return result

def _requant(value,rule,params):
 if "shift" in rule:r=shift_nearest_away(value,int(np.asarray(params[rule["shift"]]).flat[0]))
 elif "multiplier" in rule:r=shift_nearest_away(np.asarray(value,dtype=np.int64)*rule["multiplier"],rule["right_shift"])
 else:r=div_nearest_away(value,rule["divisor"])
 return saturate_i8(r)
def _conv(value,weight,bias,attrs):
 kh,kw=attrs["kernel"];sh,sw=attrs["stride"];groups=attrs.get("groups",1);windows=np.lib.stride_tricks.sliding_window_view(value,(kh,kw),axis=(-2,-1))[:,:,::sh,::sw];oc=attrs["out_channels"]
 if groups==value.shape[1]==oc:r=np.einsum("nchwkl,ckl->nchw",windows.astype(np.int64),weight.reshape(oc,kh,kw).astype(np.int64),optimize=True)
 else:r=np.einsum("nchwkl,ockl->nohw",windows.astype(np.int64),weight.astype(np.int64),optimize=True)
 return r+bias.astype(np.int64).reshape(1,-1,1,1)
def _pool(value,average):
 n,c,h,w=value.shape;windows=value.reshape(n,c,h//2,2,w//2,2)
 return saturate_i8(div_nearest_away(windows.astype(np.int64).sum(axis=(3,5)),4)) if average else windows.max(axis=(3,5)).astype(np.int8)
def _layer_norm(value,scale,gamma=None,beta=None):
 s=value.astype(np.int64);length=s.shape[-1];mean=np.trunc(s.sum(-1)/length).astype(np.int64);d=s-mean[...,None];var=np.sum(d*d,axis=-1,dtype=np.int64)//length;den=np.vectorize(lambda x:max(1,math.isqrt(int(x))))(var);r=saturate_i8(np.trunc(d*scale/den[...,None]).astype(np.int64))
 return saturate_i8(div_nearest_away(r.astype(np.int64)*gamma.astype(np.int64),64)+beta.astype(np.int64)) if gamma is not None else r
def _softmax(value):
 s=value.astype(np.int16);d=np.clip(s.max(-1,keepdims=True)-s,0,255);e=SOFTMAX_Q7_LUT[d];total=e.sum(-1,keepdims=True)
 return np.clip((e*128+total//2)//total,0,127).astype(np.int8)

def _execute(inputs,config,params,trace=False):
 tensors={"input":np.asarray(inputs,dtype=np.int8)};traces=[]
 for n in config["nodes"]:
  values=[tensors[x] for x in n["inputs"]];op=n["op"];a=n.get("attrs",{});p=n.get("parameters",{})
  if op in {"conv2d","depthwise_conv2d","pointwise_conv2d"}:r=_conv(values[0],params[p["weight"]],params[p["bias"]],a)
  elif op=="linear":r=np.matmul(values[0].astype(np.int64),params[p["weight"]].astype(np.int64).T)+params[p["bias"]].astype(np.int64)
  elif op in {"flatten","reshape"}:r=values[0].reshape((values[0].shape[0],*a.get("shape",n["output_shape"])))
  elif op=="permute":r=values[0].transpose((0,*[x+1 for x in a["order"]]))
  elif op=="identity":r=values[0].copy()
  elif op=="relu":r=np.maximum(values[0],0).astype(np.int8)
  elif op=="relu6":r=np.clip(values[0],0,a.get("parameter",96)).astype(np.int8)
  elif op=="leaky_relu":
   s=values[0].astype(np.int64);r=saturate_i8(np.where(s>=0,s,div_nearest_away(s*a.get("parameter",13),128)))
  elif op=="hard_swish":
   s=values[0].astype(np.int64);r=saturate_i8(div_nearest_away(s*np.clip(s+48,0,96),96))
  elif op=="gelu_approx":r=GELU_Q4_LUT[values[0].astype(np.int16)+128]
  elif op=="max_pool2d":r=_pool(values[0],False)
  elif op=="avg_pool2d":r=_pool(values[0],True)
  elif op=="global_avg_pool2d":
   area=values[0].shape[-2]*values[0].shape[-1];r=saturate_i8(div_nearest_away(values[0].astype(np.int64).sum(axis=(-2,-1)),area))[...,None,None]
  elif op in {"layer_norm","layer_norm_affine"}:r=_layer_norm(values[0],a["output_scale"],params[p["gamma"]] if op.endswith("affine") else None,params[p["beta"]] if op.endswith("affine") else None)
  elif op=="tensor_add":r=saturate_i8(values[0].astype(np.int64)+values[1].astype(np.int64))
  elif op=="parameter_add":r=saturate_i8(values[0].astype(np.int64)+params[p["value"]].astype(np.int64))
  elif op=="matmul":
   left,right=values
   if a.get("transpose_a"):left=left.swapaxes(-1,-2)
   if a.get("transpose_b"):right=right.swapaxes(-1,-2)
   r=np.matmul(left.astype(np.int64),right.astype(np.int64))
  elif op=="requantize":r=_requant(values[0],a,params)
  elif op=="softmax":r=_softmax(values[0])
  elif op=="reduce_mean":
   axis=a["axis"]+1;r=saturate_i8(div_nearest_away(values[0].astype(np.int64).sum(axis=axis),values[0].shape[axis]))
  elif op=="concat":r=np.concatenate(values,axis=a["axis"]+1)
  else:raise ValueError(f"unsupported interpreter op: {op}")
  if n.get("requantize") is not None:r=_requant(r,n["requantize"],params)
  if n["output_dtype"]=="int8" and r.dtype!=np.int8:r=saturate_i8(r)
  tensors[n["output"]]=r
  if trace:traces.append((n["name"],np.asarray(r).copy()))
 return tensors[config["output"]["tensor"]],traces

def _legacy_graph(c,params):
 nodes=[];local={};pid=0;previous="input"
 for i,layer in enumerate(c["layers"]):
  attrs={k:layer[k] for k in ("kernel","stride","groups","out_channels","parameter","output_scale") if k in layer};bindings={}
  if layer.get("parameters"):
   wb=layer["parameters"]["weight"];bank=params["kernels" if wb["file"]=="kernels.bin" else "weights"];w=bank[wb["offset"]:wb["offset"]+wb["count"]]
   bb=layer["parameters"]["bias"];b=params["biases"][bb["offset"]:bb["offset"]+bb["count"]]
   if layer["op"] in {"conv2d","depthwise_conv2d","pointwise_conv2d"}:w=w.reshape(layer["out_channels"],layer["input_shape"][0]//layer.get("groups",1),*layer["kernel"])
   else:w=w.reshape(layer["out_features"],-1);attrs["out_features"]=layer["out_features"]
   local[pid]=w;bindings["weight"]=pid;pid+=1;local[pid]=b;bindings["bias"]=pid;pid+=1
  node={"name":layer["name"],"op":layer["op"],"inputs":[previous],"output":f"v{i}","output_shape":layer["output_shape"],"output_dtype":"int32" if i==len(c["layers"])-1 else "int8","attrs":attrs,"parameters":bindings}
  if layer["op"]=="flatten":node["attrs"]={"shape":layer["output_shape"]};node["op"]="reshape"
  if "requantize" in layer:
   local[pid]=params["shifts"][layer["requantize"]["offset"]:layer["requantize"]["offset"]+1];node["requantize"]={"shift":pid,"round":"nearest_away"};pid+=1
  nodes.append(node);previous=node["output"]
 return {"nodes":nodes,"output":{"tensor":previous}},local

def infer(inputs,config_or_path,params_or_root,batch_size=128):
 c=validate_network(load_json(Path(config_or_path))) if isinstance(config_or_path,(str,Path)) else validate_network(config_or_path);p=load_parameters(c,params_or_root) if isinstance(params_or_root,(str,Path)) else params_or_root
 graph,values=_legacy_graph(c,p) if c["schema_version"]==1 else (c,p);x=np.asarray(inputs,dtype=np.int8).reshape((-1,*c["input"]["shape"]));out=[]
 for start in range(0,len(x),batch_size):out.append(_execute(x[start:start+batch_size],graph,values)[0].reshape(len(x[start:start+batch_size]),-1))
 return np.concatenate(out).astype(np.int32)
def infer_one(input_tensor,config,params,trace=False):
 c=validate_network(config);graph,values=_legacy_graph(c,params) if c["schema_version"]==1 else (c,params);x=np.asarray(input_tensor,dtype=np.int8).reshape((1,*c["input"]["shape"]));r,traces=_execute(x,graph,values,trace);logits=r.reshape(-1).astype(np.int32)
 return (logits,traces) if trace else logits
