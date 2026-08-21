#!/usr/bin/env python3
"""Lower validated network JSON into backend-neutral static DAG IR v2."""
from __future__ import annotations
import json,math
from pathlib import Path
from config import parameter_tensors,validate_network

IR_ABI_VERSION=2
OPCODES={name:index+1 for index,name in enumerate((
 "conv2d","depthwise_conv2d","pointwise_conv2d","identity","relu","relu6",
 "leaky_relu","hard_swish","gelu_approx","max_pool2d","avg_pool2d",
 "global_avg_pool2d","flatten","linear","layer_norm","reshape","permute",
 "tensor_add","parameter_add","matmul","requantize","softmax","reduce_mean",
 "layer_norm_affine","concat"))}

def gelu_q4_lut():
 table=[]
 for q in range(-128,128):
  x=q/16;value=.5*x*(1+math.tanh(math.sqrt(2/math.pi)*(x+.044715*x**3)));scaled=value*16
  rounded=math.floor(scaled+.5) if scaled>=0 else math.ceil(scaled-.5);table.append(max(-128,min(127,rounded)))
 return table
def softmax_q7_lut():return [int(math.floor(math.exp(-d/16)*32767+.5)) for d in range(256)]
def elements(shape):return math.prod(shape)
def blocked_matmul_cycles(m,n,k,rows,cols,max_k):
 """Exact scheduler cycles for one blocked MatMul, excluding graph dispatch."""
 if min(m,n,k,rows,cols,max_k)<=0:raise ValueError("matrix dimensions must be positive")
 cycles=0
 for m0 in range(0,m,rows):
  mb=min(rows,m-m0)
  for n0 in range(0,n,cols):
   nb=min(cols,n-n0)
   for k0 in range(0,k,max_k):
    kb=min(max_k,k-k0)
    # config, A load, B load, start, clear, skewed compute/drain, output
    cycles+=1+mb*kb+kb*nb+1+1+(kb+mb+nb-2)+mb*nb
 return cycles
def strides(shape):
 result=[];stride=1
 for size in reversed(shape):result.append(stride);stride*=size
 return list(reversed(result))

def _arena(tensors,nodes):
 # Deterministic first-fit allocation in 32-bit words with exact lifetime reuse.
 free=[];active=[];high=0
 for tid,tensor in enumerate(tensors):
  born=tensor["producer"]
  still=[]
  for end,offset,size in active:
   if end<born:free.append((offset,size))
   else:still.append((end,offset,size))
  active=still;free.sort()
  size=tensor["elements"];choice=None
  for index,(offset,capacity) in enumerate(free):
   if capacity>=size:choice=(index,offset,capacity);break
  if choice is None:offset=high;high+=size
  else:
   index,offset,capacity=choice;free.pop(index)
   if capacity>size:free.append((offset+size,capacity-size))
  tensor["arena_offset"]=offset
  active.append((tensor["last_use"],offset,size))
 return high

def _v1_to_v2(config):
 """Lower the external sequential schema-v1 contract into the v2 DAG form."""
 parameter_specs=[];nodes=[];previous="input";next_id=0
 for index,layer in enumerate(config["layers"]):
  op=layer["op"];attrs={};bindings={}
  if op in {"conv2d","depthwise_conv2d","pointwise_conv2d"}:
   attrs={key:layer[key] for key in ("out_channels","kernel","stride","padding","groups")}
   weight_shape=[layer["out_channels"],layer["input_shape"][0]//layer["groups"],*layer["kernel"]]
  elif op=="linear":
   attrs={"out_features":layer["out_features"]};weight_shape=[layer["out_features"],layer["input_shape"][-1]]
  elif op in {"max_pool2d","avg_pool2d"}:attrs={key:layer[key] for key in ("kernel","stride")}
  elif op=="layer_norm":attrs={key:layer[key] for key in ("elements","output_scale")}
  elif op in {"identity","relu","relu6","leaky_relu","hard_swish","gelu_approx"}:attrs={"parameter":layer.get("parameter",0)}
  if layer.get("parameters"):
   for role,shape in (("weight",weight_shape),("bias",[layer["output_shape"][-1] if op=="linear" else layer["out_channels"]])):
    legacy=layer["parameters"][role];parameter_specs.append({"id":next_id,"name":f"{layer['name']}.{role}","dtype":legacy["dtype"],"shape":shape,"count":math.prod(shape),"legacy":legacy});bindings[role]=next_id;next_id+=1
  requantize=None
  if layer.get("requantize") is not None:
   legacy={"file":"shifts.bin","offset":layer["requantize"]["offset"],"count":1,"dtype":"uint8"};parameter_specs.append({"id":next_id,"name":f"{layer['name']}.shift","dtype":"uint8","shape":[1],"count":1,"legacy":legacy});requantize={"shift":next_id,"round":"nearest_away"};next_id+=1
  output=f"v{index}"
  final=index==len(config["layers"])-1
  node={"name":layer["name"],"op":op,"inputs":[previous],"output":output,"output_shape":layer["output_shape"],"output_dtype":"int32" if final else "int8","attrs":attrs,"parameters":bindings}
  if not final:node["output_frac_bits"]=4
  if requantize is not None:node["requantize"]=requantize
  nodes.append(node);previous=output
 converted={"schema_version":2,"name":config["name"],"input":{**config["input"],"tensor":"input","frac_bits":7},"parameter_tensors":parameter_specs,"nodes":nodes,"output":{"tensor":previous,"dtype":"int32","shape":config["output"]["shape"],"classes":config["output"]["classes"],"emit_argmax":True},"parameters":{"manifest":"params/manifest.json","file":"params/parameters.bin"}}
 return validate_network(converted)

def compile_network(config):
 config=validate_network(config)
 if config["schema_version"]==1:config=_v1_to_v2(config)
 names={"input":0};tensors=[{"id":0,"name":"input","shape":config["input"]["shape"],"dtype":"int8","frac_bits":7,"producer":0,"last_use":0}]
 for index,node in enumerate(config["nodes"],1):
  names[node["output"]]=len(tensors);tensors.append({"id":len(tensors),"name":node["output"],"shape":node["output_shape"],"dtype":node["output_dtype"],"frac_bits":node.get("output_frac_bits"),"producer":index,"last_use":index})
 for index,node in enumerate(config["nodes"],1):
  for name in node["inputs"]:tensors[names[name]]["last_use"]=max(tensors[names[name]]["last_use"],index)
 tensors[names[config["output"]["tensor"]]]["last_use"]=len(config["nodes"])+1
 for tensor in tensors:tensor["elements"]=elements(tensor["shape"]);tensor["strides"]=strides(tensor["shape"])
 arena_words=_arena(tensors,config["nodes"]);params=[];base=0
 for spec in parameter_tensors(config):params.append({**spec,"element_offset":base});base+=spec["count"]
 lowered=[];work=0
 for index,node in enumerate(config["nodes"]):
  inputs=[names[name] for name in node["inputs"]];output=names[node["output"]];op=node["op"]
  item={"index":index,"name":node["name"],"op":op,"opcode":OPCODES[op],"inputs":inputs,"output":output,"attrs":node.get("attrs",{}),"parameters":node.get("parameters",{}),"requantize":node.get("requantize")}
  if op=="linear":work+=tensors[output]["elements"]*tensors[inputs[0]]["shape"][-1]
  elif op in {"conv2d","depthwise_conv2d","pointwise_conv2d"}:work+=tensors[output]["elements"]*(tensors[inputs[0]]["shape"][0]//item["attrs"].get("groups",1))*math.prod(item["attrs"]["kernel"])
  elif op=="matmul":work+=tensors[output]["elements"]*tensors[inputs[0]]["shape"][-1]
  else:work+=tensors[output]["elements"]
  lowered.append(item)
 return {"ir_version":2,"ir_abi_version":IR_ABI_VERSION,"name":config["name"],"input_tensor":0,"output_tensor":names[config["output"]["tensor"]],"input_elements":elements(config["input"]["shape"]),"score_count":config["output"]["classes"],"activation_arena_words":arena_words,"parameter_elements":base,"parameter_tensors":params,"tensors":tensors,"nodes":lowered,"workload_cycles_scalar":work,"gelu_q4_lut":gelu_q4_lut(),"softmax_q7_lut":softmax_q7_lut()}
def write_ir(path,ir):path.write_text(json.dumps(ir,indent=2,sort_keys=True)+"\n",encoding="utf-8")
