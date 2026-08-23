#!/usr/bin/env python3
"""Schema-v2 DAG, v1 compatibility and static-arena compiler regression."""
import copy,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/"sw/runtime"))
from config import ConfigError,load_json,network_sha,validate_artifacts,validate_network
from ir import (IR_ABI_VERSION,OPCODES,blocked_matmul_cycles,compile_network,
                gelu_q4_lut,softmax_q7_lut)

def rejects(config,needle):
 try:validate_network(config)
 except ConfigError as error:assert needle in str(error),(needle,str(error));return
 raise AssertionError(f"configuration unexpectedly accepted ({needle})")

def v1_fixture():
 return {"schema_version":1,"name":"V1Fixture","input":{"batch":1,"dtype":"int8","layout":"CHW","shape":[1,2,2]},"layers":[{"name":"gap","op":"global_avg_pool2d","input_shape":[1,2,2],"output_shape":[1,1,1]},{"name":"flatten","op":"flatten","input_shape":[1,1,1],"output_shape":[1]},{"name":"fc","op":"linear","input_shape":[1],"output_shape":[10],"out_features":10,"parameters":{"weight":{"file":"weights.bin","offset":0,"count":10,"dtype":"int8"},"bias":{"file":"biases.bin","offset":0,"count":10,"dtype":"int32-le"}}}],"output":{"dtype":"int32","shape":[10],"classes":10,"emit_argmax":True},"parameters":{"manifest":"params/manifest.json"}}

def main():
 names=("LeNet5","TinyMLP","TinyCNN","DepthwiseCNN","TinyTransformer");paths=[ROOT/"tests"/name/"network.json" for name in names];configs=[validate_network(load_json(path)) for path in paths]
 assert all(c["schema_version"]==2 for c in configs);v1=validate_network(v1_fixture());assert v1["schema_version"]==1
 v1_ir=compile_network(v1);assert v1_ir["ir_version"]==2 and v1_ir["nodes"][-1]["op"]=="linear"
 fixture=validate_network(load_json(ROOT/"tests/Unit/dag_runtime/network.json"));fixture_ir=compile_network(fixture)
 transpose_node=next(node for node in fixture_ir["nodes"] if node["op"]=="matmul");assert transpose_node["attrs"]["transpose_a"] and not transpose_node["attrs"]["transpose_b"]
 ops={node["op"] for c in (*configs,fixture) for node in c["nodes"]};required={"conv2d","depthwise_conv2d","pointwise_conv2d","linear","layer_norm","layer_norm_affine","reshape","permute","tensor_add","parameter_add","concat","matmul","requantize","softmax","reduce_mean"};assert required<=ops,required-ops
 for config in configs:
  ir=compile_network(config);assert ir["ir_abi_version"]==IR_ABI_VERSION==2;assert len(ir["nodes"])==len(config["nodes"]);assert all(node["opcode"]==OPCODES[node["op"]] for node in ir["nodes"]);assert ir["activation_arena_words"]<=sum(t["elements"] for t in ir["tensors"]);assert all("arena_offset" in t for t in ir["tensors"]);assert [p["id"] for p in ir["parameter_tensors"]]==list(range(len(ir["parameter_tensors"])))
 assert len(gelu_q4_lut())==256 and len(softmax_q7_lut())==256 and softmax_q7_lut()[0]==32767
 assert blocked_matmul_cycles(16,16,16,4,4,32)==2704
 assert blocked_matmul_cycles(16,16,16,4,4,32)<4096
 broken=copy.deepcopy(configs[-1]);broken["nodes"][0]["op"]="unknown";rejects(broken,"unsupported op")
 broken=copy.deepcopy(configs[-1]);broken["nodes"][3]["inputs"]=["future"];rejects(broken,"undefined/future")
 broken=copy.deepcopy(configs[-1]);broken["nodes"][22]["inputs"][1]="patch_embed";rejects(broken,"equal shapes")
 broken=copy.deepcopy(configs[-1]);broken["parameter_tensors"][2]["id"]=99;rejects(broken,"dense")
 try:validate_artifacts(paths[1],ROOT/"tests/TinyCNN/params")
 except ConfigError as error:assert "different network" in str(error)
 else:raise AssertionError("mismatched manifest accepted")
 assert all(len(network_sha(item))==64 for item in configs)
 with tempfile.TemporaryDirectory() as temporary:
  directory=Path(temporary);output=directory/"network.json";(directory/"model.py").write_text("from torch import nn\nMODEL_NAME='Bad'\ndef build_model(): return nn.Sequential(nn.Flatten(),nn.Sigmoid(),nn.Linear(784,10))\n");result=subprocess.run([sys.executable,str(ROOT/"sw/framework/configure.py"),"--model-dir",str(directory),"--output",str(output)],capture_output=True,text=True);assert result.returncode and "unsupported module" in result.stderr and not output.exists()
 with tempfile.TemporaryDirectory() as temporary:
  directory=Path(temporary);output=directory/"network.json";(directory/"model.py").write_text("import torch\nfrom torch import nn\nMODEL_NAME='Branch'\nclass M(nn.Module):\n def __init__(self): super().__init__(); self.f=nn.Flatten(); self.a=nn.Linear(784,16); self.b=nn.Linear(784,16); self.c=nn.Linear(16,10)\n def forward(self,x):\n  x=self.f(x); return self.c(self.a(x)+self.b(x))\ndef build_model(): return M()\n");result=subprocess.run([sys.executable,str(ROOT/"sw/framework/configure.py"),"--model-dir",str(directory),"--output",str(output)],capture_output=True,text=True);graph=validate_network(load_json(output)) if result.returncode==0 else None;assert graph and any(node["op"]=="tensor_add" for node in graph["nodes"])
 print(f"schema-v2 compiler tests: PASS ({len(ops)} opcodes, DAG/lifetime/manifest rejection, v1 lowering)")
if __name__=="__main__":main()
