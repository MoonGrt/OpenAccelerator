#!/usr/bin/env python3
"""Deterministic schema/IR rejection and coverage tests."""
import copy, json, subprocess, sys, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/"sw/runtime"))
from config import ConfigError,load_json,network_sha,parameter_counts,validate_artifacts,validate_network
from ir import OPCODES,compile_network,gelu_q4_lut

def rejects(config,needle):
 try:validate_network(config)
 except ConfigError as error:
  assert needle in str(error),(needle,str(error));return
 raise AssertionError(f"configuration unexpectedly accepted ({needle})")

def gap_fixture():
 return {"schema_version":1,"name":"GlobalAveragePoolFixture",
  "input":{"batch":1,"dtype":"int8","layout":"CHW","shape":[1,2,2]},
  "layers":[
   {"name":"gap","op":"global_avg_pool2d","input_shape":[1,2,2],"output_shape":[1,1,1]},
   {"name":"flatten","op":"flatten","input_shape":[1,1,1],"output_shape":[1]},
   {"name":"fc","op":"linear","input_shape":[1],"output_shape":[10],"out_features":10,
    "parameters":{"weight":{"file":"weights.bin","offset":0,"count":10,"dtype":"int8"},
                  "bias":{"file":"biases.bin","offset":0,"count":10,"dtype":"int32-le"}}}],
  "output":{"dtype":"int32","shape":[10],"classes":10,"emit_argmax":True},
  "parameters":{"manifest":"params/manifest.json"}}

def main():
 paths=[ROOT/"tests"/name/"network.json" for name in ("LeNet5","TinyMLP","TinyCNN","DepthwiseCNN")]
 configs=[validate_network(load_json(path)) for path in paths]
 coverage_configs=configs+[validate_network(gap_fixture())]
 ops={layer["op"] for config in coverage_configs for layer in config["layers"]}
 required={"conv2d","depthwise_conv2d","pointwise_conv2d","identity","relu","relu6","leaky_relu","hard_swish","gelu_approx","max_pool2d","avg_pool2d","global_avg_pool2d","flatten","linear","layer_norm"}
 assert ops==required,(required-ops,ops-required)
 for config in coverage_configs:
  ir=compile_network(config);assert len(ir["layers"])==len(config["layers"]);assert set(OPCODES)>=ops
  counts=parameter_counts(config);assert counts==ir["parameter_counts"]
  for kind in counts:assert counts[kind]>=0
 assert len(gelu_q4_lut())==256 and gelu_q4_lut()!=[0]*256
 assert {q:gelu_q4_lut()[q+128] for q in (-128,-16,0,16,127)}=={-128:0,-16:-3,0:0,16:13,127:127}
 broken=copy.deepcopy(configs[1]);broken["layers"][0]["op"]="unknown";rejects(broken,"unsupported op")
 broken=copy.deepcopy(configs[2]);broken["layers"][1]["input_shape"]=[1];rejects(broken,"does not follow")
 broken=copy.deepcopy(configs[2]);broken["layers"][0]["requantize"]["round"]="floor";rejects(broken,"requantize")
 broken=copy.deepcopy(configs[1]);broken["layers"][1]["parameters"]["weight"]["offset"]=1
 try:parameter_counts(broken)
 except ConfigError as error:assert "starts at" in str(error)
 else:raise AssertionError("sparse parameter offsets accepted")
 try:validate_artifacts(paths[1],ROOT/"tests/TinyCNN/params")
 except ConfigError as error:assert "different network" in str(error)
 else:raise AssertionError("mismatched manifest accepted")
 assert all(len(network_sha(item))==64 for item in configs)
 with tempfile.TemporaryDirectory() as temporary:
  directory=Path(temporary);output=directory/"network.json"
  (directory/"model.py").write_text("from torch import nn\nMODEL_NAME='Bad'\ndef build_model(): return nn.Sequential(nn.Flatten(),nn.Sigmoid(),nn.Linear(784,10))\n")
  result=subprocess.run([sys.executable,str(ROOT/"tests/framework/configure.py"),"--model-dir",str(directory),"--output",str(output)],capture_output=True,text=True)
  assert result.returncode!=0 and "unsupported module" in result.stderr and not output.exists()
 with tempfile.TemporaryDirectory() as temporary:
  directory=Path(temporary);output=directory/"network.json"
  (directory/"model.py").write_text("import torch\nfrom torch import nn\nMODEL_NAME='Branch'\nclass M(nn.Module):\n def __init__(self): super().__init__(); self.f=nn.Flatten(); self.a=nn.Linear(784,10); self.b=nn.Linear(784,10)\n def forward(self,x):\n  x=self.f(x); return self.a(x)+self.b(x)\ndef build_model(): return M()\n")
  result=subprocess.run([sys.executable,str(ROOT/"tests/framework/configure.py"),"--model-dir",str(directory),"--output",str(output)],capture_output=True,text=True)
  assert result.returncode!=0 and ("non-sequential" in result.stderr or "branch" in result.stderr) and not output.exists()
 print("schema-v1 compiler tests: PASS (15 opcodes, rejection paths, offsets, manifest)")
if __name__=="__main__":main()
