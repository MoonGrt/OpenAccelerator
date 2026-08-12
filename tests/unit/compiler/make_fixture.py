#!/usr/bin/env python3
"""Create deterministic runtime-only parameters for backend opcode testing."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/"sw/runtime"))
from config import load_json,network_sha,parameter_counts,validate_network
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument("network",type=Path);p.add_argument("output",type=Path)
 p.add_argument("--zero",action="store_true",help="emit all-zero parameters to test tied logits")
 a=p.parse_args()
 config=validate_network(load_json(a.network));counts=parameter_counts(config);a.output.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(2026)
 if a.zero:
  np.zeros(counts["kernels"],dtype=np.int8).tofile(a.output/"kernels.bin")
  np.zeros(counts["weights"],dtype=np.int8).tofile(a.output/"weights.bin")
  np.zeros(counts["biases"],dtype="<i4").tofile(a.output/"biases.bin")
 else:
  rng.integers(-4,5,counts["kernels"],dtype=np.int8).tofile(a.output/"kernels.bin")
  rng.integers(-4,5,counts["weights"],dtype=np.int8).tofile(a.output/"weights.bin")
  rng.integers(-16,17,counts["biases"],dtype=np.int32).astype("<i4").tofile(a.output/"biases.bin")
 np.full(counts["shifts"],7,dtype=np.uint8).tofile(a.output/"shifts.bin")
 names=("kernels.bin","weights.bin","biases.bin","shifts.bin")
 manifest={"architecture":"zero-tie-fixture" if a.zero else "deterministic-opcode-fixture","network_sha256":network_sha(config),"counts":counts,
  "sha256":{name:sha(a.output/name) for name in names}}
 (a.output/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
 print(a.output)
if __name__=="__main__":main()
