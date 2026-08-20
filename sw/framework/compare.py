#!/usr/bin/env python3
"""Compare two OpenAccel OAO1 streams byte-for-byte."""
import argparse,struct
from pathlib import Path
def decode(path):
 data=Path(path).read_bytes()
 if len(data)<12 or data[:4]!=b"OAO1":raise ValueError(f"invalid OAO1: {path}")
 samples,scores=struct.unpack_from("<II",data,4);size=scores*4+4
 if len(data)!=12+samples*size:raise ValueError(f"wrong OAO1 size: {path}")
 result=[];offset=12
 for _ in range(samples):
  logits=struct.unpack_from(f"<{scores}i",data,offset);predicted,reserved=struct.unpack_from("<HH",data,offset+scores*4)
  if reserved:raise ValueError("non-zero reserved field")
  result.append((logits,predicted));offset+=size
 return result
def main():
 p=argparse.ArgumentParser();p.add_argument("expected");p.add_argument("actual");a=p.parse_args();left=decode(a.expected);right=decode(a.actual)
 if left!=right:
  for sample,(wanted,got) in enumerate(zip(left,right)):
   if wanted!=got:raise SystemExit(f"sample {sample} mismatch: expected {wanted}, got {got}")
  raise SystemExit("sample count mismatch")
 print(f"runtime regression: PASS {len(right)} samples, exact logits/classes")
if __name__=="__main__":main()
