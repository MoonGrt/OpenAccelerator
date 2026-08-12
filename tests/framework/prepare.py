#!/usr/bin/env python3
"""Create ten deterministic MNIST inputs and exact OAO1 golden results."""
import argparse,struct,sys
from pathlib import Path
import numpy as np
FRAMEWORK=Path(__file__).resolve().parent;sys.path.insert(0,str(FRAMEWORK))
from fixed import infer,quantize_images
from mnist import first_index_per_class,load_split

def main():
 p=argparse.ArgumentParser();p.add_argument("--network",type=Path,required=True);p.add_argument("--params",type=Path,required=True);p.add_argument("--data",type=Path,required=True);p.add_argument("--input",type=Path,required=True);p.add_argument("--expected",type=Path,required=True);a=p.parse_args()
 images,labels=load_split(a.data,False);indices=first_index_per_class(labels);selected=images[indices];quant=quantize_images(selected)[:,None,:,:]
 logits=infer(quant,a.network,a.params);predictions=logits.argmax(1)
 a.input.parent.mkdir(parents=True,exist_ok=True);a.expected.parent.mkdir(parents=True,exist_ok=True);quant.reshape(-1).tofile(a.input)
 with a.expected.open("wb") as out:
  out.write(b"OAO1");out.write(struct.pack("<II",len(selected),logits.shape[1]))
  for values,predicted in zip(logits,predictions):out.write(values.astype("<i4").tobytes());out.write(struct.pack("<HH",int(predicted),0))
 correct=int(np.sum(predictions==np.arange(10)))
 print(f"{a.network.parent.name}: prepared {len(selected)} exact samples ({correct}/10 classified correctly)")
if __name__=="__main__":main()
