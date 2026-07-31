# Modern MNIST LeNet-5

OpenAccel implements the common 28x28/ReLU/max-pool LeNet-5 variant with
Conv1 1->6, Conv2 6->16, and fully connected layers 256->120->84->10.
The software reference, MNIST files, training scripts, and exported model all
live in `sw/cnn/LeNet5`.

```bash
python3 -m pip install -r sw/cnn/LeNet5/requirements.txt
make -C sw/cnn/LeNet5 train
make -C sw/cnn/LeNet5 export
make -C sw/cnn/LeNet5 verify
make run DESIGN=cnn BACKEND=verilog
make run DESIGN=cnn BACKEND=chisel TOOL=mill
make run DESIGN=cnn BACKEND=spinal TOOL=sbt
```

Training is deterministic with seed 2026. Normal `make run` never trains and
only consumes committed files from `sw/cnn/LeNet5/params`. The shared C++
driver selects the first MNIST test image of each class, computes a bit-exact
reference, verifies all ten logits and the class, and exercises output
backpressure. See [`LENET5_INTERFACE.md`](LENET5_INTERFACE.md) for the full
port and quantization contract.
