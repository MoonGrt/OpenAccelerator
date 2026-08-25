# Modern MNIST LeNet-5

OpenAccel implements the common 28x28/ReLU/max-pool LeNet-5 variant with
Conv1 1->6, Conv2 6->16, and fully connected layers 256->120->84->10.
The software reference, MNIST files, training scripts, and exported model all
live in `tests/cnn/LeNet5`.

```bash
python3 -m pip install -r tests/cnn/LeNet5/requirements.txt
make -C tests/cnn/LeNet5 train
make -C tests/cnn/LeNet5 config
make -C tests/cnn/LeNet5 export
make -C tests/cnn/LeNet5 verify
make run DESIGN=cnn BACKEND=verilog
make run DESIGN=cnn BACKEND=chisel TOOL=mill
make run DESIGN=cnn BACKEND=spinal TOOL=sbt
```

Training is deterministic with seed 2026. Normal `make run` never trains and
only consumes committed files from `tests/cnn/LeNet5/params` and the committed
`network.json`. The generic launcher processes the first MNIST test image of
each class, and the test compares all ten logits and the class against the
NumPy bit-exact model. See [`LENET5_INTERFACE.md`](LENET5_INTERFACE.md) for
the fixed-top contract and [`RUNTIME.md`](RUNTIME.md) for the generated-top
and host API contracts.
