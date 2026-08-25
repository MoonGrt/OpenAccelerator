# CIFAR-10 data

The CIFAR-10 images are not stored in Git. Download and deterministically
convert them with:

```bash
python3 tests/data/download.py CIFAR10
```

The installed files use the safe binary record format: one label byte followed
by 3072 channel-major RGB bytes for every 32×32 image. The download script uses
the FastAI CIFAR-10 mirror and converts its lossless PNG images without resizing
or normalization. Class IDs and file order are deterministic: airplane,
automobile, bird, cat, deer, dog, frog, horse, ship, truck.

- Dataset description: https://www.cs.toronto.edu/~kriz/cifar.html
- Download mirror: https://s3.amazonaws.com/fast-ai-imageclas/cifar10.tgz
- Dataset version: `fastai-png-class-major-v1`
- Downloaded archive SHA-256:
  `637c5814e11aefcb6ee76d5f59c67ddc8de7f5b5077502a195b0833d1e3e4441`

The complete machine-readable version, URL, archive SHA-256, and output-file
SHA-256 values are stored in `tests/data/datasets.json`. Run
`python3 tests/data/download.py CIFAR10 --verify-only` for an offline check.
Normal `make run` never downloads data automatically.

The five `data_batch_*.bin` files contain 50,000 training images. The
`test_batch.bin` file contains 10,000 test images. Runtime regression only
requires the test batch; explicit training requires all five training files.

| File | SHA-256 |
| --- | --- |
| `data_batch_1.bin` | `52f718072e8001c16b9fe81b94eff969a8f80a6227cb3f1c15e65632cbaf9bcf` |
| `data_batch_2.bin` | `a04270ea5e78afe89a2ff500a11b1f4c3097972358fa9454800a9d6022e82ade` |
| `data_batch_3.bin` | `9f8db1abba2e5541f6c42e65b63a1c86ece57ec5ab2e33ccd6d0927ced757ed4` |
| `data_batch_4.bin` | `a4e26af2f1f0a5798c6e578f8c95a4554080ac2c6ed8815e4acb613352c348b7` |
| `data_batch_5.bin` | `ca44c5584f20b54584324e258aa9d3175ae543e5cb3f7266871820eeea175d44` |
| `test_batch.bin` | `e358cf52f834c991786d4d6876925bc7cda94acda58ca16582a7ffec3158c49e` |
