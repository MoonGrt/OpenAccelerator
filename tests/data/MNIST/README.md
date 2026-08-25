# MNIST data

MNIST is not stored in Git. Download and verify the original IDX files with:

```bash
python3 tests/data/download.py MNIST
```

The script downloads the four gzip archives from the PyTorch/OSSCI mirror,
with Yann LeCun's original host as a fallback, verifies each archive SHA-256,
and installs the uncompressed IDX files expected by the tests. Dataset version,
URLs, archive SHA-256 values, and installed-file SHA-256 values are recorded in
`tests/data/datasets.json`.

- Original dataset: https://yann.lecun.com/exdb/mnist/
- Format: original big-endian IDX images and labels
- Installed split: 60,000 training images and 10,000 test images

Use `python3 tests/data/download.py MNIST --verify-only` for an offline integrity
check. Normal `make run` does not access the network and reports a preflight
error when the required test files are absent.
