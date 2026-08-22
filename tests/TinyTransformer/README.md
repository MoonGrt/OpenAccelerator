# TinyTransformer

MNIST patch-encoder regression using 16 learned-position tokens, two attention
heads, a 16→32→16 feed-forward block, pre-normalization, residual connections
and token-mean classification.  Hardware regression uses committed integer
parameters; retraining and export are explicit Makefile targets.

The committed model reaches 95.07% floating-point and 93.92% bit-exact
integer accuracy on all 10,000 MNIST test images. PTQ alone did not reach the
integer gate, so the committed parameters include the deterministic five-epoch
fake-quant fine-tuning result (`make qat`).
