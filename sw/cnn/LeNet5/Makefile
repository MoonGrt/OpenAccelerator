PYTHON ?= python3

.PHONY: train export verify clean clean-all

train:
	$(PYTHON) src/train.py

export: params/float_model.npz
	$(PYTHON) src/export.py

verify: params/manifest.json
	$(PYTHON) src/verify.py

params/float_model.npz:
	$(MAKE) train

params/manifest.json: params/float_model.npz src/export.py src/fixed.py src/model.py src/mnist.py
	$(MAKE) export

clean:
	rm -rf build __pycache__ src/__pycache__

clean-all: clean
	rm -rf .pytest_cache
