# Shared test-network workflow.  The including Makefile sets accuracy gates.
OPENACCEL_HOME ?= $(abspath ../..)
-include $(OPENACCEL_HOME)/.config
PYTHON ?= python3
BACKEND ?= auto
TOOL ?= $(if $(CONFIG_SBT),sbt,mill)
WAVE ?= $(CONFIG_WAVE)
MODEL_DIR := $(CURDIR)
NETWORK := $(MODEL_DIR)/network.json
PARAMS := $(MODEL_DIR)/params
DATA_ROOT := $(OPENACCEL_HOME)/tests/data/MNIST
BUILD := $(MODEL_DIR)/build
INPUT := $(BUILD)/inputs.i8
EXPECTED := $(BUILD)/expected.bin
RUN_KEY := $(BACKEND)-$(TOOL)-$(if $(filter y,$(WAVE)),trace,notrace)
ACTUAL := $(BUILD)/actual-$(RUN_KEY).bin
WAVE_FILE := $(if $(filter y,$(WAVE)),$(BUILD)/OpenAccelNetwork.vcd,)
PARAMETER_FILES := params/float_model.npz params/kernels.bin params/weights.bin params/biases.bin params/shifts.bin params/manifest.json
DATA_FILES := $(DATA_ROOT)/t10k-images.idx3-ubyte $(DATA_ROOT)/t10k-labels.idx1-ubyte

.DEFAULT_GOAL := run

preflight:
	@test -s network.json || { echo "$(notdir $(MODEL_DIR)): missing network.json" >&2; exit 2; }
	@for file in $(PARAMETER_FILES); do test -e "$$file" || { echo "$(notdir $(MODEL_DIR)): missing $$file" >&2; exit 2; }; done
	@for file in $(DATA_FILES); do test -s "$$file" || { echo "missing shared MNIST data: $$file" >&2; exit 2; }; done
	$(PYTHON) $(OPENACCEL_HOME)/sw/runtime/config.py $(NETWORK) --params $(PARAMS)

$(INPUT) $(EXPECTED): $(OPENACCEL_HOME)/tests/framework/prepare.py $(OPENACCEL_HOME)/tests/framework/fixed.py network.json $(wildcard $(PARAMETER_FILES)) $(DATA_FILES) | preflight
	@mkdir -p $(BUILD)
	$(PYTHON) $(OPENACCEL_HOME)/tests/framework/prepare.py --network $(NETWORK) --params $(PARAMS) --data $(DATA_ROOT) --input $(INPUT) --expected $(EXPECTED)

rtl: preflight
	$(MAKE) -C $(OPENACCEL_HOME)/sw BACKEND=$(BACKEND) TOOL=$(TOOL) WAVE=$(WAVE) NETWORK=$(NETWORK) PARAMS=$(PARAMS) rtl

build: preflight
	$(MAKE) -C $(OPENACCEL_HOME)/sw BACKEND=$(BACKEND) TOOL=$(TOOL) WAVE=$(WAVE) NETWORK=$(NETWORK) PARAMS=$(PARAMS) build

run: preflight $(INPUT) $(EXPECTED)
	$(MAKE) -C $(OPENACCEL_HOME)/sw BACKEND=$(BACKEND) TOOL=$(TOOL) WAVE=$(WAVE) NETWORK=$(NETWORK) PARAMS=$(PARAMS) INPUT=$(INPUT) OUTPUT=$(ACTUAL) WAVE_FILE=$(WAVE_FILE) run
	$(PYTHON) $(OPENACCEL_HOME)/tests/framework/compare.py $(EXPECTED) $(ACTUAL)

wave:
	$(MAKE) run WAVE=y BACKEND=$(BACKEND) TOOL=$(TOOL)

train:
	$(PYTHON) $(OPENACCEL_HOME)/tests/framework/train.py --model-dir $(MODEL_DIR) --data $(DATA_ROOT) --threshold $(FLOAT_THRESHOLD)

config:
	$(PYTHON) $(OPENACCEL_HOME)/tests/framework/configure.py --model-dir $(MODEL_DIR) --output network.json

check-config:
	$(PYTHON) $(OPENACCEL_HOME)/tests/framework/configure.py --model-dir $(MODEL_DIR) --output network.json --check

export:
	@test -s params/float_model.npz || { echo "train the model before export" >&2; exit 2; }
	$(PYTHON) $(OPENACCEL_HOME)/tests/framework/export.py --model-dir $(MODEL_DIR) --data $(DATA_ROOT) --network $(NETWORK) --float-threshold $(FLOAT_THRESHOLD) --quant-threshold $(QUANT_THRESHOLD)

verify: preflight check-config
	$(PYTHON) $(OPENACCEL_HOME)/tests/framework/verify.py --model-dir $(MODEL_DIR) --data $(DATA_ROOT) --float-threshold $(FLOAT_THRESHOLD) --quant-threshold $(QUANT_THRESHOLD)

clean:
	rm -rf $(BUILD) __pycache__ src/__pycache__

clean-all: clean
	rm -rf .pytest_cache

.PHONY: preflight rtl build run wave train config check-config export verify clean clean-all
