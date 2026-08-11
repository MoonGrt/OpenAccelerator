OPENACCEL_HOME ?= $(abspath ../..)
-include $(OPENACCEL_HOME)/.config
PYTHON ?= python3
BACKEND ?= auto
TOOL ?= $(if $(CONFIG_SBT),sbt,mill)
WAVE ?= $(CONFIG_WAVE)
NETWORK := $(abspath network.json)
PARAMS := $(abspath params)
BUILD := $(abspath build)
INPUT := $(BUILD)/inputs.i8
EXPECTED := $(BUILD)/expected.bin
RUN_KEY := $(BACKEND)-$(TOOL)-$(if $(filter y,$(WAVE)),trace,notrace)
ACTUAL := $(BUILD)/actual-$(RUN_KEY).bin
WAVE_FILE := $(if $(filter y,$(WAVE)),$(BUILD)/OpenAccelNetwork.vcd,)
PARAMETER_FILES := params/float_model.npz params/kernels.bin params/weights.bin \
  params/biases.bin params/shifts.bin params/manifest.json
DATA_FILES := dataset/MNIST/t10k-images.idx3-ubyte \
  dataset/MNIST/t10k-labels.idx1-ubyte

.DEFAULT_GOAL := run

preflight:
	@test -s network.json || { echo "LeNet5: missing network configuration: network.json" >&2; exit 2; }
	@for file in $(PARAMETER_FILES); do \
	  test -s "$$file" || { echo "LeNet5: missing trained parameter: $$file" >&2; exit 2; }; \
	done
	@for file in $(DATA_FILES); do \
	  test -s "$$file" || { echo "LeNet5: missing MNIST test data: $$file" >&2; exit 2; }; \
	done
	$(PYTHON) $(OPENACCEL_HOME)/sw/runtime/config.py $(NETWORK) --params $(PARAMS)

$(INPUT) $(EXPECTED): src/prepare.py src/fixed.py src/mnist.py $(PARAMETER_FILES) $(DATA_FILES)
	@mkdir -p $(BUILD)
	$(PYTHON) src/prepare.py --data dataset/MNIST --params params \
	  --input $(INPUT) --expected $(EXPECTED)

rtl: preflight
	$(MAKE) -C $(OPENACCEL_HOME)/sw BACKEND=$(BACKEND) TOOL=$(TOOL) WAVE=$(WAVE) \
	  NETWORK=$(NETWORK) PARAMS=$(PARAMS) rtl

build: preflight
	$(MAKE) -C $(OPENACCEL_HOME)/sw BACKEND=$(BACKEND) TOOL=$(TOOL) WAVE=$(WAVE) \
	  NETWORK=$(NETWORK) PARAMS=$(PARAMS) build

run: preflight $(INPUT) $(EXPECTED)
	$(MAKE) -C $(OPENACCEL_HOME)/sw BACKEND=$(BACKEND) TOOL=$(TOOL) WAVE=$(WAVE) \
	  NETWORK=$(NETWORK) PARAMS=$(PARAMS) INPUT=$(INPUT) OUTPUT=$(ACTUAL) \
	  WAVE_FILE=$(WAVE_FILE) run
	$(PYTHON) src/compare.py $(EXPECTED) $(ACTUAL)

wave:
	$(MAKE) run WAVE=y BACKEND=$(BACKEND) TOOL=$(TOOL)

train:
	$(PYTHON) src/train.py

config:
	$(PYTHON) src/configure.py --output network.json

check-config:
	$(PYTHON) src/configure.py --output network.json --check

export:
	@test -s params/float_model.npz || { echo "LeNet5: train the model before export" >&2; exit 2; }
	@test -s network.json || { echo "LeNet5: run 'make config' before export" >&2; exit 2; }
	$(PYTHON) src/export.py --network network.json

verify: preflight
	$(PYTHON) src/verify.py

clean:
	rm -rf $(BUILD) __pycache__ src/__pycache__

clean-all: clean
	rm -rf .pytest_cache

.PHONY: preflight rtl build run wave train config check-config export verify clean clean-all
