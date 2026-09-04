# Shared software workflow for test networks. The including Makefile sets accuracy gates.
OPENACCEL_HOME ?= $(abspath ../../..)
-include $(OPENACCEL_HOME)/.config

PYTHON ?= python3
BUILD_JOBS := $(shell nproc)
PARALLEL_SUBMAKE = $(if $(findstring jobserver,$(MAKEFLAGS)),,-j$(BUILD_JOBS))
BACKEND ?= auto
TOOL ?= $(if $(CONFIG_SBT),sbt,mill)
WAVE ?= $(CONFIG_WAVE)
NETWORK_MAPPING ?= auto
MODEL_DIR := $(CURDIR)
NETWORK_KIND ?= $(notdir $(abspath $(MODEL_DIR)/..))
NETWORK := $(MODEL_DIR)/network.json
PARAMS := $(MODEL_DIR)/params
DATASET ?= MNIST
DATA_ROOT := $(OPENACCEL_HOME)/tests/data/$(DATASET)
BUILD := $(MODEL_DIR)/build
INPUT := $(BUILD)/inputs.i8
EXPECTED := $(BUILD)/expected.bin
MODEL_WAVE_FILE := $(BUILD)/OpenAccelNetwork.vcd
RUN_KEY := $(BACKEND)-$(TOOL)-$(NETWORK_MAPPING)-$(if $(filter y,$(WAVE)),trace,notrace)
ACTUAL := $(BUILD)/actual-$(RUN_KEY).bin
WAVE_FILE := $(if $(filter y,$(WAVE)),$(MODEL_WAVE_FILE),)
GTKWAVE ?= gtkwave
PARAMETER_FILES := params/float_model.npz params/parameters.bin params/manifest.json
NETWORK_ARRAY_M ?= $(if $(CONFIG_NETWORK_ARRAY_M),$(CONFIG_NETWORK_ARRAY_M),4)
NETWORK_ARRAY_N ?= $(if $(CONFIG_NETWORK_ARRAY_N),$(CONFIG_NETWORK_ARRAY_N),4)
NETWORK_ARRAY_MAX_K ?= $(if $(CONFIG_NETWORK_ARRAY_MAX_K),$(CONFIG_NETWORK_ARRAY_MAX_K),32)
NETWORK_CONV_MAC_LANES ?= $(if $(CONFIG_NETWORK_CONV_MAC_LANES),$(CONFIG_NETWORK_CONV_MAC_LANES),1)
NETWORK_DEPTHWISE_CHANNEL_LANES ?= $(if $(CONFIG_NETWORK_DEPTHWISE_CHANNEL_LANES),$(CONFIG_NETWORK_DEPTHWISE_CHANNEL_LANES),1)
NETWORK_ACTIVATION_BANKS ?= $(if $(CONFIG_NETWORK_ACTIVATION_BANKS),$(CONFIG_NETWORK_ACTIVATION_BANKS),4)
NETWORK_PARAMETER_BANKS ?= $(if $(CONFIG_NETWORK_PARAMETER_BANKS),$(CONFIG_NETWORK_PARAMETER_BANKS),4)
TRAIN_EPOCHS ?= 20

ifeq ($(DATASET),MNIST)
DATA_FILES := $(DATA_ROOT)/t10k-images.idx3-ubyte \
  $(DATA_ROOT)/t10k-labels.idx1-ubyte
else ifeq ($(DATASET),CIFAR10)
DATA_FILES := $(DATA_ROOT)/test_batch.bin
else
$(error Unsupported DATASET=$(DATASET); use MNIST or CIFAR10)
endif
RUNTIME_ARGS := BACKEND=$(BACKEND) TOOL=$(TOOL) WAVE=$(WAVE) \
  NETWORK_KIND=$(NETWORK_KIND) NETWORK_MAPPING=$(NETWORK_MAPPING) \
  NETWORK=$(NETWORK) PARAMS=$(PARAMS) \
  NETWORK_ARRAY_M=$(NETWORK_ARRAY_M) NETWORK_ARRAY_N=$(NETWORK_ARRAY_N) \
  NETWORK_ARRAY_MAX_K=$(NETWORK_ARRAY_MAX_K) \
  NETWORK_CONV_MAC_LANES=$(NETWORK_CONV_MAC_LANES) \
  NETWORK_DEPTHWISE_CHANNEL_LANES=$(NETWORK_DEPTHWISE_CHANNEL_LANES) \
  NETWORK_ACTIVATION_BANKS=$(NETWORK_ACTIVATION_BANKS) \
  NETWORK_PARAMETER_BANKS=$(NETWORK_PARAMETER_BANKS) BUILD_JOBS=$(BUILD_JOBS)
PREPARE_SOURCES := $(OPENACCEL_HOME)/sw/framework/prepare.py \
  $(OPENACCEL_HOME)/sw/framework/fixed.py network.json \
  $(wildcard $(PARAMETER_FILES)) $(DATA_FILES)

.DEFAULT_GOAL := run

preflight:
	@test -s network.json || { echo "$(notdir $(MODEL_DIR)): missing network.json" >&2; exit 2; }
	@for file in $(PARAMETER_FILES); do \
	  test -e "$$file" || { echo "$(notdir $(MODEL_DIR)): missing $$file" >&2; exit 2; }; \
	done
	@for file in $(DATA_FILES); do \
	  test -s "$$file" || { echo "missing shared $(DATASET) data: $$file" >&2; exit 2; }; \
	done

$(INPUT) $(EXPECTED): $(PREPARE_SOURCES) | preflight
	@mkdir -p $(BUILD)
	$(PYTHON) $(OPENACCEL_HOME)/sw/framework/prepare.py \
	  --network $(NETWORK) --params $(PARAMS) --data $(DATA_ROOT) --dataset $(DATASET) \
	  --input $(INPUT) --expected $(EXPECTED)

prepare: preflight $(INPUT) $(EXPECTED)

rtl: preflight
	$(MAKE) $(PARALLEL_SUBMAKE) -C $(OPENACCEL_HOME)/sw $(RUNTIME_ARGS) rtl

build: preflight
	$(MAKE) $(PARALLEL_SUBMAKE) -C $(OPENACCEL_HOME)/sw $(RUNTIME_ARGS) build

run: preflight $(INPUT) $(EXPECTED)
	$(MAKE) $(PARALLEL_SUBMAKE) -C $(OPENACCEL_HOME)/sw $(RUNTIME_ARGS) \
	  INPUT=$(INPUT) OUTPUT=$(ACTUAL) WAVE_FILE=$(WAVE_FILE) run
	$(PYTHON) $(OPENACCEL_HOME)/sw/framework/compare.py $(EXPECTED) $(ACTUAL)

wave:
	@test -s $(MODEL_WAVE_FILE) || { \
	  echo "Waveform not found: $(MODEL_WAVE_FILE)" >&2; \
	  echo "Run 'make run BACKEND=$(BACKEND) TOOL=$(TOOL) WAVE=y' first." >&2; \
	  exit 2; \
	}
	$(GTKWAVE) $(MODEL_WAVE_FILE) >/dev/null 2>&1 &

train:
	$(PYTHON) $(OPENACCEL_HOME)/sw/framework/train.py \
	  --model-dir $(MODEL_DIR) --data $(DATA_ROOT) --dataset $(DATASET) \
	  --epochs $(TRAIN_EPOCHS) --threshold $(FLOAT_THRESHOLD)

config:
	$(PYTHON) $(OPENACCEL_HOME)/sw/framework/configure.py --model-dir $(MODEL_DIR) --output network.json

check-config:
	$(PYTHON) $(OPENACCEL_HOME)/sw/framework/configure.py --model-dir $(MODEL_DIR) --output network.json --check

export:
	@test -s params/float_model.npz || { echo "train the model before export" >&2; exit 2; }
	$(PYTHON) $(OPENACCEL_HOME)/sw/framework/export.py \
	  --model-dir $(MODEL_DIR) --data $(DATA_ROOT) --dataset $(DATASET) \
	  --network $(NETWORK) \
	  --float-threshold $(FLOAT_THRESHOLD) --quant-threshold $(QUANT_THRESHOLD)

qat:
	$(PYTHON) $(OPENACCEL_HOME)/sw/framework/qat.py \
	  --model-dir $(MODEL_DIR) --data $(DATA_ROOT) --dataset $(DATASET) --epochs 5

verify: preflight check-config
	$(PYTHON) $(OPENACCEL_HOME)/sw/framework/verify.py \
	  --model-dir $(MODEL_DIR) --data $(DATA_ROOT) --dataset $(DATASET) \
	  --float-threshold $(FLOAT_THRESHOLD) --quant-threshold $(QUANT_THRESHOLD)

clean:
	rm -rf $(BUILD) __pycache__ src/__pycache__

clean-all: clean
	rm -rf .pytest_cache

.PHONY: preflight prepare rtl build run wave train config check-config export qat verify clean clean-all
