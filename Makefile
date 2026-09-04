OPENACCEL_HOME := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
export OPENACCEL_HOME

-include $(OPENACCEL_HOME)/.config
include $(OPENACCEL_HOME)/scripts/config.mk

BACKEND ?= auto
PYTHON ?= python3
MODEL ?= LeNet5
TOOL ?= $(if $(CONFIG_SBT),sbt,mill)
WAVE ?= $(CONFIG_WAVE)
NETWORK_MAPPING ?= auto
NETWORK_ARRAY_M ?= $(if $(CONFIG_NETWORK_ARRAY_M),$(CONFIG_NETWORK_ARRAY_M),4)
NETWORK_ARRAY_N ?= $(if $(CONFIG_NETWORK_ARRAY_N),$(CONFIG_NETWORK_ARRAY_N),4)
NETWORK_ARRAY_MAX_K ?= $(if $(CONFIG_NETWORK_ARRAY_MAX_K),$(CONFIG_NETWORK_ARRAY_MAX_K),32)
NETWORK_CONV_MAC_LANES ?= $(if $(CONFIG_NETWORK_CONV_MAC_LANES),$(CONFIG_NETWORK_CONV_MAC_LANES),1)
NETWORK_DEPTHWISE_CHANNEL_LANES ?= $(if $(CONFIG_NETWORK_DEPTHWISE_CHANNEL_LANES),$(CONFIG_NETWORK_DEPTHWISE_CHANNEL_LANES),1)
NETWORK_ACTIVATION_BANKS ?= $(if $(CONFIG_NETWORK_ACTIVATION_BANKS),$(CONFIG_NETWORK_ACTIVATION_BANKS),4)
NETWORK_PARAMETER_BANKS ?= $(if $(CONFIG_NETWORK_PARAMETER_BANKS),$(CONFIG_NETWORK_PARAMETER_BANKS),4)
SUPPORTED_BACKENDS := auto verilog chisel spinal
include $(OPENACCEL_HOME)/tests/models.mk
SUPPORTED_MODELS := $(MODELS)
GTKWAVE ?= gtkwave
BUILD_JOBS := $(shell nproc)

ifeq ($(BACKEND),auto)
  ifeq ($(CONFIG_CHISEL),y)
    SELECTED_BACKEND := chisel
  else ifeq ($(CONFIG_SPINAL),y)
    SELECTED_BACKEND := spinal
  else
    SELECTED_BACKEND := verilog
  endif
else
  SELECTED_BACKEND := $(BACKEND)
endif

MODEL_GROUP := $(if $(filter $(MODEL),$(TRANSFORMER_MODELS)),transformer,cnn)
MODEL_DIR := tests/$(MODEL_GROUP)/$(MODEL)
MODEL_WAVE_FILE := $(MODEL_DIR)/build/OpenAccelNetwork.vcd
NETWORK_ARGS := BACKEND=$(BACKEND) TOOL=$(TOOL) WAVE=$(WAVE) \
  NETWORK_MAPPING=$(NETWORK_MAPPING) \
  NETWORK_ARRAY_M=$(NETWORK_ARRAY_M) NETWORK_ARRAY_N=$(NETWORK_ARRAY_N) \
  NETWORK_ARRAY_MAX_K=$(NETWORK_ARRAY_MAX_K) \
  NETWORK_CONV_MAC_LANES=$(NETWORK_CONV_MAC_LANES) \
  NETWORK_DEPTHWISE_CHANNEL_LANES=$(NETWORK_DEPTHWISE_CHANNEL_LANES) \
  NETWORK_ACTIVATION_BANKS=$(NETWORK_ACTIVATION_BANKS) \
  NETWORK_PARAMETER_BANKS=$(NETWORK_PARAMETER_BANKS) BUILD_JOBS=$(BUILD_JOBS)
ifneq ($(filter $(BACKEND),$(SUPPORTED_BACKENDS)),$(BACKEND))
$(error Unsupported BACKEND=$(BACKEND); use auto, verilog, chisel, or spinal)
endif
ifneq ($(filter $(TOOL),mill sbt),$(TOOL))
$(error Unsupported TOOL=$(TOOL); use mill or sbt)
endif
ifneq ($(filter $(NETWORK_MAPPING),auto structural shared generic),$(NETWORK_MAPPING))
$(error Unsupported NETWORK_MAPPING=$(NETWORK_MAPPING); use auto, structural, shared, or generic)
endif

.DEFAULT_GOAL := run

ifneq ($(filter $(MODEL),$(SUPPORTED_MODELS)),$(MODEL))
$(error Unsupported MODEL=$(MODEL); use $(SUPPORTED_MODELS))
endif

build:
	$(MAKE) -C $(MODEL_DIR) $(NETWORK_ARGS) build

rtl:
	$(MAKE) -C $(MODEL_DIR) $(NETWORK_ARGS) rtl

verilate: build

run:
	$(MAKE) -C $(MODEL_DIR) $(NETWORK_ARGS) run

benchmark:
	$(PYTHON) scripts/benchmark.py --model $(MODEL) --backend $(SELECTED_BACKEND) \
	  --tool $(TOOL) --mapping $(NETWORK_MAPPING) --array-m $(NETWORK_ARRAY_M) \
	  --array-n $(NETWORK_ARRAY_N) --array-max-k $(NETWORK_ARRAY_MAX_K) \
	  --conv-mac-lanes $(NETWORK_CONV_MAC_LANES) \
	  --depthwise-channel-lanes $(NETWORK_DEPTHWISE_CHANNEL_LANES) \
	  --activation-banks $(NETWORK_ACTIVATION_BANKS) \
	  --parameter-banks $(NETWORK_PARAMETER_BANKS) --jobs $(BUILD_JOBS)

qor:
	$(PYTHON) scripts/qor.py

cache-check:
	$(PYTHON) scripts/check_incremental_build.py --model $(MODEL) \
	  --backend $(SELECTED_BACKEND) --tool $(TOOL) --mapping $(NETWORK_MAPPING) \
	  --depthwise-channel-lanes $(NETWORK_DEPTHWISE_CHANNEL_LANES) \
	  --jobs $(BUILD_JOBS)

networks:
	@for model in $(CNN_MODELS); do \
	  $(MAKE) run MODEL=$$model BACKEND=$(BACKEND) TOOL=$(TOOL) WAVE=$(WAVE) \
	    NETWORK_MAPPING=$(NETWORK_MAPPING) || exit $$?; \
	done
	@for model in $(TRANSFORMER_MODELS); do \
	  $(MAKE) run MODEL=$$model BACKEND=$(BACKEND) TOOL=$(TOOL) WAVE=$(WAVE) \
	    NETWORK_MAPPING=generic || exit $$?; \
	done

networks-all:
	@for backend in verilog chisel spinal; do \
	  $(MAKE) networks BACKEND=$$backend TOOL=$(TOOL) WAVE=$(WAVE) || exit $$?; \
	done

operators:
	$(MAKE) -C hw BACKEND=$(BACKEND) TOOL=$(TOOL) BUILD_JOBS=$(BUILD_JOBS) operator-test

operators-all:
	@for backend in verilog chisel spinal; do \
	  $(MAKE) operators BACKEND=$$backend TOOL=$(TOOL) || exit $$?; \
	done

unit:
	$(MAKE) -C tests/unit BACKEND=$(BACKEND) TOOL=$(TOOL) run

components:
	$(MAKE) -C hw/common BACKEND=$(BACKEND) TOOL=$(TOOL) BUILD_JOBS=$(BUILD_JOBS) components

component:
	@test -n "$(COMPONENT)" || { echo "COMPONENT is required" >&2; exit 2; }
	$(MAKE) -C hw/common BACKEND=$(BACKEND) TOOL=$(TOOL) COMPONENT=$(COMPONENT) \
	  BUILD_JOBS=$(BUILD_JOBS) \
	  COMPONENT_DATA_WIDTH=$(or $(COMPONENT_DATA_WIDTH),8) \
	  COMPONENT_ACC_WIDTH=$(or $(COMPONENT_ACC_WIDTH),32) component

components-all:
	@for backend in verilog chisel spinal; do \
	  $(MAKE) components BACKEND=$$backend TOOL=$(TOOL) || exit $$?; \
	done

include $(OPENACCEL_HOME)/scripts/quality.mk

check: format-check lint unit

wave:
	@test -s $(MODEL_WAVE_FILE) || { \
	  echo "Waveform not found: $(MODEL_WAVE_FILE)" >&2; \
	  echo "Run 'make run MODEL=$(MODEL) BACKEND=$(BACKEND) TOOL=$(TOOL) WAVE=y' first." >&2; \
	  exit 2; \
	}
	$(GTKWAVE) $(MODEL_WAVE_FILE) >/dev/null 2>&1 &

clean:
	$(MAKE) -C hw clean
	$(MAKE) -C sw clean
	$(MAKE) -C tests clean

clean-all: clean
	$(MAKE) -C hw clean-all
	$(MAKE) -C sw clean-all
	$(MAKE) -C tests clean-all
	$(MAKE) -C tools/kconfig clean
	$(MAKE) -C tools/fixdep clean
	@echo "All generated and Scala intermediate files have been removed."

.PHONY: build rtl verilate run benchmark qor cache-check networks networks-all operators operators-all unit component components components-all check wave clean clean-all
