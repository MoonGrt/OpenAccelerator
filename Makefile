OPENACCEL_HOME := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
export OPENACCEL_HOME

-include $(OPENACCEL_HOME)/.config
include $(OPENACCEL_HOME)/scripts/config.mk

BACKEND ?= auto
MODEL ?= LeNet5
TOOL ?= $(if $(CONFIG_SBT),sbt,mill)
WAVE ?= $(CONFIG_WAVE)
NETWORK_MAPPING ?= auto
NETWORK_ARRAY_M ?= $(if $(CONFIG_NETWORK_ARRAY_M),$(CONFIG_NETWORK_ARRAY_M),4)
NETWORK_ARRAY_N ?= $(if $(CONFIG_NETWORK_ARRAY_N),$(CONFIG_NETWORK_ARRAY_N),4)
NETWORK_ARRAY_MAX_K ?= $(if $(CONFIG_NETWORK_ARRAY_MAX_K),$(CONFIG_NETWORK_ARRAY_MAX_K),32)
SUPPORTED_BACKENDS := auto verilog chisel spinal
include $(OPENACCEL_HOME)/tests/models.mk
SUPPORTED_MODELS := $(MODELS)
GTKWAVE ?= gtkwave

MODEL_GROUP := $(if $(filter $(MODEL),$(TRANSFORMER_MODELS)),transformer,cnn)
MODEL_DIR := tests/$(MODEL_GROUP)/$(MODEL)
NETWORK_ARGS := BACKEND=$(BACKEND) TOOL=$(TOOL) WAVE=$(WAVE) \
  NETWORK_MAPPING=$(NETWORK_MAPPING) \
  NETWORK_ARRAY_M=$(NETWORK_ARRAY_M) NETWORK_ARRAY_N=$(NETWORK_ARRAY_N) \
  NETWORK_ARRAY_MAX_K=$(NETWORK_ARRAY_MAX_K)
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
	$(MAKE) -C hw BACKEND=$(BACKEND) TOOL=$(TOOL) operator-test

operators-all:
	@for backend in verilog chisel spinal; do \
	  $(MAKE) operators BACKEND=$$backend TOOL=$(TOOL) || exit $$?; \
	done

unit:
	$(MAKE) -C tests/unit BACKEND=$(BACKEND) TOOL=$(TOOL) run

components:
	$(MAKE) -C hw/common BACKEND=$(BACKEND) TOOL=$(TOOL) components

component:
	@test -n "$(COMPONENT)" || { echo "COMPONENT is required" >&2; exit 2; }
	$(MAKE) -C hw/common BACKEND=$(BACKEND) TOOL=$(TOOL) COMPONENT=$(COMPONENT) \
	  COMPONENT_DATA_WIDTH=$(or $(COMPONENT_DATA_WIDTH),8) \
	  COMPONENT_ACC_WIDTH=$(or $(COMPONENT_ACC_WIDTH),32) component

components-all:
	@for backend in verilog chisel spinal; do \
	  $(MAKE) components BACKEND=$$backend TOOL=$(TOOL) || exit $$?; \
	done

include $(OPENACCEL_HOME)/scripts/quality.mk

check: format-check lint unit

wave:
	$(MAKE) -C $(MODEL_DIR) $(NETWORK_ARGS) WAVE=y run
	$(GTKWAVE) $(MODEL_DIR)/build/OpenAccelNetwork.vcd >/dev/null 2>&1 &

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

.PHONY: build rtl verilate run networks networks-all operators operators-all unit component components components-all check wave clean clean-all
