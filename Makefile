OPENACCEL_HOME := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
export OPENACCEL_HOME

-include $(OPENACCEL_HOME)/.config
include $(OPENACCEL_HOME)/scripts/config.mk

BACKEND ?= auto
DESIGN ?= auto
MODEL ?= LeNet5
TOOL ?= $(if $(CONFIG_SBT),sbt,mill)
WAVE ?= $(CONFIG_WAVE)
TPU_TILE_M ?= $(if $(CONFIG_TPU_TILE_M),$(CONFIG_TPU_TILE_M),4)
TPU_TILE_N ?= $(if $(CONFIG_TPU_TILE_N),$(CONFIG_TPU_TILE_N),4)
TPU_GRID_M ?= $(if $(CONFIG_TPU_GRID_M),$(CONFIG_TPU_GRID_M),2)
TPU_GRID_N ?= $(if $(CONFIG_TPU_GRID_N),$(CONFIG_TPU_GRID_N),2)
TPU_MAX_K ?= $(if $(CONFIG_TPU_MAX_K),$(CONFIG_TPU_MAX_K),32)
NETWORK_ARRAY_M ?= $(if $(CONFIG_NETWORK_ARRAY_M),$(CONFIG_NETWORK_ARRAY_M),4)
NETWORK_ARRAY_N ?= $(if $(CONFIG_NETWORK_ARRAY_N),$(CONFIG_NETWORK_ARRAY_N),4)
NETWORK_ARRAY_MAX_K ?= $(if $(CONFIG_NETWORK_ARRAY_MAX_K),$(CONFIG_NETWORK_ARRAY_MAX_K),32)
SUPPORTED_BACKENDS := auto verilog chisel spinal
SUPPORTED_DESIGNS := auto cnn tpu
SUPPORTED_MODELS := LeNet5 TinyMLP TinyCNN DepthwiseCNN TinyTransformer
GTKWAVE ?= gtkwave

ifneq ($(filter $(BACKEND),$(SUPPORTED_BACKENDS)),$(BACKEND))
$(error Unsupported BACKEND=$(BACKEND); use auto, verilog, chisel, or spinal)
endif
ifneq ($(filter $(DESIGN),$(SUPPORTED_DESIGNS)),$(DESIGN))
$(error Unsupported DESIGN=$(DESIGN); use auto, cnn, or tpu)
endif
ifneq ($(filter $(TOOL),mill sbt),$(TOOL))
$(error Unsupported TOOL=$(TOOL); use mill or sbt)
endif

.DEFAULT_GOAL := run

ifeq ($(DESIGN),auto)
  ifeq ($(CONFIG_TPU),y)
    ACCEL_DESIGN := tpu
  else
    ACCEL_DESIGN := cnn
  endif
else
  ACCEL_DESIGN := $(DESIGN)
endif

ifeq ($(ACCEL_DESIGN),cnn)
ifneq ($(filter $(MODEL),$(SUPPORTED_MODELS)),$(MODEL))
$(error Unsupported MODEL=$(MODEL); use $(SUPPORTED_MODELS))
endif
endif

build:
	@if [ "$(ACCEL_DESIGN)" = tpu ]; then \
	  $(MAKE) -C hw BACKEND=$(BACKEND) DESIGN=tpu TOOL=$(TOOL) WAVE=$(WAVE) \
	    TPU_TILE_M=$(TPU_TILE_M) TPU_TILE_N=$(TPU_TILE_N) TPU_GRID_M=$(TPU_GRID_M) TPU_GRID_N=$(TPU_GRID_N) TPU_MAX_K=$(TPU_MAX_K) rtl; \
	else \
	  $(MAKE) -C tests/$(MODEL) BACKEND=$(BACKEND) TOOL=$(TOOL) WAVE=$(WAVE) NETWORK_ARRAY_M=$(NETWORK_ARRAY_M) NETWORK_ARRAY_N=$(NETWORK_ARRAY_N) NETWORK_ARRAY_MAX_K=$(NETWORK_ARRAY_MAX_K) build; \
	fi

rtl:
	@if [ "$(ACCEL_DESIGN)" = tpu ]; then \
	  $(MAKE) -C hw BACKEND=$(BACKEND) DESIGN=tpu TOOL=$(TOOL) WAVE=$(WAVE) \
	    TPU_TILE_M=$(TPU_TILE_M) TPU_TILE_N=$(TPU_TILE_N) TPU_GRID_M=$(TPU_GRID_M) TPU_GRID_N=$(TPU_GRID_N) TPU_MAX_K=$(TPU_MAX_K) rtl; \
	else \
	  $(MAKE) -C tests/$(MODEL) BACKEND=$(BACKEND) TOOL=$(TOOL) WAVE=$(WAVE) NETWORK_ARRAY_M=$(NETWORK_ARRAY_M) NETWORK_ARRAY_N=$(NETWORK_ARRAY_N) NETWORK_ARRAY_MAX_K=$(NETWORK_ARRAY_MAX_K) rtl; \
	fi

verilate: build

run:
	@if [ "$(ACCEL_DESIGN)" = tpu ]; then \
	  $(MAKE) -C hw BACKEND=$(BACKEND) DESIGN=tpu TOOL=$(TOOL) WAVE=$(WAVE) \
	    TPU_TILE_M=$(TPU_TILE_M) TPU_TILE_N=$(TPU_TILE_N) TPU_GRID_M=$(TPU_GRID_M) TPU_GRID_N=$(TPU_GRID_N) TPU_MAX_K=$(TPU_MAX_K) run; \
	else \
	  $(MAKE) -C tests/$(MODEL) BACKEND=$(BACKEND) TOOL=$(TOOL) WAVE=$(WAVE) NETWORK_ARRAY_M=$(NETWORK_ARRAY_M) NETWORK_ARRAY_N=$(NETWORK_ARRAY_N) NETWORK_ARRAY_MAX_K=$(NETWORK_ARRAY_MAX_K) run; \
	fi

networks:
	@for model in $(SUPPORTED_MODELS); do \
	  $(MAKE) run DESIGN=cnn MODEL=$$model BACKEND=$(BACKEND) TOOL=$(TOOL) WAVE=$(WAVE) || exit $$?; \
	done

networks-all:
	@for backend in verilog chisel spinal; do \
	  $(MAKE) networks DESIGN=cnn BACKEND=$$backend TOOL=$(TOOL) WAVE=$(WAVE) || exit $$?; \
	done

operators:
	$(MAKE) -C hw BACKEND=$(BACKEND) TOOL=$(TOOL) operator-test

operators-all:
	@for backend in verilog chisel spinal; do \
	  $(MAKE) operators BACKEND=$$backend TOOL=$(TOOL) || exit $$?; \
	done

legacy-cnn:
	$(MAKE) -C hw BACKEND=$(BACKEND) DESIGN=cnn TOOL=$(TOOL) WAVE=$(WAVE) run

wave:
	@if [ "$(ACCEL_DESIGN)" = tpu ]; then \
	  $(MAKE) run DESIGN=tpu BACKEND=$(BACKEND) TOOL=$(TOOL) WAVE=y; \
	  $(MAKE) -C hw BACKEND=$(BACKEND) DESIGN=tpu TOOL=$(TOOL) WAVE=y wave; \
	else \
	  $(MAKE) -C tests/$(MODEL) BACKEND=$(BACKEND) TOOL=$(TOOL) WAVE=y run; \
	  $(GTKWAVE) tests/$(MODEL)/build/OpenAccelNetwork.vcd >/dev/null 2>&1 & \
	fi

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

.PHONY: build rtl verilate run networks networks-all operators operators-all legacy-cnn wave clean clean-all
