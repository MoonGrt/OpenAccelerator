OPENACCEL_HOME := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
export OPENACCEL_HOME

-include $(OPENACCEL_HOME)/.config
include $(OPENACCEL_HOME)/scripts/config.mk

BACKEND ?= auto
DESIGN ?= auto
TOOL ?= $(if $(CONFIG_SBT),sbt,mill)
WAVE ?= $(CONFIG_WAVE)
TPU_TILE_M ?= $(if $(CONFIG_TPU_TILE_M),$(CONFIG_TPU_TILE_M),4)
TPU_TILE_N ?= $(if $(CONFIG_TPU_TILE_N),$(CONFIG_TPU_TILE_N),4)
TPU_GRID_M ?= $(if $(CONFIG_TPU_GRID_M),$(CONFIG_TPU_GRID_M),2)
TPU_GRID_N ?= $(if $(CONFIG_TPU_GRID_N),$(CONFIG_TPU_GRID_N),2)
TPU_MAX_K ?= $(if $(CONFIG_TPU_MAX_K),$(CONFIG_TPU_MAX_K),32)
SUPPORTED_BACKENDS := auto verilog chisel spinal
SUPPORTED_DESIGNS := auto cnn tpu

ifneq ($(filter $(BACKEND),$(SUPPORTED_BACKENDS)),$(BACKEND))
$(error Unsupported BACKEND=$(BACKEND); use auto, verilog, chisel, or spinal)
endif
ifneq ($(filter $(DESIGN),$(SUPPORTED_DESIGNS)),$(DESIGN))
$(error Unsupported DESIGN=$(DESIGN); use auto, cnn, or tpu)
endif
ifneq ($(filter $(TOOL),mill sbt),$(TOOL))
$(error Unsupported TOOL=$(TOOL); use mill or sbt)
endif

.DEFAULT_GOAL := build

build:
	$(MAKE) -C hw BACKEND=$(BACKEND) DESIGN=$(DESIGN) TOOL=$(TOOL) WAVE=$(WAVE) \
	  TPU_TILE_M=$(TPU_TILE_M) TPU_TILE_N=$(TPU_TILE_N) TPU_GRID_M=$(TPU_GRID_M) TPU_GRID_N=$(TPU_GRID_N) TPU_MAX_K=$(TPU_MAX_K) rtl

rtl verilate:
	$(MAKE) -C hw BACKEND=$(BACKEND) DESIGN=$(DESIGN) TOOL=$(TOOL) WAVE=$(WAVE) \
	  TPU_TILE_M=$(TPU_TILE_M) TPU_TILE_N=$(TPU_TILE_N) TPU_GRID_M=$(TPU_GRID_M) TPU_GRID_N=$(TPU_GRID_N) TPU_MAX_K=$(TPU_MAX_K) $@

run:
	$(MAKE) -C hw BACKEND=$(BACKEND) DESIGN=$(DESIGN) TOOL=$(TOOL) WAVE=$(WAVE) \
	  TPU_TILE_M=$(TPU_TILE_M) TPU_TILE_N=$(TPU_TILE_N) TPU_GRID_M=$(TPU_GRID_M) TPU_GRID_N=$(TPU_GRID_N) TPU_MAX_K=$(TPU_MAX_K) run

operators:
	$(MAKE) -C hw BACKEND=$(BACKEND) TOOL=$(TOOL) operator-test

operators-all:
	@for backend in verilog chisel spinal; do \
	  $(MAKE) operators BACKEND=$$backend TOOL=$(TOOL) || exit $$?; \
	done

wave: run
	$(MAKE) -C hw BACKEND=$(BACKEND) DESIGN=$(DESIGN) TOOL=$(TOOL) WAVE=$(WAVE) \
	  TPU_TILE_M=$(TPU_TILE_M) TPU_TILE_N=$(TPU_TILE_N) TPU_GRID_M=$(TPU_GRID_M) TPU_GRID_N=$(TPU_GRID_N) TPU_MAX_K=$(TPU_MAX_K) wave

clean:
	$(MAKE) -C hw clean
	$(MAKE) -C sw clean

clean-all: clean
	$(MAKE) -C hw clean-all
	$(MAKE) -C sw clean-all
	$(MAKE) -C tools/kconfig clean
	$(MAKE) -C tools/fixdep clean
	@echo "All generated and Scala intermediate files have been removed."

.PHONY: build rtl verilate run operators operators-all wave clean clean-all
