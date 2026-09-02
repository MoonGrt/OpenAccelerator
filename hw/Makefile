OPENACCEL_HOME := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
export OPENACCEL_HOME
-include $(OPENACCEL_HOME)/.config

BACKEND ?= auto
DESIGN ?= auto
TOOL ?= $(if $(CONFIG_SBT),sbt,mill)
WAVE ?= $(CONFIG_WAVE)
GTKWAVE ?= gtkwave
BUILD_JOBS := $(shell nproc)
ARRAY_TILE_M ?= 4
ARRAY_TILE_N ?= 4
ARRAY_GRID_M ?= 2
ARRAY_GRID_N ?= 2
ARRAY_MAX_K ?= 32
ARRAY_PARAMS := ARRAY_TILE_M=$(ARRAY_TILE_M) ARRAY_TILE_N=$(ARRAY_TILE_N) ARRAY_GRID_M=$(ARRAY_GRID_M) ARRAY_GRID_N=$(ARRAY_GRID_N) ARRAY_MAX_K=$(ARRAY_MAX_K) BUILD_JOBS=$(BUILD_JOBS)
NETWORK_ARRAY_M ?= $(if $(CONFIG_NETWORK_ARRAY_M),$(CONFIG_NETWORK_ARRAY_M),4)
NETWORK_ARRAY_N ?= $(if $(CONFIG_NETWORK_ARRAY_N),$(CONFIG_NETWORK_ARRAY_N),4)
NETWORK_ARRAY_MAX_K ?= $(if $(CONFIG_NETWORK_ARRAY_MAX_K),$(CONFIG_NETWORK_ARRAY_MAX_K),32)
NETWORK_WEIGHT_WIDTH ?= 8
NETWORK_ARRAY_PARAMS := NETWORK_ARRAY_M=$(NETWORK_ARRAY_M) NETWORK_ARRAY_N=$(NETWORK_ARRAY_N) NETWORK_ARRAY_MAX_K=$(NETWORK_ARRAY_MAX_K) NETWORK_WEIGHT_WIDTH=$(NETWORK_WEIGHT_WIDTH)
COMPONENT ?= DotProduct
COMPONENT_DATA_WIDTH ?= 8
COMPONENT_ACC_WIDTH ?= 32

ifeq ($(BACKEND),auto)
  ifeq ($(CONFIG_CHISEL),y)
    HDL_BACKEND := chisel
  else ifeq ($(CONFIG_SPINAL),y)
    HDL_BACKEND := spinal
  else
    HDL_BACKEND := verilog
  endif
else
  HDL_BACKEND := $(BACKEND)
endif

ifeq ($(DESIGN),auto)
  ACCEL_DESIGN := systolic-array
else
  ACCEL_DESIGN := $(DESIGN)
endif

ifneq ($(filter $(HDL_BACKEND),verilog chisel spinal),$(HDL_BACKEND))
$(error Unsupported BACKEND=$(BACKEND))
endif
ifneq ($(filter $(ACCEL_DESIGN),systolic-array),$(ACCEL_DESIGN))
$(error Unsupported DESIGN=$(DESIGN))
endif
ifneq ($(filter $(NETWORK_WEIGHT_WIDTH),4 8),$(NETWORK_WEIGHT_WIDTH))
$(error Unsupported NETWORK_WEIGHT_WIDTH=$(NETWORK_WEIGHT_WIDTH); use 4 or 8)
endif

rtl:
	$(MAKE) -C $(HDL_BACKEND) DESIGN=$(ACCEL_DESIGN) TOOL=$(TOOL) WAVE=$(WAVE) $(ARRAY_PARAMS) rtl

verilate:
	$(MAKE) -C $(HDL_BACKEND) DESIGN=$(ACCEL_DESIGN) TOOL=$(TOOL) WAVE=$(WAVE) $(ARRAY_PARAMS) verilate

run:
	$(MAKE) -C $(HDL_BACKEND) DESIGN=$(ACCEL_DESIGN) TOOL=$(TOOL) WAVE=$(WAVE) $(ARRAY_PARAMS) verilate

operator-test:
	$(MAKE) -C $(HDL_BACKEND) DESIGN=operators TOOL=$(TOOL) WAVE=n BUILD_JOBS=$(BUILD_JOBS) verilate

matmul-test:
	$(MAKE) -C $(HDL_BACKEND) DESIGN=matmul-engine TOOL=$(TOOL) WAVE=n \
	  BUILD_JOBS=$(BUILD_JOBS) $(NETWORK_ARRAY_PARAMS) verilate

component:
	$(MAKE) -C $(HDL_BACKEND) DESIGN=component COMPONENT=$(COMPONENT) TOOL=$(TOOL) \
	  BUILD_JOBS=$(BUILD_JOBS) \
	  COMPONENT_DATA_WIDTH=$(COMPONENT_DATA_WIDTH) COMPONENT_ACC_WIDTH=$(COMPONENT_ACC_WIDTH) component

wave:
	$(eval WAVE_TOP := TiledSystolicArray)
	@test -s build/wave/$(HDL_BACKEND)/$(WAVE_TOP).vcd || { \
	  echo "Waveform not found: build/wave/$(HDL_BACKEND)/$(WAVE_TOP).vcd" >&2; \
	  echo "Run 'make -C hw run BACKEND=$(BACKEND) WAVE=y' first." >&2; \
	  exit 2; \
	}
	$(GTKWAVE) build/wave/$(HDL_BACKEND)/$(WAVE_TOP).vcd >/dev/null 2>&1 &

clean:
	$(MAKE) -C verilog clean
	$(MAKE) -C chisel clean
	$(MAKE) -C spinal clean
	rm -rf build

clean-all: clean
	$(MAKE) -C chisel clean-all
	$(MAKE) -C spinal clean-all

.PHONY: rtl verilate run operator-test matmul-test component wave clean clean-all
