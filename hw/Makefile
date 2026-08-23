OPENACCEL_HOME := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
export OPENACCEL_HOME
-include $(OPENACCEL_HOME)/.config

BACKEND ?= auto
DESIGN ?= auto
TOOL ?= $(if $(CONFIG_SBT),sbt,mill)
WAVE ?= $(CONFIG_WAVE)
GTKWAVE ?= gtkwave
TPU_TILE_M ?= $(if $(CONFIG_TPU_TILE_M),$(CONFIG_TPU_TILE_M),4)
TPU_TILE_N ?= $(if $(CONFIG_TPU_TILE_N),$(CONFIG_TPU_TILE_N),4)
TPU_GRID_M ?= $(if $(CONFIG_TPU_GRID_M),$(CONFIG_TPU_GRID_M),2)
TPU_GRID_N ?= $(if $(CONFIG_TPU_GRID_N),$(CONFIG_TPU_GRID_N),2)
TPU_MAX_K ?= $(if $(CONFIG_TPU_MAX_K),$(CONFIG_TPU_MAX_K),32)
TPU_PARAMS := TPU_TILE_M=$(TPU_TILE_M) TPU_TILE_N=$(TPU_TILE_N) TPU_GRID_M=$(TPU_GRID_M) TPU_GRID_N=$(TPU_GRID_N) TPU_MAX_K=$(TPU_MAX_K)
NETWORK_ARRAY_M ?= $(if $(CONFIG_NETWORK_ARRAY_M),$(CONFIG_NETWORK_ARRAY_M),4)
NETWORK_ARRAY_N ?= $(if $(CONFIG_NETWORK_ARRAY_N),$(CONFIG_NETWORK_ARRAY_N),4)
NETWORK_ARRAY_MAX_K ?= $(if $(CONFIG_NETWORK_ARRAY_MAX_K),$(CONFIG_NETWORK_ARRAY_MAX_K),32)
NETWORK_ARRAY_PARAMS := NETWORK_ARRAY_M=$(NETWORK_ARRAY_M) NETWORK_ARRAY_N=$(NETWORK_ARRAY_N) NETWORK_ARRAY_MAX_K=$(NETWORK_ARRAY_MAX_K)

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
  ifeq ($(CONFIG_TPU),y)
    ACCEL_DESIGN := tpu
  else
    ACCEL_DESIGN := cnn
  endif
else
  ACCEL_DESIGN := $(DESIGN)
endif

ifneq ($(filter $(HDL_BACKEND),verilog chisel spinal),$(HDL_BACKEND))
$(error Unsupported BACKEND=$(BACKEND))
endif
ifneq ($(filter $(ACCEL_DESIGN),cnn tpu),$(ACCEL_DESIGN))
$(error Unsupported DESIGN=$(DESIGN))
endif

rtl:
	$(MAKE) -C $(HDL_BACKEND) DESIGN=$(ACCEL_DESIGN) TOOL=$(TOOL) WAVE=$(WAVE) $(TPU_PARAMS) rtl

verilate:
	$(MAKE) -C $(HDL_BACKEND) DESIGN=$(ACCEL_DESIGN) TOOL=$(TOOL) WAVE=$(WAVE) $(TPU_PARAMS) verilate

run:
	$(MAKE) -C $(HDL_BACKEND) DESIGN=$(ACCEL_DESIGN) TOOL=$(TOOL) WAVE=$(WAVE) $(TPU_PARAMS) verilate

operator-test:
	$(MAKE) -C $(HDL_BACKEND) DESIGN=operators TOOL=$(TOOL) WAVE=n verilate

matmul-test:
	$(MAKE) -C $(HDL_BACKEND) DESIGN=matmul-engine TOOL=$(TOOL) WAVE=n $(NETWORK_ARRAY_PARAMS) verilate

wave:
	$(eval WAVE_TOP := $(if $(filter tpu,$(ACCEL_DESIGN)),TPU,LeNet5))
	@test -s build/wave/$(HDL_BACKEND)/$(WAVE_TOP).vcd || { \
	  echo "No waveform was generated; enable CONFIG_WAVE in menuconfig." >&2; \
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

.PHONY: rtl verilate run operator-test matmul-test wave clean clean-all
