# Shared Verilator build/run rules. The including backend declares TOP,
# BACKEND_NAME, BUILD, WAVE_DIR, DESIGN, SHAPE_KEY, RTL_PREREQUISITE,
# SIM_RTL, DRIVER, VERILATOR_PARAMS and DRIVER_FLAGS.
TRACE_MODE := $(if $(filter y,$(WAVE)),trace,notrace)
VERILATOR_VERSION := $(word 2,$(shell verilator --version 2>/dev/null))
VERILATOR_CACHE_KEY := v$(subst .,_,$(VERILATOR_VERSION))
CACHE_DIR := $(BUILD)/verilated/$(BACKEND_NAME)/$(DESIGN)/$(SHAPE_KEY)/$(TRACE_MODE)/$(VERILATOR_CACHE_KEY)
OBJ := $(CACHE_DIR)/obj
SIM := $(OBJ)/V$(TOP)
TRACE_FLAGS := $(if $(filter y,$(WAVE)),--trace,)
TRACE_ARG := $(if $(filter y,$(WAVE)),$(abspath $(WAVE_DIR)/$(TOP).vcd),)
VERILATOR_LINT_FLAGS ?= -Wall
# GCC can report false-positive maybe-uninitialized warnings for Verilator's
# guarded nonblocking-array temporaries. Keep project/testbench warnings fatal,
# but suppress that generated-code-only diagnostic.
COMMON_DRIVER_FLAGS ?= -CFLAGS "-std=c++17 -Wall -Wextra -Werror -Wno-maybe-uninitialized"
BUILD_JOBS := $(shell nproc)
VERILATOR_MAKE_FLAGS ?= OPT_FAST=-O3 OPT_SLOW=-O1

$(SIM): $(RTL_PREREQUISITE) $(DRIVER) Makefile $(OPENACCEL_HOME)/hw/common/verilator.mk
	@rm -rf $(CACHE_DIR)
	@mkdir -p $(OBJ)
	verilator --cc --exe --build -j $(BUILD_JOBS) -MAKEFLAGS "$(VERILATOR_MAKE_FLAGS)" \
	  $(TRACE_FLAGS) $(VERILATOR_LINT_FLAGS) \
	  --output-split 5000 --output-split-cfuncs 1000 \
	  --top-module $(TOP) $(VERILATOR_PARAMS) -Mdir $(OBJ) \
	  $(SIM_RTL) $(DRIVER) $(DRIVER_FLAGS) $(COMMON_DRIVER_FLAGS)

verilate: $(SIM)
	@if [ "$(WAVE)" = y ]; then mkdir -p $(WAVE_DIR); else rm -rf $(WAVE_DIR); fi
	$(SIM) $(OPENACCEL_HOME) $(TRACE_ARG)

.PHONY: verilate
