# Shared Verilator build/run rules. The including backend declares TOP,
# BACKEND_NAME, BUILD, WAVE_DIR, DESIGN, SHAPE_KEY, RTL_PREREQUISITE,
# SIM_RTL, DRIVER, VERILATOR_PARAMS and DRIVER_FLAGS.
TRACE_MODE := $(if $(filter y,$(WAVE)),trace,notrace)
CACHE_DIR := $(BUILD)/verilated/$(BACKEND_NAME)/$(DESIGN)/$(SHAPE_KEY)/$(TRACE_MODE)
OBJ := $(CACHE_DIR)/obj
SIM := $(OBJ)/V$(TOP)
TRACE_FLAGS := $(if $(filter y,$(WAVE)),--trace,)
TRACE_ARG := $(if $(filter y,$(WAVE)),$(abspath $(WAVE_DIR)/$(TOP).vcd),)
VERILATOR_LINT_FLAGS ?= -Wall
COMMON_DRIVER_FLAGS ?= -CFLAGS "-std=c++17 -Wall -Wextra -Werror"

$(SIM): $(RTL_PREREQUISITE) $(DRIVER) Makefile $(OPENACCEL_HOME)/hw/common/verilator.mk
	verilator --lint-only $(VERILATOR_LINT_FLAGS) \
	  --top-module $(TOP) $(VERILATOR_PARAMS) $(SIM_RTL)
	@rm -rf $(CACHE_DIR)
	@mkdir -p $(OBJ)
	verilator --cc --exe --build $(TRACE_FLAGS) $(VERILATOR_LINT_FLAGS) \
	  --top-module $(TOP) $(VERILATOR_PARAMS) -Mdir $(OBJ) \
	  $(SIM_RTL) $(DRIVER) $(DRIVER_FLAGS) $(COMMON_DRIVER_FLAGS)

verilate: $(SIM)
	@if [ "$(WAVE)" = y ]; then mkdir -p $(WAVE_DIR); else rm -rf $(WAVE_DIR); fi
	$(SIM) $(OPENACCEL_HOME) $(TRACE_ARG)

.PHONY: verilate
