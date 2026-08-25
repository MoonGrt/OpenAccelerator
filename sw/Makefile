OPENACCEL_HOME ?= $(abspath ..)
-include $(OPENACCEL_HOME)/.config

PYTHON ?= python3
CXX ?= g++
AR ?= ar
BACKEND ?= auto
TOOL ?= $(if $(CONFIG_SBT),sbt,mill)
WAVE ?= $(CONFIG_WAVE)
NETWORK ?= $(OPENACCEL_HOME)/tests/cnn/LeNet5/network.json
PARAMS ?= $(OPENACCEL_HOME)/tests/cnn/LeNet5/params
INPUT ?=
OUTPUT ?=
WAVE_FILE ?=
NETWORK_ARRAY_M ?= $(if $(CONFIG_NETWORK_ARRAY_M),$(CONFIG_NETWORK_ARRAY_M),4)
NETWORK_ARRAY_N ?= $(if $(CONFIG_NETWORK_ARRAY_N),$(CONFIG_NETWORK_ARRAY_N),4)
NETWORK_ARRAY_MAX_K ?= $(if $(CONFIG_NETWORK_ARRAY_MAX_K),$(CONFIG_NETWORK_ARRAY_MAX_K),32)
IR_ABI_VERSION := 3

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

ifneq ($(filter $(HDL_BACKEND),verilog chisel spinal),$(HDL_BACKEND))
$(error Unsupported BACKEND=$(BACKEND))
endif
ifneq ($(filter $(TOOL),mill sbt),$(TOOL))
$(error Unsupported TOOL=$(TOOL); use mill or sbt)
endif

NETWORK_SHA := $(shell $(PYTHON) runtime/config.py $(NETWORK) --params $(PARAMS) --print-sha 2>/dev/null)
# Cache paths only need a compact identity.  The generated metadata and the
# runtime manifest check continue to carry and compare the complete SHA-256.
NETWORK_KEY := $(shell printf '%s' '$(NETWORK_SHA)' | cut -c 1-16)-a$(NETWORK_ARRAY_M)x$(NETWORK_ARRAY_N)k$(NETWORK_ARRAY_MAX_K)-ir$(IR_ABI_VERSION)
TRACE_MODE := $(if $(filter y,$(WAVE)),trace,notrace)
TRACE_VALUE := $(if $(filter y,$(WAVE)),1,0)
BUILD := build
META_DIR := $(BUILD)/generated/$(NETWORK_KEY)
META_HEADER := $(META_DIR)/network_metadata.h
NETWORK_IR := $(META_DIR)/network_ir.json
RTL_STAMP := $(META_DIR)/.$(HDL_BACKEND)-$(TOOL)-layout3.rtl
RTL_DIR := $(OPENACCEL_HOME)/hw/build/rtl/$(HDL_BACKEND)/network/$(TOOL)/$(NETWORK_KEY)
RTL_FILELIST := $(META_DIR)/$(HDL_BACKEND).f
LIB_DIR := $(BUILD)/lib/$(HDL_BACKEND)/$(TOOL)/$(NETWORK_KEY)/$(TRACE_MODE)
OBJ := $(LIB_DIR)/obj
LIB := $(LIB_DIR)/libopenaccel.a
BIN_DIR := $(BUILD)/bin/$(HDL_BACKEND)/$(TOOL)/$(NETWORK_KEY)/$(TRACE_MODE)
LAUNCH := $(BIN_DIR)/openaccel-launch
VERILATOR_ROOT := $(shell verilator --getenv VERILATOR_ROOT)
VERILATOR_INCLUDE := $(VERILATOR_ROOT)/include
TRACE_FLAGS := $(if $(filter y,$(WAVE)),--trace,)
TRACE_OBJECT := $(if $(filter y,$(WAVE)),$(OBJ)/verilated_vcd_c.o,)
BACKEND_SOURCES := $(shell find $(OPENACCEL_HOME)/hw/$(HDL_BACKEND) -type f \
  \( -name '*.sv' -o -name '*.scala' -o -name '*.py' -o -name 'Makefile' -o -name 'build.sbt' -o -name 'build.mill' \) \
  -not -path '*/out/*' -not -path '*/target/*' -not -path '*/build/*' | sort)

ifeq ($(filter clean clean-all,$(MAKECMDGOALS)),)
ifeq ($(strip $(NETWORK_SHA)),)
$(error Network configuration or trained parameters are missing/invalid; run the test preflight for details)
endif
endif

.DEFAULT_GOAL := build

preflight:
	$(PYTHON) runtime/config.py $(NETWORK) --params $(PARAMS)

$(META_HEADER): $(NETWORK) runtime/config.py runtime/ir.py runtime/generate.py Makefile
	@mkdir -p $(META_DIR)
	$(PYTHON) runtime/generate.py --network $(NETWORK) --output $(META_DIR) --array-m $(NETWORK_ARRAY_M) --array-n $(NETWORK_ARRAY_N) --array-max-k $(NETWORK_ARRAY_MAX_K)

$(RTL_STAMP): $(META_HEADER) $(BACKEND_SOURCES)
	@rm -rf $(RTL_DIR)
	$(MAKE) -C $(OPENACCEL_HOME)/hw/$(HDL_BACKEND) DESIGN=network \
	  NETWORK_HASH=$(NETWORK_KEY) NETWORK_IR=$(abspath $(NETWORK_IR)) TOOL=$(TOOL) WAVE=$(WAVE) \
	  NETWORK_ARRAY_M=$(NETWORK_ARRAY_M) NETWORK_ARRAY_N=$(NETWORK_ARRAY_N) \
	  NETWORK_ARRAY_MAX_K=$(NETWORK_ARRAY_MAX_K) rtl
	@find $(RTL_DIR) -type f \( -name '*.sv' -o -name '*.v' \) -print | sort > $(RTL_FILELIST)
	@test -s $(RTL_FILELIST)
	@touch $@

rtl: preflight $(RTL_STAMP)

$(LIB): $(RTL_STAMP) runtime/runtime.cpp include/openaccel/runtime.h Makefile
	@rm -rf $(LIB_DIR)
	@mkdir -p $(OBJ)
	verilator --lint-only -Wall -Wno-fatal -Wno-UNUSED --top-module OpenAccelNetwork -f $(RTL_FILELIST)
	verilator --cc $(TRACE_FLAGS) -Wall -Wno-fatal -Wno-UNUSED \
	  --top-module OpenAccelNetwork -Mdir $(OBJ) -f $(RTL_FILELIST)
	$(MAKE) -C $(OBJ) -f VOpenAccelNetwork.mk VOpenAccelNetwork__ALL.a
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror -DVM_TRACE=$(TRACE_VALUE) \
	  -Iinclude -I$(META_DIR) -I$(OBJ) -isystem $(VERILATOR_INCLUDE) -isystem $(VERILATOR_INCLUDE)/vltstd \
	  -c runtime/runtime.cpp -o $(OBJ)/runtime.o
	$(CXX) -std=c++17 -O2 -DVM_TRACE=$(TRACE_VALUE) -I$(VERILATOR_INCLUDE) \
	  -I$(VERILATOR_INCLUDE)/vltstd -c $(VERILATOR_INCLUDE)/verilated.cpp -o $(OBJ)/verilated.o
	@if [ "$(WAVE)" = y ]; then \
	  $(CXX) -std=c++17 -O2 -DVM_TRACE=1 -I$(VERILATOR_INCLUDE) -I$(VERILATOR_INCLUDE)/vltstd \
	    -c $(VERILATOR_INCLUDE)/verilated_vcd_c.cpp -o $(OBJ)/verilated_vcd_c.o; \
	fi
	$(AR) rcs $@ $(OBJ)/VOpenAccelNetwork__ALL.o $(OBJ)/runtime.o \
	  $(OBJ)/verilated.o $(TRACE_OBJECT)

library: preflight $(LIB)

$(LAUNCH): launch.cpp include/openaccel/runtime.h $(LIB) Makefile
	@mkdir -p $(BIN_DIR)
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude launch.cpp $(LIB) -pthread -o $@

build: preflight $(LAUNCH)

run: build
	@test -n "$(INPUT)" || { echo "INPUT is required" >&2; exit 2; }
	@test -n "$(OUTPUT)" || { echo "OUTPUT is required" >&2; exit 2; }
	@mkdir -p $(dir $(OUTPUT)) $(if $(WAVE_FILE),$(dir $(WAVE_FILE)))
	$(LAUNCH) --network $(NETWORK) --params $(PARAMS) --input $(INPUT) --output $(OUTPUT) \
	  $(if $(WAVE_FILE),--wave $(WAVE_FILE))

print-library:
	@echo $(abspath $(LIB))

print-launch:
	@echo $(abspath $(LAUNCH))

clean:
	rm -rf $(BUILD) framework/__pycache__

clean-all: clean

.PHONY: preflight rtl library build run print-library print-launch clean clean-all
