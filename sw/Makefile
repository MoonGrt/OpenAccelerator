OPENACCEL_HOME ?= $(abspath ..)
-include $(OPENACCEL_HOME)/.config

PYTHON ?= python3
CXX ?= g++
AR ?= ar
BUILD_JOBS := $(shell nproc)
# Reuse an inherited GNU make jobserver. Direct `make -C sw` invocations have
# no jobserver, so their Verilator sub-build receives the local CPU count.
PARALLEL_SUBMAKE = $(if $(findstring jobserver,$(MAKEFLAGS)),,-j$(BUILD_JOBS))
BACKEND ?= auto
TOOL ?= $(if $(CONFIG_SBT),sbt,mill)
WAVE ?= $(CONFIG_WAVE)
NETWORK_KIND ?= auto
NETWORK_MAPPING ?= auto
NETWORK ?= $(OPENACCEL_HOME)/tests/cnn/LeNet5/network.json
PARAMS ?= $(OPENACCEL_HOME)/tests/cnn/LeNet5/params
INPUT ?=
OUTPUT ?=
WAVE_FILE ?=
NETWORK_ARRAY_M ?= $(if $(CONFIG_NETWORK_ARRAY_M),$(CONFIG_NETWORK_ARRAY_M),4)
NETWORK_ARRAY_N ?= $(if $(CONFIG_NETWORK_ARRAY_N),$(CONFIG_NETWORK_ARRAY_N),4)
NETWORK_ARRAY_MAX_K ?= $(if $(CONFIG_NETWORK_ARRAY_MAX_K),$(CONFIG_NETWORK_ARRAY_MAX_K),32)
NETWORK_CONV_MAC_LANES ?= $(if $(CONFIG_NETWORK_CONV_MAC_LANES),$(CONFIG_NETWORK_CONV_MAC_LANES),1)
NETWORK_DEPTHWISE_CHANNEL_LANES ?= $(if $(CONFIG_NETWORK_DEPTHWISE_CHANNEL_LANES),$(CONFIG_NETWORK_DEPTHWISE_CHANNEL_LANES),1)
NETWORK_ACTIVATION_BANKS ?= $(if $(CONFIG_NETWORK_ACTIVATION_BANKS),$(CONFIG_NETWORK_ACTIVATION_BANKS),4)
NETWORK_PARAMETER_BANKS ?= $(if $(CONFIG_NETWORK_PARAMETER_BANKS),$(CONFIG_NETWORK_PARAMETER_BANKS),4)
IR_ABI_VERSION := 10
OPCODE_ABI_VERSION := 7
STRUCTURE_ABI_VERSION := 9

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
ifneq ($(filter $(NETWORK_ACTIVATION_BANKS),1 2 4 8),$(NETWORK_ACTIVATION_BANKS))
$(error NETWORK_ACTIVATION_BANKS must be 1, 2, 4, or 8)
endif
ifneq ($(filter $(NETWORK_PARAMETER_BANKS),1 2 4 8),$(NETWORK_PARAMETER_BANKS))
$(error NETWORK_PARAMETER_BANKS must be 1, 2, 4, or 8)
endif
ifneq ($(filter $(NETWORK_CONV_MAC_LANES),1 2 4 8),$(NETWORK_CONV_MAC_LANES))
$(error NETWORK_CONV_MAC_LANES must be 1, 2, 4, or 8)
endif
ifneq ($(filter $(NETWORK_DEPTHWISE_CHANNEL_LANES),1 2 4 8),$(NETWORK_DEPTHWISE_CHANNEL_LANES))
$(error NETWORK_DEPTHWISE_CHANNEL_LANES must be 1, 2, 4, or 8)
endif

ifeq ($(NETWORK_KIND),auto)
  NETWORK_KIND := $(if $(findstring /tests/transformer/,$(abspath $(NETWORK))),transformer,cnn)
endif
ifneq ($(filter $(NETWORK_KIND),cnn transformer),$(NETWORK_KIND))
$(error Unsupported NETWORK_KIND=$(NETWORK_KIND); use cnn or transformer)
endif
ifeq ($(NETWORK_KIND),transformer)
  ifneq ($(filter $(NETWORK_MAPPING),auto generic),$(NETWORK_MAPPING))
$(error Transformer networks require NETWORK_MAPPING=generic or auto)
  endif
  NETWORK_IMPL := generic
else
  ifeq ($(NETWORK_MAPPING),auto)
    ifeq ($(CONFIG_NETWORK_MAPPING_SHARED),y)
      NETWORK_IMPL := shared
    else
      NETWORK_IMPL := structural
    endif
  else
    NETWORK_IMPL := $(NETWORK_MAPPING)
  endif
  ifneq ($(filter $(NETWORK_IMPL),structural shared),$(NETWORK_IMPL))
$(error CNN networks require NETWORK_MAPPING=structural, shared, or auto)
  endif
endif

# Depthwise channel parallelism belongs to the CNN structure mapper.  Keep the
# generic Transformer cache stable when a caller changes this CNN-only knob.
NETWORK_DEPTHWISE_CHANNEL_LANES_EFFECTIVE := $(if $(filter cnn,$(NETWORK_KIND)),$(NETWORK_DEPTHWISE_CHANNEL_LANES),1)

NETWORK_SHA := $(shell $(PYTHON) runtime/config.py $(NETWORK) --params $(PARAMS) --print-sha 2>/dev/null)
# Cache paths only need a compact identity.  The generated metadata and the
# runtime manifest check continue to carry and compare the complete SHA-256.
NETWORK_KEY := $(shell printf '%s' '$(NETWORK_SHA)' | cut -c 1-16)-$(NETWORK_IMPL)-a$(NETWORK_ARRAY_M)x$(NETWORK_ARRAY_N)k$(NETWORK_ARRAY_MAX_K)-c$(NETWORK_CONV_MAC_LANES)d$(NETWORK_DEPTHWISE_CHANNEL_LANES_EFFECTIVE)-b$(NETWORK_ACTIVATION_BANKS)p$(NETWORK_PARAMETER_BANKS)-ir$(IR_ABI_VERSION)-op$(OPCODE_ABI_VERSION)$(if $(filter structural shared,$(NETWORK_IMPL)),-map$(STRUCTURE_ABI_VERSION),)
TRACE_MODE := $(if $(filter y,$(WAVE)),trace,notrace)
TRACE_VALUE := $(if $(filter y,$(WAVE)),1,0)
BUILD := build
META_DIR := $(BUILD)/generated/$(NETWORK_KEY)
META_HEADER := $(META_DIR)/network_metadata.h
NETWORK_IR := $(META_DIR)/network_ir.json
RTL_STAMP := $(META_DIR)/.$(HDL_BACKEND)-$(TOOL)-layout3.rtl
HIERARCHY_STAMP := $(META_DIR)/.$(HDL_BACKEND)-$(TOOL)-mapping-hierarchy
RTL_READY := $(if $(filter cnn,$(NETWORK_KIND)),$(HIERARCHY_STAMP),$(RTL_STAMP))
RTL_DIR := $(OPENACCEL_HOME)/hw/build/rtl/$(HDL_BACKEND)/network-$(NETWORK_IMPL)/$(TOOL)/$(NETWORK_KEY)
RTL_FILELIST := $(META_DIR)/$(HDL_BACKEND).f
MAPPING_CHECKER := $(OPENACCEL_HOME)/scripts/check_mapping_hierarchy.py
VERILATOR_ROOT := $(shell verilator --getenv VERILATOR_ROOT)
VERILATOR_INCLUDE := $(VERILATOR_ROOT)/include
VERILATOR_VERSION := $(word 2,$(shell verilator --version 2>/dev/null))
VERILATOR_MAJOR := $(word 1,$(subst ., ,$(VERILATOR_VERSION)))
VERILATOR_CACHE_KEY := v$(subst .,_,$(VERILATOR_VERSION))
LIB_DIR := $(BUILD)/lib/$(HDL_BACKEND)/$(TOOL)/$(NETWORK_KEY)/$(TRACE_MODE)/$(VERILATOR_CACHE_KEY)
OBJ := $(LIB_DIR)/obj
LIB := $(LIB_DIR)/libopenaccel.a
BIN_DIR := $(BUILD)/bin/$(HDL_BACKEND)/$(TOOL)/$(NETWORK_KEY)/$(TRACE_MODE)/$(VERILATOR_CACHE_KEY)
LAUNCH := $(BIN_DIR)/openaccel-launch
TRACE_FLAGS := $(if $(filter y,$(WAVE)),--trace,)
TOP_PARAMETERS := $(if $(filter verilog,$(HDL_BACKEND)),-GACTIVATION_BANKS=$(NETWORK_ACTIVATION_BANKS) -GPARAMETER_BANKS=$(NETWORK_PARAMETER_BANKS),)
ifeq ($(HDL_BACKEND),chisel)
# CIRCT aggregates modules, widens arithmetic before explicit truncation, and
# emits empty connections for the deliberately disabled systolic boundaries.
# Keep these generated-code exemptions local to the Chisel backend.
VERILATOR_WARNINGS := -Wall -Wno-DECLFILENAME -Wno-WIDTH -Wno-UNUSED -Wno-PINCONNECTEMPTY
else ifeq ($(HDL_BACKEND),spinal)
# SpinalHDL retains widened intermediates and enum debug strings in generated
# RTL. Every warning outside these generated-code classes remains fatal.
VERILATOR_WARNINGS := -Wall -Wno-WIDTH -Wno-UNUSED
else
VERILATOR_WARNINGS := -Wall
endif
TRACE_OBJECT := $(if $(filter y,$(WAVE)),$(OBJ)/verilated_vcd_c.o,)
VERILATED_MAKE := $(OBJ)/VOpenAccelNetwork.mk
VERILATED_ARCHIVE := $(OBJ)/VOpenAccelNetwork__ALL.a
RUNTIME_OBJECT := $(OBJ)/runtime.o
VERILATED_OBJECT := $(OBJ)/verilated.o
# Verilator 5 moved VlThreadPool out of verilated.cpp. Verilator 4 ships the
# same source file, but it may only be compiled for explicitly threaded models.
VERILATED_THREADS_OBJECT := $(if $(filter-out 0 1 2 3 4,$(VERILATOR_MAJOR)),$(OBJ)/verilated_threads.o,)
BACKEND_BUILD_SOURCES := $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/Makefile
ifeq ($(HDL_BACKEND),verilog)
  BACKEND_SOURCES := $(BACKEND_BUILD_SOURCES) \
    $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/accel/OpenAccelOpcodePkg.sv \
    $(wildcard $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/compute/array/*.sv) \
    $(if $(filter generic,$(NETWORK_IMPL)),\
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/accel/ExecutionCounter.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/accel/NetworkDispatcher.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/accel/OpenAccelNetwork.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/memory/ParameterStore.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/memory/local/MatrixAddressGenerator.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/memory/local/ReductionAddressGenerator.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/memory/local/SpatialWindowAddressGenerator.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/memory/local/TensorArena.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/memory/local/TensorCoordinateDecoder.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/memory/local/TensorTransformAddressGenerator.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/memory/local/BroadcastAddressGenerator.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/operators/activation/ActivationNode.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/operators/cnn/ConvNode.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/operators/cnn/PoolNode.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/operators/normalization/NormalizationNode.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/operators/normalization/SoftmaxNode.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/operators/reduction/ArgMax.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/operators/reduction/ReductionNode.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/operators/tensor/TensorNode.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/operators/transformer/EmbeddingNode.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/operators/transformer/GatherNode.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/operators/transformer/RotaryNode.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/compute/primitive/PerChannelRequantize.sv \
      $(OPENACCEL_HOME)/hw/verilog/scripts/emit_network.py,\
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/accel/OpenAccelCnnNode.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/memory/ParameterStore.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/operators/activation/ActivationNode.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/operators/cnn/ConvNode.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/operators/cnn/DepthwiseChannelEngine.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/operators/cnn/LinearNode.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/operators/cnn/PoolNode.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/operators/normalization/NormalizationNode.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/operators/normalization/SoftmaxNode.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/operators/reduction/ArgMax.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/operators/reduction/ReductionNode.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/operators/tensor/TensorNode.sv \
      $(OPENACCEL_HOME)/hw/verilog/src/main/systemverilog/compute/primitive/PerChannelRequantize.sv \
      $(OPENACCEL_HOME)/hw/verilog/scripts/emit_cnn.py)
else
  BACKEND_SOURCES := $(BACKEND_BUILD_SOURCES) \
    $(OPENACCEL_HOME)/hw/common/scala-backend.mk \
    $(if $(filter sbt,$(TOOL)),\
      $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/build.sbt \
      $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/project/build.properties,\
      $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/build.mill) \
    $(wildcard $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/accel/Network*.scala) \
    $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/accel/ExecutionCounter.scala \
    $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/accel/OpenAccelNetwork.scala \
    $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/compute/array/MatMulEngine.scala \
    $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/compute/array/SystolicArray.scala \
    $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/compute/primitive/PerChannelRequantize.scala \
    $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/memory/ParameterStore.scala \
    $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/memory/local/MatrixAddressGenerator.scala \
    $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/memory/local/TensorArena.scala \
    $(if $(filter generic,$(NETWORK_IMPL)),\
      $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/memory/local/ReductionAddressGenerator.scala \
      $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/memory/local/SpatialWindowAddressGenerator.scala \
      $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/memory/local/TensorCoordinateDecoder.scala \
      $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/memory/local/TensorTransformAddressGenerator.scala \
      $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/memory/local/BroadcastAddressGenerator.scala) \
    $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/operators/activation/ActivationNode.scala \
    $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/operators/cnn/ConvNode.scala \
    $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/operators/cnn/DepthwiseChannelEngine.scala \
    $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/operators/cnn/LinearNode.scala \
    $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/operators/cnn/PoolNode.scala \
    $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/operators/matrix/MatMulNode.scala \
    $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/operators/normalization/NormalizationNode.scala \
    $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/operators/normalization/SoftmaxNode.scala \
    $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/operators/reduction/ArgMax.scala \
    $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/operators/reduction/ReductionNode.scala \
    $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/operators/tensor/TensorNode.scala \
    $(if $(filter generic,$(NETWORK_IMPL)),\
      $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/operators/transformer/EmbeddingNode.scala \
      $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/operators/transformer/GatherNode.scala \
      $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/operators/transformer/RotaryNode.scala) \
    $(if $(filter structural shared,$(NETWORK_IMPL)),\
      $(wildcard $(OPENACCEL_HOME)/hw/$(HDL_BACKEND)/src/main/scala/accel/Cnn*.scala))
endif

ifeq ($(filter clean clean-all,$(MAKECMDGOALS)),)
ifeq ($(strip $(NETWORK_SHA)),)
$(error Network configuration or trained parameters are missing/invalid; run the test preflight for details)
endif
endif

.DEFAULT_GOAL := build

preflight:
	$(PYTHON) runtime/config.py $(NETWORK) --params $(PARAMS)

$(META_HEADER): $(NETWORK) runtime/config.py runtime/ir.py runtime/json_schema.py runtime/opcodes.py \
  runtime/opcodes.json runtime/structure.py runtime/generate.py \
  runtime/schema/network-v2.schema.json runtime/schema/opcodes.schema.json
	@mkdir -p $(META_DIR)
	$(PYTHON) runtime/generate.py --network $(NETWORK) --output $(META_DIR) --array-m $(NETWORK_ARRAY_M) --array-n $(NETWORK_ARRAY_N) --array-max-k $(NETWORK_ARRAY_MAX_K) --conv-mac-lanes $(NETWORK_CONV_MAC_LANES) --depthwise-channel-lanes $(NETWORK_DEPTHWISE_CHANNEL_LANES_EFFECTIVE) --activation-banks $(NETWORK_ACTIVATION_BANKS) --parameter-banks $(NETWORK_PARAMETER_BANKS) --mapping $(NETWORK_IMPL) --network-kind $(NETWORK_KIND)

$(RTL_STAMP): $(META_HEADER) $(BACKEND_SOURCES)
	@rm -rf $(RTL_DIR)
	$(MAKE) -C $(OPENACCEL_HOME)/hw/$(HDL_BACKEND) DESIGN=network-$(NETWORK_IMPL) \
	  NETWORK_HASH=$(NETWORK_KEY) NETWORK_IR=$(abspath $(NETWORK_IR)) TOOL=$(TOOL) WAVE=$(WAVE) \
	  NETWORK_ARRAY_M=$(NETWORK_ARRAY_M) NETWORK_ARRAY_N=$(NETWORK_ARRAY_N) \
	  NETWORK_ARRAY_MAX_K=$(NETWORK_ARRAY_MAX_K) \
	  NETWORK_CONV_MAC_LANES=$(NETWORK_CONV_MAC_LANES) \
	  NETWORK_DEPTHWISE_CHANNEL_LANES=$(NETWORK_DEPTHWISE_CHANNEL_LANES_EFFECTIVE) \
	  NETWORK_ACTIVATION_BANKS=$(NETWORK_ACTIVATION_BANKS) \
	  NETWORK_PARAMETER_BANKS=$(NETWORK_PARAMETER_BANKS) rtl
	@find $(RTL_DIR) -type f \( -name '*.sv' -o -name '*.v' \) -print | \
	  awk '{ priority = /Pkg\.sv$$/ ? 0 : 1; print priority " " $$0 }' | \
	  sort | cut -d' ' -f2- > $(RTL_FILELIST)
	@test -s $(RTL_FILELIST)
	@touch $@

$(HIERARCHY_STAMP): $(RTL_STAMP) $(MAPPING_CHECKER)
	$(PYTHON) $(MAPPING_CHECKER) --backend $(HDL_BACKEND) \
	  --structure $(META_DIR)/network_structure.json --ir $(NETWORK_IR) \
	  --rtl-dir $(RTL_DIR)
	@touch $@

rtl: preflight $(RTL_READY)

$(VERILATED_MAKE): $(RTL_STAMP) Makefile | $(if $(filter cnn,$(NETWORK_KIND)),$(HIERARCHY_STAMP))
	@rm -rf $(OBJ)
	@mkdir -p $(OBJ)
	verilator --cc $(TRACE_FLAGS) $(VERILATOR_WARNINGS) $(TOP_PARAMETERS) \
	  --output-split 5000 --output-split-cfuncs 1000 \
	  --top-module OpenAccelNetwork -Mdir $(OBJ) -f $(RTL_FILELIST)
	@test -s $@

$(VERILATED_ARCHIVE): $(VERILATED_MAKE)
	$(MAKE) $(PARALLEL_SUBMAKE) -C $(OBJ) -f VOpenAccelNetwork.mk \
	  OPT_FAST=-O3 OPT_SLOW=-O1 VOpenAccelNetwork__ALL.a

$(RUNTIME_OBJECT): runtime/runtime.cpp include/openaccel/runtime.h $(META_HEADER) $(VERILATED_MAKE)
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror -DVM_TRACE=$(TRACE_VALUE) \
	  -Iinclude -I$(META_DIR) -I$(OBJ) -isystem $(VERILATOR_INCLUDE) -isystem $(VERILATOR_INCLUDE)/vltstd \
	  -c runtime/runtime.cpp -o $@

$(VERILATED_OBJECT): $(VERILATOR_INCLUDE)/verilated.cpp $(VERILATED_MAKE)
	$(CXX) -std=c++17 -O2 -DVM_TRACE=$(TRACE_VALUE) -I$(VERILATOR_INCLUDE) \
	  -I$(VERILATOR_INCLUDE)/vltstd -c $(VERILATOR_INCLUDE)/verilated.cpp -o $@

ifneq ($(VERILATED_THREADS_OBJECT),)
$(VERILATED_THREADS_OBJECT): $(VERILATOR_INCLUDE)/verilated_threads.cpp $(VERILATED_MAKE)
	$(CXX) -std=c++17 -O2 -DVM_TRACE=$(TRACE_VALUE) -I$(VERILATOR_INCLUDE) \
	  -I$(VERILATOR_INCLUDE)/vltstd -c $(VERILATOR_INCLUDE)/verilated_threads.cpp -o $@
endif

ifeq ($(WAVE),y)
$(TRACE_OBJECT): $(VERILATOR_INCLUDE)/verilated_vcd_c.cpp $(VERILATED_MAKE)
	$(CXX) -std=c++17 -O2 -DVM_TRACE=1 -I$(VERILATOR_INCLUDE) -I$(VERILATOR_INCLUDE)/vltstd \
	  -c $(VERILATOR_INCLUDE)/verilated_vcd_c.cpp -o $@
endif

$(LIB): $(VERILATED_ARCHIVE) $(RUNTIME_OBJECT) $(VERILATED_OBJECT) \
  $(VERILATED_THREADS_OBJECT) $(TRACE_OBJECT)
	@mkdir -p $(dir $@)
	@rm -f $@
	$(AR) rcs $@ $(OBJ)/VOpenAccelNetwork*.o $(RUNTIME_OBJECT) \
	  $(VERILATED_OBJECT) $(VERILATED_THREADS_OBJECT) $(TRACE_OBJECT)

library: preflight $(LIB)

$(LAUNCH): launch.cpp include/openaccel/runtime.h $(LIB)
	@mkdir -p $(BIN_DIR)
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude launch.cpp $(LIB) -pthread -o $@

build: preflight $(LAUNCH)

run: build
	@test -n "$(INPUT)" || { echo "INPUT is required" >&2; exit 2; }
	@test -n "$(OUTPUT)" || { echo "OUTPUT is required" >&2; exit 2; }
	@mkdir -p $(dir $(OUTPUT)) $(if $(WAVE_FILE),$(dir $(WAVE_FILE)))
	$(LAUNCH) --network $(NETWORK) --params $(PARAMS) --input $(INPUT) --output $(OUTPUT) \
	  $(if $(WAVE_FILE),--wave $(WAVE_FILE)) $(EXTRA_RUN_ARGS)

print-library:
	@echo $(abspath $(LIB))

print-launch:
	@echo $(abspath $(LAUNCH))

clean:
	rm -rf $(BUILD) framework/__pycache__

clean-all: clean

.PHONY: preflight rtl library build run print-library print-launch clean clean-all
