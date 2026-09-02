# Common Chisel/Spinal build graph. The including backend only declares its
# name, Mill module, generator entry points, RTL extension and lint policy.
OPENACCEL_HOME ?= $(abspath ../..)
-include $(OPENACCEL_HOME)/.config

TOOL ?= mill
WAVE ?= $(CONFIG_WAVE)
DESIGN ?= systolic-array
ARRAY_TILE_M ?= 4
ARRAY_TILE_N ?= 4
ARRAY_GRID_M ?= 2
ARRAY_GRID_N ?= 2
ARRAY_MAX_K ?= 32
BUILD := ../build
RTL_ROOT := $(BUILD)/rtl/$(BACKEND_NAME)
WAVE_DIR := $(BUILD)/wave/$(BACKEND_NAME)
NETWORK_HASH ?=
NETWORK_IR ?=
NETWORK_ARRAY_M ?= 4
NETWORK_ARRAY_N ?= 4
NETWORK_ARRAY_MAX_K ?= 32
NETWORK_WEIGHT_WIDTH ?= 8
NETWORK_CONV_MAC_LANES ?= 1
NETWORK_DEPTHWISE_CHANNEL_LANES ?= 1
NETWORK_ACTIVATION_BANKS ?= 4
NETWORK_PARAMETER_BANKS ?= 4
COMPONENT ?= DotProduct
COMPONENT_DATA_WIDTH ?= 8
COMPONENT_ACC_WIDTH ?= 32

ifeq ($(DESIGN),systolic-array)
TOP := TiledSystolicArray
GENERATOR := $(SYSTOLIC_GENERATOR)
DRIVER := $(OPENACCEL_HOME)/hw/common/tests/systolic_array/systolic_array_main.cpp
SHAPE_KEY := tm$(ARRAY_TILE_M)tn$(ARRAY_TILE_N)gm$(ARRAY_GRID_M)gn$(ARRAY_GRID_N)k$(ARRAY_MAX_K)
GENERATOR_ARGS := $(ARRAY_TILE_M) $(ARRAY_TILE_N) $(ARRAY_GRID_M) $(ARRAY_GRID_N) $(ARRAY_MAX_K)
DRIVER_FLAGS := -CFLAGS "-DARRAY_TILE_M=$(ARRAY_TILE_M) -DARRAY_TILE_N=$(ARRAY_TILE_N) -DARRAY_GRID_M=$(ARRAY_GRID_M) -DARRAY_GRID_N=$(ARRAY_GRID_N) -DARRAY_MAX_K=$(ARRAY_MAX_K)"
SCALA_SOURCES := src/main/scala/accel/TiledSystolicArray.scala \
  src/main/scala/compute/array/SystolicArray.scala
else ifeq ($(DESIGN),network-generic)
ifeq ($(strip $(NETWORK_HASH)),)
$(error NETWORK_HASH is required for DESIGN=network-generic)
endif
ifeq ($(strip $(NETWORK_IR)),)
$(error NETWORK_IR is required for DESIGN=network-generic)
endif
TOP := OpenAccelNetwork
GENERATOR := $(NETWORK_GENERATOR)
DRIVER :=
SHAPE_KEY := $(TOOL)/$(NETWORK_HASH)
GENERATOR_ARGS := $(abspath $(NETWORK_IR)) $(CURDIR) $(NETWORK_ARRAY_M) $(NETWORK_ARRAY_N) $(NETWORK_ARRAY_MAX_K) $(NETWORK_ACTIVATION_BANKS) $(NETWORK_PARAMETER_BANKS)
DRIVER_FLAGS :=
SCALA_SOURCES := src/main/scala/accel/OpenAccelNetwork.scala \
  src/main/scala/accel/ExecutionCounter.scala \
  src/main/scala/accel/NetworkDispatcher.scala \
  src/main/scala/accel/NetworkInterface.scala \
  src/main/scala/accel/NetworkIr.scala \
  src/main/scala/accel/NetworkOpcode.scala \
  src/main/scala/accel/NetworkState.scala \
  src/main/scala/memory/ParameterStore.scala \
  src/main/scala/memory/local/MatrixAddressGenerator.scala \
  src/main/scala/memory/local/ReductionAddressGenerator.scala \
  src/main/scala/memory/local/SpatialWindowAddressGenerator.scala \
  src/main/scala/memory/local/TensorArena.scala \
  src/main/scala/memory/local/TensorCoordinateDecoder.scala \
  src/main/scala/memory/local/TensorTransformAddressGenerator.scala \
  src/main/scala/memory/local/BroadcastAddressGenerator.scala \
  src/main/scala/operators/activation/ActivationNode.scala \
  src/main/scala/operators/cnn/ConvNode.scala \
  src/main/scala/operators/cnn/LinearNode.scala \
  src/main/scala/operators/cnn/PoolNode.scala \
  src/main/scala/operators/matrix/MatMulNode.scala \
  src/main/scala/operators/normalization/NormalizationNode.scala \
  src/main/scala/operators/normalization/SoftmaxNode.scala \
  src/main/scala/operators/reduction/ArgMax.scala \
  src/main/scala/operators/reduction/ReductionNode.scala \
  src/main/scala/operators/tensor/TensorNode.scala \
  src/main/scala/operators/transformer/EmbeddingNode.scala \
  src/main/scala/operators/transformer/RotaryNode.scala
else ifneq ($(filter $(DESIGN),network-structural network-shared),)
ifeq ($(strip $(NETWORK_HASH)),)
$(error NETWORK_HASH is required for $(DESIGN))
endif
ifeq ($(strip $(NETWORK_IR)),)
$(error NETWORK_IR is required for $(DESIGN))
endif
TOP := OpenAccelNetwork
GENERATOR := $(CNN_GENERATOR)
DRIVER :=
SHAPE_KEY := $(TOOL)/$(NETWORK_HASH)
CNN_MAPPING := $(patsubst network-%,%,$(DESIGN))
GENERATOR_ARGS := $(abspath $(NETWORK_IR)) $(CURDIR) $(CNN_MAPPING) \
  $(NETWORK_ARRAY_M) $(NETWORK_ARRAY_N) $(NETWORK_ARRAY_MAX_K) \
  $(NETWORK_ACTIVATION_BANKS) $(NETWORK_PARAMETER_BANKS) $(NETWORK_CONV_MAC_LANES) \
  $(NETWORK_DEPTHWISE_CHANNEL_LANES)
DRIVER_FLAGS :=
SCALA_SOURCES := src/main/scala/accel/CnnStructureGenerator.scala \
  src/main/scala/accel/CnnStructure.scala \
  src/main/scala/accel/CnnMappedNetwork.scala \
  src/main/scala/accel/CnnNodeEngine.scala \
  src/main/scala/accel/OpenAccelNetwork.scala \
  src/main/scala/accel/NetworkInterface.scala \
  src/main/scala/accel/NetworkIr.scala \
  src/main/scala/accel/NetworkOpcode.scala \
  src/main/scala/accel/NetworkState.scala \
  src/main/scala/memory/ParameterStore.scala \
  src/main/scala/memory/local/TensorArena.scala \
  src/main/scala/operators/activation/ActivationNode.scala \
  src/main/scala/operators/cnn/ConvNode.scala \
  src/main/scala/operators/cnn/DepthwiseChannelEngine.scala \
  src/main/scala/operators/cnn/LinearNode.scala \
  src/main/scala/operators/cnn/PoolNode.scala \
  src/main/scala/operators/normalization/NormalizationNode.scala \
  src/main/scala/operators/normalization/SoftmaxNode.scala \
  src/main/scala/operators/reduction/ArgMax.scala \
  src/main/scala/operators/reduction/ReductionNode.scala \
  src/main/scala/operators/tensor/TensorNode.scala
else ifeq ($(DESIGN),matmul-engine)
TOP := MatMulEngine
GENERATOR := $(MATMUL_GENERATOR)
DRIVER := $(OPENACCEL_HOME)/hw/common/tests/matmul_engine/matmul_engine_main.cpp
SHAPE_KEY := m$(NETWORK_ARRAY_M)n$(NETWORK_ARRAY_N)k$(NETWORK_ARRAY_MAX_K)w$(NETWORK_WEIGHT_WIDTH)
GENERATOR_ARGS := $(NETWORK_ARRAY_M) $(NETWORK_ARRAY_N) $(NETWORK_ARRAY_MAX_K) $(NETWORK_WEIGHT_WIDTH)
DRIVER_FLAGS := -CFLAGS "-DNETWORK_ARRAY_M=$(NETWORK_ARRAY_M) -DNETWORK_ARRAY_N=$(NETWORK_ARRAY_N) -DNETWORK_ARRAY_MAX_K=$(NETWORK_ARRAY_MAX_K) -DNETWORK_WEIGHT_WIDTH=$(NETWORK_WEIGHT_WIDTH)"
SCALA_SOURCES := src/main/scala/compute/array/MatMulEngine.scala \
  src/main/scala/compute/array/SystolicArray.scala
else ifeq ($(DESIGN),operators)
TOP := OperatorTestTop
GENERATOR := $(OPERATOR_GENERATOR)
DRIVER := $(OPENACCEL_HOME)/hw/common/tests/operators/operators_main.cpp \
  $(OPENACCEL_HOME)/hw/common/tests/operators/operator_tests.cpp
SHAPE_KEY := fixed
GENERATOR_ARGS :=
DRIVER_FLAGS :=
SCALA_SOURCES := $(shell find src/main/scala/compute src/main/scala/memory \
  src/main/scala/operators -type f -name '*.scala' | sort)
else ifeq ($(DESIGN),component)
TOP := $(COMPONENT)
GENERATOR := $(COMPONENT_GENERATOR)
DRIVER :=
SHAPE_KEY := $(COMPONENT)-d$(COMPONENT_DATA_WIDTH)-a$(COMPONENT_ACC_WIDTH)
GENERATOR_ARGS := $(COMPONENT) $(COMPONENT_DATA_WIDTH) $(COMPONENT_ACC_WIDTH)
DRIVER_FLAGS :=
SCALA_SOURCES := $(shell find src/main/scala/compute src/main/scala/memory \
  src/main/scala/operators -type f -name '*.scala' | sort)
else
$(error Unsupported DESIGN=$(DESIGN); use systolic-array, network-generic, network-structural, network-shared, matmul-engine, or operators)
endif

RTL_DIR := $(RTL_ROOT)/$(DESIGN)/$(SHAPE_KEY)
RTL := $(RTL_DIR)/$(TOP).$(RTL_EXTENSION)
GEN_STAMP := $(RTL_DIR)/.$(TOOL).stamp
GENERATED_RTL = $(wildcard $(RTL_DIR)/*.v $(RTL_DIR)/*.sv)
ACTIVE_MILL_MODULE := $(if $(filter network-%,$(DESIGN)),$(MILL_NETWORK_MODULE),$(MILL_MODULE))
ACTIVE_SBT_PREFIX := $(if $(filter network-%,$(DESIGN)),$(SBT_NETWORK_PROJECT) / ,)
SCALA_BUILD_FILES := $(if $(filter sbt,$(TOOL)),build.sbt project/build.properties,build.mill)

rtl: $(GEN_STAMP)

$(GEN_STAMP): $(SCALA_SOURCES) $(if $(filter network-%,$(DESIGN)),$(NETWORK_IR)) \
    $(SCALA_BUILD_FILES) Makefile $(OPENACCEL_HOME)/hw/common/scala-backend.mk
	@rm -rf $(RTL_DIR)
	@mkdir -p $(RTL_DIR)
	@if [ "$(TOOL)" = sbt ]; then \
	  sbt -batch "$(ACTIVE_SBT_PREFIX)runMain $(GENERATOR) $(abspath $(RTL_DIR)) $(GENERATOR_ARGS)"; \
	else \
	  mill -i $(ACTIVE_MILL_MODULE).runMain $(GENERATOR) $(abspath $(RTL_DIR)) $(GENERATOR_ARGS); \
	fi
	@test -s $(RTL)
	@touch $@

RTL_PREREQUISITE := $(GEN_STAMP)
SIM_RTL = $(GENERATED_RTL)
include $(OPENACCEL_HOME)/hw/common/verilator.mk

component: rtl
	verilator --lint-only $(VERILATOR_LINT_FLAGS) --top-module $(TOP) $(GENERATED_RTL)

clean:
	rm -rf $(RTL_ROOT) $(BUILD)/verilated/$(BACKEND_NAME) $(WAVE_DIR)

clean-all: clean
	rm -rf out target $(BACKEND_CLEAN_ALL) .bloop .metals .scala-build project/target

.PHONY: rtl verilate component clean clean-all
