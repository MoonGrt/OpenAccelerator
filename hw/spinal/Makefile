OPENACCEL_HOME ?= $(abspath ../..)
-include $(OPENACCEL_HOME)/.config
TOOL ?= mill
WAVE ?= $(CONFIG_WAVE)
DESIGN ?= cnn
TPU_TILE_M ?= 4
TPU_TILE_N ?= 4
TPU_GRID_M ?= 2
TPU_GRID_N ?= 2
TPU_MAX_K ?= 32
BUILD := ../build
RTL_ROOT := $(BUILD)/rtl/spinal
WAVE_DIR := $(BUILD)/wave/spinal
ALL_SCALA_SOURCES := $(shell find src/main/scala -type f -name '*.scala' | sort)
NETWORK_HASH ?=
NETWORK_IR ?=
NETWORK_ARRAY_M ?= 4
NETWORK_ARRAY_N ?= 4
NETWORK_ARRAY_MAX_K ?= 32

ifeq ($(DESIGN),tpu)
TOP := TPU
GENERATOR := accel.TPUGen
DRIVER := $(OPENACCEL_HOME)/hw/common/tests/systolic_array/systolic_array_main.cpp
SHAPE_KEY := tm$(TPU_TILE_M)tn$(TPU_TILE_N)gm$(TPU_GRID_M)gn$(TPU_GRID_N)k$(TPU_MAX_K)
GENERATOR_ARGS := $(TPU_TILE_M) $(TPU_TILE_N) $(TPU_GRID_M) $(TPU_GRID_N) $(TPU_MAX_K)
DRIVER_FLAGS := -CFLAGS "-DTPU_TILE_M=$(TPU_TILE_M) -DTPU_TILE_N=$(TPU_TILE_N) -DTPU_GRID_M=$(TPU_GRID_M) -DTPU_GRID_N=$(TPU_GRID_N) -DTPU_MAX_K=$(TPU_MAX_K)"
SCALA_SOURCES := src/main/scala/accel/tpu.scala \
  src/main/scala/compute/array/SystolicArray.scala
else ifeq ($(DESIGN),cnn)
TOP := LeNet5
GENERATOR := accel.LeNet5Gen
DRIVER := $(OPENACCEL_HOME)/tests/cnn/LeNet5/src/legacy_main.cpp
SHAPE_KEY := fixed
GENERATOR_ARGS :=
DRIVER_FLAGS :=
SCALA_SOURCES := src/main/scala/accel/cnn.scala
else ifeq ($(DESIGN),network-generic)
ifeq ($(strip $(NETWORK_HASH)),)
$(error NETWORK_HASH is required for DESIGN=network-generic)
endif
ifeq ($(strip $(NETWORK_IR)),)
$(error NETWORK_IR is required for DESIGN=network-generic)
endif
TOP := OpenAccelNetwork
GENERATOR := accel.OpenAccelNetworkGen
DRIVER :=
SHAPE_KEY := $(TOOL)/$(NETWORK_HASH)
GENERATOR_ARGS := $(abspath $(NETWORK_IR)) $(CURDIR) $(NETWORK_ARRAY_M) $(NETWORK_ARRAY_N) $(NETWORK_ARRAY_MAX_K)
DRIVER_FLAGS :=
SCALA_SOURCES := src/main/scala/accel/network.scala \
  src/main/scala/accel/NetworkDescriptor.scala \
  src/main/scala/compute/array/MatMulEngine.scala \
  src/main/scala/compute/array/SystolicArray.scala \
  vsrc/accel/network.sv
else ifneq ($(filter $(DESIGN),network-structural network-shared),)
ifeq ($(strip $(NETWORK_HASH)),)
$(error NETWORK_HASH is required for $(DESIGN))
endif
ifeq ($(strip $(NETWORK_IR)),)
$(error NETWORK_IR is required for $(DESIGN))
endif
TOP := OpenAccelNetwork
GENERATOR := accel.OpenAccelCnnStructureGen
DRIVER :=
SHAPE_KEY := $(TOOL)/$(NETWORK_HASH)
CNN_MAPPING := $(patsubst network-%,%,$(DESIGN))
GENERATOR_ARGS := $(abspath $(NETWORK_IR)) $(CURDIR) $(CNN_MAPPING) \
  $(NETWORK_ARRAY_M) $(NETWORK_ARRAY_N) $(NETWORK_ARRAY_MAX_K)
DRIVER_FLAGS :=
SCALA_SOURCES := src/main/scala/accel/CnnStructure.scala \
  src/main/scala/compute/array/MatMulEngine.scala \
  src/main/scala/compute/array/SystolicArray.scala \
  scripts/emit_cnn.py vsrc/accel/CnnNodeEngine.sv
else ifeq ($(DESIGN),matmul-engine)
TOP := MatMulEngine
GENERATOR := compute.array.MatMulEngineGen
DRIVER := $(OPENACCEL_HOME)/hw/common/tests/matmul_engine/matmul_engine_main.cpp
SHAPE_KEY := m$(NETWORK_ARRAY_M)n$(NETWORK_ARRAY_N)k$(NETWORK_ARRAY_MAX_K)
GENERATOR_ARGS := $(NETWORK_ARRAY_M) $(NETWORK_ARRAY_N) $(NETWORK_ARRAY_MAX_K)
DRIVER_FLAGS := -CFLAGS "-DNETWORK_ARRAY_M=$(NETWORK_ARRAY_M) -DNETWORK_ARRAY_N=$(NETWORK_ARRAY_N) -DNETWORK_ARRAY_MAX_K=$(NETWORK_ARRAY_MAX_K)"
SCALA_SOURCES := src/main/scala/compute/array/MatMulEngine.scala \
  src/main/scala/compute/array/SystolicArray.scala
else ifeq ($(DESIGN),operators)
TOP := OperatorTestTop
GENERATOR := operators.OperatorTestTopGen
DRIVER := $(OPENACCEL_HOME)/hw/common/tests/operators/operators_main.cpp
SHAPE_KEY := fixed
GENERATOR_ARGS :=
DRIVER_FLAGS :=
SCALA_SOURCES := src/main/scala/operators/OperatorTestTop.scala \
  src/main/scala/compute/primitive/Mac.scala \
  src/main/scala/compute/primitive/Requantize.scala \
  src/main/scala/operators/activation/Activation.scala \
  src/main/scala/operators/cnn/Pool2D.scala \
  src/main/scala/operators/tensor/Elementwise.scala \
  src/main/scala/memory/local/TensorWindowBuffer.scala \
  src/main/scala/operators/cnn/Conv2D.scala \
  src/main/scala/operators/cnn/DepthwiseConv2D.scala \
  src/main/scala/operators/cnn/PointwiseConv2D.scala \
  src/main/scala/operators/cnn/FullyConnected.scala \
  src/main/scala/operators/cnn/GlobalAveragePool.scala \
  src/main/scala/memory/local/StreamFIFO.scala \
  src/main/scala/operators/tensor/Concat.scala \
  src/main/scala/operators/tensor/Flatten.scala \
  src/main/scala/operators/tensor/LayoutConvert.scala \
  src/main/scala/operators/norm/LayerNorm.scala
else
$(error Unsupported DESIGN=$(DESIGN); use cnn, tpu, network-generic, network-structural, network-shared, matmul-engine, or operators)
endif

RTL_DIR := $(RTL_ROOT)/$(DESIGN)/$(SHAPE_KEY)
RTL := $(if $(filter network-%,$(DESIGN)),$(RTL_DIR)/$(TOP).sv,$(RTL_DIR)/$(TOP).v)
GEN_STAMP := $(RTL_DIR)/.$(TOOL).stamp
TRACE_MODE := $(if $(filter y,$(WAVE)),trace,notrace)
CACHE_DIR := $(BUILD)/verilated/spinal/$(DESIGN)/$(SHAPE_KEY)/$(TRACE_MODE)
OBJ := $(CACHE_DIR)/obj
SIM := $(OBJ)/V$(TOP)
GENERATED_RTL = $(wildcard $(RTL_DIR)/*.v $(RTL_DIR)/*.sv)
TRACE_FLAGS := $(if $(filter y,$(WAVE)),--trace,)
TRACE_ARG := $(if $(filter y,$(WAVE)),$(abspath $(WAVE_DIR)/$(TOP).vcd),)

rtl: $(GEN_STAMP)

$(GEN_STAMP): $(SCALA_SOURCES) $(if $(filter network-%,$(DESIGN)),$(NETWORK_IR)) build.sbt build.mill project/build.properties Makefile
	@rm -rf $(RTL_DIR)
	@mkdir -p $(RTL_DIR)
	@if [ "$(TOOL)" = sbt ]; then \
	  sbt -batch "runMain $(GENERATOR) $(abspath $(RTL_DIR)) $(GENERATOR_ARGS)"; \
	else \
	  mill -i spinal.runMain $(GENERATOR) $(abspath $(RTL_DIR)) $(GENERATOR_ARGS); \
	fi
	@test -s $(RTL)
	@touch $@

$(SIM): $(GEN_STAMP) $(DRIVER) Makefile
	verilator --lint-only -Wall -Wno-fatal -Wno-UNUSED \
	  --top-module $(TOP) $(GENERATED_RTL)
	@rm -rf $(CACHE_DIR)
	@mkdir -p $(OBJ)
	verilator --cc --exe --build $(TRACE_FLAGS) -Wall -Wno-fatal -Wno-UNUSED \
	  --top-module $(TOP) -Mdir $(OBJ) $(GENERATED_RTL) $(DRIVER) $(DRIVER_FLAGS)

verilate: $(SIM)
	@if [ "$(WAVE)" = y ]; then mkdir -p $(WAVE_DIR); else rm -rf $(WAVE_DIR); fi
	$(SIM) $(OPENACCEL_HOME) $(TRACE_ARG)

tpu-unit:
	@if [ "$(TOOL)" = sbt ]; then \
	  sbt -batch "Test / runMain tpu.TPUTest"; \
	else \
	  mill -i spinalTest.runMain tpu.TPUTest; \
	fi

clean:
	rm -rf $(RTL_ROOT) $(BUILD)/verilated/spinal $(WAVE_DIR)

clean-all: clean
	rm -rf out target build .bloop .metals .scala-build project/target simWorkspace

.PHONY: rtl verilate tpu-unit clean clean-all
