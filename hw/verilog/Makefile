OPENACCEL_HOME ?= $(abspath ../..)
-include $(OPENACCEL_HOME)/.config
WAVE ?= $(CONFIG_WAVE)
DESIGN ?= systolic-array
ARRAY_TILE_M ?= 4
ARRAY_TILE_N ?= 4
ARRAY_GRID_M ?= 2
ARRAY_GRID_N ?= 2
ARRAY_MAX_K ?= 32
BUILD := ../build
BACKEND_NAME := verilog
RTL_ROOT := $(BUILD)/rtl/verilog
ALL_RTL_SOURCES := $(shell find src/main/systemverilog -type f -name '*.sv' | sort)
WAVE_DIR := $(BUILD)/wave/verilog
NETWORK_HASH ?=
NETWORK_IR ?=
NETWORK_ARRAY_M ?= 4
NETWORK_ARRAY_N ?= 4
NETWORK_ARRAY_MAX_K ?= 32
NETWORK_WEIGHT_WIDTH ?= 8
NETWORK_CONV_MAC_LANES ?= 1
NETWORK_DEPTHWISE_CHANNEL_LANES ?= 1
COMPONENT ?= DotProduct
COMPONENT_DATA_WIDTH ?= 8
COMPONENT_ACC_WIDTH ?= 32

ifeq ($(DESIGN),systolic-array)
TOP := TiledSystolicArray
DRIVER := $(OPENACCEL_HOME)/hw/common/tests/systolic_array/systolic_array_main.cpp
SHAPE_KEY := tm$(ARRAY_TILE_M)tn$(ARRAY_TILE_N)gm$(ARRAY_GRID_M)gn$(ARRAY_GRID_N)k$(ARRAY_MAX_K)
VERILATOR_PARAMS := -GTILE_M=$(ARRAY_TILE_M) -GTILE_N=$(ARRAY_TILE_N) -GGRID_M=$(ARRAY_GRID_M) -GGRID_N=$(ARRAY_GRID_N) -GMAX_K=$(ARRAY_MAX_K)
DRIVER_FLAGS := -CFLAGS "-DARRAY_TILE_M=$(ARRAY_TILE_M) -DARRAY_TILE_N=$(ARRAY_TILE_N) -DARRAY_GRID_M=$(ARRAY_GRID_M) -DARRAY_GRID_N=$(ARRAY_GRID_N) -DARRAY_MAX_K=$(ARRAY_MAX_K)"
RTL_SOURCES := src/main/systemverilog/accel/TiledSystolicArray.sv \
  src/main/systemverilog/compute/array/SystolicArray.sv \
  src/main/systemverilog/compute/array/SystolicPe.sv
else ifeq ($(DESIGN),network-generic)
ifeq ($(strip $(NETWORK_HASH)),)
$(error NETWORK_HASH is required for DESIGN=network-generic)
endif
ifeq ($(strip $(NETWORK_IR)),)
$(error NETWORK_IR is required for DESIGN=network-generic)
endif
TOP := OpenAccelNetwork
DRIVER :=
SHAPE_KEY := $(TOOL)/$(NETWORK_HASH)
VERILATOR_PARAMS :=
DRIVER_FLAGS :=
RTL_SOURCES := src/main/systemverilog/accel/OpenAccelOpcodePkg.sv \
  src/main/systemverilog/accel/ExecutionCounter.sv \
  src/main/systemverilog/accel/NetworkDispatcher.sv \
  src/main/systemverilog/accel/OpenAccelNetwork.sv \
  src/main/systemverilog/memory/ParameterStore.sv \
  src/main/systemverilog/memory/local/MatrixAddressGenerator.sv \
  src/main/systemverilog/memory/local/TensorArena.sv \
  src/main/systemverilog/memory/local/TensorCoordinateDecoder.sv \
  src/main/systemverilog/memory/local/SpatialWindowAddressGenerator.sv \
  src/main/systemverilog/memory/local/ReductionAddressGenerator.sv \
  src/main/systemverilog/memory/local/TensorTransformAddressGenerator.sv \
  src/main/systemverilog/memory/local/BroadcastAddressGenerator.sv \
  src/main/systemverilog/operators/activation/ActivationNode.sv \
  src/main/systemverilog/operators/cnn/ConvNode.sv \
  src/main/systemverilog/operators/cnn/PoolNode.sv \
  src/main/systemverilog/operators/normalization/NormalizationNode.sv \
  src/main/systemverilog/operators/normalization/SoftmaxNode.sv \
  src/main/systemverilog/operators/reduction/ArgMax.sv \
  src/main/systemverilog/operators/reduction/ReductionNode.sv \
  src/main/systemverilog/operators/tensor/TensorNode.sv \
  src/main/systemverilog/operators/transformer/EmbeddingNode.sv \
  src/main/systemverilog/operators/transformer/GatherNode.sv \
  src/main/systemverilog/operators/transformer/RotaryNode.sv \
  src/main/systemverilog/compute/primitive/PerChannelRequantize.sv \
  src/main/systemverilog/compute/array/MatMulEngine.sv \
  src/main/systemverilog/compute/array/SystolicArray.sv \
  src/main/systemverilog/compute/array/SystolicPe.sv
else ifneq ($(filter $(DESIGN),network-structural network-shared),)
ifeq ($(strip $(NETWORK_HASH)),)
$(error NETWORK_HASH is required for $(DESIGN))
endif
ifeq ($(strip $(NETWORK_IR)),)
$(error NETWORK_IR is required for $(DESIGN))
endif
TOP := OpenAccelNetwork
DRIVER :=
SHAPE_KEY := $(TOOL)/$(NETWORK_HASH)
VERILATOR_PARAMS :=
DRIVER_FLAGS :=
CNN_MAPPING := $(patsubst network-%,%,$(DESIGN))
NETWORK_STRUCTURE := $(dir $(NETWORK_IR))/network_structure.json
RTL_SOURCES := src/main/systemverilog/accel/OpenAccelOpcodePkg.sv \
  src/main/systemverilog/accel/OpenAccelCnnNode.sv \
  src/main/systemverilog/memory/ParameterStore.sv \
  src/main/systemverilog/operators/activation/ActivationNode.sv \
  src/main/systemverilog/operators/cnn/ConvNode.sv \
  src/main/systemverilog/operators/cnn/DepthwiseChannelEngine.sv \
  src/main/systemverilog/operators/cnn/LinearNode.sv \
  src/main/systemverilog/operators/cnn/PoolNode.sv \
  src/main/systemverilog/operators/normalization/NormalizationNode.sv \
  src/main/systemverilog/operators/normalization/SoftmaxNode.sv \
  src/main/systemverilog/operators/reduction/ArgMax.sv \
  src/main/systemverilog/operators/reduction/ReductionNode.sv \
  src/main/systemverilog/operators/tensor/TensorNode.sv \
  src/main/systemverilog/compute/primitive/PerChannelRequantize.sv \
  src/main/systemverilog/compute/array/MatMulEngine.sv \
  src/main/systemverilog/compute/array/SystolicArray.sv \
  src/main/systemverilog/compute/array/SystolicPe.sv
else ifeq ($(DESIGN),matmul-engine)
TOP := MatMulEngine
DRIVER := $(OPENACCEL_HOME)/hw/common/tests/matmul_engine/matmul_engine_main.cpp
SHAPE_KEY := m$(NETWORK_ARRAY_M)n$(NETWORK_ARRAY_N)k$(NETWORK_ARRAY_MAX_K)w$(NETWORK_WEIGHT_WIDTH)
VERILATOR_PARAMS := -GROWS=$(NETWORK_ARRAY_M) -GCOLS=$(NETWORK_ARRAY_N) -GMAX_K=$(NETWORK_ARRAY_MAX_K) -GWEIGHT_WIDTH=$(NETWORK_WEIGHT_WIDTH)
DRIVER_FLAGS := -CFLAGS "-DNETWORK_ARRAY_M=$(NETWORK_ARRAY_M) -DNETWORK_ARRAY_N=$(NETWORK_ARRAY_N) -DNETWORK_ARRAY_MAX_K=$(NETWORK_ARRAY_MAX_K) -DNETWORK_WEIGHT_WIDTH=$(NETWORK_WEIGHT_WIDTH)"
RTL_SOURCES := src/main/systemverilog/compute/array/MatMulEngine.sv \
  src/main/systemverilog/compute/array/SystolicArray.sv \
  src/main/systemverilog/compute/array/SystolicPe.sv
else ifeq ($(DESIGN),operators)
TOP := OperatorTestTop
DRIVER := $(OPENACCEL_HOME)/hw/common/tests/operators/operators_main.cpp \
  $(OPENACCEL_HOME)/hw/common/tests/operators/operator_tests.cpp
SHAPE_KEY := fixed
VERILATOR_PARAMS :=
DRIVER_FLAGS :=
RTL_SOURCES := src/main/systemverilog/operators/OperatorTestTop.sv \
  src/main/systemverilog/operators/PrimitiveTestTop.sv \
  src/main/systemverilog/operators/CnnTestTop.sv \
  src/main/systemverilog/operators/NormalizationTestTop.sv \
  src/main/systemverilog/operators/TensorTestTop.sv \
  src/main/systemverilog/operators/MemoryStreamTestTop.sv \
  src/main/systemverilog/compute/primitive/Mac.sv \
  src/main/systemverilog/compute/primitive/DotProduct.sv \
  src/main/systemverilog/compute/primitive/Int4DotProduct.sv \
  src/main/systemverilog/compute/primitive/MixedPrecisionDotProduct.sv \
  src/main/systemverilog/compute/primitive/Sparse2of4DotProduct.sv \
  src/main/systemverilog/compute/primitive/Requantize.sv \
  src/main/systemverilog/compute/primitive/PerChannelRequantize.sv \
  src/main/systemverilog/operators/activation/Activation.sv \
  src/main/systemverilog/operators/activation/ActivationLut.sv \
  src/main/systemverilog/operators/cnn/Pool2D.sv \
  src/main/systemverilog/operators/tensor/Elementwise.sv \
  src/main/systemverilog/memory/local/TensorWindowBuffer.sv \
  src/main/systemverilog/operators/cnn/Conv2D.sv \
  src/main/systemverilog/operators/cnn/DepthwiseConv2D.sv \
  src/main/systemverilog/operators/cnn/DepthwiseChannelEngine.sv \
  src/main/systemverilog/operators/cnn/PointwiseConv2D.sv \
  src/main/systemverilog/operators/cnn/FullyConnected.sv \
  src/main/systemverilog/operators/cnn/GlobalAveragePool.sv \
  src/main/systemverilog/memory/local/StreamFIFO.sv \
  src/main/systemverilog/memory/local/TensorBuffer.sv \
  src/main/systemverilog/memory/stream/RoundRobinArbiter.sv \
  src/main/systemverilog/memory/local/ReferenceCountBuffer.sv \
  src/main/systemverilog/memory/local/KvTensorBuffer.sv \
  src/main/systemverilog/operators/tensor/Concat.sv \
  src/main/systemverilog/operators/tensor/Flatten.sv \
  src/main/systemverilog/operators/tensor/LayoutConvert.sv \
  src/main/systemverilog/operators/tensor/Split.sv \
  src/main/systemverilog/operators/norm/LayerNorm.sv \
  src/main/systemverilog/operators/norm/RMSNorm.sv \
  src/main/systemverilog/operators/norm/MaskedSoftmax.sv \
  src/main/systemverilog/operators/transformer/RotaryPositionEmbedding.sv \
  src/main/systemverilog/operators/transformer/RotaryNode.sv \
  src/main/systemverilog/operators/transformer/EmbeddingLookup.sv
else ifeq ($(DESIGN),component)
TOP := $(COMPONENT)
DRIVER :=
SHAPE_KEY := $(COMPONENT)-d$(COMPONENT_DATA_WIDTH)-a$(COMPONENT_ACC_WIDTH)
WIDTH_ACC_COMPONENTS := DotProduct Int4DotProduct MixedPrecisionDotProduct Sparse2of4DotProduct PerChannelRequantize ConvolutionEngine DepthwiseChannelEngine PoolingEngine BatchNorm \
  AffineLayerNorm RMSNorm Softmax MaskedSoftmax RotaryPositionEmbedding ReduceEngine \
  ElementwiseEngine
WIDTH_COMPONENTS := ActivationLut Pad2D Slice Split Permute ResizeNearest2D \
  TensorBuffer ReferenceCountBuffer KvTensorBuffer EmbeddingLookup \
  SkidBuffer StreamFIFO StreamFork StreamArbiter RoundRobinArbiter
VERILATOR_PARAMS := $(if $(filter $(COMPONENT),$(WIDTH_ACC_COMPONENTS)),\
  -GDATA_WIDTH=$(COMPONENT_DATA_WIDTH) -GACC_WIDTH=$(COMPONENT_ACC_WIDTH),\
  $(if $(filter $(COMPONENT),$(WIDTH_COMPONENTS)),-GDATA_WIDTH=$(COMPONENT_DATA_WIDTH),))
DRIVER_FLAGS :=
COMPONENT_SOURCE := $(shell find src/main/systemverilog -type f -name '$(COMPONENT).sv' | head -1)
ifeq ($(strip $(COMPONENT_SOURCE)),)
$(error Unknown SystemVerilog component $(COMPONENT))
endif
RTL_SOURCES := $(COMPONENT_SOURCE)
ifeq ($(COMPONENT),RotaryPositionEmbedding)
RTL_SOURCES += src/main/systemverilog/operators/transformer/RotaryNode.sv
endif
else
$(error Unsupported DESIGN=$(DESIGN); use systolic-array, network-generic, network-structural, network-shared, matmul-engine, or operators)
endif

RTL_DIR := $(RTL_ROOT)/$(DESIGN)/$(SHAPE_KEY)
RTL_FILES := $(patsubst src/main/systemverilog/%,$(RTL_DIR)/%,$(RTL_SOURCES))

ifeq ($(DESIGN),network-generic)
DESCRIPTOR := $(RTL_DIR)/OpenAccelDescriptorPkg.sv
rtl: $(DESCRIPTOR) $(RTL_FILES)

$(DESCRIPTOR): $(NETWORK_IR) scripts/emit_network.py
	@mkdir -p $(dir $@)
	python3 scripts/emit_network.py --ir $(NETWORK_IR) --output $@
else ifneq ($(filter $(DESIGN),network-structural network-shared),)
CNN_TOP := $(RTL_DIR)/OpenAccelNetwork.sv
RTL_FILES += $(CNN_TOP)
rtl: $(CNN_TOP) $(filter-out $(CNN_TOP),$(RTL_FILES))

$(CNN_TOP): $(NETWORK_IR) $(NETWORK_STRUCTURE) scripts/emit_cnn.py
	@mkdir -p $(dir $@)
	python3 scripts/emit_cnn.py --ir $(NETWORK_IR) --structure $(NETWORK_STRUCTURE) --output $@
else
rtl: $(RTL_FILES)
endif

$(RTL_DIR)/%: src/main/systemverilog/%
	@mkdir -p $(dir $@)
	cp $< $@

RTL_PREREQUISITE := $(RTL_FILES)
SIM_RTL = $(RTL_FILES)
include ../common/verilator.mk

component: rtl
	verilator --lint-only $(VERILATOR_LINT_FLAGS) $(VERILATOR_PARAMS) --top-module $(TOP) $(SIM_RTL)

clean:
	rm -rf $(RTL_ROOT) $(BUILD)/verilated/verilog $(WAVE_DIR)

.PHONY: rtl verilate component clean
