OPENACCEL_HOME ?= $(abspath ../..)
-include $(OPENACCEL_HOME)/.config

BACKEND ?= auto
TOOL ?= $(if $(CONFIG_SBT),sbt,mill)
WAVE ?= n
BUILD_JOBS := $(shell nproc)
NETWORK_ARRAY_M ?= $(if $(CONFIG_NETWORK_ARRAY_M),$(CONFIG_NETWORK_ARRAY_M),4)
NETWORK_ARRAY_N ?= $(if $(CONFIG_NETWORK_ARRAY_N),$(CONFIG_NETWORK_ARRAY_N),4)
NETWORK_ARRAY_MAX_K ?= $(if $(CONFIG_NETWORK_ARRAY_MAX_K),$(CONFIG_NETWORK_ARRAY_MAX_K),32)
NETWORK_WEIGHT_WIDTH ?= 8
ARRAY_TILE_M ?= 4
ARRAY_TILE_N ?= 4
ARRAY_GRID_M ?= 2
ARRAY_GRID_N ?= 2
ARRAY_MAX_K ?= 32
COMPONENT ?= DotProduct
COMPONENT_DATA_WIDTH ?= 8
COMPONENT_ACC_WIDTH ?= 32
PUBLIC_COMPONENTS := DotProduct Int4DotProduct MixedPrecisionDotProduct Sparse2of4DotProduct PerChannelRequantize ActivationLut ConvolutionEngine DepthwiseChannelEngine PoolingEngine \
  BatchNorm AffineLayerNorm RMSNorm Softmax MaskedSoftmax RotaryPositionEmbedding \
  EmbeddingLookup KvTensorBuffer \
  ReduceEngine ArgMax ElementwiseEngine \
  Pad2D Slice Split Permute ResizeNearest2D BroadcastAddressGenerator TensorBuffer ReferenceCountBuffer ParameterStore \
  SkidBuffer StreamFIFO StreamFork StreamArbiter RoundRobinArbiter

.DEFAULT_GOAL := run

run: operators

operators:
	$(MAKE) -C $(OPENACCEL_HOME)/hw BACKEND=$(BACKEND) TOOL=$(TOOL) \
	  BUILD_JOBS=$(BUILD_JOBS) operator-test

matmul-engine:
	$(MAKE) -C $(OPENACCEL_HOME)/hw BACKEND=$(BACKEND) TOOL=$(TOOL) \
	  BUILD_JOBS=$(BUILD_JOBS) \
	  NETWORK_ARRAY_M=$(NETWORK_ARRAY_M) NETWORK_ARRAY_N=$(NETWORK_ARRAY_N) \
	  NETWORK_ARRAY_MAX_K=$(NETWORK_ARRAY_MAX_K) \
	  NETWORK_WEIGHT_WIDTH=$(NETWORK_WEIGHT_WIDTH) matmul-test

int4-matmul-engine:
	$(MAKE) matmul-engine NETWORK_WEIGHT_WIDTH=4

systolic-array:
	$(MAKE) -C $(OPENACCEL_HOME)/hw BACKEND=$(BACKEND) TOOL=$(TOOL) \
	  WAVE=$(WAVE) DESIGN=systolic-array BUILD_JOBS=$(BUILD_JOBS) \
	  ARRAY_TILE_M=$(ARRAY_TILE_M) ARRAY_TILE_N=$(ARRAY_TILE_N) \
	  ARRAY_GRID_M=$(ARRAY_GRID_M) ARRAY_GRID_N=$(ARRAY_GRID_N) \
	  ARRAY_MAX_K=$(ARRAY_MAX_K) run

components: operators matmul-engine int4-matmul-engine systolic-array
	@for component in $(PUBLIC_COMPONENTS); do \
	  $(MAKE) component COMPONENT=$$component || exit $$?; \
	done

component:
	$(MAKE) -C $(OPENACCEL_HOME)/hw BACKEND=$(BACKEND) TOOL=$(TOOL) COMPONENT=$(COMPONENT) \
	  BUILD_JOBS=$(BUILD_JOBS) \
	  COMPONENT_DATA_WIDTH=$(COMPONENT_DATA_WIDTH) COMPONENT_ACC_WIDTH=$(COMPONENT_ACC_WIDTH) component

clean:
	rm -rf ../build/common

.PHONY: run operators matmul-engine int4-matmul-engine systolic-array component components clean
