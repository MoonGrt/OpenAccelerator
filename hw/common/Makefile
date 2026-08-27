OPENACCEL_HOME ?= $(abspath ../..)
-include $(OPENACCEL_HOME)/.config

BACKEND ?= auto
TOOL ?= $(if $(CONFIG_SBT),sbt,mill)
WAVE ?= n
NETWORK_ARRAY_M ?= $(if $(CONFIG_NETWORK_ARRAY_M),$(CONFIG_NETWORK_ARRAY_M),4)
NETWORK_ARRAY_N ?= $(if $(CONFIG_NETWORK_ARRAY_N),$(CONFIG_NETWORK_ARRAY_N),4)
NETWORK_ARRAY_MAX_K ?= $(if $(CONFIG_NETWORK_ARRAY_MAX_K),$(CONFIG_NETWORK_ARRAY_MAX_K),32)
ARRAY_TILE_M ?= 4
ARRAY_TILE_N ?= 4
ARRAY_GRID_M ?= 2
ARRAY_GRID_N ?= 2
ARRAY_MAX_K ?= 32
COMPONENT ?= DotProduct
COMPONENT_DATA_WIDTH ?= 8
COMPONENT_ACC_WIDTH ?= 32
PUBLIC_COMPONENTS := DotProduct ActivationLut ConvolutionEngine PoolingEngine \
  BatchNorm AffineLayerNorm Softmax ReduceEngine ArgMax ElementwiseEngine \
  Pad2D Slice Permute ResizeNearest2D TensorBuffer ParameterStore \
  SkidBuffer StreamFork StreamArbiter

.DEFAULT_GOAL := run

run: operators

operators:
	$(MAKE) -C $(OPENACCEL_HOME)/hw BACKEND=$(BACKEND) TOOL=$(TOOL) operator-test

matmul-engine:
	$(MAKE) -C $(OPENACCEL_HOME)/hw BACKEND=$(BACKEND) TOOL=$(TOOL) \
	  NETWORK_ARRAY_M=$(NETWORK_ARRAY_M) NETWORK_ARRAY_N=$(NETWORK_ARRAY_N) \
	  NETWORK_ARRAY_MAX_K=$(NETWORK_ARRAY_MAX_K) matmul-test

systolic-array:
	$(MAKE) -C $(OPENACCEL_HOME)/hw BACKEND=$(BACKEND) TOOL=$(TOOL) \
	  WAVE=$(WAVE) DESIGN=systolic-array \
	  ARRAY_TILE_M=$(ARRAY_TILE_M) ARRAY_TILE_N=$(ARRAY_TILE_N) \
	  ARRAY_GRID_M=$(ARRAY_GRID_M) ARRAY_GRID_N=$(ARRAY_GRID_N) \
	  ARRAY_MAX_K=$(ARRAY_MAX_K) run

components: operators matmul-engine systolic-array
	@for component in $(PUBLIC_COMPONENTS); do \
	  $(MAKE) component COMPONENT=$$component || exit $$?; \
	done

component:
	$(MAKE) -C $(OPENACCEL_HOME)/hw BACKEND=$(BACKEND) TOOL=$(TOOL) COMPONENT=$(COMPONENT) \
	  COMPONENT_DATA_WIDTH=$(COMPONENT_DATA_WIDTH) COMPONENT_ACC_WIDTH=$(COMPONENT_ACC_WIDTH) component

clean:
	rm -rf ../build/common

.PHONY: run operators matmul-engine systolic-array component components clean
