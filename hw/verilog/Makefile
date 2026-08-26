OPENACCEL_HOME ?= $(abspath ../..)
-include $(OPENACCEL_HOME)/.config
WAVE ?= $(CONFIG_WAVE)
DESIGN ?= cnn
TPU_TILE_M ?= 4
TPU_TILE_N ?= 4
TPU_GRID_M ?= 2
TPU_GRID_N ?= 2
TPU_MAX_K ?= 32
BUILD := ../build
RTL_ROOT := $(BUILD)/rtl/verilog
ALL_RTL_SOURCES := $(shell find vsrc -type f -name '*.sv' | sort)
WAVE_DIR := $(BUILD)/wave/verilog
NETWORK_HASH ?=
NETWORK_IR ?=
NETWORK_ARRAY_M ?= 4
NETWORK_ARRAY_N ?= 4
NETWORK_ARRAY_MAX_K ?= 32

ifeq ($(DESIGN),tpu)
TOP := TPU
DRIVER := $(OPENACCEL_HOME)/hw/common/tests/systolic_array/systolic_array_main.cpp
SHAPE_KEY := tm$(TPU_TILE_M)tn$(TPU_TILE_N)gm$(TPU_GRID_M)gn$(TPU_GRID_N)k$(TPU_MAX_K)
VERILATOR_PARAMS := -GTILE_M=$(TPU_TILE_M) -GTILE_N=$(TPU_TILE_N) -GGRID_M=$(TPU_GRID_M) -GGRID_N=$(TPU_GRID_N) -GMAX_K=$(TPU_MAX_K)
DRIVER_FLAGS := -CFLAGS "-DTPU_TILE_M=$(TPU_TILE_M) -DTPU_TILE_N=$(TPU_TILE_N) -DTPU_GRID_M=$(TPU_GRID_M) -DTPU_GRID_N=$(TPU_GRID_N) -DTPU_MAX_K=$(TPU_MAX_K)"
RTL_SOURCES := vsrc/accel/tpu.sv vsrc/compute/array/SystolicArray.sv
else ifeq ($(DESIGN),cnn)
TOP := LeNet5
DRIVER := $(OPENACCEL_HOME)/tests/cnn/LeNet5/src/legacy_main.cpp
SHAPE_KEY := fixed
VERILATOR_PARAMS :=
DRIVER_FLAGS :=
RTL_SOURCES := vsrc/accel/cnn.sv \
  vsrc/compute/primitive/Activation.sv \
  vsrc/compute/tile/ConvTile.sv \
  vsrc/memory/local/WindowBuffer.sv \
  vsrc/misc/MaxMin.sv \
  vsrc/misc/StreamMap.sv \
  vsrc/operators/cnn/Fullconnect.sv \
  vsrc/operators/cnn/Pool.sv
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
RTL_SOURCES := vsrc/accel/network.sv \
  vsrc/compute/array/MatMulEngine.sv \
  vsrc/compute/array/SystolicArray.sv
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
RTL_SOURCES := vsrc/accel/CnnNodeEngine.sv \
  vsrc/compute/array/MatMulEngine.sv \
  vsrc/compute/array/SystolicArray.sv
else ifeq ($(DESIGN),matmul-engine)
TOP := MatMulEngine
DRIVER := $(OPENACCEL_HOME)/hw/common/tests/matmul_engine/matmul_engine_main.cpp
SHAPE_KEY := m$(NETWORK_ARRAY_M)n$(NETWORK_ARRAY_N)k$(NETWORK_ARRAY_MAX_K)
VERILATOR_PARAMS := -GROWS=$(NETWORK_ARRAY_M) -GCOLS=$(NETWORK_ARRAY_N) -GMAX_K=$(NETWORK_ARRAY_MAX_K)
DRIVER_FLAGS := -CFLAGS "-DNETWORK_ARRAY_M=$(NETWORK_ARRAY_M) -DNETWORK_ARRAY_N=$(NETWORK_ARRAY_N) -DNETWORK_ARRAY_MAX_K=$(NETWORK_ARRAY_MAX_K)"
RTL_SOURCES := vsrc/compute/array/MatMulEngine.sv \
  vsrc/compute/array/SystolicArray.sv
else ifeq ($(DESIGN),operators)
TOP := OperatorTestTop
DRIVER := $(OPENACCEL_HOME)/hw/common/tests/operators/operators_main.cpp
SHAPE_KEY := fixed
VERILATOR_PARAMS :=
DRIVER_FLAGS :=
RTL_SOURCES := vsrc/operators/OperatorTestTop.sv \
  vsrc/compute/primitive/Mac.sv \
  vsrc/compute/primitive/Requantize.sv \
  vsrc/operators/activation/Activation.sv \
  vsrc/operators/cnn/Pool2D.sv \
  vsrc/operators/tensor/Elementwise.sv \
  vsrc/memory/local/TensorWindowBuffer.sv \
  vsrc/operators/cnn/Conv2D.sv \
  vsrc/operators/cnn/DepthwiseConv2D.sv \
  vsrc/operators/cnn/PointwiseConv2D.sv \
  vsrc/operators/cnn/FullyConnected.sv \
  vsrc/operators/cnn/GlobalAveragePool.sv \
  vsrc/memory/local/StreamFIFO.sv \
  vsrc/operators/tensor/Concat.sv \
  vsrc/operators/tensor/Flatten.sv \
  vsrc/operators/tensor/LayoutConvert.sv \
  vsrc/operators/norm/LayerNorm.sv
else
$(error Unsupported DESIGN=$(DESIGN); use cnn, tpu, network-generic, network-structural, network-shared, matmul-engine, or operators)
endif

RTL_DIR := $(RTL_ROOT)/$(DESIGN)/$(SHAPE_KEY)
RTL_FILES := $(patsubst vsrc/%,$(RTL_DIR)/%,$(RTL_SOURCES))
TRACE_MODE := $(if $(filter y,$(WAVE)),trace,notrace)
CACHE_DIR := $(BUILD)/verilated/verilog/$(DESIGN)/$(SHAPE_KEY)/$(TRACE_MODE)
OBJ := $(CACHE_DIR)/obj
SIM := $(OBJ)/V$(TOP)
TRACE_FLAGS := $(if $(filter y,$(WAVE)),--trace,)
TRACE_ARG := $(if $(filter y,$(WAVE)),$(abspath $(WAVE_DIR)/$(TOP).vcd),)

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

$(RTL_DIR)/%: vsrc/%
	@mkdir -p $(dir $@)
	cp $< $@

$(SIM): $(RTL_FILES) $(DRIVER) Makefile
	verilator --lint-only -Wall -Wno-fatal -Wno-UNUSED -Wno-BLKSEQ \
	  --top-module $(TOP) $(VERILATOR_PARAMS) $(RTL_FILES)
	@rm -rf $(CACHE_DIR)
	@mkdir -p $(OBJ)
	verilator --cc --exe --build $(TRACE_FLAGS) -Wall -Wno-fatal -Wno-UNUSED -Wno-BLKSEQ \
	  --top-module $(TOP) $(VERILATOR_PARAMS) -Mdir $(OBJ) $(RTL_FILES) $(DRIVER) $(DRIVER_FLAGS)

verilate: $(SIM)
	@if [ "$(WAVE)" = y ]; then mkdir -p $(WAVE_DIR); else rm -rf $(WAVE_DIR); fi
	$(SIM) $(OPENACCEL_HOME) $(TRACE_ARG)

clean:
	rm -rf $(RTL_ROOT) $(BUILD)/verilated/verilog $(WAVE_DIR)

.PHONY: rtl verilate clean
