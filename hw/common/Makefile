OPENACCEL_HOME ?= $(abspath ../..)
-include $(OPENACCEL_HOME)/.config

BUILD := ../build/common
CXX ?= g++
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

.DEFAULT_GOAL := run

run: $(BUILD)/operator_test
	$(BUILD)/operator_test

operators:
	$(MAKE) -C $(OPENACCEL_HOME)/hw BACKEND=$(BACKEND) TOOL=$(TOOL) operator-test

matmul-engine:
	$(MAKE) -C $(OPENACCEL_HOME)/hw BACKEND=$(BACKEND) TOOL=$(TOOL) \
	  NETWORK_ARRAY_M=$(NETWORK_ARRAY_M) NETWORK_ARRAY_N=$(NETWORK_ARRAY_N) \
	  NETWORK_ARRAY_MAX_K=$(NETWORK_ARRAY_MAX_K) matmul-test

systolic-array:
	$(MAKE) -C $(OPENACCEL_HOME)/hw BACKEND=$(BACKEND) TOOL=$(TOOL) \
	  WAVE=$(WAVE) DESIGN=tpu \
	  TPU_TILE_M=$(ARRAY_TILE_M) TPU_TILE_N=$(ARRAY_TILE_N) \
	  TPU_GRID_M=$(ARRAY_GRID_M) TPU_GRID_N=$(ARRAY_GRID_N) \
	  TPU_MAX_K=$(ARRAY_MAX_K) run

components: operators matmul-engine systolic-array

$(BUILD)/operator_test: tests/operators.cpp
	@mkdir -p $(BUILD)
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror -o $@ $<

clean:
	rm -rf $(BUILD)

.PHONY: run operators matmul-engine systolic-array components clean
