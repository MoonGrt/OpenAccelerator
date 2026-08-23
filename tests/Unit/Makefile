OPENACCEL_HOME ?= $(abspath ../..)
-include $(OPENACCEL_HOME)/.config

BACKEND ?= auto
TOOL ?= $(if $(CONFIG_SBT),sbt,mill)
WAVE ?= n
NETWORK_ARRAY_M ?= $(if $(CONFIG_NETWORK_ARRAY_M),$(CONFIG_NETWORK_ARRAY_M),4)
NETWORK_ARRAY_N ?= $(if $(CONFIG_NETWORK_ARRAY_N),$(CONFIG_NETWORK_ARRAY_N),4)
NETWORK_ARRAY_MAX_K ?= $(if $(CONFIG_NETWORK_ARRAY_MAX_K),$(CONFIG_NETWORK_ARRAY_MAX_K),32)

.DEFAULT_GOAL := operators

compiler:
	python3 compiler/compiler_test.py

transformer-ops:
	python3 transformer_ops/transformer_ops_test.py

dag-runtime:
	$(MAKE) -C dag_runtime BACKEND=$(BACKEND) TOOL=$(TOOL) run

operators:
	$(MAKE) -C $(OPENACCEL_HOME) BACKEND=$(BACKEND) TOOL=$(TOOL) operators

systolic-array:
	$(MAKE) -C $(OPENACCEL_HOME) BACKEND=$(BACKEND) TOOL=$(TOOL) WAVE=$(WAVE) DESIGN=tpu run

matmul-engine:
	$(MAKE) -C $(OPENACCEL_HOME)/hw BACKEND=$(BACKEND) TOOL=$(TOOL) \
	  NETWORK_ARRAY_M=$(NETWORK_ARRAY_M) NETWORK_ARRAY_N=$(NETWORK_ARRAY_N) \
	  NETWORK_ARRAY_MAX_K=$(NETWORK_ARRAY_MAX_K) matmul-test

run: compiler transformer-ops dag-runtime operators matmul-engine systolic-array

clean:
	$(MAKE) -C dag_runtime clean
	rm -rf compiler/__pycache__ transformer_ops/__pycache__

.PHONY: compiler transformer-ops dag-runtime operators matmul-engine systolic-array run clean clean-all

clean-all: clean
