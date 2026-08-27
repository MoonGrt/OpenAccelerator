OPENACCEL_HOME ?= $(abspath ../..)
-include $(OPENACCEL_HOME)/.config

BACKEND ?= auto
TOOL ?= $(if $(CONFIG_SBT),sbt,mill)

.DEFAULT_GOAL := compiler

compiler:
	python3 compiler/compiler_test.py

transformer-ops:
	python3 transformer_ops/transformer_ops_test.py

dag-runtime:
	$(MAKE) -C dag_runtime BACKEND=$(BACKEND) TOOL=$(TOOL) run

component-network:
	$(MAKE) -C component_network BACKEND=$(BACKEND) TOOL=$(TOOL) run

run: compiler transformer-ops dag-runtime component-network

clean:
	$(MAKE) -C dag_runtime clean
	$(MAKE) -C component_network clean
	rm -rf compiler/__pycache__ transformer_ops/__pycache__

.PHONY: compiler transformer-ops dag-runtime component-network run clean clean-all

clean-all: clean
