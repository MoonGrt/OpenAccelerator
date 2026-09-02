OPENACCEL_HOME ?= $(abspath ../..)
-include $(OPENACCEL_HOME)/.config

BACKEND ?= auto
TOOL ?= $(if $(CONFIG_SBT),sbt,mill)

.DEFAULT_GOAL := compiler

compiler:
	python3 $(OPENACCEL_HOME)/scripts/generate_opcodes.py --check
	python3 compiler/compiler_test.py

transformer-ops:
	python3 transformer_ops/transformer_ops_test.py

baselines:
	python3 $(OPENACCEL_HOME)/scripts/check_model_baselines.py

dag-runtime:
	$(MAKE) -C dag_runtime BACKEND=$(BACKEND) TOOL=$(TOOL) run

component-network:
	$(MAKE) -C component_network BACKEND=$(BACKEND) TOOL=$(TOOL) NETWORK_FILE=network.json run
	$(MAKE) -C component_network BACKEND=$(BACKEND) TOOL=$(TOOL) NETWORK_FILE=network_embedding.json run
	$(MAKE) -C component_network BACKEND=$(BACKEND) TOOL=$(TOOL) NETWORK_FILE=network_gather.json run
	$(MAKE) -C component_network BACKEND=$(BACKEND) TOOL=$(TOOL) NETWORK_FILE=network_per_channel.json run
	$(MAKE) -C component_network BACKEND=$(BACKEND) TOOL=$(TOOL) NETWORK_FILE=network_text_encoder.json run
	$(MAKE) -C component_network BACKEND=$(BACKEND) TOOL=$(TOOL) NETWORK_FILE=network_int4.json run
	$(MAKE) -C component_network BACKEND=$(BACKEND) TOOL=$(TOOL) NETWORK_FILE=network_sparse2of4.json run
	$(MAKE) -C component_network BACKEND=$(BACKEND) TOOL=$(TOOL) \
	  NETWORK_FILE=network_depthwise_tail.json NETWORK_KIND=cnn NETWORK_MAPPING=structural \
	  NETWORK_DEPTHWISE_CHANNEL_LANES=4 run
	$(MAKE) -C component_network BACKEND=$(BACKEND) TOOL=$(TOOL) \
	  NETWORK_FILE=network_depthwise_tail.json NETWORK_KIND=cnn NETWORK_MAPPING=shared \
	  NETWORK_DEPTHWISE_CHANNEL_LANES=4 run

run: compiler transformer-ops baselines dag-runtime component-network

clean:
	$(MAKE) -C dag_runtime clean
	$(MAKE) -C component_network clean
	rm -rf compiler/__pycache__ transformer_ops/__pycache__

.PHONY: compiler transformer-ops baselines dag-runtime component-network run clean clean-all

clean-all: clean
