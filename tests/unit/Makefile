OPENACCEL_HOME ?= $(abspath ../..)
-include $(OPENACCEL_HOME)/.config

BACKEND ?= auto
TOOL ?= $(if $(CONFIG_SBT),sbt,mill)
WAVE ?= n

.DEFAULT_GOAL := operators

compiler:
	python3 compiler/compiler_test.py

operators:
	$(MAKE) -C $(OPENACCEL_HOME) BACKEND=$(BACKEND) TOOL=$(TOOL) operators

systolic-array:
	$(MAKE) -C $(OPENACCEL_HOME) BACKEND=$(BACKEND) TOOL=$(TOOL) WAVE=$(WAVE) DESIGN=tpu run

run: compiler operators systolic-array

clean:
	rm -rf compiler/__pycache__

.PHONY: compiler operators systolic-array run clean clean-all

clean-all: clean
