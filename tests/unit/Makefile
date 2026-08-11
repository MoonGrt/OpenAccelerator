OPENACCEL_HOME ?= $(abspath ../..)
-include $(OPENACCEL_HOME)/.config

BACKEND ?= auto
TOOL ?= $(if $(CONFIG_SBT),sbt,mill)
WAVE ?= n

.DEFAULT_GOAL := operators

operators:
	$(MAKE) -C $(OPENACCEL_HOME) BACKEND=$(BACKEND) TOOL=$(TOOL) operators

systolic-array:
	$(MAKE) -C $(OPENACCEL_HOME) BACKEND=$(BACKEND) TOOL=$(TOOL) WAVE=$(WAVE) DESIGN=tpu run

run: operators systolic-array

clean:
	@true

.PHONY: operators systolic-array run clean
