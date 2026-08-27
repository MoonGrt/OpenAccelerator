OPENACCEL_HOME ?= $(abspath ../../..)
BACKEND ?= verilog
TOOL ?= mill
BUILD := $(CURDIR)/build

run:
	python3 prepare.py
	$(MAKE) -C $(OPENACCEL_HOME)/sw BACKEND=$(BACKEND) TOOL=$(TOOL) WAVE=n \
	  NETWORK=$(CURDIR)/network.json PARAMS=$(BUILD)/params \
	  NETWORK_KIND=transformer NETWORK_MAPPING=generic \
	  NETWORK_ARRAY_M=2 NETWORK_ARRAY_N=2 NETWORK_ARRAY_MAX_K=4 \
	  INPUT=$(BUILD)/inputs.i8 OUTPUT=$(BUILD)/actual.bin run
	python3 $(OPENACCEL_HOME)/sw/framework/compare.py $(BUILD)/expected.bin $(BUILD)/actual.bin

clean:
	rm -rf build __pycache__

.PHONY: run clean clean-all
clean-all: clean
