MODEL ?= LeNet5
include models.mk
BACKEND ?= auto
TOOL ?= mill
WAVE ?=
BUILD_JOBS := $(shell nproc)
NETWORK_MAPPING ?= auto
NETWORK_ARRAY_M ?= 4
NETWORK_ARRAY_N ?= 4
NETWORK_ARRAY_MAX_K ?= 32
NETWORK_CONV_MAC_LANES ?= 1
NETWORK_DEPTHWISE_CHANNEL_LANES ?= 1
NETWORK_ARGS = BACKEND=$(BACKEND) TOOL=$(TOOL) WAVE=$(WAVE) \
  NETWORK_MAPPING=$(NETWORK_MAPPING) \
  NETWORK_ARRAY_M=$(NETWORK_ARRAY_M) NETWORK_ARRAY_N=$(NETWORK_ARRAY_N) \
  NETWORK_ARRAY_MAX_K=$(NETWORK_ARRAY_MAX_K) \
  NETWORK_CONV_MAC_LANES=$(NETWORK_CONV_MAC_LANES) \
  NETWORK_DEPTHWISE_CHANNEL_LANES=$(NETWORK_DEPTHWISE_CHANNEL_LANES) BUILD_JOBS=$(BUILD_JOBS)

model_dir = $(if $(filter $(1),$(TRANSFORMER_MODELS)),transformer/$(1),cnn/$(1))

.DEFAULT_GOAL := run

run:
	$(MAKE) -C $(call model_dir,$(MODEL)) $(NETWORK_ARGS) run

networks:
	@for model in $(CNN_MODELS); do \
	  $(MAKE) -C cnn/$$model $(NETWORK_ARGS) run || exit $$?; \
	done
	@for model in $(TRANSFORMER_MODELS); do \
	  $(MAKE) -C transformer/$$model $(NETWORK_ARGS) NETWORK_MAPPING=generic run || exit $$?; \
	done

clean:
	@for directory in $(MODEL_DIRS); do \
	  $(MAKE) -C $$directory clean || exit $$?; \
	done
	$(MAKE) -C unit clean

clean-all:
	@for directory in $(MODEL_DIRS); do \
	  $(MAKE) -C $$directory clean-all || exit $$?; \
	done
	$(MAKE) -C unit clean-all

.PHONY: run networks clean clean-all
