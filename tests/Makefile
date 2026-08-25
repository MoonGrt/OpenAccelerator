MODEL ?= LeNet5
CNN_MODELS := LeNet5 TinyMLP TinyCNN DepthwiseCNN CNN4 SqueezeNet
TRANSFORMER_MODELS := TinyTransformer AttentionOnly MicroTransformer HybridTransformer
MODELS := $(CNN_MODELS) $(TRANSFORMER_MODELS)
MODEL_DIRS := $(addprefix cnn/,$(CNN_MODELS)) \
  $(addprefix transformer/,$(TRANSFORMER_MODELS))

model_dir = $(if $(filter $(1),$(TRANSFORMER_MODELS)),transformer/$(1),cnn/$(1))

.DEFAULT_GOAL := run

run:
	$(MAKE) -C $(call model_dir,$(MODEL)) run

networks:
	@for directory in $(MODEL_DIRS); do \
	  $(MAKE) -C $$directory run || exit $$?; \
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
