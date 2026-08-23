MODEL ?= LeNet5
MODELS := LeNet5 TinyMLP TinyCNN DepthwiseCNN TinyTransformer

.DEFAULT_GOAL := run

run:
	$(MAKE) -C $(MODEL) run

networks:
	@for model in $(MODELS); do $(MAKE) -C $$model run || exit $$?; done

clean:
	@for model in $(MODELS); do $(MAKE) -C $$model clean || exit $$?; done
	$(MAKE) -C Unit clean

clean-all:
	@for model in $(MODELS); do $(MAKE) -C $$model clean-all || exit $$?; done
	$(MAKE) -C Unit clean-all

.PHONY: run networks clean clean-all
