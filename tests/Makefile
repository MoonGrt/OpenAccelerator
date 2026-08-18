MODEL ?= LeNet5
MODELS := LeNet5 TinyMLP TinyCNN DepthwiseCNN

.DEFAULT_GOAL := run

run:
	$(MAKE) -C $(MODEL) run

networks:
	@for model in $(MODELS); do $(MAKE) -C $$model run || exit $$?; done

clean:
	@for model in $(MODELS); do $(MAKE) -C $$model clean || exit $$?; done
	$(MAKE) -C unit clean
	rm -rf framework/__pycache__

clean-all:
	@for model in $(MODELS); do $(MAKE) -C $$model clean-all || exit $$?; done
	$(MAKE) -C unit clean-all

.PHONY: run networks clean clean-all
