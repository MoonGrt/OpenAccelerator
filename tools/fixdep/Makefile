CC ?= gcc
BUILD := build

$(BUILD)/fixdep: fixdep.c
	@mkdir -p $(BUILD)
	$(CC) -O2 -Wall -Werror -o $@ $<

clean:
	rm -rf $(BUILD)

.PHONY: clean
