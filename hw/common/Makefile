BUILD := ../build/common
CXX ?= g++

run: $(BUILD)/operator_test
	$(BUILD)/operator_test

$(BUILD)/operator_test: tests/operators.cpp
	@mkdir -p $(BUILD)
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror -o $@ $<

clean:
	rm -rf $(BUILD)

.PHONY: run clean
