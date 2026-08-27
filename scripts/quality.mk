PYTHON ?= python3
RUFF ?= $(PYTHON) -m ruff
CLANG_FORMAT ?= clang-format
SCALAFMT ?= scalafmt
VERIBLE_FORMAT ?= verible-verilog-format
VERILATOR ?= verilator

PYTHON_SOURCES := $(shell find sw tests scripts -type f -name '*.py' \
  -not -path '*/build/*' -not -path '*/__pycache__/*' | sort)
CPP_SOURCES := $(shell find sw hw/common/tests -type f \
  \( -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.h' -o -name '*.hpp' \) \
  -not -path '*/build/*' | sort)
SCALA_SOURCES := $(shell find hw/chisel/src hw/spinal/src -type f -name '*.scala' | sort)
SYSTEMVERILOG_SOURCES := $(shell find hw/verilog/src/main/systemverilog -type f \
  \( -name '*.sv' -o -name '*.v' \) | sort)

format:
	$(RUFF) format $(PYTHON_SOURCES)
	$(CLANG_FORMAT) -i $(CPP_SOURCES)
	$(SCALAFMT) $(SCALA_SOURCES)
	$(VERIBLE_FORMAT) --inplace $(SYSTEMVERILOG_SOURCES)

format-check:
	$(RUFF) format --check $(PYTHON_SOURCES)
	$(CLANG_FORMAT) --dry-run --Werror $(CPP_SOURCES)
	$(SCALAFMT) --test $(SCALA_SOURCES)
	$(VERIBLE_FORMAT) --verify $(SYSTEMVERILOG_SOURCES)
	$(PYTHON) scripts/check_markdown_links.py

lint:
	$(RUFF) check $(PYTHON_SOURCES)
	$(PYTHON) -m compileall -q sw tests scripts
	$(PYTHON) scripts/check_backend_isolation.py
	$(MAKE) -C hw/verilog DESIGN=operators verilate

.PHONY: format format-check lint
