COLOR_RED := $(shell echo "\033[1;31m")
COLOR_END := $(shell echo "\033[0m")

ifeq ($(wildcard $(OPENACCEL_HOME)/.config),)
$(warning $(COLOR_RED)Warning: .config does not exist; run 'make menuconfig'.$(COLOR_END))
endif

Q := @
KCONFIG_PATH := $(OPENACCEL_HOME)/tools/kconfig
FIXDEP_PATH := $(OPENACCEL_HOME)/tools/fixdep
Kconfig := $(OPENACCEL_HOME)/Kconfig
CONF := $(KCONFIG_PATH)/build/conf
MCONF := $(KCONFIG_PATH)/build/mconf
FIXDEP := $(FIXDEP_PATH)/build/fixdep
silent := -s
rm-distclean := sw/include/generated sw/include/config .config .config.old

$(CONF):
	$(Q)$(MAKE) $(silent) -C $(KCONFIG_PATH) NAME=conf
$(MCONF):
	$(Q)$(MAKE) $(silent) -C $(KCONFIG_PATH) NAME=mconf
$(FIXDEP):
	$(Q)$(MAKE) $(silent) -C $(FIXDEP_PATH)

menuconfig: $(MCONF) $(CONF) $(FIXDEP)
	$(Q)cd $(OPENACCEL_HOME) && $(MCONF) $(Kconfig)
	$(Q)cd $(OPENACCEL_HOME) && $(CONF) $(silent) --syncconfig $(Kconfig)

help:
	@echo "OpenAccel targets:"
	@echo "  menuconfig                configure the project"
	@echo "  make / run                 default LeNet5 runtime regression"
	@echo "  make run MODEL=DepthwiseCNN  run one configured network"
	@echo "  NETWORK_MAPPING=structural|shared  select CNN mapping"
	@echo "  NETWORK_CONV_MAC_LANES=1|2|4|8  set convolution reduction parallelism"
	@echo "  NETWORK_DEPTHWISE_CHANNEL_LANES=1|2|4|8  set depthwise channel parallelism"
	@echo "  NETWORK_ARRAY_M/N/MAX_K=<n>      set matrix-engine geometry"
	@echo "  Parallel build jobs automatically use all CPUs reported by nproc"
	@echo "  make networks              run all five networks on one backend"
	@echo "  make networks-all          run all networks on all three backends"
	@echo "  benchmark                 write phased build/runtime performance JSON"
	@echo "  qor                       compare CNN reduction/channel lane synthesis"
	@echo "  cache-check               verify zero-rebuild incremental behavior"
	@echo "  build / rtl / verilate"
	@echo "  wave                      open an existing VCD (run with WAVE=y first)"
	@echo "  operators BACKEND=<backend> / operators-all"
	@echo "  unit / components / format / format-check / lint / check"
	@echo "  clean / clean-all / distclean"

distclean: clean-all
	-$(RM) -r $(rm-distclean)

.PHONY: menuconfig help distclean
