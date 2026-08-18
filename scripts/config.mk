COLOR_RED := $(shell echo "\033[1;31m")
COLOR_END := $(shell echo "\033[0m")

ifeq ($(wildcard $(OPENACCEL_HOME)/.config),)
$(warning $(COLOR_RED)Warning: .config does not exist; run 'make cnn_verilog_defconfig' or 'make menuconfig'.$(COLOR_END))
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

savedefconfig: $(CONF)
	$(Q)mkdir -p $(OPENACCEL_HOME)/configs
	$(Q)cd $(OPENACCEL_HOME) && $< $(silent) --savedefconfig=configs/defconfig $(Kconfig)

%defconfig: $(CONF) $(FIXDEP)
	$(Q)cd $(OPENACCEL_HOME) && $< $(silent) --defconfig=configs/$@ $(Kconfig)
	$(Q)cd $(OPENACCEL_HOME) && $< $(silent) --syncconfig $(Kconfig)

help:
	@echo "OpenAccel targets:"
	@echo "  cnn_{verilog,chisel,spinal}_defconfig"
	@echo "  menuconfig / savedefconfig"
	@echo "  make / run                 default LeNet5 runtime regression"
	@echo "  make run MODEL=TinyCNN     run one configured network"
	@echo "  make networks              run all four networks on one backend"
	@echo "  make networks-all          run all networks on all three backends"
	@echo "  build / rtl / verilate / wave"
	@echo "  legacy-cnn BACKEND=<backend>  fixed LeNet5 top regression"
	@echo "  operators BACKEND=<backend> / operators-all"
	@echo "  clean / clean-all / distclean"

distclean: clean-all
	-$(RM) -r $(rm-distclean)

.PHONY: menuconfig savedefconfig help distclean
