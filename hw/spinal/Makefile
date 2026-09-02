BACKEND_NAME := spinal
MILL_MODULE := spinal
MILL_NETWORK_MODULE := spinalNetwork
SBT_NETWORK_PROJECT := network
RTL_EXTENSION := v
SYSTOLIC_GENERATOR := accel.TiledSystolicArrayGen
NETWORK_GENERATOR := accel.OpenAccelNetworkGen
CNN_GENERATOR := accel.OpenAccelCnnStructureGen
MATMUL_GENERATOR := compute.array.MatMulEngineGen
OPERATOR_GENERATOR := operators.OperatorTestTopGen
COMPONENT_GENERATOR := operators.ComponentElaborate
BACKEND_CLEAN_ALL := build simWorkspace

# SpinalHDL emits widened divide/shift intermediates and debug enum strings.
# These generated-code warnings are locally exempted; all others remain fatal.
VERILATOR_LINT_FLAGS := -Wall -Wno-WIDTH -Wno-UNUSED

include ../common/scala-backend.mk

systolic-array-unit:
	@if [ "$(TOOL)" = sbt ]; then \
	  sbt -batch "Test / runMain systolic_array.TiledSystolicArrayTest"; \
	else \
	  mill -i spinalTest.runMain systolic_array.TiledSystolicArrayTest; \
	fi

.PHONY: systolic-array-unit
