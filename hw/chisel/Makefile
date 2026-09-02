BACKEND_NAME := chisel
MILL_MODULE := chisel
MILL_NETWORK_MODULE := chiselNetwork
SBT_NETWORK_PROJECT := network
RTL_EXTENSION := sv
SYSTOLIC_GENERATOR := accel.TiledSystolicArrayElaborate
NETWORK_GENERATOR := accel.OpenAccelNetworkElaborate
CNN_GENERATOR := accel.OpenAccelCnnStructureElaborate
MATMUL_GENERATOR := compute.array.MatMulEngineElaborate
OPERATOR_GENERATOR := operators.OperatorTestTopElaborate
COMPONENT_GENERATOR := operators.ComponentElaborate

# CIRCT intentionally emits several modules in one file, widened arithmetic,
# and empty connections for deliberately disabled systolic boundary outputs.
# Every other Verilator warning remains fatal.
VERILATOR_LINT_FLAGS := -Wall -Wno-DECLFILENAME -Wno-WIDTH -Wno-UNUSED -Wno-PINCONNECTEMPTY

include ../common/scala-backend.mk
