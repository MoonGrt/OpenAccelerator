#include "VOperatorTestTop.h"
#include "operator_tests.hpp"
#include "verilated.h"

#include <cstdio>

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  VOperatorTestTop device;
  runOperatorTests(device);
  std::puts("Cross-backend neural-network operator tests: PASS");
  return 0;
}
