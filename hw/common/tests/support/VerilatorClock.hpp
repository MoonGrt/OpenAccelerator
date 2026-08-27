#pragma once

namespace openaccel::test {

// Advance one complete synchronous cycle while leaving the clock low.  The
// helper is intentionally DUT-agnostic so every backend uses identical edge
// ordering in component tests.
template <typename Device> void tick(Device &device) {
  device.clk = 0;
  device.eval();
  device.clk = 1;
  device.eval();
  device.clk = 0;
  device.eval();
}

} // namespace openaccel::test
