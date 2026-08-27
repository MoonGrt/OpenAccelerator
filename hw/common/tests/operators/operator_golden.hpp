#pragma once

#include <algorithm>
#include <cstdint>

namespace openaccel::test {

template <typename T> T clampValue(T value, T minimum, T maximum) {
  return std::min(std::max(value, minimum), maximum);
}

inline int64_t arithmeticShift(int64_t value, unsigned shift) {
  if (shift == 0)
    return value;
  const uint64_t denominator = uint64_t{1} << shift;
  if (value >= 0)
    return value / static_cast<int64_t>(denominator);
  const uint64_t magnitude = static_cast<uint64_t>(-value);
  return -static_cast<int64_t>((magnitude + denominator - 1) / denominator);
}

inline uint8_t requantize(int32_t value, unsigned shift, bool roundNearest, bool unsignedOutput) {
  int64_t scaled = value;
  if (shift != 0) {
    if (roundNearest) {
      const uint64_t magnitude = value < 0 ? static_cast<uint64_t>(-static_cast<int64_t>(value))
                                           : static_cast<uint64_t>(value);
      const uint64_t rounded = (magnitude + (uint64_t{1} << (shift - 1))) >> shift;
      scaled = value < 0 ? -static_cast<int64_t>(rounded) : static_cast<int64_t>(rounded);
    } else {
      scaled = arithmeticShift(value, shift);
    }
  }
  if (unsignedOutput)
    return static_cast<uint8_t>(clampValue<int64_t>(scaled, 0, 255));
  return static_cast<uint8_t>(static_cast<int8_t>(clampValue<int64_t>(scaled, -128, 127)));
}

inline int8_t activate(int8_t value, unsigned mode, uint8_t parameter) {
  int32_t activated = value;
  if (mode == 1) {
    activated = std::max<int32_t>(value, 0);
  } else if (mode == 2) {
    activated = clampValue<int32_t>(value, 0, parameter);
  } else if (mode == 3 && value < 0) {
    activated = static_cast<int32_t>(arithmeticShift(value * parameter, 7));
  } else if (mode == 4 || mode == 5) {
    if (parameter == 0)
      return 0;
    const int32_t gate = clampValue<int32_t>(value + parameter, 0, 2 * parameter);
    activated = value * gate / (2 * parameter);
  }
  return static_cast<int8_t>(clampValue<int32_t>(activated, -128, 127));
}

} // namespace openaccel::test
