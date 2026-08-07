#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>

static int8_t activate(int32_t value, unsigned shift) {
  if (value <= 0) return 0;
  int64_t rounded = value;
  if (shift) rounded = (rounded + (int64_t{1} << (shift - 1))) >> shift;
  return static_cast<int8_t>(std::min<int64_t>(rounded, 127));
}

int main() {
  const std::array<int8_t, 4> pixels{{1, -2, 3, 4}};
  const std::array<int8_t, 4> kernel{{2, 1, -1, 3}};
  int32_t convolution = 0;
  for (unsigned i = 0; i < pixels.size(); ++i)
    convolution += pixels[i] * kernel[i];
  if (convolution != 9) return 1;

  if (activate(convolution, 0) != 9 || activate(-1, 3) != 0 ||
      activate(11, 2) != 3 || activate(100000, 1) != 127) return 1;

  const std::array<int8_t, 4> poolValues{{-4, 7, 2, 6}};
  if (*std::max_element(poolValues.begin(), poolValues.end()) != 7) return 1;

  const std::array<int8_t, 4> fcWeight{{1, 2, 3, 4}};
  int32_t fc = 5;
  for (unsigned i = 0; i < pixels.size(); ++i) fc += pixels[i] * fcWeight[i];
  if (fc != 27) return 1;

  // Strict greater-than updates preserve the lowest index on equal scores.
  const std::array<int32_t, 4> scores{{4, 9, 9, -2}};
  unsigned best = 0;
  for (unsigned i = 1; i < scores.size(); ++i)
    if (scores[i] > scores[best]) best = i;
  if (best != 1) return 1;

  std::puts("Neural-network operator reference tests: PASS");
  return 0;
}
