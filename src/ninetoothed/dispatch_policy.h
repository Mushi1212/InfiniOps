#ifndef INFINI_OPS_NINETOOTHED_DISPATCH_POLICY_H_
#define INFINI_OPS_NINETOOTHED_DISPATCH_POLICY_H_

#include <cstddef>

#include "device.h"

namespace infini::ops::ninetoothed {

// C500 BF16 measurements showed no consistent gain at 32 rows and faster
// tiled kernels at 128 rows. Use the intermediate power of two as a
// scheduling heuristic, not a shape constraint.
constexpr bool UseRowTiles(Device::Type device, std::size_t rows) {
  constexpr std::size_t kMinRows = 64;
  return device == Device::Type::kMetax && rows >= kMinRows;
}

// MUSA also benefits from linear cache writes during single-token decode.
constexpr bool UseFlatCache(Device::Type device, std::size_t tokens) {
  return device == Device::Type::kMoore || UseRowTiles(device, tokens);
}

}  // namespace infini::ops::ninetoothed

#endif
