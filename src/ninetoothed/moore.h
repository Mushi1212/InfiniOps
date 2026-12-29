#ifndef INFINI_OPS_NINETOOTHED_MOORE_H_
#define INFINI_OPS_NINETOOTHED_MOORE_H_

#ifdef WITH_MOORE
#include "operator.h"

namespace infini::ops {

// Probe NineToothed first, then preserve the original order of every other
// compiled provider. An absent slot contributes an empty list as usual.
template <typename Key>
struct ActiveImplementations<Key, Device::Type::kMoore> {
 private:
  static constexpr std::size_t kSlot = 9;

  template <std::size_t... I>
  static auto Ordered(std::index_sequence<I...>)
      -> std::index_sequence<kSlot, (I < kSlot ? I : I + 1)...>;

 public:
  using type = typename detail::ActiveImplementationsHelper<
      Key, Device::Type::kMoore,
      decltype(Ordered(
          std::make_index_sequence<kMaxImplementations - 1>{}))>::type;
};

}  // namespace infini::ops
#endif

#endif  // INFINI_OPS_NINETOOTHED_MOORE_H_
