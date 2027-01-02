#ifndef INFINI_OPS_COMMON_OPERATOR_CHECK_H_
#define INFINI_OPS_COMMON_OPERATOR_CHECK_H_

#include <cassert>
#include <cstdio>

namespace infini::ops::detail {

// A failed device launch cannot be retried by dispatch after it may have
// modified the output. Keep the diagnostic in release builds as well.
inline void OperatorFailure(const char* file, int line, const char* function,
                            const char* operation, long long status) {
  std::fprintf(stderr, "%s:%d: %s: error: %s (status %lld)\n", file, line,
               function, operation, status);
  assert(false && "Operator execution failed.");
}

}  // namespace infini::ops::detail

#define INFINI_OPS_FAILURE(operation, status) \
  ::infini::ops::detail::OperatorFailure(     \
      __FILE__, __LINE__, __func__, operation, static_cast<long long>(status))

#endif
