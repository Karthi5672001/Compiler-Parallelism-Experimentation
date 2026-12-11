#include <cstddef>
#include <cstdint>

// Different parameter names: recognition must not depend on source
// identifiers; the pass must report the actual base names from the IR.
extern "C" void indirect_add_variable_names(const int *idx,
                                            std::uint64_t *out,
                                            long long count) {
  for (long long k = 0; k < count; ++k) {
    out[static_cast<std::size_t>(idx[k])] +=
        static_cast<std::uint64_t>(k + 1);
  }
}
