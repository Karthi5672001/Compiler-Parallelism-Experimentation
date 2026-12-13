#include <cstddef>
#include <cstdint>

// Two distinct containers: output buffer is out->buf, index stream
// is in->idx. Schema v2 base offsets name both exactly (buf field
// offset 0, idx field offset 8 bytes = 2 int elems); distinct
// roots keep the runtime alias obligation (required).
struct Container {
  std::uint64_t *buf;
  const int *idx;
};

extern "C" void container_two_fields(Container *out, Container *in,
                                     long long n) {
  for (long long i = 0; i < n; ++i)
    out->buf[static_cast<std::size_t>(in->idx[i])] +=
        static_cast<std::uint64_t>(i + 1);
}
