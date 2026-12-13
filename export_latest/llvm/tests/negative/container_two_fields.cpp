#include <cstddef>
#include <cstdint>

// Two distinct containers: output buffer is out->buf, index stream
// is in->idx. Distinct roots, so the alias policy alone would emit
// (MayAlias -> runtime obligation) naming the bases "out"/"in" --
// the containers, not the buffers. Field slots cannot be named
// exactly without a schema base-offset binding; refusal required.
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
