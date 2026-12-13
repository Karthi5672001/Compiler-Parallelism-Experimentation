#include <cstddef>
#include <cstdint>

// Container-indirect form: fixed-size member arrays. Schema v2
// base offsets name both buffers exactly (buf@0, idx@8192 bytes =
// 2048 int elems) and the static extents [0,8192) / [8192,12288)
// are disjoint, so the region emits with proved_disjoint.
struct Fixed {
  std::uint64_t buf[1024];
  int idx[1024];
};

extern "C" void container_member_array(Fixed *c, long long n) {
  for (long long i = 0; i < n; ++i)
    c->buf[static_cast<std::size_t>(c->idx[i])] +=
        static_cast<std::uint64_t>(i + 1);
}
