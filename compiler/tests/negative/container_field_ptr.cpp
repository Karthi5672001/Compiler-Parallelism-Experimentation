#include <cstddef>
#include <cstdint>

// Container-indirect form: the index and output buffers are pointer
// FIELDS of a struct, loaded on every iteration. Both bases resolve
// to the same root (%c), so the alias policy refuses outright
// (SameStorage). Emission would also misname the buffers: %c is the
// container, not either buffer, and the schema has no
// base-offset/field binding to name the fields exactly. Refusal
// stays (Scaling S4 item 4: only where evidence can be exact).
struct Container {
  std::uint64_t *buf;
  const int *idx;
};

extern "C" void container_field_ptr(Container *c, long long n) {
  for (long long i = 0; i < n; ++i)
    c->buf[static_cast<std::size_t>(c->idx[i])] +=
        static_cast<std::uint64_t>(i + 1);
}
