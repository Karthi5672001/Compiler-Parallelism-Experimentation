#include <cstddef>
#include <cstdint>

// Container-indirect form: fixed-size member arrays. The two fields
// ARE disjoint storage (distinct struct members), so aliasing could
// in principle be proved -- but both bases name the same root (%c)
// and the schema has no base byte-offset to distinguish buf@0 from
// idx@8192. Without that, the emitted names would misidentify both
// buffers. Evidence cannot be made exact within the current
// schema, so the refusal stays.
struct Fixed {
  std::uint64_t buf[1024];
  int idx[1024];
};

extern "C" void container_member_array(Fixed *c, long long n) {
  for (long long i = 0; i < n; ++i)
    c->buf[static_cast<std::size_t>(c->idx[i])] +=
        static_cast<std::uint64_t>(i + 1);
}
