// Embedded requirements metadata (V5.12).
//
// The LLVM pass emits, for each recognised region, a record
//
//     "SEML" | u32 version | u32 length | JSON requirements
//
// into a versioned metadata section:
//   Mach-O: __DATA,__sem_leases
//   ELF:    sem_leases
//
// Unsupported systems ignore the section and execute the
// conventional path; a missing section, unknown magic or unknown
// version is treated as "no metadata".

#include "semantic_leases.hpp"

#include <cstring>

#if defined(__APPLE__)
#include <mach-o/getsect.h>
#include <mach-o/ldsyms.h>
#endif

namespace {

std::uint32_t read_u32_le(const unsigned char* p) {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) |
           (static_cast<std::uint32_t>(p[3]) << 24);
}

constexpr std::uint32_t kMetadataVersion = 1;
constexpr std::size_t kRecordHeaderBytes = 12;  // magic + version + length

}  // namespace

std::vector<std::string> read_embedded_requirements_records() {
    std::vector<std::string> records;

    const unsigned char* data = nullptr;
    unsigned long size = 0;

#if defined(__APPLE__)
    data = getsectiondata(&_mh_execute_header, "__DATA", "__sem_leases",
                          &size);
#elif defined(__ELF__) && (defined(__GNUC__) || defined(__clang__))
    extern char __start_sem_leases[] __attribute__((weak));
    extern char __stop_sem_leases[] __attribute__((weak));
    if (__start_sem_leases != nullptr && __stop_sem_leases != nullptr) {
        data = reinterpret_cast<const unsigned char*>(__start_sem_leases);
        size = static_cast<unsigned long>(
            __stop_sem_leases - __start_sem_leases);
    }
#else
    // PE/COFF and other object formats have no start/stop section
    // symbols. Embedded metadata is unavailable there and the
    // conventional (non-lease) path runs.
#endif

    if (data == nullptr || size == 0) {
        return records;
    }

    std::size_t pos = 0;
    while (pos + kRecordHeaderBytes <= size) {
        if (std::memcmp(data + pos, "SEML", 4) == 0) {
            const std::uint32_t version = read_u32_le(data + pos + 4);
            const std::uint32_t length = read_u32_le(data + pos + 8);
            if (version == kMetadataVersion &&
                pos + kRecordHeaderBytes + length <= size) {
                records.emplace_back(
                    reinterpret_cast<const char*>(data + pos +
                                                  kRecordHeaderBytes),
                    length);
                pos += kRecordHeaderBytes + length;
                continue;
            }
        }
        ++pos;
    }

    return records;
}
