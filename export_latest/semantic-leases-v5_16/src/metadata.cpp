// Embedded requirements metadata (V5.12).
//
// The LLVM pass emits, for each recognised region, a record
//
//     "SEML" | u32 version | u32 length | JSON requirements
//
// into a versioned metadata section:
//   Mach-O: __DATA,__sem_leases
//   ELF:    sem_leases
//   PE/COFF: sem_leas (COFF section names are 8 bytes; the pass
//            names the section exactly that on Windows triples)
//
// Unsupported systems ignore the section and execute the
// conventional path; a missing section, unknown magic or unknown
// version is treated as "no metadata".

#include "semantic_leases.hpp"

#include <cstring>

#if defined(__APPLE__)
#include <mach-o/getsect.h>
#include <mach-o/ldsyms.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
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
#elif defined(_WIN32)
    // PE/COFF has no __start_/__stop_ section symbols; walk the
    // main image's section table (the runtime is statically linked
    // into the executable carrying the records) for "sem_leas".
    const auto* base = reinterpret_cast<const unsigned char*>(
        GetModuleHandleW(nullptr));
    if (base != nullptr) {
        const auto* dos =
            reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
        if (dos->e_magic == IMAGE_DOS_SIGNATURE && dos->e_lfanew > 0) {
            const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(
                base + dos->e_lfanew);
            if (nt->Signature == IMAGE_NT_SIGNATURE) {
                const IMAGE_SECTION_HEADER* sec = IMAGE_FIRST_SECTION(nt);
                for (WORD i = 0; i < nt->FileHeader.NumberOfSections;
                     ++i, ++sec) {
                    if (std::memcmp(sec->Name, "sem_leas", 8) == 0) {
                        data = base + sec->VirtualAddress;
                        size = sec->Misc.VirtualSize != 0
                                   ? sec->Misc.VirtualSize
                                   : sec->SizeOfRawData;
                        break;
                    }
                }
            }
        }
    }
#else
    // Other object formats: no section walk available; embedded
    // metadata is unavailable and the conventional path runs.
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
