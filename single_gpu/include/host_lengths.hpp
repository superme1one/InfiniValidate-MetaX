#pragma once
#include <cstddef>
#include <cstdint>
// Host-only predicate. Never reads a device pointer. Nonuniform requests fall back.
namespace iv_maca {
__attribute__((visibility("hidden"))) inline bool uniform_lengths(const int32_t *past, const int32_t *total,
                            size_t batch, size_t query_len) {
    if (!past || !total || batch == 0 || query_len == 0 || query_len > INT32_MAX)
        return false;
    if (past[0] < 0 || total[0] <= past[0]
        || int64_t(total[0]) - past[0] != int64_t(query_len)) return false;
    for (size_t i = 1; i < batch; ++i)
        if (past[i] != past[0] || total[i] != total[0]) return false;
    return true;
}
}
