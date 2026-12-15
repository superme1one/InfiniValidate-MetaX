#pragma once
#include <cstddef>
// Experimental MHA prefill case only. All other cases retain original dispatch.
static inline bool iv_rope_prefill64(bool bf16, bool i64, bool neox,
        bool batched, std::size_t batch, std::size_t heads,
        std::size_t sequence, std::size_t table, int device_limit) {
    return bf16 && i64 && neox && batched && batch == 16 && heads == 28
        && sequence > 1 && table == 64 && device_limit >= 64;
}
