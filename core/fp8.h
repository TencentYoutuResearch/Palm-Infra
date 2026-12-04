#pragma once

#include <cstddef>
#include <cstdint>

namespace mollm {

// Validate the domain of the bias-only E4M3FN -> FP32 conversion. This
// excludes zero, FP8 subnormals, negative values and NaNs. Empty input does
// not establish the property. The OR reduction permits vectorized scans.
inline bool e4m3fn_all_positive_normal(const uint8_t* codes, std::size_t count) {
    if(!codes || !count)return false;
    uint8_t invalid=0;
    for(std::size_t i=0;i<count;++i)invalid|=uint8_t(uint8_t(codes[i]-8u)>118u);
    return invalid==0;
}

} // namespace mollm
