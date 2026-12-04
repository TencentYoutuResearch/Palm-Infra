#pragma once
// Storage-format conversions shared by operator domains (shader only).
inline float round_bf16(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16) & 1u);
    return as_type<float>(bits & 0xffff0000u);
}
inline float decode_e4m3(uchar code) {
    uint exponent = (code >> 3) & 15, mantissa = code & 7;
    if(exponent==15 && mantissa==7)return as_type<float>(0x7fc00000u);
    uint sign=uint(code & 128)<<24;
    if(exponent)return as_type<float>(sign | ((exponent+120u)<<23) | (mantissa<<20));
    float value=float(mantissa)*(1.0f/512.0f);
    return as_type<float>(as_type<uint>(value)|sign);
}
inline float decode_e2m1(uchar code) {
    uint magnitude=code&7;
    uint bits=magnitude<2?magnitude*0x3f000000u:0x3f000000u+(magnitude<<22);
    return as_type<float>(bits | (uint(code&8)<<28));
}
