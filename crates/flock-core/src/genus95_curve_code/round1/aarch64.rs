//! NEON forms of the vector operations of the round-1 kernel.

pub(super) use std::arch::aarch64::{
    uint8x16_t as Plane, uint64x2_t as WordPair, vandq_u8 as and, vandq_u64 as and_words,
    vbslq_u8 as select_bits, vcombine_u8 as join_halves, vdupq_n_u8 as splat_u8,
    vdupq_n_u64 as splat_u64, veorq_u8 as xor, veorq_u64 as xor_words, vgetq_lane_u64 as lane_u64,
    vld1_u8 as load_half, vld1q_u8 as load_plane, vreinterpretq_u64_u8 as as_words,
    vshlq_n_u8 as shift_left_u8, vshrq_n_u8 as shift_right_u8, vst1q_u8 as store_plane,
};
use std::arch::aarch64::{
    vmull_p64, vreinterpretq_u8_u16, vreinterpretq_u8_u32, vreinterpretq_u8_u64,
    vreinterpretq_u16_u8, vreinterpretq_u32_u8, vreinterpretq_u64_p128, vreinterpretq_u64_u8,
    vtrn1q_u8, vtrn1q_u16, vtrn1q_u32, vtrn1q_u64, vtrn2q_u8, vtrn2q_u16, vtrn2q_u32, vtrn2q_u64,
};

#[inline(always)]
pub(super) unsafe fn clmul64(a: u64, b: u64) -> WordPair {
    unsafe { vreinterpretq_u64_p128(vmull_p64(a, b)) }
}

#[inline]
pub(super) unsafe fn transpose16x16(r: &mut [Plane; 16]) {
    unsafe {
        for i in 0..16 {
            if i & 1 == 0 {
                let (x, y) = (r[i], r[i + 1]);
                r[i] = vtrn1q_u8(x, y);
                r[i + 1] = vtrn2q_u8(x, y);
            }
        }
        for i in 0..16 {
            if i & 2 == 0 {
                let x = vreinterpretq_u16_u8(r[i]);
                let y = vreinterpretq_u16_u8(r[i + 2]);
                r[i] = vreinterpretq_u8_u16(vtrn1q_u16(x, y));
                r[i + 2] = vreinterpretq_u8_u16(vtrn2q_u16(x, y));
            }
        }
        for i in 0..16 {
            if i & 4 == 0 {
                let x = vreinterpretq_u32_u8(r[i]);
                let y = vreinterpretq_u32_u8(r[i + 4]);
                r[i] = vreinterpretq_u8_u32(vtrn1q_u32(x, y));
                r[i + 4] = vreinterpretq_u8_u32(vtrn2q_u32(x, y));
            }
        }
        for i in 0..16 {
            if i & 8 == 0 {
                let x = vreinterpretq_u64_u8(r[i]);
                let y = vreinterpretq_u64_u8(r[i + 8]);
                r[i] = vreinterpretq_u8_u64(vtrn1q_u64(x, y));
                r[i + 8] = vreinterpretq_u8_u64(vtrn2q_u64(x, y));
            }
        }
    }
}
