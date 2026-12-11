//! x86-64 forms of the vector operations of the round-1 kernel, on 128-bit
//! SSE2 vectors. The 16×16 byte transpose uses AVX-512 VBMI when the build
//! enables it. `clmul64` uses PCLMULQDQ when the build enables it and the
//! software routine otherwise.
//!
//! The shared kernel calls the same operations on both architectures.
//! The x86 wrappers are unsafe to match the NEON intrinsics.
//! Each `load_half` reads eight bytes from a possibly unaligned row.

pub(super) use std::arch::x86_64::{
    __m128i as Plane, __m128i as WordPair, _mm_and_si128 as and, _mm_and_si128 as and_words,
    _mm_loadu_si64 as load_half, _mm_unpacklo_epi64 as join_halves, _mm_xor_si128 as xor,
    _mm_xor_si128 as xor_words,
};
pub(super) use std::convert::identity as as_words;
use std::{arch::x86_64 as x86, mem::transmute};

/// Each byte moves to its 8-bit index rotated one bit right (VBMI) or left
/// (SSE2). Four passes swap the 4-bit row and column indices, transposing
/// the tile.
pub(super) unsafe fn transpose16x16(rows: &mut [Plane; 16]) {
    for _ in 0..4 {
        #[cfg(target_feature = "avx512vbmi")]
        unsafe {
            let [a, b, c, d] = transmute::<[Plane; 16], [x86::__m512i; 4]>(*rows);
            let index = |odd| transmute(std::array::from_fn::<_, 64, _>(|i| 2 * i as u8 + odd));
            let pick = |lo, hi, odd| x86::_mm512_permutex2var_epi8(lo, index(odd), hi);
            let next = [pick(a, b, 0), pick(c, d, 0), pick(a, b, 1), pick(c, d, 1)];
            *rows = transmute::<[x86::__m512i; 4], [Plane; 16]>(next);
        }
        #[cfg(not(target_feature = "avx512vbmi"))]
        transpose_pass_sse2(rows);
    }
}

/// One pass of the SSE2 transpose. A build with AVX-512 VBMI does not call it,
/// and `transposes_match_the_definition` runs it in every build.
#[cfg_attr(target_feature = "avx512vbmi", allow(dead_code))]
fn transpose_pass_sse2(rows: &mut [Plane; 16]) {
    for (i, (a, b)) in std::iter::zip(*rows, (*rows).into_iter().skip(8)).enumerate() {
        rows[2 * i] = unsafe { x86::_mm_unpacklo_epi8(a, b) };
        rows[2 * i + 1] = unsafe { x86::_mm_unpackhi_epi8(a, b) };
    }
}

pub(super) unsafe fn lane_u64<const I: i32>(a: WordPair) -> u64 {
    unsafe { transmute::<WordPair, [u64; 2]>(a)[I as usize] }
}
pub(super) unsafe fn splat_u8(a: u8) -> Plane {
    unsafe { x86::_mm_set1_epi8(a as i8) }
}
pub(super) unsafe fn splat_u64(a: u64) -> WordPair {
    unsafe { x86::_mm_set1_epi64x(a as i64) }
}

pub(super) unsafe fn clmul64(a: u64, b: u64) -> WordPair {
    #[cfg(target_feature = "pclmulqdq")]
    unsafe {
        x86::_mm_clmulepi64_si128::<0>(splat_u64(a), splat_u64(b))
    }
    #[cfg(not(target_feature = "pclmulqdq"))]
    clmul64_software(a, b)
}

/// `clmul64` for a build without PCLMULQDQ. A build with PCLMULQDQ does not
/// call it, and `clmul64_matches_software` runs it in every build.
#[cfg_attr(target_feature = "pclmulqdq", allow(dead_code))]
fn clmul64_software(a: u64, b: u64) -> WordPair {
    unsafe { transmute::<[u64; 2], _>(crate::field::gf2_128::software::clmul64(a, b).into()) }
}

/// # Safety
/// `p` must point to 16 readable bytes.
pub(super) unsafe fn load_plane(p: *const u8) -> Plane {
    // SAFETY: the caller guarantees the 16 bytes and the load is unaligned.
    unsafe { x86::_mm_loadu_si128(p.cast()) }
}
/// # Safety
/// `p` must point to 16 writable bytes.
pub(super) unsafe fn store_plane(p: *mut u8, a: Plane) {
    // SAFETY: the caller guarantees the 16 bytes and the store is unaligned.
    unsafe { x86::_mm_storeu_si128(p.cast(), a) }
}
/// Takes each bit from `a` where `mask` is set and from `b` elsewhere.
pub(super) unsafe fn select_bits(mask: Plane, a: Plane, b: Plane) -> Plane {
    unsafe { xor(b, and(mask, xor(a, b))) }
}

// Mask each byte after the word shift so no bit crosses into its neighbor.
pub(super) unsafe fn shift_left_u8<const N: i32>(a: Plane) -> Plane {
    unsafe { and(x86::_mm_slli_epi16::<N>(a), splat_u8(u8::MAX << N)) }
}
pub(super) unsafe fn shift_right_u8<const N: i32>(a: Plane) -> Plane {
    unsafe { and(x86::_mm_srli_epi16::<N>(a), splat_u8(u8::MAX >> N)) }
}

#[cfg(test)]
mod tests {
    use std::array::from_fn;

    use super::*;

    type Tile = [[u8; 16]; 16];

    /// `transpose16x16` and the SSE2 pass against `out[i][j] = in[j][i]` on a
    /// tile of 256 distinct bytes.
    #[test]
    fn transposes_match_the_definition() {
        let tile: Tile = from_fn(|i| from_fn(|j| (16 * i + j) as u8));
        let want: Tile = from_fn(|i| from_fn(|j| (16 * j + i) as u8));

        let mut rows = unsafe { transmute::<Tile, [Plane; 16]>(tile) };
        unsafe { transpose16x16(&mut rows) };
        assert_eq!(unsafe { transmute::<[Plane; 16], Tile>(rows) }, want);

        let mut rows = unsafe { transmute::<Tile, [Plane; 16]>(tile) };
        for _ in 0..4 {
            transpose_pass_sse2(&mut rows);
        }
        assert_eq!(unsafe { transmute::<[Plane; 16], Tile>(rows) }, want);
    }

    /// With PCLMULQDQ this compares the instruction with the software routine.
    #[test]
    fn clmul64_matches_software() {
        let words = [0, 1, 0x8000_0000_0000_0001, 0x0123_4567_89ab_cdef, u64::MAX];
        for a in words {
            for b in words {
                let got = unsafe { transmute::<WordPair, [u64; 2]>(clmul64(a, b)) };
                let want = unsafe { transmute::<WordPair, [u64; 2]>(clmul64_software(a, b)) };
                assert_eq!(got, want, "{a:#x} times {b:#x}");
            }
        }
        // The square of the all-ones word has a one at every even bit.
        let square = unsafe { transmute::<WordPair, [u64; 2]>(clmul64(u64::MAX, u64::MAX)) };
        assert_eq!(square, [0x5555_5555_5555_5555; 2]);
    }
}
