//! Eight full blocks take three transposes. Two pair A with B for four
//! blocks each. The third pairs adjacent C blocks in the supplied list.
//! Each 128-bit lane holds one plane of one block. Multiply by that
//! block's `eq` weight before combining lanes into the shared accumulators.

use std::{
    arch::x86_64::{
        __m128i, __m512i, _mm_xor_si128, _mm256_castsi256_si128, _mm256_extracti128_si256,
        _mm256_xor_si256, _mm512_and_si512, _mm512_castsi512_si256, _mm512_clmulepi64_epi128,
        _mm512_extracti64x4_epi64, _mm512_loadu_si512, _mm512_set1_epi8, _mm512_set1_epi64,
        _mm512_setzero_si512, _mm512_shuffle_i64x2, _mm512_slli_epi16, _mm512_srli_epi16,
        _mm512_ternarylogic_epi64, _mm512_unpackhi_epi8, _mm512_unpackhi_epi64,
        _mm512_unpacklo_epi8, _mm512_unpacklo_epi64, _mm512_xor_si512,
    },
    array::from_fn,
};

use super::{C_EVEN_MASK, C_ODD_MASK, UnredAcc as Acc};
use crate::field::{F128, gf2_128::x86_64::f128x4_set};

type Plane = __m512i;

// Compile the same XOR gates as the 128-bit kernel for four blocks at once.
mod simd {
    pub(super) use std::arch::x86_64::{_mm512_set1_epi8 as splat_u8, _mm512_xor_si512 as xor};
}
include!("../slp_derived.rs");

/// Lane `p` of row `c` pairs the rows from `srcs[2p]` and `srcs[2p + 1]`.
/// The caller must leave at least 64 readable bytes at `off` in every source.
#[inline(always)]
unsafe fn load_rows(srcs: &[&[u8; 1024]; 8], off: usize) -> [__m512i; 8] {
    unsafe {
        let r: [__m512i; 8] = from_fn(|i| _mm512_loadu_si512(srcs[i].as_ptr().add(off).cast()));
        let t0 = _mm512_unpacklo_epi64(r[0], r[1]);
        let t1 = _mm512_unpackhi_epi64(r[0], r[1]);
        let t2 = _mm512_unpacklo_epi64(r[2], r[3]);
        let t3 = _mm512_unpackhi_epi64(r[2], r[3]);
        let t4 = _mm512_unpacklo_epi64(r[4], r[5]);
        let t5 = _mm512_unpackhi_epi64(r[4], r[5]);
        let t6 = _mm512_unpacklo_epi64(r[6], r[7]);
        let t7 = _mm512_unpackhi_epi64(r[6], r[7]);
        let u0 = _mm512_shuffle_i64x2::<0x44>(t0, t2);
        let u1 = _mm512_shuffle_i64x2::<0xEE>(t0, t2);
        let u2 = _mm512_shuffle_i64x2::<0x44>(t4, t6);
        let u3 = _mm512_shuffle_i64x2::<0xEE>(t4, t6);
        let w0 = _mm512_shuffle_i64x2::<0x44>(t1, t3);
        let w1 = _mm512_shuffle_i64x2::<0xEE>(t1, t3);
        let w2 = _mm512_shuffle_i64x2::<0x44>(t5, t7);
        let w3 = _mm512_shuffle_i64x2::<0xEE>(t5, t7);
        [
            _mm512_shuffle_i64x2::<0x88>(u0, u2),
            _mm512_shuffle_i64x2::<0x88>(w0, w2),
            _mm512_shuffle_i64x2::<0xDD>(u0, u2),
            _mm512_shuffle_i64x2::<0xDD>(w0, w2),
            _mm512_shuffle_i64x2::<0x88>(u1, u3),
            _mm512_shuffle_i64x2::<0x88>(w1, w3),
            _mm512_shuffle_i64x2::<0xDD>(u1, u3),
            _mm512_shuffle_i64x2::<0xDD>(w1, w3),
        ]
    }
}

/// One swap of the bit transpose. `m` selects the bits that stay. The word
/// shifts move bits across byte borders only into positions that `m` discards.
#[inline(always)]
unsafe fn swap<const N: u32>(q: &mut [__m512i; 8], a: usize, b: usize, m: __m512i) {
    unsafe {
        let t = q[a];
        q[a] = _mm512_ternarylogic_epi64::<0xCA>(m, t, _mm512_slli_epi16::<N>(q[b]));
        q[b] = _mm512_ternarylogic_epi64::<0xCA>(m, _mm512_srli_epi16::<N>(t), q[b]);
    }
}

/// The 16×16 byte transpose of `round1/x86_64.rs`, in every lane.
#[inline(always)]
unsafe fn transpose16x16(v: &mut [__m512i; 16]) {
    unsafe {
        for _ in 0..4 {
            let old = *v;
            for i in 0..8 {
                v[2 * i] = _mm512_unpacklo_epi8(old[i], old[i + 8]);
                v[2 * i + 1] = _mm512_unpackhi_epi8(old[i], old[i + 8]);
            }
        }
    }
}

/// `transpose_128x128_2src` of the shared kernel in four lanes. Lane `p` of
/// `dst[0..64]` holds the planes of `srcs[2p]` and lane `p` of `dst[64..128]`
/// the planes of `srcs[2p + 1]`.
#[inline(always)]
unsafe fn transpose(srcs: &[&[u8; 1024]; 8], dst: &mut [Plane; 128]) {
    unsafe {
        let m4 = _mm512_set1_epi8(0x0F);
        let m2 = _mm512_set1_epi8(0x33);
        let m1 = _mm512_set1_epi8(0x55);
        let mut ws = [[_mm512_setzero_si512(); 16]; 8];
        for gi in 0..16 {
            let mut q = load_rows(srcs, gi * 64);
            for (a, b) in [(0, 4), (1, 5), (2, 6), (3, 7)] {
                swap::<4>(&mut q, a, b, m4);
            }
            for (a, b) in [(0, 2), (1, 3), (4, 6), (5, 7)] {
                swap::<2>(&mut q, a, b, m2);
            }
            for (a, b) in [(0, 1), (2, 3), (4, 5), (6, 7)] {
                swap::<1>(&mut q, a, b, m1);
            }
            for k in 0..8 {
                ws[k][gi] = q[k];
            }
        }
        for k in 0..8 {
            let mut v = ws[k];
            transpose16x16(&mut v);
            for c in 0..16 {
                dst[c * 8 + k] = v[c];
            }
        }
    }
}

/// The three unreduced parts of `eq · x` in every lane.
#[inline(always)]
unsafe fn mul_parts(eq: __m512i, x: __m512i) -> [__m512i; 3] {
    unsafe {
        [
            _mm512_clmulepi64_epi128::<0x00>(eq, x),
            _mm512_xor_si512(
                _mm512_clmulepi64_epi128::<0x10>(eq, x),
                _mm512_clmulepi64_epi128::<0x01>(eq, x),
            ),
            _mm512_clmulepi64_epi128::<0x11>(eq, x),
        ]
    }
}

/// XOR the four lanes of each unreduced part into its accumulator.
#[inline(always)]
unsafe fn add_lanes(acc: &mut Acc, parts: [__m512i; 3]) {
    unsafe {
        for t in 0..3 {
            acc[t] = _mm_xor_si128(acc[t], fold_lanes(parts[t]));
        }
    }
}

#[inline(always)]
unsafe fn eq_lanes(eq: [F128; 4]) -> __m512i {
    unsafe { f128x4_set(eq[0], eq[1], eq[2], eq[3]) }
}

/// The XOR of the four lanes.
#[inline(always)]
unsafe fn fold_lanes(v: __m512i) -> __m128i {
    unsafe {
        let y = _mm256_xor_si256(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v));
        _mm_xor_si128(_mm256_castsi256_si128(y), _mm256_extracti128_si256::<1>(y))
    }
}

/// Form the three groups of product coordinates and fold each into its sum.
#[inline(never)]
unsafe fn product_fold(
    af: &[Plane; 160],
    bf: &[Plane; 160],
    ap: &[Plane; 64],
    bp: &[Plane; 64],
    eq: Plane,
    res: &mut [Acc; 160],
) {
    use std::arch::x86_64::{_mm512_and_si512 as and, _mm512_xor_si512 as xor};
    unsafe {
        for p in 0..64 {
            let product = xor(and(af[p], bp[p]), and(ap[p], bf[p]));
            add_lanes(&mut res[p], mul_parts(eq, product));
        }
        for p in 0..64 {
            let product = xor(
                xor(and(af[64 + p], bp[p]), and(af[p], bf[p])),
                and(ap[p], bf[64 + p]),
            );
            add_lanes(&mut res[64 + p], mul_parts(eq, product));
        }
        for p in 0..32 {
            let product = xor(
                xor(and(af[128 + p], bp[p]), and(af[64 + p], bf[p])),
                xor(and(af[p], bf[64 + p]), and(ap[p], bf[128 + p])),
            );
            add_lanes(&mut res[128 + p], mul_parts(eq, product));
        }
    }
}

/// Process eight full blocks. Partial blocks use the masked single-block path.
pub(super) fn full_blocks(
    packed: [&[u8]; 3],
    eq: &[F128],
    blocks: [usize; 8],
    res: &mut [Acc; 160],
    bank0: &mut [Acc; 64],
    bank1: &mut [Acc; 64],
) {
    #[cfg(test)]
    tests::LAST_GROUP.set(Some(blocks));
    let [a, b, c] = packed.map(|bytes| bytes.as_chunks::<1024>().0);
    // SAFETY: this module is built only with the required CPU features. All
    // sources passed to the transpose are references to complete blocks.
    unsafe {
        let mut planes = [_mm512_setzero_si512(); 128];
        transpose(&blocks.map(|i| &c[i]), &mut planes);
        let eq_lo = eq_lanes(from_fn(|j| eq[blocks[2 * j]]));
        let eq_hi = eq_lanes(from_fn(|j| eq[blocks[2 * j + 1]]));
        // The banks split even and odd bit positions within each plane.
        // Both members of every C pair contribute to both banks.
        for (bank, mask) in [(bank0, C_EVEN_MASK), (bank1, C_ODD_MASK)] {
            let mask = _mm512_set1_epi64(mask as i64);
            for j in 0..64 {
                let x = mul_parts(eq_lo, _mm512_and_si512(planes[j], mask));
                let y = mul_parts(eq_hi, _mm512_and_si512(planes[64 + j], mask));
                add_lanes(&mut bank[j], from_fn(|k| _mm512_xor_si512(x[k], y[k])));
            }
        }

        let mut af = [_mm512_setzero_si512(); 160];
        let mut bf = [_mm512_setzero_si512(); 160];
        for group in blocks.as_chunks::<4>().0 {
            let srcs = from_fn(|i| {
                let block = group[i / 2];
                if i % 2 == 0 { &a[block] } else { &b[block] }
            });
            transpose(&srcs, &mut planes);
            let halves = planes.as_chunks::<64>().0;
            let (ap, bp) = (&halves[0], &halves[1]);
            encode_straight_line_program_derived(ap, &mut af);
            encode_straight_line_program_derived(bp, &mut bf);
            product_fold(&af, &bf, ap, bp, eq_lanes(group.map(|i| eq[i])), res);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use crate::{
        genus95_curve_code::round1::{
            F128, round1_straight_line_program_packed_banks as reference,
            round1_straight_line_program_packed_banks_fused as dense,
            round1_straight_line_program_packed_banks_fused_padded as padded,
        },
        test_rng::Rng,
        zerocheck::BlockCoverage,
    };

    thread_local! {
        pub(super) static LAST_GROUP: Cell<Option<[usize; 8]>> = const { Cell::new(None) };
    }

    #[test]
    fn dense_and_padded_dispatch_to_avx512() {
        // A private worker keeps both drivers and the dispatch probe on the
        // same thread. Each input has exactly one group of eight live blocks.
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| {
                let mut rng = Rng(0x5120_0008);
                let [a, b, c]: [Vec<u8>; 3] =
                    std::array::from_fn(|_| (0..9 * 1024).map(|_| rng.next_u64() as u8).collect());
                let mut eq = rng.f128_vec(9);
                let [x, y, z] = [&a, &b, &c].map(|bytes| &bytes[..8 * 1024]);
                let got = dense(x, y, z, &eq[..8]);
                assert_eq!(LAST_GROUP.take(), Some([0, 1, 2, 3, 4, 5, 6, 7]));
                assert_eq!(got, reference(x, y, z, &eq[..8]));

                let mut coverage = vec![BlockCoverage::Full; 9];
                coverage[3] = BlockCoverage::Dead;
                let got = padded(&a, &b, &c, &eq, &coverage);
                assert_eq!(LAST_GROUP.take(), Some([0, 1, 2, 4, 5, 6, 7, 8]));
                // The unfused reference visits all nine blocks.
                eq[3] = F128::ZERO;
                assert_eq!(got, reference(&a, &b, &c, &eq));
            });
    }
}
