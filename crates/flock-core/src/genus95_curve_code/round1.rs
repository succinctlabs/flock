//! The first round of the AG zerocheck folds the products of A and B
//! and the values of C with one `eq` weight per block.
//!
//! Each block contains 128 rows of 64 bits. Transposing it gives 64 planes
//! of 128 bits each. The generated encoder operates on these planes.
//! The 128-bit path uses NEON on aarch64 and SSE2 on x86-64.
//! With AVX-512F, AVX-512BW and VPCLMULQDQ, the fused kernels also
//! process eight full blocks at a time. Each vector holds the same
//! plane from four blocks. Both widths compile the same encoder.
//!
//! The fused kernels return 160 product coordinates and two C banks.
//! The prover uses the first 158 product coordinates and the sum of the
//! banks for the message. The opening needs the two banks separately.
//!
//! The packed SLP kernels use the complete 1024-byte blocks in A and ignore
//! trailing bytes. B and C need only cover the bytes used by those blocks.

#[cfg(target_arch = "aarch64")]
mod aarch64;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "vpclmulqdq"
))]
mod avx512;
#[cfg(target_arch = "x86_64")]
mod x86_64;
#[cfg(target_arch = "aarch64")]
use aarch64 as simd;
#[cfg(target_arch = "x86_64")]
use x86_64 as simd;

use std::sync::OnceLock;

use rayon::{
    current_num_threads,
    prelude::{IntoParallelIterator, ParallelIterator},
};
use simd::{
    Plane, WordPair, and, and_words, as_words, clmul64, join_halves, lane_u64, load_half,
    load_plane, select_bits, shift_left_u8, shift_right_u8, splat_u8, splat_u64, store_plane,
    transpose16x16, xor, xor_words,
};

use crate::{
    field::{F128, F256Unreduced},
    genus95_curve_code::{messages::BaseMessage, product::extended_base_product_message},
    zerocheck::BlockCoverage,
};

#[inline(always)]
unsafe fn product_bs(
    af: &[Plane; 160],
    bf: &[Plane; 160],
    ax: &[Plane; 64],
    bx: &[Plane; 64],
    out: &mut [Plane; 160],
) {
    unsafe {
        for p in 0..64 {
            out[p] = xor(and(af[p], bx[p]), and(ax[p], bf[p]));
        }
        for p in 0..64 {
            out[64 + p] = xor(
                xor(and(af[64 + p], bx[p]), and(af[p], bf[p])),
                and(ax[p], bf[64 + p]),
            );
        }
        for p in 0..32 {
            out[128 + p] = xor(
                xor(and(af[128 + p], bx[p]), and(af[64 + p], bf[p])),
                xor(and(af[p], bf[64 + p]), and(ax[p], bf[128 + p])),
            );
        }
    }
}

#[inline(always)]
unsafe fn fold_bs(prod: &[Plane; 160], eq: F128, res: &mut [F128; 160]) {
    unsafe {
        for j in 0..160 {
            let pf = as_words(prod[j]);
            res[j] += eq
                * F128 {
                    lo: lane_u64::<0>(pf),
                    hi: lane_u64::<1>(pf),
                };
        }
    }
}

/// Like [`transpose_128x128`] but reads each 16-byte row as `lo`'s 8 bytes at
/// `base_lo + row*8` (low lanes) ‖ `hi`'s 8 bytes at `base_hi + row*8` (high
/// lanes) — straight from the packed witnesses, no intermediate interleave buf.
/// So `dst[0..64]` are `lo`'s planes and `dst[64..128]` are `hi`'s. (`lo == hi`
/// with different bases pairs two blocks of one witness.)
fn transpose_128x128_2src(
    lo: &[u8],
    base_lo: usize,
    hi: &[u8],
    base_hi: usize,
    dst: &mut [Plane; 128],
) {
    unsafe {
        let (m4, m2, m1) = (splat_u8(0x0F), splat_u8(0x33), splat_u8(0x55));
        let mut ws = [0u8; 8 * 16 * 16];
        for gi in 0..16usize {
            let mut q = [splat_u8(0); 8];
            for k in 0..8 {
                let row = gi * 8 + k;
                let l = load_half(lo.as_ptr().add(base_lo + row * 8));
                let h = load_half(hi.as_ptr().add(base_hi + row * 8));
                q[k] = join_halves(l, h);
            }
            for &(a, b) in &[(0, 4), (1, 5), (2, 6), (3, 7)] {
                let t = q[a];
                q[a] = select_bits(m4, t, shift_left_u8::<4>(q[b]));
                q[b] = select_bits(m4, shift_right_u8::<4>(t), q[b]);
            }
            for &(a, b) in &[(0, 2), (1, 3), (4, 6), (5, 7)] {
                let t = q[a];
                q[a] = select_bits(m2, t, shift_left_u8::<2>(q[b]));
                q[b] = select_bits(m2, shift_right_u8::<2>(t), q[b]);
            }
            for &(a, b) in &[(0, 1), (2, 3), (4, 5), (6, 7)] {
                let t = q[a];
                q[a] = select_bits(m1, t, shift_left_u8::<1>(q[b]));
                q[b] = select_bits(m1, shift_right_u8::<1>(t), q[b]);
            }
            for k in 0..8 {
                store_plane(ws.as_mut_ptr().add((k * 16 + gi) * 16), q[k]);
            }
        }
        for k in 0..8usize {
            let mut v = [splat_u8(0); 16];
            for i in 0..16 {
                v[i] = load_plane(ws.as_ptr().add((k * 16 + i) * 16));
            }
            transpose16x16(&mut v);
            for c in 0..16 {
                dst[c * 8 + k] = v[c];
            }
        }
    }
}

fn transpose_128x128(src: &[u8], dst: &mut [Plane; 128]) {
    unsafe {
        let (m4, m2, m1) = (splat_u8(0x0F), splat_u8(0x33), splat_u8(0x55));
        let mut ws = [0u8; 8 * 16 * 16];
        for gi in 0..16usize {
            let so = gi * 8 * 16;
            let mut q = [splat_u8(0); 8];
            for k in 0..8 {
                q[k] = load_plane(src.as_ptr().add(so + k * 16));
            }
            for &(a, b) in &[(0, 4), (1, 5), (2, 6), (3, 7)] {
                let t = q[a];
                q[a] = select_bits(m4, t, shift_left_u8::<4>(q[b]));
                q[b] = select_bits(m4, shift_right_u8::<4>(t), q[b]);
            }
            for &(a, b) in &[(0, 2), (1, 3), (4, 6), (5, 7)] {
                let t = q[a];
                q[a] = select_bits(m2, t, shift_left_u8::<2>(q[b]));
                q[b] = select_bits(m2, shift_right_u8::<2>(t), q[b]);
            }
            for &(a, b) in &[(0, 1), (2, 3), (4, 5), (6, 7)] {
                let t = q[a];
                q[a] = select_bits(m1, t, shift_left_u8::<1>(q[b]));
                q[b] = select_bits(m1, shift_right_u8::<1>(t), q[b]);
            }
            for k in 0..8 {
                store_plane(ws.as_mut_ptr().add((k * 16 + gi) * 16), q[k]);
            }
        }
        for k in 0..8usize {
            let mut v = [splat_u8(0); 16];
            for i in 0..16 {
                v[i] = load_plane(ws.as_ptr().add((k * 16 + i) * 16));
            }
            transpose16x16(&mut v);
            for c in 0..16 {
                dst[c * 8 + k] = v[c];
            }
        }
    }
}

#[inline(always)]
unsafe fn fold_c(cp: &[Plane; 64], eq: F128, wbar: &mut [F128; 64]) {
    unsafe {
        for k in 0..64 {
            let pf = as_words(cp[k]);
            wbar[k] += eq
                * F128 {
                    lo: lane_u64::<0>(pf),
                    hi: lane_u64::<1>(pf),
                };
        }
    }
}

/// Keep three sums for each product coordinate. For the low and high
/// halves of `eq` and `x`, accumulate low times low, the XOR of the
/// two cross products and high times high. Both widths produce these
/// same three parts before reduction.
type UnredAcc = [WordPair; 3];

/// Add the unreduced product of `eq` and `x` to one accumulator.
#[inline(always)]
unsafe fn mul_acc_unred(acc: &mut UnredAcc, eq: F128, x: WordPair) {
    unsafe {
        let xl = lane_u64::<0>(x);
        let xh = lane_u64::<1>(x);
        acc[0] = xor_words(acc[0], clmul64(eq.lo, xl));
        acc[1] = xor_words(acc[1], xor_words(clmul64(eq.lo, xh), clmul64(eq.hi, xl)));
        acc[2] = xor_words(acc[2], clmul64(eq.hi, xh));
    }
}

/// Fold an [`UnredAcc`] to `(r0..r3)` and reduce mod p (same math as
/// [`crate::field::F256Unreduced::reduce`], so results are bit-identical).
#[inline]
fn reduce_unred(acc: &UnredAcc) -> F128 {
    unsafe {
        F256Unreduced {
            r0: lane_u64::<0>(acc[0]),
            r1: lane_u64::<1>(acc[0]) ^ lane_u64::<0>(acc[1]),
            r2: lane_u64::<0>(acc[2]) ^ lane_u64::<1>(acc[1]),
            r3: lane_u64::<1>(acc[2]),
        }
        .reduce()
    }
}

/// Multiply each product coordinate by the block's weight as soon as it
/// is available. The caller reduces each accumulator once per chunk.
#[inline(always)]
unsafe fn product_fold_bs(
    af: &[Plane; 160],
    bf: &[Plane; 160],
    ax: &[Plane; 64],
    bx: &[Plane; 64],
    eq: F128,
    res: &mut [UnredAcc; 160],
) {
    unsafe {
        #[inline(always)]
        unsafe fn acc(res: &mut UnredAcc, eq: F128, pr: Plane) {
            unsafe {
                mul_acc_unred(res, eq, as_words(pr));
            }
        }
        for p in 0..64 {
            let pr = xor(and(af[p], bx[p]), and(ax[p], bf[p]));
            acc(&mut res[p], eq, pr);
        }
        for p in 0..64 {
            let pr = xor(
                xor(and(af[64 + p], bx[p]), and(af[p], bf[p])),
                and(ax[p], bf[64 + p]),
            );
            acc(&mut res[64 + p], eq, pr);
        }
        for p in 0..32 {
            let pr = xor(
                xor(and(af[128 + p], bx[p]), and(af[64 + p], bf[p])),
                xor(and(af[p], bf[64 + p]), and(ax[p], bf[128 + p])),
            );
            acc(&mut res[128 + p], eq, pr);
        }
    }
}

// ---------------------------------------------------------------------------
// Production path: encode against `M` derived from the M2 evaluator's own
// extension, so the kernel emits coordinates in the evaluator's basis (identity
// bridge to `product_code_message`). The legacy bench SLP (`M_MASK` /
// `encode_slp`, a *different coordinate labeling* of the same code) was deleted
// in the bloat sweep; `m_derived_from_evaluator_is_identity_bridge` pins the
// bridge.
// ---------------------------------------------------------------------------

/// The by-point fresh encode `M` (160×64) for the genus-95 product code, derived
/// once from the M2 evaluator's extension. Fresh slot `s` (0..158) == evaluator
/// product coord `64 + s` (order1|order2|order3); slots 158,159 are D³ garbage
/// (only 30 D³ points exist). Built lazily from `extended_base_product_message`.
fn derived_m() -> &'static [u64; 160] {
    static M: OnceLock<[u64; 160]> = OnceLock::new();
    M.get_or_init(|| {
        let mut m = [0u64; 160];
        for j in 0..64 {
            let ext = extended_base_product_message(BaseMessage(1u64 << j));
            for s in 0..158 {
                if ext.get_bit(64 + s) {
                    m[s] |= 1u64 << j;
                }
            }
        }
        m
    })
}

/// Direct bitsliced encode `out = M · inp`: one XOR per set bit of each row.
/// The generated `slp_derived.rs` provides the optimized form.
#[inline]
unsafe fn encode_direct(m: &[u64; 160], inp: &[Plane; 64], out: &mut [Plane; 160]) {
    unsafe {
        for s in 0..160 {
            let mut acc = splat_u8(0);
            let mut mask = m[s];
            while mask != 0 {
                let j = mask.trailing_zeros() as usize;
                acc = xor(acc, inp[j]);
                mask &= mask - 1;
            }
            out[s] = acc;
        }
    }
}

/// Read a bit-packed witness (LSB-first) into pre-bitsliced 128-message blocks.
///
/// AG variable order (derived from the RS packed layout in
/// `univariate_skip_optimized`): **skip = low 6 bits**, **inner = next 7 bits**,
/// **outer = high `m−13` bits**. So one 64-bit skip-message is 8 contiguous LE
/// bytes and a 128-message block is 1024 contiguous bytes. Message `i` within a
/// block is the inner position weighted `γ^i` by the kernel's within-block
/// reinterpret (the geometric-progression friendly challenges). Whether this
/// ordering matches the commitment is confirmed end-to-end in M3.
pub fn blocks_from_packed(packed: &[u8]) -> Vec<[Plane; 64]> {
    assert_eq!(
        packed.len() % 1024,
        0,
        "packed witness must be a whole number of 128-message (1024-byte) blocks"
    );
    let n = packed.len() / 1024;
    let z = unsafe { splat_u8(0) };
    // SIMD bit-transpose, pairing two 64-bit-message blocks into one 128-wide
    // `transpose_128x128` so the transpose runs at full utilization (no zero
    // padding). Halves the transpose calls vs one-block-per-pass.
    let mut out: Vec<[Plane; 64]> = Vec::with_capacity(n);
    let mut buf = [0u8; 128 * 16];
    let mut planes = [z; 128];
    let mut o = 0;
    while o + 1 < n {
        let (b0, b1) = (o * 1024, (o + 1) * 1024);
        for r in 0..128 {
            buf[r * 16..r * 16 + 8].copy_from_slice(&packed[b0 + r * 8..b0 + r * 8 + 8]);
            buf[r * 16 + 8..r * 16 + 16].copy_from_slice(&packed[b1 + r * 8..b1 + r * 8 + 8]);
        }
        transpose_128x128(&buf, &mut planes);
        let mut p0 = [z; 64];
        p0.copy_from_slice(&planes[0..64]);
        out.push(p0);
        let mut p1 = [z; 64];
        p1.copy_from_slice(&planes[64..128]);
        out.push(p1);
        o += 2;
    }
    if o < n {
        // Final odd block: pad the high half with zeros.
        let b0 = o * 1024;
        for r in 0..128 {
            buf[r * 16..r * 16 + 8].copy_from_slice(&packed[b0 + r * 8..b0 + r * 8 + 8]);
            buf[r * 16 + 8..r * 16 + 16].fill(0);
        }
        transpose_128x128(&buf, &mut planes);
        let mut p0 = [z; 64];
        p0.copy_from_slice(&planes[0..64]);
        out.push(p0);
    }
    out
}

/// Raw fused AB+C round-1 over pre-bitsliced blocks: returns the AB product
/// fresh coords (160, D-scaled; slots 158/159 garbage) and the folded C message
/// `wbar` (64, D-scaled) WITHOUT encoding C. The AG-skip protocol sends `wbar`
/// (the c message) directly, not its codeword, so the prover wants it raw.
pub fn round1_raw(
    a_pl: &[[Plane; 64]],
    b_pl: &[[Plane; 64]],
    c_pl: &[[Plane; 64]],
    eq: &[F128],
    n: usize,
) -> ([F128; 160], [F128; 64]) {
    let m = derived_m();
    let z = unsafe { splat_u8(0) };
    let mut res = [F128::ZERO; 160];
    let mut wbar = [F128::ZERO; 64];
    let mut af = [z; 160];
    let mut bf = [z; 160];
    let mut prod = [z; 160];
    for o in 0..n {
        unsafe {
            encode_direct(m, &a_pl[o], &mut af);
            encode_direct(m, &b_pl[o], &mut bf);
            product_bs(&af, &bf, &a_pl[o], &b_pl[o], &mut prod);
            fold_bs(&prod, eq[o], &mut res);
            fold_c(&c_pl[o], eq[o], &mut wbar);
        }
    }
    (res, wbar)
}

/// [`round1_raw`] reading the three packed witnesses (one `eq` per 1024-byte block).
pub fn round1_raw_packed(
    a_packed: &[u8],
    b_packed: &[u8],
    c_packed: &[u8],
    eq: &[F128],
) -> ([F128; 160], [F128; 64]) {
    crate::suboptimal_path!(
        "reference round-1 (raw, non-bitsliced)",
        "round1_straight_line_program_packed_banks_fused"
    );
    let ap = blocks_from_packed(a_packed);
    let bp = blocks_from_packed(b_packed);
    let cp = blocks_from_packed(c_packed);
    let n = ap.len();
    assert_eq!(eq.len(), n, "one eq weight per block");
    round1_raw(&ap, &bp, &cp, eq, n)
}

// The generated `encode_straight_line_program_derived`.
include!("slp_derived.rs");

fn dense_block_count(a: &[u8], b: &[u8], c: &[u8], eq: &[F128]) -> usize {
    let n = a.len() / 1024;
    assert_eq!(eq.len(), n, "one eq weight per block");
    assert!(
        b.len() >= n * 1024 && c.len() >= n * 1024,
        "short witness block"
    );
    n
}

/// Transpose the inputs, encode A and B with the generated XOR gates,
/// then fold their product and C. The first 158 product coordinates
/// and `wbar` match [`round1_raw_packed`]. No output transpose is needed.
pub fn round1_straight_line_program_packed(
    a_packed: &[u8],
    b_packed: &[u8],
    c_packed: &[u8],
    eq: &[F128],
) -> ([F128; 160], [F128; 64]) {
    crate::suboptimal_path!(
        "unfused SLP round-1",
        "round1_straight_line_program_packed_banks_fused"
    );
    let n = dense_block_count(a_packed, b_packed, c_packed, eq);
    let nthreads = current_num_threads().max(1);
    let chunk0 = n.div_ceil(8 * nthreads).max(1); // ~8 chunks/thread
    let chunk = chunk0 + (chunk0 & 1); // even, so the block-pair loop tiles each chunk exactly
    let nchunks = n.div_ceil(chunk);
    (0..nchunks)
        .into_par_iter()
        .map(|ci| {
            let start = ci * chunk;
            let end = ((ci + 1) * chunk).min(n);
            let z = unsafe { splat_u8(0) };
            let mut res = [F128::ZERO; 160];
            let mut wbar = [F128::ZERO; 64];
            let mut af = [z; 160];
            let mut bf = [z; 160];
            let mut prod = [z; 160];
            // Per-chunk bitslice scratch. Process blocks in PAIRS so every
            // transpose_128x128 is fully used (128 input columns, no zero pad):
            // a+b of a block pair into one transpose (a→[0..64], b→[64..128]); the
            // two blocks' c pair into one more (c_o→[0..64], c_{o+1}→[64..128]).
            // 3 transposes per 2 blocks vs 4 with c padded per-block.
            let mut pab = [z; 128];
            let mut pc = [z; 128];
            let mut o = start;
            while o + 1 < end {
                let (cb0, cb1) = (o * 1024, (o + 1) * 1024);
                // The two blocks' c paired straight from packed (no interleave buf):
                // pc[0..64] = block o's c, pc[64..128] = block o+1's c.
                transpose_128x128_2src(c_packed, cb0, c_packed, cb1, &mut pc);
                let cp0: &[Plane; 64] = pc[0..64].try_into().unwrap();
                let cp1: &[Plane; 64] = pc[64..128].try_into().unwrap();
                unsafe {
                    process_block(
                        a_packed, b_packed, cb0, eq[o], cp0, &mut pab, &mut af, &mut bf, &mut prod,
                        &mut res, &mut wbar,
                    );
                    process_block(
                        a_packed,
                        b_packed,
                        cb1,
                        eq[o + 1],
                        cp1,
                        &mut pab,
                        &mut af,
                        &mut bf,
                        &mut prod,
                        &mut res,
                        &mut wbar,
                    );
                }
                o += 2;
            }
            if o < end {
                // Trailing odd block (only n odd, i.e. m=13): c padded via buf.
                let mut buf = [0u8; 128 * 16];
                bitslice_block_into(c_packed, o * 1024, &mut buf, &mut pc);
                let cp: &[Plane; 64] = pc[0..64].try_into().unwrap();
                unsafe {
                    process_block(
                        a_packed,
                        b_packed,
                        o * 1024,
                        eq[o],
                        cp,
                        &mut pab,
                        &mut af,
                        &mut bf,
                        &mut prod,
                        &mut res,
                        &mut wbar,
                    );
                }
            }
            (res, wbar)
        })
        .reduce(
            || ([F128::ZERO; 160], [F128::ZERO; 64]),
            |(mut r1, mut w1), (r2, w2)| {
                for j in 0..160 {
                    r1[j] += r2[j];
                }
                for k in 0..64 {
                    w1[k] += w2[k];
                }
                (r1, w1)
            },
        )
}

/// One block of the SLP round-1: pair a+b into one transpose (a→`pab[0..64]`,
/// b→`pab[64..128]`), then encode·product·fold into `res` and fold c (`cp`, the
/// caller-supplied c planes) into `wbar`. The accumulators are shared across the
/// chunk's blocks; `buf`/`pab` are reused scratch.
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn process_block(
    a_packed: &[u8],
    b_packed: &[u8],
    base: usize,
    eq_o: F128,
    cp: &[Plane; 64],
    pab: &mut [Plane; 128],
    af: &mut [Plane; 160],
    bf: &mut [Plane; 160],
    prod: &mut [Plane; 160],
    res: &mut [F128; 160],
    wbar: &mut [F128; 64],
) {
    // a+b straight from the packed witnesses into one transpose (no interleave buf).
    transpose_128x128_2src(a_packed, base, b_packed, base, pab);
    let ap: &[Plane; 64] = (&pab[0..64]).try_into().unwrap();
    let bp: &[Plane; 64] = (&pab[64..128]).try_into().unwrap();
    unsafe {
        encode_straight_line_program_derived(ap, af);
        encode_straight_line_program_derived(bp, bf);
        product_bs(af, bf, ap, bp, prod);
        fold_bs(prod, eq_o, res);
        fold_c(cp, eq_o, wbar);
    }
}

/// Encode A and B for one block and accumulate their weighted product.
/// The caller handles C separately so two blocks can share a transpose.
#[inline]
unsafe fn process_block_fused(
    a_packed: &[u8],
    b_packed: &[u8],
    base: usize,
    eq_o: F128,
    pab: &mut [Plane; 128],
    af: &mut [Plane; 160],
    bf: &mut [Plane; 160],
    res: &mut [UnredAcc; 160],
) {
    transpose_128x128_2src(a_packed, base, b_packed, base, pab);
    let ap: &[Plane; 64] = (&pab[0..64]).try_into().unwrap();
    let bp: &[Plane; 64] = (&pab[64..128]).try_into().unwrap();
    unsafe {
        encode_straight_line_program_derived(ap, af);
        encode_straight_line_program_derived(bp, bf);
        product_fold_bs(af, bf, ap, bp, eq_o, res);
    }
}

/// Two-bank variant of [`fold_c`] for `s_hat_v_c` capture: split each plane's
/// `pf = Σ_i x^i·bit_i` by the parity of the friendly index `i` (= the 7th
/// packing bit / friendly bit 0) into `bank0` (even `i`) and `bank1` (odd `i`).
/// Since the even/odd bit sets partition `pf`, `bank0[k] + bank1[k]` equals
/// [`fold_c`]'s `wbar[k]` bit-for-bit (XOR partition + field-mult distributivity).
const C_EVEN_MASK: u64 = 0x5555_5555_5555_5555; // bits 0,2,4,…
const C_ODD_MASK: u64 = 0xAAAA_AAAA_AAAA_AAAA; // bits 1,3,5,…
unsafe fn fold_c_banks(cp: &[Plane; 64], eq: F128, bank0: &mut [F128; 64], bank1: &mut [F128; 64]) {
    unsafe {
        for k in 0..64 {
            let pf = as_words(cp[k]);
            let lo = lane_u64::<0>(pf);
            let hi = lane_u64::<1>(pf);
            let even = F128 {
                lo: lo & C_EVEN_MASK,
                hi: hi & C_EVEN_MASK,
            };
            let odd = F128 {
                lo: lo & C_ODD_MASK,
                hi: hi & C_ODD_MASK,
            };
            bank0[k] += eq * even;
            bank1[k] += eq * odd;
        }
    }
}

/// [`process_block`] with the two-bank c-fold ([`fold_c_banks`]) for `s_hat_v_c`
/// capture. The AB path is identical; only the c accumulation differs.
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn process_block_banks(
    a_packed: &[u8],
    b_packed: &[u8],
    base: usize,
    eq_o: F128,
    cp: &[Plane; 64],
    pab: &mut [Plane; 128],
    af: &mut [Plane; 160],
    bf: &mut [Plane; 160],
    prod: &mut [Plane; 160],
    res: &mut [F128; 160],
    bank0: &mut [F128; 64],
    bank1: &mut [F128; 64],
) {
    transpose_128x128_2src(a_packed, base, b_packed, base, pab);
    let ap: &[Plane; 64] = (&pab[0..64]).try_into().unwrap();
    let bp: &[Plane; 64] = (&pab[64..128]).try_into().unwrap();
    unsafe {
        encode_straight_line_program_derived(ap, af);
        encode_straight_line_program_derived(bp, bf);
        product_bs(af, bf, ap, bp, prod);
        fold_bs(prod, eq_o, res);
        fold_c_banks(cp, eq_o, bank0, bank1);
    }
}

/// Return the two C banks separately for the opening. Their sum equals
/// `wbar` in [`round1_straight_line_program_packed`]. The fused kernels use
/// this unfused implementation as their test reference.
pub fn round1_straight_line_program_packed_banks(
    a_packed: &[u8],
    b_packed: &[u8],
    c_packed: &[u8],
    eq: &[F128],
) -> ([F128; 160], [F128; 64], [F128; 64]) {
    crate::suboptimal_path!(
        "unfused banks round-1",
        "round1_straight_line_program_packed_banks_fused"
    );
    let n = dense_block_count(a_packed, b_packed, c_packed, eq);
    let nthreads = current_num_threads().max(1);
    let chunk0 = n.div_ceil(8 * nthreads).max(1);
    let chunk = chunk0 + (chunk0 & 1);
    let nchunks = n.div_ceil(chunk);
    (0..nchunks)
        .into_par_iter()
        .map(|ci| {
            let start = ci * chunk;
            let end = ((ci + 1) * chunk).min(n);
            let z = unsafe { splat_u8(0) };
            let mut res = [F128::ZERO; 160];
            let mut bank0 = [F128::ZERO; 64];
            let mut bank1 = [F128::ZERO; 64];
            let mut af = [z; 160];
            let mut bf = [z; 160];
            let mut prod = [z; 160];
            let mut pab = [z; 128];
            let mut pc = [z; 128];
            let mut o = start;
            while o + 1 < end {
                let (cb0, cb1) = (o * 1024, (o + 1) * 1024);
                transpose_128x128_2src(c_packed, cb0, c_packed, cb1, &mut pc);
                let cp0: &[Plane; 64] = pc[0..64].try_into().unwrap();
                let cp1: &[Plane; 64] = pc[64..128].try_into().unwrap();
                unsafe {
                    process_block_banks(
                        a_packed, b_packed, cb0, eq[o], cp0, &mut pab, &mut af, &mut bf, &mut prod,
                        &mut res, &mut bank0, &mut bank1,
                    );
                    process_block_banks(
                        a_packed,
                        b_packed,
                        cb1,
                        eq[o + 1],
                        cp1,
                        &mut pab,
                        &mut af,
                        &mut bf,
                        &mut prod,
                        &mut res,
                        &mut bank0,
                        &mut bank1,
                    );
                }
                o += 2;
            }
            if o < end {
                let mut buf = [0u8; 128 * 16];
                bitslice_block_into(c_packed, o * 1024, &mut buf, &mut pc);
                let cp: &[Plane; 64] = pc[0..64].try_into().unwrap();
                unsafe {
                    process_block_banks(
                        a_packed,
                        b_packed,
                        o * 1024,
                        eq[o],
                        cp,
                        &mut pab,
                        &mut af,
                        &mut bf,
                        &mut prod,
                        &mut res,
                        &mut bank0,
                        &mut bank1,
                    );
                }
            }
            (res, bank0, bank1)
        })
        .reduce(
            || ([F128::ZERO; 160], [F128::ZERO; 64], [F128::ZERO; 64]),
            |(mut r1, mut a0, mut a1), (r2, b0, b1)| {
                for j in 0..160 {
                    r1[j] += r2[j];
                }
                for k in 0..64 {
                    a0[k] += b0[k];
                    a1[k] += b1[k];
                }
                (r1, a0, a1)
            },
        )
}

/// Paired-c transpose (`transpose_128x128_2src` on `(c[base0], c[base1])`) with
/// the eq-fold done straight from the registers in pass B, using the two-bank
/// c-split of [`fold_c_banks`]:
/// each plane is masked into its even/odd-index halves in SIMD registers and
/// each half is eq-multiplied unreduced into its bank. Same pass structure —
/// the `pc` buffer never exists.
fn transpose_fold_c_banks_2src(
    c_packed: &[u8],
    base0: usize,
    base1: usize,
    eq0: F128,
    eq1: F128,
    bank0: &mut [UnredAcc; 64],
    bank1: &mut [UnredAcc; 64],
) {
    unsafe {
        let (m4, m2, m1) = (splat_u8(0x0F), splat_u8(0x33), splat_u8(0x55));
        let even = splat_u64(C_EVEN_MASK);
        let odd = splat_u64(C_ODD_MASK);
        let mut ws = [0u8; 8 * 16 * 16];
        for gi in 0..16usize {
            let mut q = [splat_u8(0); 8];
            for k in 0..8 {
                let row = gi * 8 + k;
                let l = load_half(c_packed.as_ptr().add(base0 + row * 8));
                let h = load_half(c_packed.as_ptr().add(base1 + row * 8));
                q[k] = join_halves(l, h);
            }
            for &(a, b) in &[(0, 4), (1, 5), (2, 6), (3, 7)] {
                let t = q[a];
                q[a] = select_bits(m4, t, shift_left_u8::<4>(q[b]));
                q[b] = select_bits(m4, shift_right_u8::<4>(t), q[b]);
            }
            for &(a, b) in &[(0, 2), (1, 3), (4, 6), (5, 7)] {
                let t = q[a];
                q[a] = select_bits(m2, t, shift_left_u8::<2>(q[b]));
                q[b] = select_bits(m2, shift_right_u8::<2>(t), q[b]);
            }
            for &(a, b) in &[(0, 1), (2, 3), (4, 5), (6, 7)] {
                let t = q[a];
                q[a] = select_bits(m1, t, shift_left_u8::<1>(q[b]));
                q[b] = select_bits(m1, shift_right_u8::<1>(t), q[b]);
            }
            for k in 0..8 {
                store_plane(ws.as_mut_ptr().add((k * 16 + gi) * 16), q[k]);
            }
        }
        for k in 0..8usize {
            let mut v = [splat_u8(0); 16];
            for i in 0..16 {
                v[i] = load_plane(ws.as_ptr().add((k * 16 + i) * 16));
            }
            transpose16x16(&mut v);
            for c in 0..16 {
                let x = as_words(v[c]);
                let j = c * 8 + k;
                let (jj, eq) = if c < 8 { (j, eq0) } else { (j - 64, eq1) };
                mul_acc_unred(&mut bank0[jj], eq, and_words(x, even));
                mul_acc_unred(&mut bank1[jj], eq, and_words(x, odd));
            }
        }
    }
}

// Round up to a complete group. With six blocks per chunk the AVX-512
// loop would never run, even on a long sequence of full blocks.
const FULL_GROUP: usize = if cfg!(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "vpclmulqdq"
)) {
    8
} else {
    2
};

/// Compute the same three arrays as [`round1_straight_line_program_packed_banks`].
/// Both vector widths accumulate weighted products before field reduction.
/// Reduction is linear over XOR, so each chunk reduces each coordinate once.
pub fn round1_straight_line_program_packed_banks_fused(
    a_packed: &[u8],
    b_packed: &[u8],
    c_packed: &[u8],
    eq: &[F128],
) -> ([F128; 160], [F128; 64], [F128; 64]) {
    let n = dense_block_count(a_packed, b_packed, c_packed, eq);
    let nthreads = current_num_threads().max(1);
    let chunk0 = n.div_ceil(8 * nthreads).max(1);
    let chunk = chunk0.next_multiple_of(FULL_GROUP);
    let nchunks = n.div_ceil(chunk);
    (0..nchunks)
        .into_par_iter()
        .map(|ci| {
            let start = ci * chunk;
            let end = ((ci + 1) * chunk).min(n);
            let z = unsafe { splat_u8(0) };
            let z64 = unsafe { splat_u64(0) };
            let mut res = [[z64; 3]; 160];
            let mut bank0 = [[z64; 3]; 64];
            let mut bank1 = [[z64; 3]; 64];
            let mut af = [z; 160];
            let mut bf = [z; 160];
            let mut pab = [z; 128];
            let mut o = start;
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "vpclmulqdq"
            ))]
            while end - o >= 8 {
                avx512::full_blocks(
                    [a_packed, b_packed, c_packed],
                    eq,
                    std::array::from_fn(|k| o + k),
                    &mut res,
                    &mut bank0,
                    &mut bank1,
                );
                o += 8;
            }
            while o + 1 < end {
                let (cb0, cb1) = (o * 1024, (o + 1) * 1024);
                transpose_fold_c_banks_2src(
                    c_packed,
                    cb0,
                    cb1,
                    eq[o],
                    eq[o + 1],
                    &mut bank0,
                    &mut bank1,
                );
                unsafe {
                    process_block_fused(
                        a_packed, b_packed, cb0, eq[o], &mut pab, &mut af, &mut bf, &mut res,
                    );
                    process_block_fused(
                        a_packed,
                        b_packed,
                        cb1,
                        eq[o + 1],
                        &mut pab,
                        &mut af,
                        &mut bf,
                        &mut res,
                    );
                }
                o += 2;
            }
            if o < end {
                let mut pc = [z; 128];
                let mut buf = [0u8; 128 * 16];
                bitslice_block_into(c_packed, o * 1024, &mut buf, &mut pc);
                unsafe {
                    process_block_fused(
                        a_packed,
                        b_packed,
                        o * 1024,
                        eq[o],
                        &mut pab,
                        &mut af,
                        &mut bf,
                        &mut res,
                    );
                    let even = splat_u64(C_EVEN_MASK);
                    let odd = splat_u64(C_ODD_MASK);
                    for k in 0..64 {
                        let x = as_words(pc[k]);
                        mul_acc_unred(&mut bank0[k], eq[o], and_words(x, even));
                        mul_acc_unred(&mut bank1[k], eq[o], and_words(x, odd));
                    }
                }
            }
            let mut res_r = [F128::ZERO; 160];
            let mut b0_r = [F128::ZERO; 64];
            let mut b1_r = [F128::ZERO; 64];
            for j in 0..160 {
                res_r[j] = reduce_unred(&res[j]);
            }
            for k in 0..64 {
                b0_r[k] = reduce_unred(&bank0[k]);
                b1_r[k] = reduce_unred(&bank1[k]);
            }
            (res_r, b0_r, b1_r)
        })
        .reduce(
            || ([F128::ZERO; 160], [F128::ZERO; 64], [F128::ZERO; 64]),
            |(mut r1, mut a0, mut a1), (r2, b0, b1)| {
                for j in 0..160 {
                    r1[j] += r2[j];
                }
                for k in 0..64 {
                    a0[k] += b0[k];
                    a1[k] += b1[k];
                }
                (r1, a0, a1)
            },
        )
}

/// Run [`round1_straight_line_program_packed_banks_fused`] over live blocks.
/// Keep the original block indices so each weight stays with its block
/// across gaps. A group of eight full blocks can span several gaps.
/// Copy only the live bits of each partial block into zeroed scratch
/// before passing it to the 128-bit path.
pub fn round1_straight_line_program_packed_banks_fused_padded(
    a_packed: &[u8],
    b_packed: &[u8],
    c_packed: &[u8],
    eq: &[F128],
    coverage: &[BlockCoverage],
) -> ([F128; 160], [F128; 64], [F128; 64]) {
    use crate::zerocheck::BlockCoverage;
    let n = a_packed.len() / 1024;
    assert_eq!(eq.len(), n, "one eq weight per block");
    assert_eq!(coverage.len(), n, "one coverage entry per block");
    let complete = b_packed.len().min(c_packed.len()) / 1024;
    if complete < n {
        // Only Full blocks read the original slices with SIMD. Partial blocks
        // copy their live bytes into scratch using checked slice indexing.
        assert!(
            !coverage[complete..].contains(&BlockCoverage::Full),
            "short full block"
        );
    }
    assert!(
        n.saturating_sub(1) <= u32::MAX as usize,
        "block index exceeds u32"
    );
    let live: Vec<u32> = (0..n)
        .filter(|&o| !matches!(coverage[o], BlockCoverage::Dead))
        .map(|o| o as u32)
        .collect();
    let nl = live.len();
    let nthreads = rayon::current_num_threads().max(1);
    // P+E scheduling: the P-cores (rayon) and two utility-QoS E-threads pull
    // chunks from one atomic counter (`run_hetero_chunks_stateful`), each
    // keeping a running sum merged at the end — the same shared-queue shape
    // the RS round 1 and the NTT top use, which AG round 1 had not adopted.
    // Chunks are 4× finer than the P-only loop's 8/thread so the slowest
    // core's LAST chunk cannot hold the join (an E-core runs ~1/3 P speed).
    // Measured at m=32: round 1 −2.7 / −2.8 / −4.6 ms MT, 3/3.
    let chunk0 = nl.div_ceil(32 * nthreads).max(1);
    let chunk = chunk0.next_multiple_of(FULL_GROUP);
    let nchunks = nl.div_ceil(chunk);
    let per_chunk = |ci: usize| -> ([F128; 160], [F128; 64], [F128; 64]) {
        let start = ci * chunk;
        let end = ((ci + 1) * chunk).min(nl);
        let z = unsafe { splat_u8(0) };
        let z64 = unsafe { splat_u64(0) };
        let mut res = [[z64; 3]; 160];
        let mut bank0 = [[z64; 3]; 64];
        let mut bank1 = [[z64; 3]; 64];
        let mut af = [z; 160];
        let mut bf = [z; 160];
        let mut pab = [z; 128];
        // The SINGLE path (a cleansed partial, or an unpaired full):
        // the dense kernel's tail branch, source-parameterized so a
        // 1024-byte scratch block passes with base 0.
        let single = |a_src: &[u8],
                      b_src: &[u8],
                      c_src: &[u8],
                      base: usize,
                      eq_o: F128,
                      af: &mut [Plane; 160],
                      bf: &mut [Plane; 160],
                      pab: &mut [Plane; 128],
                      res: &mut [UnredAcc; 160],
                      bank0: &mut [UnredAcc; 64],
                      bank1: &mut [UnredAcc; 64]| {
            let mut pc = [z; 128];
            let mut buf = [0u8; 128 * 16];
            bitslice_block_into(c_src, base, &mut buf, &mut pc);
            unsafe {
                process_block_fused(a_src, b_src, base, eq_o, pab, af, bf, res);
                let even = splat_u64(C_EVEN_MASK);
                let odd = splat_u64(C_ODD_MASK);
                for k in 0..64 {
                    let x = as_words(pc[k]);
                    mul_acc_unred(&mut bank0[k], eq_o, and_words(x, even));
                    mul_acc_unred(&mut bank1[k], eq_o, and_words(x, odd));
                }
            }
        };
        let mut i = start;
        while i < end {
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "vpclmulqdq"
            ))]
            if let Some(group) = live[i..end].first_chunk::<8>() {
                let blocks = group.map(|o| o as usize);
                if blocks
                    .iter()
                    .all(|&o| matches!(coverage[o], BlockCoverage::Full))
                {
                    avx512::full_blocks(
                        [a_packed, b_packed, c_packed],
                        eq,
                        blocks,
                        &mut res,
                        &mut bank0,
                        &mut bank1,
                    );
                    i += 8;
                    continue;
                }
            }
            let o = live[i] as usize;
            match &coverage[o] {
                BlockCoverage::Full => {
                    // Two full blocks can share a C transpose even across a gap.
                    let o2 = if i + 1 < end { live[i + 1] as usize } else { o };
                    if i + 1 < end && matches!(coverage[o2], BlockCoverage::Full) {
                        transpose_fold_c_banks_2src(
                            c_packed,
                            o * 1024,
                            o2 * 1024,
                            eq[o],
                            eq[o2],
                            &mut bank0,
                            &mut bank1,
                        );
                        unsafe {
                            process_block_fused(
                                a_packed,
                                b_packed,
                                o * 1024,
                                eq[o],
                                &mut pab,
                                &mut af,
                                &mut bf,
                                &mut res,
                            );
                            process_block_fused(
                                a_packed,
                                b_packed,
                                o2 * 1024,
                                eq[o2],
                                &mut pab,
                                &mut af,
                                &mut bf,
                                &mut res,
                            );
                        }
                        i += 2;
                        continue;
                    }
                    single(
                        a_packed,
                        b_packed,
                        c_packed,
                        o * 1024,
                        eq[o],
                        &mut af,
                        &mut bf,
                        &mut pab,
                        &mut res,
                        &mut bank0,
                        &mut bank1,
                    );
                    i += 1;
                }
                BlockCoverage::Partial(ranges) => {
                    let mut a_buf = [0u8; 1024];
                    let mut b_buf = [0u8; 1024];
                    let mut c_buf = [0u8; 1024];
                    crate::zerocheck::cleanse_block(a_packed, o * 1024, ranges, &mut a_buf);
                    crate::zerocheck::cleanse_block(b_packed, o * 1024, ranges, &mut b_buf);
                    crate::zerocheck::cleanse_block(c_packed, o * 1024, ranges, &mut c_buf);
                    single(
                        &a_buf, &b_buf, &c_buf, 0, eq[o], &mut af, &mut bf, &mut pab, &mut res,
                        &mut bank0, &mut bank1,
                    );
                    i += 1;
                }
                BlockCoverage::Dead => unreachable!("the live list has no dead entry"),
            }
        }
        let mut res_r = [F128::ZERO; 160];
        let mut b0_r = [F128::ZERO; 64];
        let mut b1_r = [F128::ZERO; 64];
        for j in 0..160 {
            res_r[j] = reduce_unred(&res[j]);
        }
        for k in 0..64 {
            b0_r[k] = reduce_unred(&bank0[k]);
            b1_r[k] = reduce_unred(&bank1[k]);
        }
        (res_r, b0_r, b1_r)
    };
    type Acc = ([F128; 160], [F128; 64], [F128; 64]);
    let zero = || -> Acc { ([F128::ZERO; 160], [F128::ZERO; 64], [F128::ZERO; 64]) };
    let merge = |(mut r1, mut a0, mut a1): Acc, (r2, b0, b1): Acc| -> Acc {
        for j in 0..160 {
            r1[j] += r2[j];
        }
        for k in 0..64 {
            a0[k] += b0[k];
            a1[k] += b1[k];
        }
        (r1, a0, a1)
    };
    let states = crate::run_hetero_chunks_stateful(nchunks, zero, |s: &mut Acc, ci| {
        let c = per_chunk(ci);
        let cur = std::mem::replace(s, zero());
        *s = merge(cur, c);
    });
    states.into_iter().fold(zero(), merge)
}

/// Bit-slice one 1024-byte block at `base` into 64 low planes (the high 64 of the
/// 128-wide transpose are the zero pad). `buf`'s high 8 bytes/row stay zero.
#[inline]
fn bitslice_block_into(
    packed: &[u8],
    base: usize,
    buf: &mut [u8; 128 * 16],
    planes: &mut [Plane; 128],
) {
    for r in 0..128 {
        buf[r * 16..r * 16 + 8].copy_from_slice(&packed[base + r * 8..base + r * 8 + 8]);
    }
    transpose_128x128(buf, planes);
}

#[cfg(test)]
mod tests {
    use std::{
        collections::{BTreeSet, HashMap},
        fs::write,
    };

    use crate::{
        genus95_curve_code::{
            BaseMessage,
            product::extended_base_product_message,
            product_code_message,
            round1::{
                F128, derived_m, round1_raw_packed, round1_straight_line_program_packed,
                round1_straight_line_program_packed_banks,
                round1_straight_line_program_packed_banks_fused,
            },
        },
        test_rng::Rng,
    };

    /// Derive the by-point fresh encode `M` from the M2 evaluator's OWN extension
    /// (`extended_base_product_message`), so the kernel speaks the evaluator's
    /// coordinate convention by construction. Slot `s` (0..158) maps to evaluator
    /// product coord `64 + s` (order1|order2|order3); slots 158,159 are D³ garbage
    /// (only 30 D³ points exist). The per-row product through this `M` must then
    /// equal `product_code_message` *with the identity bridge* — proving the
    /// legacy bench `M_MASK` (since deleted) and the evaluator were the same code
    /// in a different coordinate labeling, and that deriving `M` from the
    /// evaluator reconciles them.
    #[test]
    fn m_derived_from_evaluator_is_identity_bridge() {
        let mut m_eval = [0u64; 160];
        for j in 0..64 {
            let ext = extended_base_product_message(BaseMessage(1u64 << j));
            for s in 0..158 {
                if ext.get_bit(64 + s) {
                    m_eval[s] |= 1u64 << j;
                }
            }
        }

        let mut rng = Rng(0xD00D_F00D_0000_0001);
        for _ in 0..4096 {
            let a = rng.next_u64();
            let b = rng.next_u64();
            let mut af = [false; 160];
            let mut bf = [false; 160];
            for s in 0..160 {
                af[s] = (m_eval[s] & a).count_ones() & 1 == 1;
                bf[s] = (m_eval[s] & b).count_ones() & 1 == 1;
            }
            let mut pr = [false; 160];
            for p in 0..64 {
                pr[p] = (af[p] & ((b >> p) & 1 == 1)) ^ (((a >> p) & 1 == 1) & bf[p]);
            }
            for p in 0..64 {
                pr[64 + p] = (af[64 + p] & ((b >> p) & 1 == 1))
                    ^ (af[p] & bf[p])
                    ^ (((a >> p) & 1 == 1) & bf[64 + p]);
            }
            for p in 0..32 {
                pr[128 + p] = (af[128 + p] & ((b >> p) & 1 == 1))
                    ^ (af[64 + p] & bf[p])
                    ^ (af[p] & bf[64 + p])
                    ^ (((a >> p) & 1 == 1) & bf[128 + p]);
            }
            let pm = product_code_message(BaseMessage(a), BaseMessage(b));
            for s in 0..158 {
                assert_eq!(pr[s], pm.get_bit(64 + s), "coord {s} (a={a:#x} b={b:#x})");
            }
        }
    }

    /// The Paar SLP path equals the trusted `encode_direct` path — validates the
    /// generated `encode_straight_line_program_derived` against the derived `M`.
    #[test]
    fn round1_straight_line_program_matches_raw() {
        let mut rng = Rng(0x9ABC_DEF0);
        // Cover even n (all block-pairs) and odd n (exercises the trailing
        // single-block path via odd-length chunks).
        for n in [4usize, 3, 5, 1] {
            let mk = |rng: &mut Rng| -> Vec<u8> {
                let mut p = vec![0u8; n * 1024];
                for x in p.iter_mut() {
                    *x = rng.next_u64() as u8;
                }
                p
            };
            let a = mk(&mut rng);
            let b = mk(&mut rng);
            let c = mk(&mut rng);
            let eq: Vec<F128> = (0..n)
                .map(|_| F128 {
                    lo: rng.next_u64(),
                    hi: rng.next_u64(),
                })
                .collect();

            let (slp_ab, slp_w) = round1_straight_line_program_packed(&a, &b, &c, &eq);
            let (raw_ab, raw_w) = round1_raw_packed(&a, &b, &c, &eq);
            assert!(
                (0..158).all(|s| slp_ab[s] == raw_ab[s]),
                "SLP AB != raw AB (n={n})"
            );
            assert!(
                (0..64).all(|k| slp_w[k] == raw_w[k]),
                "SLP wbar != raw wbar (n={n})"
            );
        }
    }

    #[test]
    fn packed_kernels_ignore_unused_bytes() {
        use super::{
            BlockCoverage, round1_straight_line_program_packed as message,
            round1_straight_line_program_packed_banks as banked,
            round1_straight_line_program_packed_banks_fused as fused,
            round1_straight_line_program_packed_banks_fused_padded as padded,
        };

        let a = [0x53; 1025];
        let b = [0x37; 1026];
        let c = [0x13; 1027];
        let eq = [F128::ONE];
        let expected = round1_raw_packed(&a[..1024], &b[..1024], &c[..1024], &eq);
        assert_eq!(message(&a, &b, &c, &eq), expected);
        let banks = banked(&a[..1024], &b[..1024], &c[..1024], &eq);
        assert_eq!(banked(&a, &b, &c, &eq), banks);
        assert_eq!(fused(&a, &b, &c, &eq), banks);
        assert_eq!(padded(&a, &b, &c, &eq, &[BlockCoverage::Full]), banks);

        let coverage = [BlockCoverage::Partial(vec![(0, 9)]), BlockCoverage::Dead];
        let a = [0x53; 2048];
        let eq = [F128::ONE; 2];
        assert_eq!(
            padded(&a, &b[..2], &c[..2], &eq, &coverage),
            padded(&a, &[0x37; 2048], &[0x13; 2048], &eq, &coverage)
        );
    }

    fn padded_after_dead_block(b: &[u8], c: &[u8]) {
        use super::{BlockCoverage, round1_straight_line_program_packed_banks_fused_padded};

        round1_straight_line_program_packed_banks_fused_padded(
            &[0; 2048],
            b,
            c,
            &[F128::ONE; 2],
            &[BlockCoverage::Dead, BlockCoverage::Full],
        );
    }

    #[test]
    #[should_panic(expected = "short full block")]
    fn padded_rejects_short_b_after_dead_block() {
        padded_after_dead_block(&[0; 2047], &[0; 2048]);
    }

    #[test]
    #[should_panic(expected = "short full block")]
    fn padded_rejects_short_c_after_dead_block() {
        padded_after_dead_block(&[0; 2048], &[0; 2047]);
    }

    #[test]
    fn dense_kernels_reject_short_b_and_c() {
        fn rejects<R>(kernel: fn(&[u8], &[u8], &[u8], &[F128]) -> R) {
            let block = [0; 1024];
            for (b, c) in [(1023, 1024), (1024, 1023)] {
                let run = || {
                    kernel(&block, &block[..b], &block[..c], &[F128::ONE]);
                };
                let panic = std::panic::catch_unwind(run).unwrap_err();
                assert_eq!(panic.downcast_ref::<&str>(), Some(&"short witness block"));
            }
        }

        rejects(super::round1_straight_line_program_packed);
        rejects(super::round1_straight_line_program_packed_banks);
        rejects(super::round1_straight_line_program_packed_banks_fused);
    }

    /// Check each bank separately because the opening consumes both.
    #[test]
    fn round1_straight_line_program_banks_fused_matches_banks() {
        let mut rng = Rng(0xBA2C_F05E);
        for n in [4usize, 3, 5, 1, 16] {
            let mk = |rng: &mut Rng| -> Vec<u8> {
                let mut p = vec![0u8; n * 1024];
                for x in p.iter_mut() {
                    *x = rng.next_u64() as u8;
                }
                p
            };
            let a = mk(&mut rng);
            let b = mk(&mut rng);
            let c = mk(&mut rng);
            let eq: Vec<F128> = (0..n)
                .map(|_| F128 {
                    lo: rng.next_u64(),
                    hi: rng.next_u64(),
                })
                .collect();

            let (ab, b0, b1) = round1_straight_line_program_packed_banks(&a, &b, &c, &eq);
            let (fab, f0, f1) = round1_straight_line_program_packed_banks_fused(&a, &b, &c, &eq);
            assert!(
                (0..160).all(|s| ab[s] == fab[s]),
                "fused banks res != res (n={n})"
            );
            assert!(
                (0..64).all(|k| b0[k] == f0[k] && b1[k] == f1[k]),
                "fused banks != banks (n={n})"
            );
        }
    }

    #[test]
    fn full_block_groups_match_unfused_banks_with_gaps_and_tails() {
        use super::round1_straight_line_program_packed_banks_fused_padded;
        use crate::zerocheck::BlockCoverage;

        // With one worker, 531 live blocks give 24 per padded chunk on AVX-512.
        // The first chunk starts with 17 full blocks across a gap, then a partial.
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| {
                let n = 545;
                let mut rng = Rng(0x5120_0128);
                let [a, b, c]: [Vec<u8>; 3] =
                    std::array::from_fn(|_| (0..n * 1024).map(|_| rng.next_u64() as u8).collect());
                let eq = rng.f128_vec(n);
                let reference = round1_straight_line_program_packed_banks(&a, &b, &c, &eq);
                assert!(
                    reference == round1_straight_line_program_packed_banks_fused(&a, &b, &c, &eq)
                );

                let coverage: Vec<_> = (0..n)
                    .map(|i| match i % 41 {
                        3 => BlockCoverage::Dead,
                        18 => BlockCoverage::Partial(vec![(0, 8)]),
                        _ => BlockCoverage::Full,
                    })
                    .collect();
                let masked = [&a, &b, &c].map(|src| {
                    let mut bytes = src.to_vec();
                    let (blocks, _) = bytes.as_chunks_mut::<1024>();
                    for (block, kind) in std::iter::zip(blocks, &coverage) {
                        match kind {
                            BlockCoverage::Full => {}
                            BlockCoverage::Dead => block.fill(0),
                            BlockCoverage::Partial(_) => block[1..].fill(0),
                        }
                    }
                    bytes
                });
                let reference = round1_straight_line_program_packed_banks(
                    &masked[0], &masked[1], &masked[2], &eq,
                );
                assert!(
                    reference
                        == round1_straight_line_program_packed_banks_fused_padded(
                            &a, &b, &c, &eq, &coverage
                        )
                );
            });
    }

    /// The two-bank c-fold ([`round1_straight_line_program_packed_banks`]) reconstitutes the same
    /// AB message and the same `wbar` as [`round1_straight_line_program_packed`]: `res` identical
    /// and `bank0[k] + bank1[k] == wbar[k]` (the even/odd bit split is a partition
    /// of `pf`, so the field-mult distributes back to the original fold).
    #[test]
    fn round1_straight_line_program_banks_sum_matches_wbar() {
        let mut rng = Rng(0x5A17_BA17);
        for n in [4usize, 3, 5, 1] {
            let mk = |rng: &mut Rng| -> Vec<u8> {
                let mut p = vec![0u8; n * 1024];
                for x in p.iter_mut() {
                    *x = rng.next_u64() as u8;
                }
                p
            };
            let a = mk(&mut rng);
            let b = mk(&mut rng);
            let c = mk(&mut rng);
            let eq: Vec<F128> = (0..n)
                .map(|_| F128 {
                    lo: rng.next_u64(),
                    hi: rng.next_u64(),
                })
                .collect();

            let (ab, w) = round1_straight_line_program_packed(&a, &b, &c, &eq);
            let (ab2, bank0, bank1) = round1_straight_line_program_packed_banks(&a, &b, &c, &eq);
            assert!((0..158).all(|s| ab[s] == ab2[s]), "banks AB != AB (n={n})");
            assert!(
                (0..64).all(|k| bank0[k] + bank1[k] == w[k]),
                "bank0 + bank1 != wbar (n={n})"
            );
        }
    }

    /// CODEGEN: Paar greedy SLP for the derived `M`, emitted to
    /// `src/genus95_curve_code/slp_derived.rs`. Run:
    /// `cargo test --release --lib _generate_straight_line_program_derived -- --ignored --nocapture`.
    #[ignore]
    #[test]
    fn _generate_straight_line_program_derived() {
        let m = derived_m();
        // Rows over signals; signals 0..64 are the inputs. Paar repeatedly pulls
        // out the most-common co-occurring pair into a new signal (one XOR gate).
        let mut rows: Vec<BTreeSet<usize>> = (0..160)
            .map(|k| (0..64).filter(|&j| (m[k] >> j) & 1 == 1).collect())
            .collect();
        let mut gates: Vec<(usize, usize)> = Vec::new();
        let mut next = 64usize;
        loop {
            let mut counts: HashMap<(usize, usize), u32> = HashMap::new();
            for row in &rows {
                let v: Vec<usize> = row.iter().copied().collect();
                for i in 0..v.len() {
                    for j in (i + 1)..v.len() {
                        *counts.entry((v[i], v[j])).or_insert(0) += 1;
                    }
                }
            }
            // Deterministic pick: highest count, ties broken by smallest pair.
            let mut best: Option<((usize, usize), u32)> = None;
            for (&pair, &c) in &counts {
                best = match best {
                    Some((bp, bc)) if bc > c || (bc == c && bp < pair) => Some((bp, bc)),
                    _ => Some((pair, c)),
                };
            }
            let ((a, b), cnt) = match best {
                Some(x) => x,
                None => break,
            };
            if cnt < 2 {
                break;
            }
            let s = next;
            next += 1;
            gates.push((a, b));
            for row in &mut rows {
                if row.contains(&a) && row.contains(&b) {
                    row.remove(&a);
                    row.remove(&b);
                    row.insert(s);
                }
            }
        }
        let chain: usize = rows.iter().map(|r| r.len().saturating_sub(1)).sum();
        eprintln!(
            "SLP(derived M): {} gates + {} chain XORs = {} total ops",
            gates.len(),
            chain,
            gates.len() + chain
        );

        let sig = |i: usize| {
            if i < 64 {
                format!("inp[{i}]")
            } else {
                format!("s{i}")
            }
        };
        let mut src = String::new();
        src.push_str(
            "// AUTO-GENERATED by `round1::tests::_generate_straight_line_program_derived` — Paar greedy\n",
        );
        src.push_str(
            "// straight-line program for the evaluator-derived `M` (160x64). Do not edit.\n",
        );
        src.push_str("// `round1.rs` includes this file and provides `Plane` and `simd`.\n\n");
        src.push_str("#[inline(never)]\n");
        src.push_str("unsafe fn encode_straight_line_program_derived(inp: &[Plane; 64], out: &mut [Plane; 160]) {\n");
        // The two aliases keep the generated gate lines unchanged.
        src.push_str("    use simd::{splat_u8 as vdupq_n_u8, xor as veorq_u8};\n    unsafe {\n");
        for (g, &(a, b)) in gates.iter().enumerate() {
            src.push_str(&format!(
                "        let s{} = veorq_u8({}, {});\n",
                64 + g,
                sig(a),
                sig(b)
            ));
        }
        for k in 0..160 {
            let v: Vec<usize> = rows[k].iter().copied().collect();
            if v.is_empty() {
                src.push_str(&format!("        out[{k}] = vdupq_n_u8(0);\n"));
            } else {
                let mut e = sig(v[0]);
                for &x in &v[1..] {
                    e = format!("veorq_u8({}, {})", e, sig(x));
                }
                src.push_str(&format!("        out[{k}] = {e};\n"));
            }
        }
        src.push_str("    }\n}\n");
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/genus95_curve_code/slp_derived.rs"
        );
        write(path, src).expect("write slp_derived.rs");
        eprintln!("wrote {path}");
    }
}
