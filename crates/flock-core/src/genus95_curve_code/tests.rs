use std::collections::HashSet;

use crate::genus95_curve_code::{
    RngCore, Sha256Rng,
    artin_schreier::ArtinSchreierSolver,
    base_evaluator::{base_evaluation_functional, evaluate_base_functional},
    constants::{
        BASE_X_POWER_COUNT, FOUR_RUSSIANS_BLOCK_BITS, GAMMA_GROUP_COUNT, MAX_X_DEGREE,
        PRODUCT_MESSAGE_BITS, X_POWER_COUNT,
    },
    evaluator::{
        EvaluationPoint, eval_poly_mask, evaluate_product_functional,
        product_evaluation_functional, x_powers, y_powers,
    },
    field::{F128, F128Ext},
    messages::{BaseMessage, ProductMessage},
    product::{extended_base_product_message, product_code_message},
    sage_data::{ARTIN_SCHREIER_RHS, GAMMA_SLOT_MASKS, PRODUCT_DENOMINATOR},
    sampling::{eval_base_rational_function, sample_random_evaluation_point},
    tables::TABLES,
    try_evaluation_point,
};

#[test]
fn product_message_has_expected_prefix() {
    let mut rng = Sha256Rng::seed_from_u64(1);
    for _ in 0..128 {
        let left = BaseMessage::random(&mut rng);
        let right = BaseMessage::random(&mut rng);
        let product = product_code_message(left, right);
        assert_eq!(product.limbs[0], left.0 & right.0);
    }
}

#[test]
fn sampled_points_are_evaluable() {
    let mut rng = Sha256Rng::seed_from_u64(2);
    for _ in 0..8 {
        let point = sample_random_evaluation_point(&mut rng).expect("sample point");
        assert!(sampled_point_satisfies_equations(&point));

        let x_powers = x_powers(point.x);
        assert!(!eval_poly_mask(TABLES.product_denominator, &x_powers).is_zero());

        let functional = product_evaluation_functional(&point).expect("functional");
        assert!(functional.iter().any(|value| !value.is_zero()));
        assert_eq!(
            evaluate_product_functional(&functional, &ProductMessage::default()),
            F128::ZERO
        );
    }
}

#[test]
fn artin_schreier_solver_round_trip() {
    let solver = ArtinSchreierSolver::new();
    let mut rng = Sha256Rng::seed_from_u64(3);
    for _ in 0..128 {
        let z = F128::random(&mut rng);
        let rhs = z.square() + z;
        let recovered = solver.solve(rhs).expect("solvable rhs");
        assert_eq!(recovered.square() + recovered, rhs);
    }
}

#[test]
fn field_helpers_round_trip() {
    let mut rng = Sha256Rng::seed_from_u64(4);
    for _ in 0..512 {
        let left = F128::random(&mut rng);
        assert_eq!(left.square(), left * left);
        if !left.is_zero() {
            assert_eq!(left * left.inverse().unwrap(), F128::ONE);
        }
    }
}

#[test]
fn product_message_is_bilinear_and_symmetric() {
    let mut rng = Sha256Rng::seed_from_u64(5);
    for _ in 0..256 {
        let a = BaseMessage::random(&mut rng);
        let b = BaseMessage::random(&mut rng);
        let c = BaseMessage::random(&mut rng);

        assert_eq!(product_code_message(a, b), product_code_message(b, a));
        assert_eq!(
            product_code_message(BaseMessage(a.0 ^ b.0), c),
            xor_product_messages(product_code_message(a, c), product_code_message(b, c))
        );
        assert_eq!(
            product_code_message(a, BaseMessage(b.0 ^ c.0)),
            xor_product_messages(product_code_message(a, b), product_code_message(a, c))
        );
        assert_eq!(
            product_code_message(BaseMessage::default(), a),
            ProductMessage::default()
        );
    }
}

#[test]
fn functional_evaluation_is_linear() {
    let mut rng = Sha256Rng::seed_from_u64(5);
    for _ in 0..4 {
        let point = sample_random_evaluation_point(&mut rng).expect("sample point");
        let functional = product_evaluation_functional(&point).expect("functional");
        for _ in 0..64 {
            let left = ProductMessage::random(&mut rng);
            let right = ProductMessage::random(&mut rng);
            let sum = xor_product_messages(left, right);
            assert_eq!(
                evaluate_product_functional(&functional, &sum),
                evaluate_product_functional(&functional, &left)
                    + evaluate_product_functional(&functional, &right)
            );
        }
    }
}

#[test]
fn rust_product_identity_residuals_are_zero_at_sampled_points() {
    let mut rng = Sha256Rng::seed_from_u64(6);
    for _ in 0..4 {
        let point = sample_random_evaluation_point(&mut rng).expect("sample point");
        let functional = product_evaluation_functional(&point).expect("functional");
        for _ in 0..32 {
            let left = BaseMessage::random(&mut rng);
            let right = BaseMessage::random(&mut rng);
            let left_value =
                evaluate_product_functional(&functional, &extended_base_product_message(left));
            let right_value =
                evaluate_product_functional(&functional, &extended_base_product_message(right));
            let product_value =
                evaluate_product_functional(&functional, &product_code_message(left, right));
            assert_eq!((left_value * right_value) + product_value, F128::ZERO);
        }
    }
}

#[test]
fn random_nonzero_product_messages_evaluate_nonzero_at_sampled_points() {
    let mut rng = Sha256Rng::seed_from_u64(7);
    for _ in 0..4 {
        let point = sample_random_evaluation_point(&mut rng).expect("sample point");
        let functional = product_evaluation_functional(&point).expect("functional");
        for _ in 0..64 {
            let message = random_nonzero_product_message(&mut rng);
            assert_ne!(
                evaluate_product_functional(&functional, &message),
                F128::ZERO
            );
        }
    }
}

#[test]
fn base_evaluator_matches_product_path_at_sampled_points() {
    // Mirror of the Sage audit's check_base_evaluator_matches_product: the
    // direct base evaluator C(m)(P) must equal C_*(R*m)(P) for every base
    // message m at every point. extended_base_product_message(m) is exactly
    // R*m, so dotting it against the product functional is the C_*(R*m) path.
    let mut rng = Sha256Rng::seed_from_u64(11);
    for _ in 0..32 {
        let point = sample_random_evaluation_point(&mut rng).expect("sample point");
        let base_functional = base_evaluation_functional(&point).expect("base functional");
        let product_functional = product_evaluation_functional(&point).expect("product functional");
        for _ in 0..32 {
            let message = BaseMessage::random(&mut rng);
            let direct = evaluate_base_functional(&base_functional, &message);
            let via_product = evaluate_product_functional(
                &product_functional,
                &extended_base_product_message(message),
            );
            assert_eq!(direct, via_product);
        }
    }
}

#[test]
fn base_functional_evaluation_is_linear() {
    let mut rng = Sha256Rng::seed_from_u64(12);
    for _ in 0..4 {
        let point = sample_random_evaluation_point(&mut rng).expect("sample point");
        let functional = base_evaluation_functional(&point).expect("base functional");
        for _ in 0..64 {
            let left = BaseMessage::random(&mut rng);
            let right = BaseMessage::random(&mut rng);
            let sum = BaseMessage(left.0 ^ right.0);
            assert_eq!(
                evaluate_base_functional(&functional, &sum),
                evaluate_base_functional(&functional, &left)
                    + evaluate_base_functional(&functional, &right)
            );
        }
    }
}

fn sampled_point_satisfies_equations(point: &EvaluationPoint) -> bool {
    let x = point.x;
    let y = point.y;
    let x2 = x.square();
    let x3 = x2 * x;
    let x4 = x2.square();
    let x7 = x4 * x2 * x;
    let y2 = y.square();
    let y4 = y2.square();
    let base = y4 + ((x + F128::ONE) * y2) + ((x3 + x) * y) + x7 + x3;
    if !base.is_zero() {
        return false;
    }

    let tables = &*TABLES;
    let x_powers = x_powers(x);
    let y_powers = y_powers(y);
    for (z, rhs) in [point.z1, point.z2, point.z3]
        .into_iter()
        .zip(tables.artin_schreier_rhs.iter())
    {
        let Some(rhs_value) = eval_base_rational_function(rhs, &x_powers, &y_powers) else {
            return false;
        };
        if (z.square() + z) != rhs_value {
            return false;
        }
    }
    true
}

fn xor_product_messages(left: ProductMessage, right: ProductMessage) -> ProductMessage {
    let mut out = ProductMessage {
        limbs: [
            left.limbs[0] ^ right.limbs[0],
            left.limbs[1] ^ right.limbs[1],
            left.limbs[2] ^ right.limbs[2],
            left.limbs[3] ^ right.limbs[3],
        ],
    };
    out.limbs[3] &= (1u64 << 30) - 1;
    out
}

fn random_nonzero_product_message(rng: &mut impl RngCore) -> ProductMessage {
    loop {
        let message = ProductMessage::random(rng);
        if message.limbs.iter().any(|&limb| limb != 0) {
            return message;
        }
    }
}

/// Structural precondition of the minimum-distance argument's zero-count half
/// (`F2_human_audit/check_F2_product_properties.sage`, half (A)): the 222 gamma
/// functions are F-linearly independent, i.e. `w != 0 => Gamma_w != 0`.
///
/// Equivalently, the 222-column matrix whose rows are the evaluation
/// functionals `phi_P` at distinct points `P` has rank 222 -- so no nonzero
/// codeword `w` is orthogonal to every `phi_P`. We sample more than 222 points
/// and check the rank over GF(2^128) is exactly 222. The empirical sibling
/// `random_nonzero_product_messages_evaluate_nonzero_at_sampled_points` is the
/// one-sided shadow of this; the rank check pins the full structural fact.
#[test]
fn product_evaluation_functionals_have_full_rank_222() {
    const N_POINTS: usize = 256;
    let mut rng = Sha256Rng::seed_from_u64(13);
    let mut rows: Vec<[F128; PRODUCT_MESSAGE_BITS]> = Vec::with_capacity(N_POINTS);
    for _ in 0..N_POINTS {
        let point = sample_random_evaluation_point(&mut rng).expect("sample point");
        let functional = product_evaluation_functional(&point).expect("functional");
        let mut row = [F128::ZERO; PRODUCT_MESSAGE_BITS];
        for (slot, value) in functional.iter().enumerate() {
            row[slot] = *value;
        }
        rows.push(row);
    }
    assert_eq!(gf128_row_rank(rows), PRODUCT_MESSAGE_BITS);
}

/// Degree-bound guard: the explicit constants the minimum-distance bound feeds
/// on (`check_F2_product_properties.sage`, "Minimum-distance argument") are
/// derived back from the baked `sage_data` and checked to still equal the
/// values the proof uses. If a data regression raised a gamma's x-degree or the
/// denominator degree, the reconstructed zero bound `Z` -- and the relative
/// distance inequality -- would change here.
#[test]
fn baked_degrees_match_minimum_distance_constants() {
    // (1) Max x-degree of any gamma numerator, read straight off the per-slot
    // masks: slot `s` carries x-degree `s % X_POWER_COUNT` of gamma group
    // `s / X_POWER_COUNT`. This is the "x-degree at most 49" input to the bound.
    assert_eq!(GAMMA_SLOT_MASKS.len(), GAMMA_GROUP_COUNT * X_POWER_COUNT);
    let mut gamma_max_x_degree = 0usize;
    for (slot, mask) in GAMMA_SLOT_MASKS.iter().enumerate() {
        if mask.iter().any(|&limb| limb != 0) {
            gamma_max_x_degree = gamma_max_x_degree.max(slot % X_POWER_COUNT);
        }
    }
    assert_eq!(gamma_max_x_degree, MAX_X_DEGREE);
    assert_eq!(MAX_X_DEGREE, 49);

    // (2) The common evaluator denominator H has x-degree 49.
    let h_degree = mask_degree(PRODUCT_DENOMINATOR);
    assert_eq!(h_degree, 49);

    // (3) The Artin-Schreier reduction denominators. The two distinct moduli are
    // (x^10+x^4+1) [0x411, degree 10] and (x+1)(x^10+x^4+1) [0xc33, degree 11];
    // the structural excluded locus has degree deg((x+1)(x^10+x^4+1)) = 11.
    let mut as_denom_degree = 0usize;
    for row in ARTIN_SCHREIER_RHS.iter() {
        for &(_numerator, denominator) in row.iter() {
            as_denom_degree = as_denom_degree.max(mask_degree(denominator));
        }
    }
    assert_eq!(as_denom_degree, 11);
    let structural_excluded_degree = as_denom_degree;

    // Reassemble the elementary zero bound Z from these degrees exactly as the
    // Sage audit does: cover degree 32; matrix entry x-degree <= 49 + 31;
    // deg(E_w) <= 32*80; excluded x0 <= H-degree + structural-degree; finally
    // Z <= 32*deg(E_w) + 32*excluded.
    const COVER_DEGREE: usize = 32; // 4 (y) * 2 * 2 * 2 (z1, z2, z3)
    const REDUCTION_DENOM_TOTAL_DEGREE: usize = 31; // powers of (x^10+x^4+1) and (x+1)
    let entry_degree = gamma_max_x_degree + REDUCTION_DENOM_TOTAL_DEGREE;
    assert_eq!(entry_degree, 80);
    let norm_degree = COVER_DEGREE * entry_degree; // deg(E_w) bound
    assert_eq!(norm_degree, 2560);
    let excluded = h_degree + structural_excluded_degree;
    assert_eq!(excluded, 60);
    let z_max_zeros = COVER_DEGREE * norm_degree + COVER_DEGREE * excluded;
    assert_eq!(z_max_zeros, 83840);

    // Length lower bound |S| >= 2^128 - 190*2^64 - 1952 (Lang-Weil, genus 95),
    // written without overflowing u128 (2^128 - X = u128::MAX - (X - 1)).
    let s_lower: u128 = u128::MAX - (190u128 << 64) - 1951;
    // Relative distance: 1 - delta = Z / |S| < 2^-111  <=>  Z * 2^111 < |S|.
    assert!((z_max_zeros as u128) << 111 < s_lower);
}

/// Degree of a GF(2) polynomial stored as a degree-bitmask (highest set bit).
fn mask_degree(mask: u64) -> usize {
    assert!(mask != 0, "zero mask has no degree");
    (63 - mask.leading_zeros()) as usize
}

/// Rank over GF(2^128) of a set of 222-wide rows, by Gauss-Jordan elimination.
fn gf128_row_rank(mut rows: Vec<[F128; PRODUCT_MESSAGE_BITS]>) -> usize {
    let cols = PRODUCT_MESSAGE_BITS;
    let nrows = rows.len();
    let mut rank = 0usize;
    for col in 0..cols {
        let pivot = (rank..nrows).find(|&r| !rows[r][col].is_zero());
        let Some(pivot) = pivot else { continue };
        rows.swap(rank, pivot);
        let inv = rows[rank][col].inverse().expect("nonzero pivot");
        for r in 0..nrows {
            if r != rank && !rows[r][col].is_zero() {
                let factor = rows[r][col] * inv;
                for c in col..cols {
                    let term = factor * rows[rank][c];
                    rows[r][c] += term;
                }
            }
        }
        rank += 1;
        if rank == cols {
            break;
        }
    }
    rank
}

/// The rejection sampler's acceptance rate is the protocol constant
/// 1/(BASE_Y_DEGREE · 2^3) = 1/32 (up to the ~2^-56 Hasse–Weil dust) — the
/// number behind the fused-nonce grinding credit
/// (`zerocheck::ag_skip::AG_SAMPLING_CREDIT_BITS`). 200k attempts give
/// σ ≈ 4·10⁻⁴; the asserted window is ±8σ around 1/32.
#[test]
fn acceptance_rate_is_one_in_32() {
    let mut rng = Sha256Rng::new([0xACu8; 32]);
    let n: u32 = 200_000;
    let mut ok: u32 = 0;
    for _ in 0..n {
        if try_evaluation_point(&mut rng).is_some() {
            ok += 1;
        }
    }
    let p = f64::from(ok) / f64::from(n);
    assert!(
        (p - 1.0 / 32.0).abs() < 0.0032,
        "acceptance rate {p:.5} strayed from the pinned 1/32"
    );
}

/// Census of the BASE functional's in-circuit cost surfaces (phase D's
/// `emit_ag_lows` sizing): the pushed-monomial count, the total XOR terms
/// across the 64 coordinate masks, and the x-power ladder length.
#[test]
fn base_functional_circuit_census() {
    let l = &TABLES.base_layout;
    let mut xor_terms = 0usize;
    for (blk, masks) in l.block_masks.iter().enumerate() {
        let (s, e) = (
            l.block_coordinate_offsets[blk],
            l.block_coordinate_offsets[blk + 1],
        );
        for &coord in &l.block_coordinates[s..e] {
            xor_terms += masks[coord as usize].count_ones() as usize;
        }
    }
    println!(
        "base layout: input_count {} | xor terms {} | x powers {} | blocks {} (block bits {})",
        l.input_count,
        xor_terms,
        BASE_X_POWER_COUNT,
        l.block_masks.len(),
        FOUR_RUSSIANS_BLOCK_BITS,
    );
    // The in-circuit sharing estimate: per block, each DISTINCT nonzero
    // sub-mask sum is built once (popcount-1 adds), then one add folds it
    // into each affected coordinate.
    let (mut pairs, mut distinct_builds, mut distinct_total) = (0usize, 0usize, 0usize);
    for (blk, masks) in l.block_masks.iter().enumerate() {
        let (s, e) = (
            l.block_coordinate_offsets[blk],
            l.block_coordinate_offsets[blk + 1],
        );
        let mut seen = HashSet::new();
        for &coord in &l.block_coordinates[s..e] {
            let m = masks[coord as usize];
            pairs += 1;
            if seen.insert(m) {
                distinct_total += 1;
                distinct_builds += (m.count_ones() as usize).saturating_sub(1);
            }
        }
    }
    println!(
        "sharing: (block,coord) pairs {} | distinct masks {} (build adds {}) | est rows = pushes {} + builds {} + pairs {} = {}",
        pairs,
        distinct_total,
        distinct_builds,
        l.input_count,
        distinct_builds,
        pairs,
        l.input_count + distinct_builds + pairs,
    );
}

pub(super) fn point_pairs() -> Vec<(usize, usize)> {
    // Equation (A.3) orders points by their z labels except in the fourth fiber.
    let mut pairs = Vec::with_capacity(32);
    for fiber in 0..8 {
        let labels = if fiber == 3 {
            [0, 1, 2, 3, 5, 6, 4, 7]
        } else {
            [0, 1, 2, 3, 4, 5, 6, 7]
        };
        for (i, &label) in labels.iter().enumerate() {
            let j = labels.iter().position(|&z| z == (label ^ 0b011)).unwrap();
            if i < j {
                pairs.push((8 * fiber + i, 8 * fiber + j));
            }
        }
    }
    assert_eq!(pairs.len(), 32);
    pairs
}

// For each pair, a*u + b*(u + s) = (a + b)*u + b*s over F2.
// The low half selects the u terms and the high half selects the s terms.
pub(super) fn paired_coordinates(row: u64, pairs: &[(usize, usize)]) -> u64 {
    let mut mask = 0;
    for (k, &(i, j)) in pairs.iter().enumerate() {
        let a = (row >> i) & 1;
        let b = (row >> j) & 1;
        mask |= ((a ^ b) << k) | (b << (32 + k));
    }
    mask
}

pub(super) fn jet_pairs(pairs: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut jets = Vec::with_capacity(79);
    for start in [0, 64, 128] {
        for &(i, j) in pairs {
            assert_eq!(start + i < 158, start + j < 158);
            if start + j < 158 {
                jets.push((start + i, start + j));
            }
        }
    }
    assert_eq!(jets.len(), 79);
    jets
}

// Entry k is the XOR of the rows selected by the set bits of k.
pub(super) fn subset_sums(rows: &[u32; 4]) -> [u32; 16] {
    let mut sums = [0; 16];
    for (bit, &row) in rows.iter().enumerate() {
        let n = 1 << bit;
        for i in 0..n {
            sums[n + i] = sums[i] ^ row;
        }
    }
    sums
}

/// When inputs agree within each pair, the jet and numerator differences
/// have the same 16 distinct rows.
/// See `docs/ag-paired-encoder.md` for the action of the deck transformation.
#[test]
fn paired_jet_differences_have_rank_four() {
    use crate::genus95_curve_code::{
        constants::BASE_Y_DEGREE,
        sage_data::{BASE_GAMMA_SLOT_MASKS, R_ROWS},
    };

    let pairs = point_pairs();
    let restrict = |row| paired_coordinates(row, &pairs) as u32;
    let m = &R_ROWS[64..];
    assert!(m.iter().all(|row| row.count_ones().is_multiple_of(2)));
    let full: Vec<_> = jet_pairs(&pairs)
        .into_iter()
        .map(|(i, j)| m[i] ^ m[j])
        .collect();

    // The full difference map LM has rank 36. Restricting to equal values within pairs gives C.
    let mut pivots = [0u64; 64];
    for mut row in full.iter().copied() {
        while row != 0 {
            let i = row.trailing_zeros() as usize;
            if pivots[i] == 0 {
                pivots[i] = row;
                break;
            }
            row ^= pivots[i];
        }
    }
    assert_eq!(pivots.iter().filter(|&&x| x != 0).count(), 36);
    let jets = full.iter().copied().map(restrict).collect::<Vec<_>>();

    // For the first-order pair (9, 10), the second members select the correction.
    let correction = paired_coordinates(full[5], &pairs) >> 32;
    assert_eq!(pairs[5], (9, 10));
    assert_eq!(jets[5], 0x9666_5996);
    assert_eq!(correction, 0xaa10_e49e);
    // Set only input 1. The two terms cancel.
    assert_eq!(pairs[1], (1, 2));
    assert_eq!((jets[5] >> 1) & 1, 1);
    assert_eq!((correction >> 1) & 1, 1);
    assert_eq!((full[5] >> 1) & 1, 0);
    assert_eq!(
        &jets[..4],
        &[0x7fc2_1cb9, 0x555a_6aa5, 0x3cc3_cccc, 0xaaa5_955a]
    );

    // All subset sums must be distinct. Every sum occurs as a jet difference.
    let sums = subset_sums(jets.first_chunk().unwrap());
    let span = sums.into_iter().collect::<HashSet<_>>();
    assert_eq!(span.len(), 16);
    assert_eq!(jets.iter().copied().collect::<HashSet<_>>(), span);

    // The subset index is a row of W. Count uses before Paar shares gates.
    let mut weights = [0; 4];
    for jet in jets {
        let subset = sums.iter().position(|&sum| sum == jet).unwrap();
        for (bit, weight) in weights.iter_mut().enumerate() {
            *weight += (subset >> bit) & 1;
        }
    }
    assert_eq!(weights, [38, 35, 39, 35]);

    // For each power of z1, write the numerator as a + b z3 + c z2 + d z2 z3.
    // Flipping z2 and z3 changes it by b + c + d + d(z2 + z3).
    let mut coefficients = HashSet::new();
    let stride = BASE_Y_DEGREE * BASE_X_POWER_COUNT;
    for block in BASE_GAMMA_SLOT_MASKS.chunks(4 * stride) {
        for i in 0..stride {
            let [b] = block[stride + i];
            let [c] = block[2 * stride + i];
            let [d] = block[3 * stride + i];
            coefficients.insert(restrict(b ^ c ^ d));
            coefficients.insert(restrict(d));
        }
    }
    assert_eq!(coefficients, span);
}
