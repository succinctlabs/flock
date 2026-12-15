//! Time the padded AG zerocheck kernels and the full prover with grinding disabled.
//! Subtract the fused round-1 and skip→mlv fold timings from the total to estimate
//! the mlv tail and remaining overhead with and without lookahead.
//!
//!   cargo bench --bench ag_breakdown -- [m >= 20] [reps]   (default 30, 5)

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
fn main() {
    eprintln!("ag_breakdown requires aarch64 or x86-64");
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
fn main() {
    bench::run()
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
mod bench {
    use std::hint::black_box;
    use std::sync::atomic::Ordering;
    use std::time::Instant;

    use flock_prover::challenger::FsChallenger;
    use flock_prover::field::F128;
    use flock_prover::genus95_curve_code::round1::round1_straight_line_program_packed_banks_fused_padded;
    use flock_prover::zerocheck::ag_skip::{
        K_SKIP, LOOKAHEAD_DISABLE, N_INNER, fold_and_first_round_sparse, friendly_challenges,
        prove_capture_s_hat_v_c_with_grinding,
    };
    use flock_prover::zerocheck::{PaddingSpec, ZerocheckGrinding};

    use flock_core::test_rng::Rng;

    pub(super) fn run() {
        let m: usize = std::env::args()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(30);
        let reps: usize = std::env::args()
            .nth(2)
            .and_then(|s| s.parse().ok())
            .unwrap_or(5);
        assert!(m >= 20, "92/128 live columns require m >= 20");
        assert!(reps > 0, "expected at least one timed repetition");
        let bytes = (1usize << m) / 8;
        let mut rng = Rng(0xB0EA_D000 ^ m as u64);
        let mut a = vec![0u8; bytes];
        let mut b = vec![0u8; bytes];
        for x in a.iter_mut() {
            *x = rng.next_u64() as u8;
        }
        for x in b.iter_mut() {
            *x = rng.next_u64() as u8;
        }
        // PRODUCTION SHAPE: 92 of 128 chunk-columns useful (the BLAKE3 union's
        // `useful_bits = 11_707` of a 2^14 block), the rest honestly zero — so
        // the bench drives the padded/sparse kernels the prove actually calls,
        // not the dense ones. Each column is 2^(m-20) blocks of 8192 bits.
        let n_blocks = bytes / 1024;
        let per_col = n_blocks / 128;
        let live_blocks = 92 * per_col;
        for x in a[live_blocks * 1024..].iter_mut() {
            *x = 0;
        }
        for x in b[live_blocks * 1024..].iter_mut() {
            *x = 0;
        }
        let c: Vec<u8> = a.iter().zip(&b).map(|(&x, &y)| x & y).collect();
        let padding = PaddingSpec::uniform(m, live_blocks << (K_SKIP + N_INNER), 1);
        let coverage = padding.block_coverage(K_SKIP + N_INNER, n_blocks);
        let eq: Vec<F128> = (0..n_blocks).map(|_| rng.f128()).collect();
        let w: Vec<F128> = (0..64).map(|_| rng.f128()).collect();
        let mut r_rest = friendly_challenges().to_vec();
        for _ in 0..(m - K_SKIP - N_INNER) {
            r_rest.push(rng.f128());
        }

        eprintln!(
            "m={m} ({} MB/witness), {} reps, {} threads, PRODUCTION shape (92/128 cols live)",
            bytes >> 20,
            reps,
            rayon::current_num_threads()
        );
        let med = |mut v: Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.partial_cmp(y).unwrap());
            v[v.len() / 2]
        };
        let time = |f: &mut dyn FnMut()| -> f64 {
            f(); // warm
            let mut v = Vec::new();
            for _ in 0..reps {
                let t0 = Instant::now();
                f();
                v.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            med(v)
        };

        let t_r1 = time(&mut || {
            black_box(round1_straight_line_program_packed_banks_fused_padded(
                &a, &b, &c, &eq, &coverage,
            ));
        });
        let t_fold = time(&mut || {
            black_box(fold_and_first_round_sparse(&a, &b, &w, &r_rest, &coverage));
        });
        // Use the same live blocks for both the totals and the individual kernels.
        let mut prove = || {
            let mut ch = FsChallenger::new(b"ag-breakdown");
            black_box(prove_capture_s_hat_v_c_with_grinding(
                &a,
                &b,
                &c,
                m,
                &padding,
                ZerocheckGrinding::disabled(),
                &mut ch,
            ));
        };
        LOOKAHEAD_DISABLE.store(false, Ordering::Relaxed);
        let t_total_la = time(&mut prove);
        LOOKAHEAD_DISABLE.store(true, Ordering::Relaxed);
        let t_total_cl = time(&mut prove);
        LOOKAHEAD_DISABLE.store(false, Ordering::Relaxed);

        let tail_la = t_total_la - t_r1 - t_fold;
        let tail_cl = t_total_cl - t_r1 - t_fold;
        eprintln!("\nproduction AG zerocheck breakdown (medians):");
        eprintln!(
            "  round-1 URM (banks fused)      {t_r1:7.2} ms  ({:4.1}%)",
            t_r1 / t_total_la * 100.0
        );
        eprintln!(
            "  skip->mlv fold (byte-dot u64)  {t_fold:7.2} ms  ({:4.1}%)",
            t_fold / t_total_la * 100.0
        );
        eprintln!(
            "  mlv tail + misc, LOOKAHEAD     {tail_la:7.2} ms  ({:4.1}%)",
            tail_la / t_total_la * 100.0
        );
        eprintln!("  ---------------------------------------------");
        eprintln!("  TOTAL prove (lookahead)        {t_total_la:7.2} ms");
        eprintln!("  [tail+misc classic: {tail_cl:.2} ms; total classic: {t_total_cl:.2} ms]");
    }
}
