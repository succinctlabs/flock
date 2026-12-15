//! End-to-end proof benchmark for the **hybrid** SHA-256 encoding in
//! `src/r1cs_hashes/sha2.rs` (K_LOG=15, 1 instance per block).
//! Set `SHA2_ZC=ag` or `SHA2_ZC=rs` to select the zerocheck on aarch64
//! or x86-64. The default is AG on aarch64 and RS elsewhere.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    array::from_fn,
    env::var,
    hint::black_box,
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};

use flock_core::test_rng::Rng;
use flock_prover::{
    challenger::FsChallenger,
    init_perf_thread_pool, proof_io,
    r1cs_hashes::sha2::{K_LOG, Sha256HybridSetup, USEFUL_BITS, min_n_blocks_log},
};
// Peak-heap tracker (wraps System): records the high-water mark of currently
// outstanding bytes, same notion as binius64's peakmem-alloc. Negligible
// overhead (one relaxed atomic op per alloc/dealloc).
struct PeakAlloc;
static CUR: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for PeakAlloc {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            let c = CUR.fetch_add(l.size(), Ordering::Relaxed) + l.size();
            PEAK.fetch_max(c, Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) };
        CUR.fetch_sub(l.size(), Ordering::Relaxed);
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, l, new) };
        if !q.is_null() {
            if new >= l.size() {
                let c = CUR.fetch_add(new - l.size(), Ordering::Relaxed) + (new - l.size());
                PEAK.fetch_max(c, Ordering::Relaxed);
            } else {
                CUR.fetch_sub(l.size() - new, Ordering::Relaxed);
            }
        }
        q
    }
}
#[global_allocator]
static ALLOC: PeakAlloc = PeakAlloc;
fn reset_peak() {
    PEAK.store(CUR.load(Ordering::Relaxed), Ordering::Relaxed);
}
fn peak_mb() -> f64 {
    PEAK.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0)
}

fn random_input(rng: &mut Rng) -> ([u32; 8], [u32; 16]) {
    let h: [u32; 8] = from_fn(|_| rng.next_u32());
    let m: [u32; 16] = from_fn(|_| rng.next_u32());
    (h, m)
}

fn fmt_ms(s: f64) -> String {
    let ms = s * 1000.0;
    if ms < 1.0 {
        format!("{:>8.2} µs", s * 1e6)
    } else if ms < 1000.0 {
        format!("{:>8.2} ms", ms)
    } else {
        format!("{:>8.2} s ", s)
    }
}

fn bench_one(n_compressions: usize, n_runs: usize) {
    let n_log = min_n_blocks_log(n_compressions);
    let m = K_LOG + n_log;
    let n_blocks = 1usize << n_log;
    let witness_bytes = (1usize << m) / 8;
    let outer_fill = (n_compressions as f64) / (n_blocks as f64) * 100.0;
    let total_useful_bits = (n_compressions * USEFUL_BITS) as f64;
    let total_z_bits = (1u64 << m) as f64;
    let padding_pct = 100.0 * (1.0 - total_useful_bits / total_z_bits);

    println!(
        "\n=== {n_compressions:>5} compressions  (m = {m}, blocks = {n_compressions}/{n_blocks} = \
         {outer_fill:.0}%, padding = {padding_pct:.1}%, witness = {} MB) ===",
        witness_bytes >> 20
    );

    // The batch-major witness layout is the default (and only) setup path;
    // the old SHA2_BATCH_MAJOR knob selected it before it became universal.
    let setup = Sha256HybridSetup::new(n_compressions);
    let mk_inputs = |seed: u64| {
        let mut rng = Rng::new(seed);
        (0..n_compressions)
            .map(|_| random_input(&mut rng))
            .collect::<Vec<([u32; 8], [u32; 16])>>()
    };
    let input_sets: Vec<Vec<([u32; 8], [u32; 16])>> = (0..=n_runs)
        .map(|run| mk_inputs(0xC0FFEE_5A55 ^ (n_compressions as u64) ^ (run as u64)))
        .collect();

    // AG remains opt-in on x86-64.
    let zc_ag = match std::env::var("SHA2_ZC").as_deref() {
        Ok("ag") => {
            assert!(
                cfg!(any(target_arch = "aarch64", target_arch = "x86_64")),
                "SHA2_ZC=ag requires aarch64 or x86-64"
            );
            true
        }
        Ok("rs") => false,
        Err(_) => cfg!(target_arch = "aarch64"),
        Ok(v) => panic!("SHA2_ZC must be rs or ag (got {v})"),
    };
    println!("  zerocheck: {}", if zc_ag { "ag" } else { "rs" });

    // Use the same prover for warm-up and timed runs.
    macro_rules! prove {
        ($inputs:expr, $ch:expr) => {
            if zc_ag {
                #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
                {
                    let (p, _, _) = setup.prove_fast_union_ag($inputs, $ch);
                    black_box(&p);
                }
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                unreachable!("AG is unavailable on this architecture");
            } else {
                let (p, _, _) = setup.prove_fast($inputs, $ch);
                black_box(&p);
            }
        };
    }

    // Warm-up.
    {
        let mut ch = FsChallenger::new(b"flock-bench-v0");
        prove!(&input_sets[0], &mut ch);
    }

    let mut best = f64::INFINITY;
    for run in 0..n_runs {
        let inputs = &input_sets[run + 1];
        let mut ch = FsChallenger::new(b"flock-bench-v0");
        let t0 = Instant::now();
        prove!(inputs, &mut ch);
        let elapsed = t0.elapsed().as_secs_f64();
        best = best.min(elapsed);
        println!(
            "  [run {}/{}] prove_fast: {}",
            run + 1,
            n_runs,
            fmt_ms(elapsed)
        );
    }
    let hashes_per_sec = (n_compressions as f64) / best;
    println!(
        "  best prove_fast: {}   ({:.0} hashes/sec)",
        fmt_ms(best),
        hashes_per_sec
    );

    // Measure the same zerocheck flavor as the timed runs.
    macro_rules! report {
        ($prove:ident, $verify:ident, $bundle:ident) => {{
            reset_peak();
            let mut ch_p = FsChallenger::new(b"flock-bench-v0");
            let (proof, commitment, _) = setup.$prove(&input_sets[0], &mut ch_p);
            println!("  peak memory: {:>8.2} MB", peak_mb());

            let mut ch_v = FsChallenger::new(b"flock-bench-v0");
            let t = Instant::now();
            setup
                .$verify(&commitment, &proof, &mut ch_v)
                .expect("verify failed");
            println!("  verify: {}", fmt_ms(t.elapsed().as_secs_f64()));

            let bundle = proof_io::$bundle { commitment, proof };
            let bytes = bundle.to_bytes();
            println!("  proof digest: {}", blake3::hash(&bytes).to_hex());
            println!(
                "  proof size: {} bytes ({:.2} KiB)",
                bytes.len(),
                bytes.len() as f64 / 1024.0
            );
            black_box(&bundle);
        }};
    }
    if zc_ag {
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        report!(
            prove_fast_union_ag,
            verify_union_ag,
            R1csProofBundleLigeritoAg
        );
    } else {
        report!(prove_fast, verify, R1csProofBundleLigerito);
    }

    // Per-phase breakdown: the union prover prints one under `PCS_TRACE=1`
    // (witgen / compact / commit / zerocheck+lincheck / open).
    println!("  (per-phase breakdown: rerun with PCS_TRACE=1)");
}

fn main() {
    let _ = init_perf_thread_pool();
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    println!("(target: aarch64 + aes)");
    println!(
        "Hybrid SHA-256 (K_LOG=15, 1 IPB) R1CS proof_fast timings.\n\
         Boundary wins vs sha_packed expected at N = 2^k (non-3·2^k)."
    );

    // Start at the smallest registered Fast profile, m=22 (128 compressions). Override
    // with SHA2_LOG2S (space/comma-separated log2 compression counts, e.g. "12 14") —
    // used by benchmarks/bench_sha256.sh to sweep at the same sizes as the
    // competitors; each listed size is benched best-of-3.
    let specs: Vec<(usize, usize)> = match var("SHA2_LOG2S") {
        Ok(s) => s
            .split([',', ' '])
            .filter(|t| !t.is_empty())
            .map(|t| {
                let h: u32 = t
                    .parse()
                    .expect("SHA2_LOG2S: space/comma-separated integer log2 values");
                (1usize << h, 3usize)
            })
            .collect(),
        Err(_) => vec![(128usize, 2), (256, 2), (4096, 2), (16384, 2), (65536, 2)],
    };
    for &(n, n_runs) in &specs {
        bench_one(n, n_runs);
    }
}
