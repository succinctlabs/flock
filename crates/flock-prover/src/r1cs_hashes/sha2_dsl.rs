//! SHA-256 compression with declared columns, reusable additions, and a separate layout.

use std::sync::{Arc, OnceLock};

use flock_core::circuit::boolean::{
    BooleanCircuit, CircuitBuilder, CompiledColumns, PhysicalLayout, WalkPlan,
};
use flock_core::r1cs::BlockR1cs;

use super::{ProjectionCache, dsl::Placement, sha2};

mod columns;
mod eval;
pub use columns::{RoundCols, Sha256Cols, Sha256Schema, StateCols};

const H_FIELD: &str = "h_in";
const MESSAGE_FIELD: &str = "message";
const H_OUT_FIELD: &str = "h_out";

/// One reusable SHA-256 DSL artifact and its automatic aligned placement.
#[derive(Debug)]
pub struct Sha256DslCircuit {
    compiled: CompiledColumns<Sha256Schema>,
    layout: PhysicalLayout,
}

impl Sha256DslCircuit {
    pub fn compiled(&self) -> &CompiledColumns<Sha256Schema> {
        &self.compiled
    }

    pub fn circuit(&self) -> &BooleanCircuit {
        self.compiled.circuit()
    }

    pub fn layout(&self) -> &PhysicalLayout {
        &self.layout
    }

    /// Lower the DSL artifact to the block-diagonal shape used by the prover.
    pub fn to_block_r1cs(&self, n_blocks_log: usize) -> BlockR1cs {
        assert!(
            n_blocks_log >= 3,
            "lincheck needs n_outer >= 8; pick n_blocks_log >= 3"
        );
        self.circuit()
            .to_block_r1cs_with_layout(sha2::K_LOG, sha2::K_SKIP, n_blocks_log, &self.layout)
            .expect("the fixed SHA-256 aligned layout must be valid")
    }

    /// Reference evaluation of one compression, returned in physical
    /// witness order and padded to `K` bits.
    pub fn evaluate_block(&self, h_in: &[u32; 8], message: &[u32; 16]) -> Vec<bool> {
        let (_, logical) = self.generate_trace(h_in, message);
        super::dsl::physical_witness(&logical, &self.layout, sha2::K)
    }

    /// Supply named inputs and compute all declared witnesses in logical order.
    pub fn generate_trace(
        &self,
        h_in: &[u32; 8],
        message: &[u32; 16],
    ) -> (Sha256Cols<bool>, Vec<bool>) {
        self.compiled
            .evaluate(|cols| {
                super::dsl::populate_words(cols.h_in, h_in);
                super::dsl::populate_words(cols.message, message);
            })
            .expect("SHA-256 has no rejecting general constraints")
    }

    /// Compile the structural forward/reverse execution plan with aligned input/output words.
    pub fn walk_plan(&self) -> WalkPlan {
        self.circuit()
            .walk_plan_with_layout(&self.layout)
            .expect("the fixed SHA-256 aligned layout must be valid")
    }

    /// The hand-written relation's layout ([`sha2`]) as a placement of this
    /// circuit: the same fields, grouped by kind where the automatic layout
    /// follows evaluation order.
    pub(crate) fn hand_layout(&self) -> PhysicalLayout {
        let c = self.compiled.columns();
        let mut at = Placement::new(self.circuit(), sha2::Z_CONST_POS);
        at.place(c.h_in.as_flattened(), sha2::H_BASE);
        at.place(c.message.as_flattened(), sha2::M_BASE);
        at.place(c.h_out.as_flattened(), sha2::H_OUT_BASE);
        for (step, add) in c.schedule.iter().enumerate() {
            let base = sha2::SCHED_CARRY_BASE + step * sha2::SCHED_ADD_BITS;
            at.place(&add.majority_first_product, base + sha2::SC_MAJ1);
            at.place(&add.majority_second_product, base + sha2::SC_MAJ2);
            at.place(&add.ripple_product, base + sha2::SC_RIP);
        }
        for (r, round) in c.rounds.iter().enumerate() {
            at.place(
                &round.choose_product,
                sha2::CH_AND_BASE + r * sha2::WORD_BITS,
            );
            at.place(
                &round.majority_product,
                sha2::MAJ_AND_BASE + r * sha2::WORD_BITS,
            );
            let base = sha2::ROUND_BASE[r];
            at.place(&round.t1.majority_first_product, base + sha2::RC_MAJ1);
            at.place(&round.t1.majority_second_product, base + sha2::RC_MAJ2);
            at.place(&round.t1.ripple_product, base + sha2::RC_RIP);
            at.place(&round.a_new.majority_product, base + sha2::RC_AMAJ);
            at.place(&round.a_new.ripple_product, base + sha2::RC_ARIP);
            at.place(&round.e_new.carry_product, base + sha2::RC_ENEW);
            at.place(&round.add_constant.carry_product, base + sha2::RC_ADDK);
            if let Some(state) = &round.state {
                let slot = r / sha2::EA_PERIOD * sha2::WORD_BITS;
                at.place(&state.e, sha2::E_NEW_BASE + slot);
                at.place(&state.a, sha2::A_NEW_BASE + slot);
            }
        }
        for (word, add) in c.output_add.iter().enumerate() {
            let base = sha2::OUT_CARRY_BASE + word * sha2::CARRIES_PER_ADD;
            at.place(&add.carry_product, base);
        }
        at.layout(self.circuit())
    }
}

/// Build the SHA-256 DSL artifact once per process.
pub fn sha256_circuit() -> &'static Sha256DslCircuit {
    static CIRCUIT: OnceLock<Sha256DslCircuit> = OnceLock::new();
    CIRCUIT.get_or_init(build_sha256_circuit)
}

/// Cache only the compiled walk, dropping the construction artifact and its
/// normalized supports after compilation.
pub fn sha256_walk_projection() -> &'static WalkPlan {
    static WALK: OnceLock<WalkPlan> = OnceLock::new();
    WALK.get_or_init(|| build_sha256_circuit().walk_plan())
}

/// Return the cached relation for one batch shape without retaining the
/// construction artifact or structural walk.
pub fn sha256_relation_projection(n_blocks_log: usize) -> Arc<BlockR1cs> {
    assert!(
        n_blocks_log >= 3,
        "lincheck needs n_outer >= 8; pick n_blocks_log >= 3"
    );
    static RELATION: ProjectionCache<BlockR1cs> = ProjectionCache::new();
    RELATION.get_or_init(n_blocks_log, || {
        build_sha256_circuit().to_block_r1cs(n_blocks_log)
    })
}

pub(crate) fn build_sha256_circuit() -> Sha256DslCircuit {
    let compiled = CircuitBuilder::compile(Sha256Schema, eval::eval);
    let layout = compiled
        .circuit()
        .layout()
        .expect("valid aligned hash layout");
    Sha256DslCircuit { compiled, layout }
}

#[cfg(test)]
#[path = "sha2_dsl/tests.rs"]
mod tests;
