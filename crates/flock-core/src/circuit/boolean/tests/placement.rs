use super::*;
use support::Fields;

#[test]
fn automatic_layout_groups_interleaved_words_and_preserves_identity_c() {
    let compiled = CircuitBuilder::compile(
        Fields(vec![
            ("input", ColumnRole::Input, 2, 4),
            ("output", ColumnRole::Output, 2, 8),
            ("intermediate", ColumnRole::Witness, 2, 1),
        ]),
        |b, cols| {
            // Output bits are declared forwards, but defined backwards with work between them.
            b.define_linear(cols[1][1], cols[0][1]);
            b.define_and(cols[2][1], cols[0][0], cols[0][1]);
            b.define_linear(cols[1][0], cols[2][1]);
            b.define_linear(cols[2][0], cols[2][1]);
        },
    );
    let cols = compiled.columns();
    let circuit = compiled.circuit();
    let layout = circuit.layout().unwrap();
    assert_eq!(layout, circuit.layout().unwrap());
    assert_eq!(layout.value_position(circuit.one()), Some(0));
    assert_eq!(layout.value_position(cols[0][0]), Some(4));
    assert_eq!(layout.value_position(cols[0][1]), Some(5));
    assert_eq!(layout.value_position(cols[1][0]), Some(8));
    assert_eq!(layout.value_position(cols[1][1]), Some(9));
    // Internal witness fields follow evaluation order, not field bit order.
    assert_eq!(layout.value_position(cols[2][1]), Some(10));
    assert_eq!(layout.value_position(cols[2][0]), Some(11));
    assert_eq!(layout.useful_bits(), 12);
    let matrix = circuit.to_block_r1cs(4, 0, 0).unwrap();
    let plan = circuit.walk_plan().unwrap();
    assert!(matrix.c0_is_identity());
    for input in [[false, false], [false, true], [true, false], [true, true]] {
        let walked = plan.forward(&input, 4).unwrap();
        assert_eq!(walked.z, circuit.evaluate_r1cs(&input, 4).unwrap());
        assert_eq!(walked.a_z, matrix.apply_a(&walked.z));
        assert_eq!(walked.b_z, matrix.apply_b(&walked.z));
        assert_eq!(walked.c_z, matrix.apply_c(&walked.z));
        assert!(matrix.satisfies(&walked.z));
        assert_eq!(walked.z[8], input[0] & input[1]);
        assert_eq!(walked.z[9], input[1]);
        for gap in [1, 2, 3, 6, 7, 12, 15] {
            let mut invalid = walked.z.clone();
            invalid[gap] = true;
            assert!(!matrix.satisfies(&invalid));
        }
    }
    let weights: Vec<_> = (0..16).map(|i| crate::field::F128::new(i, i + 1)).collect();
    use crate::lincheck::LincheckCircuit;
    let alpha = crate::field::F128::new(13, 7);
    assert_eq!(
        plan.lincheck_circuit(4)
            .unwrap()
            .fold_alpha_batched(alpha, &weights),
        matrix
            .sparse_lincheck_circuit()
            .fold_alpha_batched(alpha, &weights)
    );

    let other = support::circuit(0, 0, |_, _| {});
    assert!(matches!(
        other.to_block_r1cs_with_layout(4, 0, 0, &layout),
        Err(R1csBuildError::InvalidLayout(LayoutError::WrongCircuit))
    ));
}

/// An explicit layout puts every value where it is told, and the matrices
/// and the walk lowered at it stay one relation. A value left out, two
/// values in one position and a misaligned word are refused.
#[test]
fn explicit_layout_places_values_and_keeps_walk_and_matrices_together() {
    let compiled = CircuitBuilder::compile(
        Fields(vec![
            ("input", ColumnRole::Input, 2, 4),
            ("output", ColumnRole::Output, 2, 8),
            ("intermediate", ColumnRole::Witness, 2, 1),
        ]),
        |b, cols| {
            b.define_linear(cols[1][1], cols[0][1]);
            b.define_and(cols[2][1], cols[0][0], cols[0][1]);
            b.define_linear(cols[1][0], cols[2][1]);
            b.define_linear(cols[2][0], cols[2][1]);
        },
    );
    let cols = compiled.columns();
    let circuit = compiled.circuit();
    let layout_at = |placed: &[(ValueId, usize)]| {
        let mut at = vec![usize::MAX; circuit.value_count()];
        for &(value, position) in placed {
            at[value.index()] = position;
        }
        circuit.layout_at(at)
    };
    // The words in the automatic layout's order reversed, the one last.
    let placed = [
        (cols[1][0], 0),
        (cols[1][1], 1),
        (cols[2][0], 2),
        (cols[2][1], 3),
        (cols[0][0], 8),
        (cols[0][1], 9),
        (circuit.one(), 15),
    ];
    let layout = layout_at(&placed).unwrap();
    for &(value, position) in &placed {
        assert_eq!(layout.value_position(value), Some(position));
    }
    assert_eq!(layout.useful_bits(), 16);
    let matrix = circuit.to_block_r1cs_with_layout(4, 0, 0, &layout).unwrap();
    let plan = circuit.walk_plan_with_layout(&layout).unwrap();
    assert!(matrix.c0_is_identity());
    for input in [[false, false], [false, true], [true, false], [true, true]] {
        let walked = plan.forward(&input, 4).unwrap();
        assert_eq!(walked.z[8..10], input);
        assert_eq!(walked.z[..2], [input[0] & input[1], input[1]]);
        assert!(walked.z[15]);
        assert_eq!(walked.a_z, matrix.apply_a(&walked.z));
        assert_eq!(walked.b_z, matrix.apply_b(&walked.z));
        assert!(matrix.satisfies(&walked.z));
    }

    let refused = |placed: &[(ValueId, usize)]| {
        assert_eq!(layout_at(placed), Err(LayoutError::InvalidPlacement));
    };
    refused(&placed[..6]);
    let mut shared = placed;
    shared[2].1 = 3;
    refused(&shared);
    let mut misaligned = placed;
    (misaligned[4].1, misaligned[5].1) = (9, 10);
    refused(&misaligned);
}
