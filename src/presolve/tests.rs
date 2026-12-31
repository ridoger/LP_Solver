use super::*;

fn lp(b: &[f64], c: &[f64], entries: &[(usize, usize, f64)]) -> LpModel {
    let a = CscMatrix::from_triplets(b.len(), c.len(), entries.iter().copied()).unwrap();
    LpModel::new(a, b.to_vec(), c.to_vec()).unwrap()
}

#[test]
fn cascading_reductions_restore_primal_and_dual_in_reverse_order() {
    // Start with the core row, so that singleton substitutions must queue
    // earlier rows again. Repeat with both signs of the forcing row.
    for sign in [1.0, -1.0] {
        let mut original = lp(
            &[9.0, 3.0 * sign, 8.0, -4.0, 0.0],
            &[7.0, 5.0, -12.0, -1.0, 2.0, 3.0, 4.0],
            &[
                (0, 0, 2.0),
                (0, 1, -1.0),
                (0, 2, 4.0),
                (0, 3, -2.0),
                (0, 4, 1.0),
                (0, 5, 1.0),
                (1, 1, sign),
                (1, 2, -2.0 * sign),
                (1, 3, -3.0 * sign),
                (2, 0, 1.0),
                (2, 1, 2.0),
                (3, 0, -2.0),
            ],
        );
        original.offset = 11.0;
        let reduced = presolve(&original, 1e-8).unwrap();
        let core = &reduced.model;
        core.validate().unwrap();
        assert_eq!(core.b, [8.0]);
        assert_eq!(core.c, [2.0, 3.0]);
        assert_eq!(core.a.elements, [1.0, 1.0]);
        assert_eq!(core.offset, 40.0);
        assert!(presolve(core, 1e-8).unwrap().stack.is_empty());
        let (x, y) = reduced.postsolve(&original, &[8.0, 0.0], &[2.0]);
        assert_eq!(x, [2.0, 3.0, 0.0, 0.0, 8.0, 0.0, 0.0]);
        assert_eq!(y, [2.0, 10.0 * sign, -1.5, -2.25, 0.0]);
        let kkt = crate::Residuals::compute(&original, &x, &y);
        assert_eq!(kkt.equality, 0.0);
        assert_eq!(kkt.nonnegative, 0.0);
        assert_eq!(kkt.dual, 0.0);
        assert_eq!(kkt.gap, 0.0);
    }
}

#[test]
fn empty_rows_columns_and_sign_contradictions() {
    let original = lp(&[0.0], &[0.0, 1.0], &[]);
    let reduced = presolve(&original, 1e-8).unwrap();
    assert_eq!((reduced.model.m(), reduced.model.n()), (0, 0));
    assert_eq!(
        reduced.postsolve(&original, &[], &[]),
        (vec![0.0; 2], vec![0.0])
    );
    let ray = lp(&[0.0], &[-1e-18], &[]);
    assert_eq!(presolve(&ray, 1e-8).unwrap_err(), Status::Unbounded);
    for original in [
        lp(&[1e-20], &[-1.0], &[]),
        lp(&[2.0], &[1.0], &[(0, 0, -1.0)]),
        lp(&[2.0], &[1.0, 1.0], &[(0, 0, -1.0), (0, 1, -2.0)]),
        lp(&[2.0, 3.0], &[1.0], &[(0, 0, 1.0), (1, 0, 1.0)]),
        // Eliminating x=0 leaves 1e-20 y = -1e-20, hence y = -1.
        lp(
            &[0.0, -1e-20],
            &[1.0, 1.0],
            &[(0, 0, 1.0), (1, 0, 1.0), (1, 1, 1e-20)],
        ),
    ] {
        assert_eq!(presolve(&original, 1e-8).unwrap_err(), Status::Infeasible);
    }
}

#[test]
fn small_rhs_is_not_a_forcing_row_and_mixed_signs_do_not_force() {
    let model = lp(
        &[1e-20, 0.0],
        &[-1.0, 0.0],
        &[(0, 0, 1e-24), (0, 1, 2e-24), (1, 0, 1.0), (1, 1, -1.0)],
    );
    let reduced = presolve(&model, 1e-8).unwrap();
    assert_eq!(reduced.model.a.elements, model.a.elements);
    assert_eq!(reduced.model.b, model.b);
    assert!(reduced.stack.is_empty());
}

#[test]
fn tiny_singletons_recover_prices_without_spurious_infinities() {
    let model = lp(
        &[1e-16, 0.0, 0.0],
        &[2e-20, 1.0, -3.0],
        &[(0, 0, 1e-20), (1, 1, 1e-320), (2, 2, -0.5)],
    );
    let reduced = presolve(&model, 1e-8).unwrap();
    let (x, y) = reduced.postsolve(&model, &[], &[]);
    assert_eq!(x, [10_000.0, 0.0, 0.0]);
    assert_eq!(y, [2.0, 0.0, 6.0]);
    assert_eq!(reduced.model.offset, 2e-16);
}

#[test]
fn roundoff_is_allowed_only_within_substitution_tolerance() {
    let model = lp(&[3.0, 0.3], &[1.0], &[(0, 0, 1.0), (1, 0, 0.1)]);
    let reduced = presolve(&model, 1e-8).unwrap();
    let (x, y) = reduced.postsolve(&model, &[], &[]);
    assert_eq!(x, [3.0]);
    assert_eq!(y, [1.0, 0.0]);
    assert_eq!(presolve(&model, 0.0).unwrap_err(), Status::Infeasible);
    let contradiction = lp(&[3.0, 0.3001], &[1.0], &[(0, 0, 1.0), (1, 0, 0.1)]);
    assert_eq!(
        presolve(&contradiction, 1e-8).unwrap_err(),
        Status::Infeasible
    );
}

#[test]
fn invalid_data_and_unrepresentable_substitutions_are_numerical_errors() {
    let mut model = lp(&[1.0], &[1.0], &[(0, 0, 1.0)]);
    for tol in [-1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(presolve(&model, tol).unwrap_err(), Status::NumericalError);
    }
    model.b.clear();
    for invalid in [
        model,
        lp(&[1e200], &[0.0], &[(0, 0, 1e-200)]),
        lp(&[1e-200], &[0.0], &[(0, 0, 1e200)]),
        lp(&[1e200], &[1e200], &[(0, 0, 1.0)]),
    ] {
        assert_eq!(
            presolve(&invalid, 1e-8).unwrap_err(),
            Status::NumericalError
        );
    }
}
