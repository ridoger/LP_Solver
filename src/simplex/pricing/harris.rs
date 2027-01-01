use super::{Engine, Position};
use crate::simplex::{Mapping, Problem, Workspace};
use crate::{CscMatrix, Options};

fn check_dual_feasibility(s: &Engine<'_>) {
    for (j, &position) in s.position.iter().enumerate() {
        let cost = position.direction() * s.reduced[j];
        assert!(
            cost >= -s.opts.dual_tolerance,
            "column {j}, signed cost {cost}"
        );
    }
}

#[test]
fn second_pivot_respects_the_remaining_dual_tolerance() {
    let lp = crate::mps::read_mps("tests/fixtures/harris.mps").unwrap();
    let opts = Options::default();
    let eps = opts.dual_tolerance;
    let (w, _, basis) = Mapping::prepare(&lp.model, opts.scaling).unwrap();
    let mut work = Workspace::new();
    let mut s = Engine::new(&w, &opts, &mut work, basis, &w.c).unwrap();
    for (row, entering) in [(0, 1), (1, 0)] {
        let (p, side) = s.choose_row().unwrap();
        assert_eq!(p, row);
        assert!(side == Position::Lower);
        s.price_row(p);
        // All nonbasics are at their lower bounds in this model.
        let delta = s
            .alpha
            .indices
            .iter()
            .filter(|&&j| s.alpha.values[j] < 0.0)
            .map(|&j| (s.reduced[j] + eps) / -s.alpha.values[j])
            .fold(f64::INFINITY, f64::min);
        let q = s.choose_column(side, s.pivot_tol).unwrap();
        let step = -s.reduced[q] / s.alpha.values[q];
        assert!(step <= delta, "row {p}, step {step} exceeds {delta}");
        if row == 1 {
            assert!((s.reduced[0] + 7.5e-9).abs() < 1e-16);
            assert!((delta - eps / 3.0).abs() < 1e-16);
            assert!(step < 0.0);
        }
        assert_eq!(q, entering);
        let old = s.basis[p];
        s.try_pivot(p, q, side, true).unwrap();
        assert_eq!(s.basis[p], q);
        assert_eq!(s.reduced[old], step);
        check_dual_feasibility(&s);
    }
}

fn row(alpha: &[f64], costs: &[f64]) -> Problem {
    let entries = alpha.iter().enumerate().map(|(j, &a)| (0, j, a));
    Problem {
        a: CscMatrix::from_triplets(1, alpha.len(), entries).unwrap(),
        b: vec![-1.0],
        c: costs.to_vec(),
        upper: vec![f64::INFINITY; alpha.len()],
    }
}

#[test]
fn upper_bounds_reverse_both_price_signs() {
    let opts = Options::default();
    let eps = opts.dual_tolerance;
    let mut lp = row(&[1., -0.75, 1.], &[0., 0.5 * eps, eps]);
    lp.upper[..2].copy_from_slice(&[1., 4.]);
    let mut work = Workspace::new();
    let mut s = Engine::new(&lp, &opts, &mut work, vec![0], &lp.c).unwrap();
    // A previous pivot consumed half the allowance at column 1's upper bound.
    s.cycle.change(&mut s.position, 1, Position::Upper);
    s.recompute(true).unwrap();
    let (p, side) = s.choose_row().unwrap();
    assert!(side == Position::Upper);
    s.price_row(p);
    let q = s.choose_column(side, s.pivot_tol).unwrap();
    assert_eq!(q, 1);
    s.try_pivot(p, q, side, true).unwrap();
    assert!(s.position[0] == Position::Upper);
    check_dual_feasibility(&s);
}

#[test]
fn weak_blocker_limits_strong_pivots_before_the_zero_threshold_retry() {
    let opts = Options::default();
    let weak = 5e-10;
    let limit = opts.dual_tolerance / weak;
    for (cost, expected) in [(limit, Some(2)), (2.0 * limit, None)] {
        let lp = row(&[1., -weak, -1.], &[0., 0., cost]);
        let mut work = Workspace::new();
        let mut s = Engine::new(&lp, &opts, &mut work, vec![0], &lp.c).unwrap();
        s.price_row(0);
        assert_eq!(s.choose_column(Position::Lower, s.pivot_tol), expected);
        if expected.is_none() {
            assert_eq!(s.choose_column(Position::Lower, 0.0), Some(1));
            s.run().unwrap();
            assert_eq!(s.basis[0], 1);
            check_dual_feasibility(&s);
        }
    }
}

#[test]
fn negative_steps_respect_leaving_and_opposite_columns() {
    let opts = Options::default();
    let eps = opts.dual_tolerance;
    // Column 1's step would violate the leaving column or column 3.
    for (cost, opposite) in [(-0.55 * eps, 0.), (-0.4 * eps, 2.)] {
        let lp = row(&[1., -0.5, -0.25, opposite], &[0., cost, 0.2 * eps, 0.]);
        let mut work = Workspace::new();
        let mut s = Engine::new(&lp, &opts, &mut work, vec![0], &lp.c).unwrap();
        s.price_row(0);
        for bland in [false, true] {
            s.cycle.bland = bland;
            assert_eq!(s.choose_column(Position::Lower, s.pivot_tol), Some(2));
        }
        s.try_pivot(0, 2, Position::Lower, true).unwrap();
        check_dual_feasibility(&s);
    }
}
