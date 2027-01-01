use super::{Engine, Problem, Start, Workspace};
use crate::{solve_with_options, CscMatrix, LpModel, Options, Status};

fn run(rows: &[&[f64]], b: &[f64], c: &[f64], status: Status, opt: f64) {
    let entries = rows
        .iter()
        .enumerate()
        .flat_map(|(i, row)| row.iter().enumerate().map(move |(j, &a)| (i, j, a)));
    let a = CscMatrix::from_triplets(b.len(), c.len(), entries).unwrap();
    let lp = LpModel::new(a, b.to_vec(), c.to_vec()).unwrap();
    for presolve in [true, false] {
        let options = Options {
            presolve,
            max_iterations: 1000,
            ..Default::default()
        };
        let sol = solve_with_options(&lp, &options).unwrap();
        assert_eq!(sol.status, status, "presolve = {presolve}, {sol:?}");
        if status == Status::Optimal {
            assert!(
                (sol.objective - opt).abs() <= 1e-7 * (1.0 + opt.abs()),
                "{sol:?}"
            );
            let dual = sol.dual.iter().zip(b).map(|(y, b)| y * b).sum::<f64>();
            assert!((dual - opt).abs() <= 1e-7 * (1.0 + opt.abs()), "{sol:?}");
            for (i, row) in rows.iter().enumerate() {
                let ax = row.iter().zip(&sol.primal).map(|(a, x)| a * x).sum::<f64>();
                assert!((ax - b[i]).abs() < 1e-7 * (1.0 + b[i].abs()), "{sol:?}");
            }
            assert!(sol
                .primal
                .iter()
                .chain(&sol.reduced_costs)
                .all(|&v| v >= -1e-8));
        }
    }
}

#[test]
fn manual_phase_one() {
    run(
        &[&[-1., 1., 1., 0.], &[1., 1., 0., 1.]],
        &[-1., 4.],
        &[-1., -2., 0., 0.],
        Status::Optimal,
        -5.5,
    );
}

#[test]
fn dse_refactor_corrects_drift_on_large_feasible_bases() {
    let m = 129;
    let opts = Options::default();
    let mut work = Workspace::new();
    for (diagonal, weight) in [(1., 1.), (2., 0.25)] {
        let lp = Problem {
            a: CscMatrix::from_triplets(m, m, (0..m).map(|i| (i, i, diagonal))).unwrap(),
            b: vec![1.; m],
            c: vec![0.; m],
            upper: vec![f64::INFINITY; m],
        };
        let mut s = Engine::new(&lp, &opts, &mut work, (0..m).collect(), &lp.c).unwrap();
        assert!(s.choose_row().is_none());
        assert_eq!(s.weight, vec![weight; m]);
        s.weight[m - 1] = 1.0001;
        s.refactor(true).unwrap();
        assert_eq!(s.weight, vec![weight; m]);
    }
}

#[test]
fn dse_refactor_matches_the_recurrence_on_a_permuted_basis() {
    let m = 129;
    let entries = (0..m).map(|i| (i, i, 2.)).chain([(0, m, -2.), (1, m, -4.)]);
    let mut lp = Problem {
        a: CscMatrix::from_triplets(m, m + 1, entries).unwrap(),
        b: vec![0.; m],
        c: vec![0.; m + 1],
        upper: vec![f64::INFINITY; m + 1],
    };
    lp.b[1] = -4.;
    lp.b[m - 1] = -1.;
    let mut basis: Vec<_> = (0..m).collect();
    basis.swap(0, 1);
    let opts = Options::default();
    let mut work = Workspace::new();
    let mut s = Engine::new(&lp, &opts, &mut work, basis, &lp.c).unwrap();
    let (p, side) = s.choose_row().unwrap();
    assert_eq!(p, 0);
    s.price_row(p);
    s.pivot(p, m, side, true).unwrap();
    // The leading inverse block is [[0, -1/4], [1/2, -1/4]].
    let mut expected = vec![0.25; m];
    expected[..2].copy_from_slice(&[1. / 16., 5. / 16.]);
    assert_eq!(s.weight, expected);
    s.weight.fill(1.0001);
    s.refactor(true).unwrap();
    assert_eq!(s.weight, expected);
}

#[test]
fn workspace_reuses_sparse_buffers_across_phases_restarts_and_feasibility_checks() {
    fn storage(work: &Workspace) -> [(*const f64, *const usize); 4] {
        [&work.rho, &work.alpha, &work.d, &work.cross]
            .map(|v| (v.values.as_ptr(), v.indices.as_ptr()))
    }
    let a = CscMatrix::from_triplets(
        2,
        4,
        [
            (0, 0, -1.),
            (0, 1, 1.),
            (0, 2, 1.),
            (1, 0, 1.),
            (1, 1, 1.),
            (1, 3, 1.),
        ],
    )
    .unwrap();
    let mut lp = LpModel::new(a, vec![-1., 4.], vec![-1., -2., 0., 0.]).unwrap();
    let mut opts = Options {
        presolve: false,
        max_iterations: 0,
        ..Default::default()
    };
    let mut work = Workspace::new();
    // Stop at the forcing pivot, before the extra row and column disappear.
    let err = crate::checked_solve(&lp, &opts, &mut work, Start::Dual).unwrap_err();
    assert_eq!(err, Status::IterationLimit);
    assert_eq!((work.rho.values.len(), work.alpha.values.len()), (3, 5));
    let buffers = storage(&work);
    for v in [&mut work.rho, &mut work.alpha, &mut work.d, &mut work.cross] {
        for i in 0..v.values.len() {
            v.set(i, 17.);
        }
    }
    opts.max_iterations = 100;
    for start in [Start::Dual, Start::Feasibility] {
        let sol = crate::checked_solve(&lp, &opts, &mut work, start).unwrap();
        assert_eq!(sol.objective, -5.5);
        assert_eq!((work.rho.values.len(), work.alpha.values.len()), (2, 4));
        assert_eq!(storage(&work), buffers);
    }
    // Reverse the sign of x in the second row. The ray in x now
    // triggers a fresh zero-cost feasibility check on the original LP.
    lp.a.elements[1] = -1.;
    let err = crate::checked_solve(&lp, &opts, &mut work, Start::Dual).unwrap_err();
    assert_eq!(err, Status::Unbounded);
    assert_eq!((work.rho.values.len(), work.alpha.values.len()), (2, 4));
    assert_eq!(storage(&work), buffers);
}

#[test]
fn no_initial_unit_basis_and_dependent_equations() {
    run(
        &[&[1., 2.], &[2., 4.]],
        &[5., 10.],
        &[2., 3.],
        Status::Optimal,
        7.5,
    );
    run(
        &[&[1., 2.], &[2., 4.]],
        &[5., 9.],
        &[2., 3.],
        Status::Infeasible,
        0.,
    );
}

#[test]
fn recession_direction_requires_feasible_point() {
    run(&[&[1., -2.]], &[1.], &[0., -1.], Status::Unbounded, 0.);
    run(
        &[&[1., -1., 0.], &[1., -1., 0.]],
        &[1., 2.],
        &[0., 0., -1.],
        Status::Infeasible,
        0.,
    );
}

// At x = 1 the unscaled reduced cost of z is -2e-6 * delta.
// A bound row with coefficient 1 becomes a box, otherwise it stays in B.
fn scaled_edge(delta: f64, bound: Option<f64>) -> LpModel {
    let mut entries = vec![
        (0, 0, 5_000_000.),
        (0, 1, -5_500_000.),
        (0, 2, -5_000_000. - delta),
        (0, 3, 1.),
    ];
    let mut b = vec![5_000_000.];
    let mut c = vec![-10., 11., 10., 0.];
    if let Some(a) = bound {
        entries.extend([(1, 2, a), (1, 4, 1.)]);
        b.push(a);
        c.push(0.);
    }
    let a = CscMatrix::from_triplets(b.len(), c.len(), entries).unwrap();
    LpModel::new(a, b, c).unwrap()
}

#[test]
fn scaled_cleanup_honors_blocking_rows_and_bounds() {
    for bound in [1., 5_000_000.] {
        let lp = scaled_edge(1., Some(bound));
        for start in [super::Start::Dual, super::Start::Feasibility] {
            let sol = crate::checked_solve(&lp, &Options::default(), &mut Workspace::new(), start)
                .unwrap();
            assert!((sol.primal[2] - 1.).abs() < 1e-12, "{sol:?}");
            assert!((sol.objective + 10.000002).abs() < 1e-12, "{sol:?}");
        }
    }
}

#[test]
fn scaled_cleanup_distinguishes_weak_descent_from_flat_edges() {
    for start in [super::Start::Dual, super::Start::Feasibility] {
        for delta in [-0.001, 0., 0.001] {
            let lp = scaled_edge(delta, None);
            let result =
                crate::checked_solve(&lp, &Options::default(), &mut Workspace::new(), start);
            if delta > 0. {
                // Even below the user tolerance a certified ray is decisive.
                assert_eq!(result.unwrap_err(), Status::Unbounded);
            } else {
                assert_eq!(result.unwrap().objective, -10.);
            }
        }
    }
}

#[test]
fn scaled_cleanup_ignores_roundoff_on_an_exact_tie() {
    // The costs of x and z cancel along (1, 1, 0), but computing c/a*a
    // rounds up by one ulp, more than the unscaled dual tolerance.
    let (a, c) = (5_000_004., 1_000_000_004.);
    let matrix = CscMatrix::from_triplets(1, 3, [(0, 0, a), (0, 1, -a), (0, 2, 1.)]).unwrap();
    let lp = LpModel::new(matrix, vec![a], vec![-c, c, 0.]).unwrap();
    let sol = crate::solve(&lp).unwrap();
    assert_eq!(sol.status, Status::Optimal);
    assert_eq!(sol.objective, -c);
}

#[test]
fn scaled_cleanup_respects_the_remaining_pivot_budget() {
    // The last available pivot puts x into the basis. The subsequent
    // violation at z must not be mistaken for optimality.
    let opts = Options {
        max_iterations: 8,
        ..Default::default()
    };
    for bound in [None, Some(1.)] {
        let lp = scaled_edge(1., bound);
        let mut work = Workspace::new();
        work.iterations = 7;
        let result = crate::checked_solve(&lp, &opts, &mut work, super::Start::Feasibility);
        assert_eq!(result.unwrap_err(), Status::IterationLimit);
        assert_eq!(work.iterations, opts.max_iterations);
    }
}

#[test]
fn large_solution_and_tiny_coefficients() {
    run(&[&[2., 1.]], &[2e10], &[-1., 0.], Status::Optimal, -1e10);
    run(
        &[&[1e-12, 2e-12]],
        &[2e-12],
        &[-1., 0.],
        Status::Optimal,
        -2.,
    );
    run(&[&[1e-12]], &[-1e-12], &[1.], Status::Infeasible, 0.);
}

#[test]
fn bound_multiplier_and_slack() {
    run(
        &[&[1., 1., 0.], &[2., 0., 1.]],
        &[3., 8.],
        &[-1., 0., 0.],
        Status::Optimal,
        -3.,
    );
    run(
        &[&[1., 1., 0.], &[2., 0., 1.]],
        &[5., 8.],
        &[-1., 0., 0.],
        Status::Optimal,
        -4.,
    );
}

#[test]
fn empty_dimensions() {
    run(&[], &[], &[0., 1.], Status::Optimal, 0.);
    run(&[], &[], &[-1.], Status::Unbounded, 0.);
    run(&[&[]], &[1.], &[], Status::Infeasible, 0.);
    run(&[], &[], &[], Status::Optimal, 0.);
}

#[test]
fn iteration_limit_and_invalid_options() {
    let a = CscMatrix::from_triplets(1, 2, [(0, 0, 2.0), (0, 1, 1.0)]).unwrap();
    let lp = LpModel::new(a, vec![1.0], vec![-1.0, 0.0]).unwrap();
    let mut opts = Options {
        max_iterations: 0,
        ..Default::default()
    };
    assert_eq!(
        solve_with_options(&lp, &opts).unwrap().status,
        Status::IterationLimit
    );
    opts.primal_tolerance = f64::NAN;
    assert!(solve_with_options(&lp, &opts).is_err());
}

#[test]
fn tiny_blockers_survive_both_ratio_tests() {
    // Row 1 is the only upper bound on x despite its small pivot.
    let eps = 1e-13;
    run(
        &[&[eps, 1., 1., 0.], &[-1., eps, 0., 1.]],
        &[1., 1.],
        &[-1., 0., 0., 0.],
        Status::Optimal,
        -1. / eps,
    );
    // Reversing the signs of the other terms instead forces x >= 1/eps.
    run(
        &[&[eps, -1., -1., 0.], &[-1., eps, 0., 1.]],
        &[1., 1.],
        &[1., 0., 0., 0.],
        Status::Optimal,
        1. / eps,
    );
}

#[test]
fn tiny_rhs_and_costs_preserve_meaningful_objectives_and_statuses() {
    run(
        &[&[1., -1., 0.]],
        &[0.],
        &[-1e-13, 0., 1.],
        Status::Unbounded,
        0.,
    );
    run(
        &[&[1., 1., 0.], &[-1., 0., 1.]],
        &[1e14, 0.],
        &[-1e-13, 0., 0.],
        Status::Optimal,
        -10.,
    );
    run(
        &[&[2., -1.], &[-1., 2.]],
        &[1e-13, 0.],
        &[1e14, 0.],
        Status::Optimal,
        20. / 3.,
    );
    // The empty improving column cannot overcome the negative forced x.
    run(
        &[&[2., -1., 0.], &[-1., 2., 0.]],
        &[-1e-13, 0.],
        &[1., 0., -1.],
        Status::Infeasible,
        0.,
    );
}

#[test]
fn exact_cancellation_preserves_the_small_objective_term() {
    let a = CscMatrix::from_triplets(3, 3, (0..3).map(|i| (i, i, 1.))).unwrap();
    let model = LpModel::new(a, vec![1.; 3], vec![1e18, 1., -1e18]).unwrap();
    let s = crate::solve(&model).unwrap();
    assert_eq!(s.status, Status::Optimal);
    assert_eq!(s.objective, 1.);
    let r = s.residuals(&model).unwrap();
    assert_eq!((r.gap, r.dual, r.equality), (0., 0., 0.));
}

#[test]
fn feasibility_restart_prices_the_true_objective_and_shares_the_pivot_budget() {
    // Beale's degenerate example with its upper bound left as a matrix row.
    let rows = [
        [0.5, -5.5, -2.5, 9., 1., 0., 0.],
        [0.5, -1.5, -0.5, 1., 0., 1., 0.],
        [2., 0., 0., 0., 0., 0., 1.],
    ];
    let entries = rows
        .iter()
        .enumerate()
        .flat_map(|(i, row)| row.iter().enumerate().map(move |(j, &a)| (i, j, a)));
    let a = CscMatrix::from_triplets(3, 7, entries).unwrap();
    let model = LpModel::new(a, vec![0., 0., 2.], vec![-10., 57., 9., 24., 0., 0., 0.]).unwrap();
    let mut opts = Options {
        scaling: false,
        presolve: false,
        max_iterations: 32,
        ..Default::default()
    };
    let mut work = Workspace::new();
    work.iterations = 7;
    let sol = crate::checked_solve(&model, &opts, &mut work, super::Start::Feasibility).unwrap();
    assert_eq!(sol.status, Status::Optimal);
    assert!((sol.objective + 1.).abs() < 1e-10);
    assert!(work.iterations > 7 && work.iterations <= opts.max_iterations);
    opts.max_iterations = work.iterations;
    let status =
        crate::checked_solve(&model, &opts, &mut work, super::Start::Feasibility).unwrap_err();
    assert_eq!(status, Status::IterationLimit);
    assert_eq!(work.iterations, opts.max_iterations);
}

#[test]
fn feasibility_restart_respects_the_size_of_a_bound_flip() {
    // The slack basis makes the transformed pivot 2^-44. When both rows
    // cap x at 1, prefer the explicit bound. With a much wider bound the
    // same tiny pivot is the only blocker and must be retained.
    let scale = 2.0_f64.powi(44);
    let a = CscMatrix::from_triplets(2, 3, [(0, 0, 1.), (0, 1, scale), (1, 0, 1.), (1, 2, 1.)])
        .unwrap();
    let opts = Options {
        scaling: false,
        presolve: false,
        ..Default::default()
    };
    for (upper, dual) in [(1., [0., -1.]), (1e8, [-1., 0.])] {
        let lp = LpModel::new(a.clone(), vec![1., upper], vec![-1., 0., 0.]).unwrap();
        let sol =
            crate::checked_solve(&lp, &opts, &mut Workspace::new(), super::Start::Feasibility)
                .unwrap();
        assert_eq!(sol.objective, -1.);
        assert_eq!(sol.dual, dual);
    }
}

#[test]
fn cycle_detection_tracks_bound_flips_as_well_as_basis_membership() {
    use super::Position::{Basic, Lower, Upper};
    let mut position = [Lower, Basic];
    let mut guard = super::CycleGuard::new(&position);
    guard.change(&mut position, 0, Upper);
    assert!(!guard.advance(&position).unwrap());
    guard.change(&mut position, 0, Basic);
    guard.change(&mut position, 1, Lower);
    assert!(!guard.advance(&position).unwrap());
    guard.change(&mut position, 0, Upper);
    guard.change(&mut position, 1, Basic);
    assert!(guard.advance(&position).unwrap());
}
