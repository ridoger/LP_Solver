//! Public API regressions for substitution roundoff and scaling.
use lp_solver::{solve, CscMatrix, LpModel, Status};

#[test]
fn proportional_equations_are_feasible() {
    // 3x = 10^9 and 6x = 2*10^9 describe the same point.
    let a = CscMatrix::from_triplets(2, 1, [(0, 0, 3.0), (1, 0, 6.0)]).unwrap();
    let lp = LpModel::new(a, vec![1e9, 2e9], vec![1.0]).unwrap();
    let result = solve(&lp).unwrap();
    assert_eq!(result.status, Status::Optimal);
    assert!((result.objective - 1e9 / 3.0).abs() < 1e-6);
}

#[test]
fn scaling_must_preserve_improving_ray() {
    // x0=(1,0,0,0), d=(5000001,0,5000000,0), A*d=0, c^T*d=-10.0
    let a = CscMatrix::from_triplets(
        1,
        4,
        [
            (0, 0, 5_000_000.0),
            (0, 1, -5_500_000.0),
            (0, 2, -5_000_001.0),
            (0, 3, 1.0),
        ],
    )
    .unwrap();
    let lp = LpModel::new(a, vec![5_000_000.0], vec![-10.0, 11.0, 10.0, 0.0]).unwrap();
    assert_eq!(solve(&lp).unwrap().status, Status::Unbounded);
}
