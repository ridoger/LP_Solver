//! Deterministic LPs with independent optimality and status checks.
use lp_solver::{solve_with_options, CscMatrix, LpModel, Options, Status};

fn coefficients(mut seed: u32) -> impl FnMut() -> f64 {
    move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        f64::from(seed % 7) - 3.0
    }
}

fn check(lp: &LpModel, expected: Status, optimum: f64) {
    for enabled in [true, false] {
        let options = Options {
            presolve: enabled,
            scaling: enabled,
            max_iterations: 500,
            ..Options::default()
        };
        let sol = solve_with_options(lp, &options).unwrap();
        assert_eq!(sol.status, expected, "{lp:?} {options:?}");
        if expected == Status::Optimal {
            assert!((sol.objective - optimum).abs() < 1e-7, "{lp:?} {sol:?}");
            let r = sol.residuals(lp).unwrap();
            assert!(r.equality.max(r.nonnegative).max(r.dual).max(r.gap) < 1e-7);
            for (x, cost) in sol.primal.iter().zip(&sol.reduced_costs) {
                assert!((x * cost).abs() < 1e-7);
            }
        }
    }
}

#[test]
fn complementary_primal_and_dual_solutions() {
    let mut draw = coefficients(3007);
    for _ in 0..64 {
        // Choose x, y, r with x >= 0, r >= 0, xᵀr = 0. Then b = Ax and
        // c = Aᵀy + r certify the optimum even if the basis is not unique.
        let y = [draw(), draw(), draw(), draw()];
        let mut b = vec![0.0; y.len()];
        let mut c = Vec::new();
        let mut entries = Vec::new();
        for j in 0..9 {
            let v = draw();
            let x = v.max(0.0);
            let mut cost = (-v).max(0.0);
            for (i, &price) in y.iter().enumerate() {
                let a = draw();
                b[i] += a * x;
                cost += a * price;
                entries.push((i, j, a));
            }
            c.push(cost);
        }
        let a = CscMatrix::from_triplets(b.len(), c.len(), entries).unwrap();
        let mut lp = LpModel::new(a, b, c).unwrap();
        lp.offset = draw();
        let optimum = lp.offset + lp.b.iter().zip(y).map(|(b, y)| b * y).sum::<f64>();
        check(&lp, Status::Optimal, optimum);
    }
}

#[test]
fn arbitrary_planar_halfspaces() {
    let mut draw = coefficients(2026);
    let mut seen = [false; 3];
    for _ in 0..128 {
        let (p, q) = (draw(), draw());
        let mut rows = vec![(-1.0, 0.0, 0.0), (0.0, -1.0, 0.0)];
        let mut entries = Vec::new();
        for i in 0..3 {
            let (a, b, rhs) = (draw(), draw(), draw());
            rows.push((a, b, rhs));
            entries.extend([(i, 0, a), (i, 1, b), (i, i + 2, 1.0)]);
        }

        // The nonnegative quadrant is pointed. Check all boundary intersections
        // for vertices and both tangents to each line for improving rays.
        let mut best = f64::INFINITY;
        let mut ray = false;
        for (i, &(a, b, r)) in rows.iter().enumerate() {
            for &(c, d, s) in &rows[..i] {
                let det = a * d - b * c;
                if det == 0.0 {
                    continue;
                }
                let (x, y) = ((r * d - b * s) / det, (a * s - r * c) / det);
                if rows.iter().all(|&(u, v, h)| u * x + v * y <= h + 1e-10) {
                    best = best.min(p * x + q * y);
                }
            }
            for (x, y) in [(b, -a), (-b, a)] {
                ray |= p * x + q * y < 0.0 && rows.iter().all(|&(u, v, _)| u * x + v * y <= 0.0);
            }
        }
        let (index, status) = if !best.is_finite() {
            (0, Status::Infeasible)
        } else if ray {
            (1, Status::Unbounded)
        } else {
            (2, Status::Optimal)
        };
        seen[index] = true;
        let a = CscMatrix::from_triplets(3, 5, entries).unwrap();
        let b = rows[2..].iter().map(|row| row.2).collect();
        let lp = LpModel::new(a, b, vec![p, q, 0.0, 0.0, 0.0]).unwrap();
        check(&lp, status, best);
    }
    assert!(seen.into_iter().all(|v| v));
}
