//! Verify candidate separating rows and recession directions when the
//! ratio test runs out of reliable pivots. Use the working LP, not the LU.

use super::{Engine, Position};
use crate::data::Sum;

/// Track each dot product's own scale. An absolute floor could erase a
/// coefficient of any size when it is the only obstruction in a row.
pub(super) fn residual(rhs: f64, terms: impl Iterator<Item = (f64, f64)>) -> (f64, f64) {
    let mut sum = Sum::default();
    sum.add(-rhs);
    let mut scale = rhs.abs();
    for (a, x) in terms {
        let term = a * x;
        if term == 0.0 && a != 0.0 && x != 0.0 {
            return (f64::NAN, f64::INFINITY);
        }
        sum.add(term);
        // Preserve low product bits as well as low bits lost in addition.
        sum.add(a.mul_add(x, -term));
        scale += term.abs();
    }
    (sum.total(), f64::EPSILON * scale)
}

/// A nominally zero component from FTRAN/BTRAN may leak into a separate
/// equation as its only term. Try removing such components, then check the
/// entire projected vector with the same componentwise residual tests.
fn verify(mut candidate: Vec<f64>, check: impl Fn(&[f64]) -> bool) -> bool {
    if candidate.iter().any(|x| !x.is_finite()) {
        return false;
    }
    if check(&candidate) {
        return true;
    }
    let cutoff = 64.0 * f64::EPSILON * candidate.iter().fold(0.0_f64, |n, x| n.max(x.abs()));
    for value in &mut candidate {
        if value.abs() <= cutoff {
            *value = 0.0;
        }
    }
    check(&candidate)
}

impl Engine<'_> {
    /// Farkas test for Ax = b, 0 ≤ x ≤ u. A separating row y satisfies
    /// yᵀb < min yᵀAx = Σ min(yᵀa_j, 0) u_j. For infinite upper bounds
    /// the corresponding column products must be nonnegative.
    pub(super) fn separating_row(&mut self, p: usize, side: Position) -> bool {
        // One step of iterative refinement on Bᵀρ = e_p. Do not change
        // the live pivot row if verification fails.
        self.cross.clear();
        for (k, &j) in self.basis.iter().enumerate() {
            let terms = self.lp.a.column(j).map(|(i, a)| (a, self.rho.values[i]));
            let (r, _) = residual(f64::from(k == p), terms);
            if r != 0.0 {
                self.cross.set(k, r);
            }
        }
        self.factor.btran(self.cross);
        let y = self
            .rho
            .values
            .iter()
            .zip(&self.cross.values)
            .map(|(r, delta)| (r - delta) * side.direction())
            .collect();
        verify(y, |y| {
            let (rhs, error) = residual(0.0, self.lp.b.iter().zip(y).map(|(&b, &v)| (b, v)));
            let mut gap = Sum::default();
            gap.add(rhs);
            for (j, &upper) in self.lp.upper.iter().enumerate() {
                if upper == 0.0 {
                    continue;
                }
                let (a, uncertainty) = residual(0.0, self.lp.a.column(j).map(|(i, a)| (a, y[i])));
                if !a.is_finite() || !uncertainty.is_finite() {
                    return false;
                }
                if upper.is_finite() {
                    gap.add((uncertainty - a).max(0.0) * upper);
                } else if a < -uncertainty {
                    return false;
                }
            }
            gap.total() < -error
        })
    }

    /// Phase I supplies a normalized homogeneous solution. For primal
    /// cleanup, form the ray (1, −B⁻¹a_q) from the entering column instead.
    /// Either way bounded variables must stay fixed and the slope must
    /// be negative. The caller separately checks primal feasibility.
    pub(super) fn improving_ray(&mut self, entering: Option<usize>) -> bool {
        let mut ray = vec![0.0; self.lp.a.ncols];
        if let Some(q) = entering {
            ray[q] = 1.0;
        }
        for (k, &j) in self.basis.iter().enumerate() {
            ray[j] = if entering.is_some() {
                -self.d.values[k]
            } else {
                self.x[k]
            };
        }

        // Refine the basic components once using the same sparse factors.
        let row_error = |i, x: &[f64]| {
            let rhs = if entering.is_some() {
                0.0
            } else {
                self.lp.b[i]
            };
            residual(rhs, self.at.column(i).map(|(j, a)| (a, x[j])))
        };
        self.cross.clear();
        for i in 0..self.lp.a.nrows {
            let (r, _) = row_error(i, &ray);
            if r != 0.0 {
                self.cross.set(i, r);
            }
        }
        self.factor.ftran(self.cross);
        for (k, &j) in self.basis.iter().enumerate() {
            let value = ray[j] - self.cross.values[k];
            if !value.is_finite() {
                return false;
            }
            ray[j] = if self.lp.upper[j].is_finite() {
                0.0
            } else {
                value.max(0.0)
            };
        }
        verify(ray, |ray| {
            let (slope, error) = residual(0.0, self.cost.iter().zip(ray).map(|(&c, &d)| (c, d)));
            slope < -error
                && (0..self.lp.a.nrows).all(|i| {
                    let (r, error) = row_error(i, ray);
                    error.is_finite() && r.abs() <= error
                })
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::simplex::{solve, Start, Workspace};
    use crate::{CscMatrix, LpModel, Options, Status};

    fn model(rows: [[f64; 4]; 2], b: [f64; 2], c: [f64; 4]) -> LpModel {
        let entries = rows
            .into_iter()
            .enumerate()
            .flat_map(|(i, row)| row.into_iter().enumerate().map(move |(j, a)| (i, j, a)));
        let a = CscMatrix::from_triplets(2, 4, entries).unwrap();
        LpModel::new(a, b.into(), c.into()).unwrap()
    }

    #[test]
    fn opposite_columns_cannot_repair_a_contradiction() {
        // x - y >= 1 and x - y <= 0. In the second pivot row
        // 11 * (15 / 11) - 15 rounds slightly negative.
        let lp = model(
            [[-11., 11., 1., 0.], [15., -15., 0., 1.]],
            [-11., 0.],
            [1., 1., 0., 0.],
        );
        assert_eq!(crate::solve(&lp).unwrap().status, Status::Infeasible);
    }

    #[test]
    fn cleanup_checks_the_ray_before_a_cancellation_pivot() {
        // The duplicated row has zero slack along (15/11, 1, 0, 0).
        // In FTRAN the computed slack component can instead block y.
        let lp = model(
            [[-11., 15., 1., 0.], [-11., 15., 0., 1.]],
            [-11., -11.],
            [0., -1., 0., 0.],
        );
        let options = Options {
            scaling: false,
            ..Default::default()
        };
        let result = solve(&lp, &options, &mut Workspace::new(), Start::Feasibility);
        assert_eq!(result.unwrap_err(), Status::Unbounded);
    }

    #[test]
    fn small_coefficient_with_a_large_upper_bound_prevents_separation() {
        let eps = 1e-13;
        let lp = model(
            [[-eps, 0., 1., 0.], [1., 0., 0., 1.]],
            [-1., 2. / eps],
            [1., 0., 0., 0.],
        );
        let options = Options {
            scaling: false,
            ..Default::default()
        };
        let (x, _) = solve(&lp, &options, &mut Workspace::new(), Start::Dual).unwrap();
        assert!((x[0] * eps - 1.).abs() < 1e-12);
    }

    #[test]
    fn genuine_small_pivots_after_cancellation_block_both_certificates() {
        // x - y ≥ 1. The second inequality forces y ≥ 1/eps in the
        // first model and y ≤ 1/eps in the second. Both are bounded.
        let eps = 2.0f64.powi(-46);
        for (a, b, cost, optimum) in [
            (-1. - eps, 0., [1., 1., 0., 0.], 1. + 2. / eps),
            (-1. + eps, 2., [0., -1., 0., 0.], -1. / eps),
        ] {
            let lp = model([[-1., 1., 1., 0.], [1., a, 0., 1.]], [-1., b], cost);
            let sol = crate::solve(&lp).unwrap();
            assert_eq!(sol.status, Status::Optimal);
            assert!((sol.objective - optimum).abs() <= 1e-13 * optimum.abs());
        }
    }
}
