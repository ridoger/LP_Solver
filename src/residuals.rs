//! Optimality checks in the input model's original units.

use crate::{data::Sum, LpModel, Options, Solution, Status};

/// Absolute and componentwise scaled residuals of a standard-form LP.
#[derive(Debug, Clone, Copy, Default)]
pub struct Residuals {
    /// max |Ax − b|
    pub equality: f64,
    /// max(0, −min x)
    pub nonnegative: f64,
    /// max(0, −min(c − Aᵀy))
    pub dual: f64,
    /// |cᵀx − bᵀy|, independent of the objective offset
    pub gap: f64,
    /// Maximum of nonnegative and |Ax − b| / (1 + |b| + |A| |x|).
    pub relative_primal: f64,
    /// Maximum dual violation divided componentwise by 1 + |c| + |A|ᵀ |y|.
    pub relative_dual: f64,
    /// gap / (1 + max(|cᵀx|, |bᵀy|))
    pub relative_gap: f64,
}

impl Solution {
    /// Recheck the vectors against a model in standard form. Returns None
    /// if the result has no solution or the model or dimensions are invalid.
    pub fn residuals(&self, model: &LpModel) -> Option<Residuals> {
        if self.status != Status::Optimal
            || self.primal.len() != model.n()
            || self.dual.len() != model.m()
            || self.primal.iter().chain(&self.dual).any(|v| !v.is_finite())
            || model.validate().is_err()
        {
            return None;
        }
        Some(Residuals::compute(model, &self.primal, &self.dual))
    }
}

impl Residuals {
    pub(crate) fn compute(lp: &LpModel, x: &[f64], y: &[f64]) -> Self {
        Self::evaluate(lp, x, y, None).0
    }

    /// Recover costs and check both objectives in one traversal of the CSC.
    pub(crate) fn evaluate(
        lp: &LpModel,
        x: &[f64],
        y: &[f64],
        mut costs: Option<&mut [f64]>,
    ) -> (Self, f64) {
        let mut r = Self::default();
        let mut activity = vec![Sum::default(); lp.m()];
        let mut magnitude = vec![0.0; lp.m()];
        let mut primal_value = Sum::default();
        for (j, &value) in x.iter().enumerate() {
            primal_value.add(lp.c[j] * value);
            r.nonnegative = r.nonnegative.max(-value);
            let mut price = Sum::default();
            price.add(-lp.c[j]);
            let mut scale = 1.0 + lp.c[j].abs();
            for (i, a) in lp.a.column(j) {
                activity[i].add(a * value);
                magnitude[i] += (a * value).abs();
                price.add(a * y[i]);
                scale += (a * y[i]).abs();
            }
            let violation = price.total();
            if let Some(costs) = &mut costs {
                costs[j] = -violation;
            }
            r.dual = r.dual.max(violation);
            r.relative_dual = r.relative_dual.max(violation / scale);
            if !scale.is_finite() || !violation.is_finite() {
                r.relative_dual = f64::INFINITY;
            }
        }
        let mut dual_value = Sum::default();
        r.relative_primal = r.nonnegative;
        for (i, &b) in lp.b.iter().enumerate() {
            dual_value.add(b * y[i]);
            activity[i].add(-b);
            let error = activity[i].total().abs();
            let scale = 1.0 + b.abs() + magnitude[i];
            r.equality = r.equality.max(error);
            r.relative_primal = r.relative_primal.max(error / scale);
            if !scale.is_finite() || !error.is_finite() {
                r.relative_primal = f64::INFINITY;
            }
        }
        let (p, d) = (primal_value.total(), dual_value.total());
        r.gap = (p - d).abs();
        r.relative_gap = r.gap / (1.0 + p.abs().max(d.abs()));
        primal_value.add(lp.offset);
        (r, primal_value.total())
    }

    pub(crate) fn acceptable(&self, opts: &Options) -> bool {
        let p = opts.primal_tolerance.max(1e-12);
        let d = opts.dual_tolerance.max(1e-12);
        self.relative_primal <= 10.0 * p
            && self.relative_dual <= 10.0 * d
            && self.relative_gap <= 10.0 * p.max(d)
    }
}
