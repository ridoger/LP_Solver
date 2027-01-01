//! Dual steepest edge, primal pricing and Harris tests with a Bland fallback.

use super::{Engine, Position};
use crate::Status;

pub(super) enum PrimalPricing {
    Dantzig,
    Devex(Vec<f64>),
}

impl PrimalPricing {
    /// Devex estimates squared edge lengths from the sparse pivot row.
    pub(super) fn update(&mut self, engine: &Engine<'_>, p: usize, q: usize, old: usize) {
        let Self::Devex(weights) = self else {
            return;
        };
        let edge = weights[q] / engine.d.values[p].powi(2);
        for &j in &engine.alpha.indices {
            weights[j] = weights[j].max(edge * engine.alpha.values[j].powi(2));
        }
        weights[old] = edge.max(1.0);
        weights[q] = 1.0;
    }
}

/// Brent's cycle test uses one checkpoint instead of a history of bases.
/// Track its Hamming distance as statuses change, so a pivot costs O(1)
/// outside the logarithmically spaced copies of the status vector.
pub(super) struct CycleGuard {
    checkpoint: Vec<Position>,
    differences: usize,
    steps: usize,
    window: usize,
    pub(super) bland: bool,
}

impl CycleGuard {
    pub(super) fn new(position: &[Position]) -> Self {
        Self {
            checkpoint: position.to_vec(),
            differences: 0,
            steps: 0,
            window: 1,
            bland: false,
        }
    }

    pub(super) fn restart(&mut self, position: &[Position]) {
        self.checkpoint.copy_from_slice(position);
        self.differences = 0;
        self.steps = 0;
        self.window = 1;
        self.bland = false;
    }

    pub(super) fn change(&mut self, position: &mut [Position], j: usize, to: Position) {
        self.differences -= usize::from(position[j] != self.checkpoint[j]);
        self.differences += usize::from(to != self.checkpoint[j]);
        position[j] = to;
    }

    /// Request a fresh factorization when switching pricing. An exact repeat
    /// under Bland's rule indicates numerical trouble, so do not spin.
    pub(super) fn advance(&mut self, position: &[Position]) -> Result<bool, Status> {
        if self.differences == 0 {
            if self.bland {
                return Err(Status::NumericalError);
            }
            self.bland = true;
            self.steps = 0;
            self.window = 1;
            return Ok(true);
        }
        self.steps += 1;
        if self.steps == self.window {
            self.checkpoint.copy_from_slice(position);
            self.differences = 0;
            self.steps = 0;
            self.window = self.window.saturating_mul(2);
        }
        Ok(false)
    }
}

impl Engine<'_> {
    fn violated_rows(&self) -> impl Iterator<Item = (usize, f64, Position)> + '_ {
        self.x.iter().enumerate().filter_map(|(i, &x)| {
            let (violation, side) = if x < 0.0 {
                (-x, Position::Lower)
            } else {
                (x - self.lp.upper[self.basis[i]], Position::Upper)
            };
            (violation > self.opts.primal_tolerance).then_some((i, violation, side))
        })
    }

    pub(super) fn needs_dse(&self) -> bool {
        !self.cycle.bland && self.violated_rows().next().is_some()
    }

    /// CHUZR with dual steepest edge pricing.
    pub(super) fn choose_row(&self) -> Option<(usize, Position)> {
        let mut best = None;
        let mut score = -1.0;
        let mut smallest = usize::MAX;
        for (i, violation, side) in self.violated_rows() {
            if self.cycle.bland {
                if self.basis[i] < smallest {
                    smallest = self.basis[i];
                    best = Some((i, side));
                }
                continue;
            }
            let ratio = violation * violation / self.weight[i];
            if ratio > score || best.is_none() {
                score = ratio;
                best = Some((i, side));
            }
        }
        best
    }

    /// CHUZC: Harris' relaxed step followed by the strongest eligible pivot.
    pub(super) fn choose_column(&self, side: Position, pivot_tol: f64) -> Option<usize> {
        let row = self.alpha.indices.iter().map(|&j| {
            let sign = self.position[j].direction();
            let pivot = -side.direction() * sign * self.alpha.values[j];
            (j, pivot, sign * self.reduced[j])
        });
        // After a signed step t, each directional cost is cost - t * pivot
        // and the leaving column's cost is t. Even weak pivots limit t.
        // A negative ratio also needs room in the opposite direction.
        let eps = self.opts.dual_tolerance;
        let mut lower = -eps;
        let mut upper = f64::INFINITY;
        for (_, pivot, cost) in row.clone() {
            if !pivot.is_finite() || !cost.is_finite() {
                return None;
            }
            if pivot > 0.0 {
                upper = upper.min((cost + eps) / pivot);
            } else if pivot < 0.0 {
                lower = lower.max((cost + eps) / pivot);
            }
        }
        // Apply the stability threshold only here. If it excludes every
        // safe choice, run() can refactor and retry with a zero threshold.
        let candidates = row.filter_map(|(j, pivot, cost)| {
            if pivot <= pivot_tol {
                return None;
            }
            let step = cost / pivot;
            (step.is_finite() && lower <= step && step <= upper).then_some((j, pivot, step))
        });
        if self.cycle.bland {
            return candidates
                .min_by(|&(j, _, x), &(k, _, y)| x.total_cmp(&y).then(j.cmp(&k)))
                .map(|(j, _, _)| j);
        }
        let mut best = None;
        let mut largest = 0.0;
        for (j, pivot, _) in candidates {
            if pivot > largest {
                largest = pivot;
                best = Some(j);
            }
        }
        best
    }

    /// Primal Harris test. A near-zero entry can tie at a degenerate vertex
    /// and otherwise be selected before a much more reliable pivot.
    pub(super) fn blocking_row(&self, q: usize, pivot_tol: f64) -> Option<(usize, Position)> {
        let sign = self.position[q].direction();
        let candidates = self.d.indices.iter().filter_map(|&i| {
            let d = sign * self.d.values[i];
            let (slack, side) = if d > pivot_tol {
                (self.x[i], Position::Lower)
            } else if d < -pivot_tol {
                (self.lp.upper[self.basis[i]] - self.x[i], Position::Upper)
            } else {
                return None;
            };
            slack
                .is_finite()
                .then_some((i, side, d.abs(), slack.max(0.0)))
        });
        if self.cycle.bland {
            return candidates
                .filter(|&(_, _, d, x)| x / d <= self.lp.upper[q])
                .min_by(|&(i, _, a, x), &(k, _, b, y)| {
                    (x / a)
                        .total_cmp(&(y / b))
                        .then(self.basis[i].cmp(&self.basis[k]))
                })
                .map(|(i, side, _, _)| (i, side));
        }
        let mut limit = self.lp.upper[q];
        for (_, _, pivot, slack) in candidates.clone() {
            limit = limit.min((slack + self.opts.primal_tolerance) / pivot);
        }
        let mut best = None;
        let mut largest = 0.0;
        for (i, side, pivot, slack) in candidates {
            if pivot > largest && slack / pivot <= limit {
                largest = pivot;
                best = Some((i, side));
            }
        }
        best
    }

    pub(super) fn primal_entering(&self, pricing: &PrimalPricing) -> Option<usize> {
        let mut best = 0.0;
        let mut entering = None;
        for (j, &cost) in self.reduced.iter().enumerate() {
            let violation = -cost * self.position[j].direction();
            if violation > self.opts.dual_tolerance && self.lp.upper[j] > 0.0 {
                if self.cycle.bland {
                    return Some(j);
                }
                let score = match pricing {
                    PrimalPricing::Dantzig => violation,
                    PrimalPricing::Devex(weights) => violation.powi(2) / weights[j],
                };
                if entering.is_none() || score > best {
                    entering = Some(j);
                    best = score;
                }
            }
        }
        entering
    }

    /// Recheck a freshly factored optimal basis. Column scaling multiplies
    /// the reduced cost by s_j, so a working tolerance can hide descent.
    pub(super) fn original_entering(&mut self) -> Result<Option<usize>, Status> {
        let Some((scales, tolerance)) = self.original_prices else {
            return Ok(None);
        };
        // Only mapped columns have scales. Appended logicals are fixed at zero.
        for (j, &scale) in scales.iter().enumerate() {
            let sign = self.position[j].direction();
            if scale >= 1.0 || self.lp.upper[j] == 0.0 || sign * self.reduced[j] >= 0.0 {
                continue;
            }
            // Do not magnify roundoff in cancellation-prone column products.
            let terms = self.lp.a.column(j).map(|(i, a)| (a, self.dual[i]));
            let (delta, error) = super::certificates::residual(self.cost[j], terms);
            if !delta.is_finite() || !error.is_finite() {
                return Err(Status::NumericalError);
            }
            let violation = sign * delta;
            if violation <= error {
                continue;
            }
            if violation > tolerance * scale {
                return Ok(Some(j));
            }
            // Within both tolerances, take no step. An independently
            // verified improving ray still rules out a finite optimum.
            if !self.lp.upper[j].is_finite() {
                self.transform(j);
                if self.blocking_row(j, self.pivot_tol).is_none() && self.improving_ray(Some(j)) {
                    return Err(Status::Unbounded);
                }
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
mod harris;
