//! Revised dual simplex. Constraints live only in sparse matrices. The
//! factorization is accessed exclusively via FTRAN, BTRAN and ETA updates.

mod certificates;
mod pricing;
mod working;

use pricing::{CycleGuard, PrimalPricing};

use crate::{data::IndexedVector, factor::LpFactor, CscMatrix, LpModel, Options, Status, Vectors};
use working::{Mapping, Problem};

const PIVOT_TOL: f64 = 1e-9;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Start {
    Dual,
    Feasibility,
}

/// One pivot budget and one set of sparse buffers per solve. Their backing
/// storage is allocated on the first nonempty working LP, after presolve.
pub(crate) struct Workspace {
    pub(crate) iterations: usize,
    rho: IndexedVector,
    alpha: IndexedVector,
    d: IndexedVector,
    cross: IndexedVector,
}

impl Workspace {
    pub(crate) fn new() -> Self {
        Self {
            iterations: 0,
            rho: IndexedVector::new(0),
            alpha: IndexedVector::new(0),
            d: IndexedVector::new(0),
            cross: IndexedVector::new(0),
        }
    }
}

pub(crate) fn solve(
    model: &LpModel,
    opts: &Options,
    work: &mut Workspace,
    start: Start,
) -> Result<Vectors, Status> {
    let (lp, map, mut basis) = Mapping::prepare(model, opts.scaling)?;
    let original_prices = opts
        .scaling
        .then_some((map.col_scale.as_slice(), opts.dual_tolerance));
    let working_options = Options {
        primal_tolerance: working_tolerance(opts.primal_tolerance, &lp.b),
        dual_tolerance: working_tolerance(opts.dual_tolerance, &lp.c),
        ..opts.clone()
    };
    let opts = &working_options;
    if opts.verbose {
        eprintln!(
            "Working LP: {} rows, {} columns, {} nonzeros",
            lp.a.nrows,
            lp.a.ncols,
            lp.a.elements.len()
        );
    }
    if lp.a.nrows == 0 {
        let mut x = vec![0.0; lp.a.ncols];
        for (j, v) in x.iter_mut().enumerate() {
            if lp.c[j] < 0.0 {
                if !lp.upper[j].is_finite() {
                    return Err(Status::Unbounded);
                }
                *v = lp.upper[j];
            }
        }
        return Ok(map.restore(model, &x, &[]));
    }

    // Boxed nonbasics can take their upper bounds. For a negative-cost
    // unbounded column, the initial dual basis needs a Big-M forcing pivot.
    if let Some(q) = (0..lp.a.ncols)
        .filter(|&j| start == Start::Dual && lp.c[j] < 0.0 && !lp.upper[j].is_finite())
        .min_by(|&i, &j| lp.c[i].total_cmp(&lp.c[j]))
    {
        let phase = lp.homogeneous(&basis);
        let slack = lp.a.ncols;
        let row = lp.a.nrows;
        basis.push(slack);
        let mut solver = Engine::new(&phase, opts, work, basis, &phase.c)?;
        if opts.verbose {
            eprintln!(
                "Phase I: Big-M forcing pivot, M = {}, column {q}",
                phase.b[row]
            );
        }
        solver.price_row(row);
        solver.pivot(row, q, Position::Lower, true)?;
        solver.run()?;
        if solver.dual[row] < 0.0 && solver.improving_ray(None) {
            return Err(Status::Unbounded);
        }
        if solver.dual[row] < -opts.dual_tolerance {
            // A small infeasibility can mask a real blocking row. Retry
            // from a feasible point with the original right-hand side.
            return Err(Status::NumericalError);
        }
        // Remove the bounding row with its slack. When the slack stayed
        // nonbasic at a zero-cost optimum, any nonzero cofactor in the last
        // row suffices. The largest one minimizes amplification of roundoff.
        let p = if let Some(p) = solver.basis.iter().position(|&j| j == slack) {
            p
        } else {
            solver.transform(slack);
            (0..=row)
                .max_by(|&a, &b| {
                    solver.d.values[a]
                        .abs()
                        .total_cmp(&solver.d.values[b].abs())
                })
                .unwrap()
        };
        basis = solver.basis;
        basis.swap_remove(p);
    }
    // A second start is only requested after a numerical failure. The zero
    // objective makes the logical basis dual feasible. Once the primal point
    // is feasible, reprice it with the true costs, retaining the active bounds.
    let zero_costs;
    let costs = if start == Start::Feasibility {
        zero_costs = vec![0.0; lp.a.ncols];
        &zero_costs
    } else {
        &lp.c
    };
    if opts.verbose {
        eprintln!("Phase II: revised dual simplex");
    }
    let mut solver = Engine::new(&lp, opts, work, basis, costs)?;
    // Phase II only. A feasibility restart uses the same column scales
    // when the true objective replaces its zero costs.
    solver.original_prices = original_prices;
    solver.run()?;
    if start == Start::Feasibility {
        if opts.verbose {
            eprintln!("Feasible basis found, restoring costs for primal cleanup");
        }
        solver.cost = &lp.c;
        solver.recompute(false)?;
        // Restoring the objective can require a full primal solve. Keep
        // Devex weights only for this restart, separate from dual row weights.
        solver.cleanup(PrimalPricing::Devex(vec![1.0; lp.a.ncols]))?;
    }
    let mut x: Vec<_> = solver
        .position
        .iter()
        .enumerate()
        .map(|(j, &s)| {
            if s == Position::Upper {
                lp.upper[j]
            } else {
                0.0
            }
        })
        .collect();
    for (i, &j) in solver.basis.iter().enumerate() {
        x[j] = solver.x[i].clamp(0.0, lp.upper[j]);
    }
    let dual = solver.dual;
    Ok(map.restore(model, &x, &dual))
}

/// An absolute tolerance must not consume an entire RHS or objective.
/// Retain at least half the requested digits relative to the vector norm.
fn working_tolerance(tolerance: f64, data: &[f64]) -> f64 {
    let norm = data.iter().fold(0.0_f64, |n, v| n.max(v.abs()));
    if norm == 0.0 {
        tolerance
    } else {
        tolerance.min(norm * tolerance.sqrt())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Position {
    Basic,
    Lower,
    Upper,
}

impl Position {
    /// Direction from the current bound into the feasible interval.
    fn direction(self) -> f64 {
        match self {
            Self::Lower => 1.0,
            Self::Upper => -1.0,
            Self::Basic => 0.0,
        }
    }
}

struct Engine<'a> {
    lp: &'a Problem,
    cost: &'a [f64],
    original_prices: Option<(&'a [f64], f64)>,
    opts: &'a Options,
    iterations: &'a mut usize,
    factor: LpFactor,
    updates: usize,
    lu_threshold: f64,
    pivot_tol: f64,
    at: CscMatrix,
    basis: Vec<usize>,
    position: Vec<Position>,
    cycle: CycleGuard,
    x: Vec<f64>,
    dual: Vec<f64>,
    reduced: Vec<f64>,
    weight: Vec<f64>,
    rho: &'a mut IndexedVector,
    alpha: &'a mut IndexedVector,
    d: &'a mut IndexedVector,
    cross: &'a mut IndexedVector,
}

impl<'a> Engine<'a> {
    fn new(
        lp: &'a Problem,
        opts: &'a Options,
        work: &'a mut Workspace,
        basis: Vec<usize>,
        cost: &'a [f64],
    ) -> Result<Self, Status> {
        let (m, n) = (lp.a.nrows, lp.a.ncols);
        let mut position = vec![Position::Lower; n];
        for &j in &basis {
            position[j] = Position::Basic;
        }
        let lu_threshold = 0.1;
        let factor = Self::factorize(lp, &basis, opts, lu_threshold)?;
        let mut state = Self {
            lp,
            cost,
            original_prices: None,
            opts,
            iterations: &mut work.iterations,
            factor,
            updates: 0,
            lu_threshold,
            pivot_tol: PIVOT_TOL,
            at: lp.a.transpose(),
            basis,
            cycle: CycleGuard::new(&position),
            position,
            x: vec![0.0; m],
            dual: vec![0.0; m],
            reduced: vec![0.0; n],
            weight: vec![1.0; m],
            rho: work.rho.reset(m),
            alpha: work.alpha.reset(n),
            d: work.d.reset(m),
            cross: work.cross.reset(m),
        };
        state.recompute(true)?;
        // Phase I starts with a singleton basis and forces a pivot even
        // though the homogeneous point is initially primal feasible.
        if state.needs_dse() || state.basis.iter().all(|&j| lp.a.column(j).len() == 1) {
            state.reset_weights();
        }
        Ok(state)
    }

    fn factorize(
        lp: &Problem,
        basis: &[usize],
        opts: &Options,
        threshold: f64,
    ) -> Result<LpFactor, Status> {
        LpFactor::with_pivot_threshold(&lp.a, basis, threshold).map_err(|error| {
            if opts.verbose {
                eprintln!("Factorization failed: {error}");
            }
            Status::NumericalError
        })
    }

    fn rebuild_basis(&mut self, dual_mode: bool) -> Result<(), Status> {
        self.factor = Self::factorize(self.lp, &self.basis, self.opts, self.lu_threshold)?;
        self.updates = 0;
        self.recompute(dual_mode)
    }

    fn refactor(&mut self, dual_mode: bool) -> Result<(), Status> {
        self.rebuild_basis(dual_mode)?;
        if dual_mode && !self.cycle.bland {
            self.reset_weights();
        }
        Ok(())
    }

    /// Recompute B⁻ᵀ c_B, c − Aᵀπ and B⁻¹ (b − A_N x_N) from original data.
    fn recompute(&mut self, dual_mode: bool) -> Result<(), Status> {
        let lp = self.lp;
        self.rho.clear();
        for (i, &j) in self.basis.iter().enumerate() {
            if self.cost[j] != 0.0 {
                self.rho.set(i, self.cost[j]);
            }
        }
        self.factor.btran(self.rho);
        self.dual.copy_from_slice(&self.rho.values);
        self.d.clear();
        for (i, &v) in lp.b.iter().enumerate() {
            if v != 0.0 {
                self.d.set(i, v);
            }
        }
        for j in 0..lp.a.ncols {
            let rc = self.cost[j] - lp.a.column_dot(j, &self.dual);
            if !rc.is_finite() {
                return Err(Status::NumericalError);
            }
            if self.position[j] == Position::Basic {
                self.reduced[j] = 0.0;
                continue;
            }
            self.reduced[j] = rc;
            if dual_mode && lp.upper[j].is_finite() && lp.upper[j] > 0.0 {
                if rc < -self.opts.dual_tolerance {
                    self.cycle.change(&mut self.position, j, Position::Upper);
                } else if rc > self.opts.dual_tolerance {
                    self.cycle.change(&mut self.position, j, Position::Lower);
                }
            }
            if self.position[j] == Position::Upper {
                for (i, a) in lp.a.column(j) {
                    self.d.add(i, -a * lp.upper[j]);
                }
            }
        }
        self.factor.ftran(self.d);
        self.x.copy_from_slice(&self.d.values);
        if self.x.iter().chain(&self.dual).any(|v| !v.is_finite()) {
            return Err(Status::NumericalError);
        }
        Ok(())
    }

    fn reset_weights(&mut self) {
        // Reuse cross to count nonzeros per row of B. If B[r,:] = a e_iᵀ
        // then row i of B⁻¹ is e_rᵀ / a, even for a permuted basis.
        self.cross.clear();
        for &j in &self.basis {
            for (r, _) in self.lp.a.column(j) {
                self.cross.add(r, 1.0);
            }
        }
        for (i, &j) in self.basis.iter().enumerate() {
            if let Some((_, a)) = self
                .lp
                .a
                .column(j)
                .find(|&(r, _)| self.cross.values[r] == 1.0)
            {
                self.weight[i] = a.recip().powi(2);
                continue;
            }
            self.rho.clear();
            self.rho.set(i, 1.0);
            self.factor.btran(self.rho);
            self.weight[i] = self
                .rho
                .indices
                .iter()
                .map(|&k| self.rho.values[k].powi(2))
                .sum();
        }
    }

    /// BTRAN followed by row-wise sparse accumulation of ρᵀA.
    fn price_row(&mut self, p: usize) {
        self.rho.clear();
        self.rho.set(p, 1.0);
        self.factor.btran(self.rho);
        self.alpha.clear();
        for &i in &self.rho.indices {
            let value = self.rho.values[i];
            for (j, a) in self.at.column(i) {
                if self.position[j] != Position::Basic && self.lp.upper[j] != 0.0 {
                    self.alpha.add(j, value * a);
                }
            }
        }
    }

    fn transform(&mut self, q: usize) {
        self.d.clear();
        for (i, v) in self.lp.a.column(q) {
            self.d.set(i, v);
        }
        self.factor.ftran(self.d);
    }

    fn run(&mut self) -> Result<(), Status> {
        self.cycle.restart(&self.position);
        loop {
            if self.factor.needs_refactor() {
                self.refactor(true)?;
            }
            let Some((p, side)) = self.choose_row() else {
                // Verify without ETA error. Only rebuild edge weights if
                // the fresh solution actually needs more dual pricing.
                if self.updates > 0 {
                    self.rebuild_basis(true)?;
                    if self.needs_dse() {
                        self.reset_weights();
                    }
                    continue;
                }
                return self.cleanup(PrimalPricing::Dantzig);
            };
            self.price_row(p);
            let q = match self.choose_column(side, self.pivot_tol) {
                Some(q) => q,
                None if self.updates > 0 => {
                    self.refactor(true)?;
                    continue;
                }
                // A cancellation in ρᵀA can look like an eligible tiny pivot.
                // Check the separating row against all columns first.
                None if self.separating_row(p, side) => return Err(Status::Infeasible),
                None => self
                    .choose_column(side, 0.0)
                    .ok_or(Status::NumericalError)?,
            };
            self.try_pivot(p, q, side, true)?;
        }
    }

    /// Reject inconsistent BTRAN/FTRAN pivots before changing the basis.
    /// Prefer larger candidates and stricter LU pivoting on a fresh solve.
    fn try_pivot(
        &mut self,
        p: usize,
        q: usize,
        side: Position,
        dual_mode: bool,
    ) -> Result<(), Status> {
        if let Err(status) = self.pivot(p, q, side, dual_mode) {
            if status != Status::NumericalError {
                return Err(status);
            }
            let magnitude = self.alpha.values[q].abs().max(self.d.values[p].abs());
            if magnitude < 1e-6 && self.pivot_tol < 1e-7 {
                self.pivot_tol = 1e-7;
            } else if self.lu_threshold < 1.0 {
                self.lu_threshold = (self.lu_threshold * 5.0).min(1.0);
            } else if self.updates == 0 {
                return Err(status);
            }
            return self.refactor(dual_mode);
        }
        self.after_move(dual_mode)
    }

    fn after_move(&mut self, dual_mode: bool) -> Result<(), Status> {
        if self.cycle.advance(&self.position)? {
            if self.opts.verbose {
                eprintln!(
                    "Repeated basis at iteration {}, switching to Bland's rule",
                    self.iterations
                );
            }
            self.refactor(dual_mode)?;
        }
        Ok(())
    }

    fn pivot(&mut self, p: usize, q: usize, side: Position, dual_mode: bool) -> Result<(), Status> {
        if *self.iterations >= self.opts.max_iterations {
            return Err(Status::IterationLimit);
        }
        // Primal pricing already computed d for its ratio test.
        if dual_mode {
            self.transform(q);
        }
        let pivot = self.d.values[p];
        let alpha = self.alpha.values[q];
        if !pivot.is_finite()
            || !alpha.is_finite()
            || pivot == 0.0
            || (pivot - alpha).abs() > 1e-6 * pivot.abs()
        {
            if self.opts.verbose {
                eprintln!(
                    "Unreliable pivot at ({p}, {q}): {pivot} vs {alpha}, updates={}, LU={}",
                    self.updates, self.lu_threshold
                );
            }
            return Err(Status::NumericalError);
        }
        let mut norm = 0.0;
        if dual_mode {
            // Goldfarb-Reid update with v = B⁻¹ρ and w_p = ρᵀρ.
            self.cross.clear();
            for &i in &self.rho.indices {
                let r = self.rho.values[i];
                self.cross.set(i, r);
                norm += r * r;
            }
            self.factor.ftran(self.cross);
        }
        self.factor
            .update(p, self.d)
            .map_err(|_| Status::NumericalError)?;
        let old = self.basis[p];
        let target = if side == Position::Lower {
            0.0
        } else {
            self.lp.upper[old]
        };
        let start = if self.position[q] == Position::Upper {
            self.lp.upper[q]
        } else {
            0.0
        };
        let dx = (self.x[p] - target) / pivot;
        let dy = self.reduced[q] / alpha;
        for &i in &self.d.indices {
            let v = self.d.values[i];
            self.x[i] -= dx * v;
            if dual_mode {
                let t = v / pivot;
                self.weight[i] =
                    (self.weight[i] + t * (t * norm - 2.0 * self.cross.values[i])).max(1e-12);
            }
        }
        self.x[p] = start + dx;
        if dual_mode {
            self.weight[p] = norm / (pivot * pivot);
        }
        for &i in &self.rho.indices {
            self.dual[i] += dy * self.rho.values[i];
        }
        for &j in &self.alpha.indices {
            self.reduced[j] -= dy * self.alpha.values[j];
        }
        self.reduced[q] = 0.0;
        self.reduced[old] = -dy;
        self.basis[p] = q;
        self.cycle.change(&mut self.position, old, side);
        self.cycle.change(&mut self.position, q, Position::Basic);
        self.updates += 1;
        *self.iterations += 1;
        if self.opts.verbose && (*self.iterations <= 5 || *self.iterations % 1000 == 0) {
            eprintln!(
                "Iteration {}: enter {q}, leave {old}, pivot {pivot:.3e}, step {dx:.3e}",
                *self.iterations
            );
        }
        Ok(())
    }

    /// Optimize from a feasible basis after restoring costs or correcting
    /// reduced-cost violations left by dual simplex.
    fn cleanup(&mut self, mut pricing: PrimalPricing) -> Result<(), Status> {
        self.cycle.restart(&self.position);
        loop {
            if self.factor.needs_refactor() {
                self.refactor(false)?;
            }
            let q = match self.primal_entering(&pricing) {
                Some(q) => q,
                None if self.updates > 0 => {
                    self.refactor(false)?;
                    continue;
                }
                None if self.choose_row().is_some() => return Err(Status::NumericalError),
                None => match self.original_entering()? {
                    Some(q) => q,
                    None => return Ok(()),
                },
            };
            if *self.iterations >= self.opts.max_iterations {
                return Err(Status::IterationLimit);
            }
            self.transform(q);
            let sign = self.position[q].direction();
            let limit = self.lp.upper[q];
            let mut leaving = self.blocking_row(q, self.pivot_tol);
            if leaving.is_none() {
                if !limit.is_finite() {
                    if self.updates > 0 {
                        self.refactor(false)?;
                        continue;
                    }
                    if self.improving_ray(Some(q)) {
                        return Err(Status::Unbounded);
                    }
                }
                // Ignore roundoff only if a full bound flip changes this row
                // by at most the primal tolerance. Infinite limits give zero.
                let fallback = (self.opts.primal_tolerance / limit).min(1e-13);
                leaving = self.blocking_row(q, fallback);
            }
            if let Some((p, side)) = leaving {
                let old = self.basis[p];
                self.price_row(p);
                self.try_pivot(p, q, side, false)?;
                // A refactor in try_pivot has replaced the pivot column.
                if self.updates > 0 {
                    pricing.update(self, p, q, old);
                }
            } else if limit.is_finite() {
                for &i in &self.d.indices {
                    self.x[i] -= sign * limit * self.d.values[i];
                }
                let side = if sign > 0.0 {
                    Position::Upper
                } else {
                    Position::Lower
                };
                self.cycle.change(&mut self.position, q, side);
                self.updates += 1;
                *self.iterations += 1;
                self.after_move(false)?;
            } else {
                return Err(Status::NumericalError);
            }
        }
    }
}

#[cfg(test)]
mod tests;
