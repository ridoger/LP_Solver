//! Sparse revised dual simplex solver for minimization in standard form.
pub mod data;
pub mod factor;
pub mod mps;
pub mod presolve;
mod residuals;
mod simplex;

pub use data::{CscMatrix, LpModel};
pub use residuals::Residuals;
use simplex::Start;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Status {
    Optimal,
    Infeasible,
    Unbounded,
    IterationLimit,
    NumericalError,
}

/// Primal and dual vectors correspond to the original standard-form model.
/// When status is not Optimal, the vectors are empty and the objective is NaN.
#[derive(Debug, Clone)]
pub struct Solution {
    pub status: Status,
    pub objective: f64,
    pub primal: Vec<f64>,
    pub dual: Vec<f64>,
    pub reduced_costs: Vec<f64>,
    pub iterations: usize,
}

/// Numerical tolerances apply to the working LP, after optional equilibration.
#[derive(Debug, Clone)]
pub struct Options {
    pub max_iterations: usize,
    pub primal_tolerance: f64,
    pub dual_tolerance: f64,
    pub presolve: bool,
    pub scaling: bool,
    pub verbose: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            max_iterations: 500_000,
            primal_tolerance: 1e-8,
            dual_tolerance: 1e-8,
            presolve: true,
            scaling: true,
            verbose: false,
        }
    }
}

/// Solve a standard-form problem with the default tolerances and presolve enabled.
pub fn solve(model: &LpModel) -> Result<Solution, String> {
    solve_with_options(model, &Options::default())
}

/// Invalid inputs return an error. Optimization outcomes are carried by `Solution::status`.
pub fn solve_with_options(model: &LpModel, options: &Options) -> Result<Solution, String> {
    model.validate()?;
    for tol in [options.primal_tolerance, options.dual_tolerance] {
        if !tol.is_finite() || tol <= 0.0 {
            return Err("solver tolerances must be positive and finite".into());
        }
    }
    let mut iterations = 0;
    let mut outcome = checked_solve(model, options, &mut iterations, Start::Dual);
    if matches!(outcome, Err(Status::NumericalError)) && iterations < options.max_iterations {
        if options.verbose {
            eprintln!("Numerical failure, restarting with a zero-cost feasibility problem");
        }
        outcome = checked_solve(model, options, &mut iterations, Start::Feasibility);
    }
    Ok(outcome.unwrap_or_else(|status| Solution::stopped(status, iterations)))
}

fn checked_solve(
    model: &LpModel,
    options: &Options,
    iterations: &mut usize,
    start: Start,
) -> Result<Solution, Status> {
    let (primal, dual) = match optimize(model, options, iterations, start) {
        // An improving ray needs a feasible point. Recheck the latter in
        // the original model before reporting an unbounded objective.
        Err(Status::Unbounded) => {
            let mut feasibility = model.clone();
            feasibility.c.fill(0.0);
            let (x, y) = optimize(&feasibility, options, iterations, Start::Dual)?;
            if x.iter().chain(&y).any(|v| !v.is_finite())
                || !Residuals::compute(&feasibility, &x, &y).acceptable(options)
            {
                return Err(Status::NumericalError);
            }
            return Err(Status::Unbounded);
        }
        result => result?,
    };
    let mut reduced_costs = vec![0.0; model.n()];
    let (residuals, objective) =
        Residuals::evaluate(model, &primal, &dual, Some(&mut reduced_costs));
    if !objective.is_finite()
        || primal
            .iter()
            .chain(&dual)
            .chain(&reduced_costs)
            .any(|v| !v.is_finite())
    {
        return Err(Status::NumericalError);
    }
    if options.verbose {
        eprintln!("Original KKT residuals: {residuals:?}");
    }
    if !residuals.acceptable(options) {
        return Err(Status::NumericalError);
    }
    Ok(Solution {
        status: Status::Optimal,
        primal,
        dual,
        objective,
        reduced_costs,
        iterations: *iterations,
    })
}

type Vectors = (Vec<f64>, Vec<f64>);

fn optimize(
    model: &LpModel,
    options: &Options,
    iterations: &mut usize,
    start: Start,
) -> Result<Vectors, Status> {
    if options.presolve {
        let reduced = presolve::presolve(model, options.primal_tolerance)?;
        let (primal, dual) = simplex::solve(&reduced.model, options, iterations, start)?;
        Ok(reduced.postsolve(model, &primal, &dual))
    } else {
        simplex::solve(model, options, iterations, start)
    }
}

impl Solution {
    fn stopped(status: Status, iterations: usize) -> Self {
        Self {
            status,
            iterations,
            objective: f64::NAN,
            primal: vec![],
            dual: vec![],
            reduced_costs: vec![],
        }
    }
}
