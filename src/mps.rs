//! Continuous MPS input, conversion to equality form, and recovery in the
//! original row and column coordinates.

use crate::data::{CscMatrix, LpModel, Sum};
use std::path::Path;

mod parser;
#[cfg(test)]
mod tests;

/// Read a fixed- or free-field MPS file using the first RHS, range and bound sets.
pub fn read_mps(path: impl AsRef<Path>) -> Result<MpsProblem, String> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse_mps(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// Parse an MPS string. Integer markers and discrete bounds are rejected.
pub fn parse_mps(text: &str) -> Result<MpsProblem, String> {
    let input = parser::parse(text)?;
    MpsProblem::from_input(input)
}

/// The input LP is retained for independent objective and feasibility checks.
/// `model` is always a minimization with nonnegative variables.
#[derive(Debug, Clone)]
pub struct MpsProblem {
    pub name: String,
    pub model: LpModel,
    pub maximize: bool,
    pub col_names: Vec<String>,
    pub row_names: Vec<String>,
    pub matrix: CscMatrix,
    pub costs: Vec<f64>,
    /// Constant in the input objective, equal to minus the objective row RHS.
    pub objective_offset: f64,
    pub col_lower: Vec<f64>,
    pub col_upper: Vec<f64>,
    pub row_lower: Vec<f64>,
    pub row_upper: Vec<f64>,
    variables: Vec<Variable>,
}

#[derive(Debug, Clone, Copy)]
enum Variable {
    Fixed(f64),
    Shift { base: f64, col: usize, sign: f64 },
    Free { plus: usize, minus: usize },
}

impl MpsProblem {
    pub fn original_primal(&self, std_x: &[f64]) -> Vec<f64> {
        assert_eq!(std_x.len(), self.model.n());
        self.variables
            .iter()
            .map(|&var| match var {
                Variable::Fixed(v) => v,
                Variable::Shift { base, col, sign } => base + sign * std_x[col],
                Variable::Free { plus, minus } => std_x[plus] - std_x[minus],
            })
            .collect()
    }

    /// Prices in the input objective sense. All original rows remain first,
    /// with unchanged coefficients of the original variables.
    pub fn original_dual(&self, std_y: &[f64]) -> Vec<f64> {
        assert_eq!(std_y.len(), self.model.m());
        std_y[..self.row_names.len()]
            .iter()
            .map(|&price| self.original_objective(price))
            .collect()
    }

    /// Convert an objective that already includes the standard-form offset.
    pub fn original_objective(&self, std_obj: f64) -> f64 {
        if self.maximize {
            -std_obj
        } else {
            std_obj
        }
    }

    /// Input reduced costs c - Aᵀy, including fixed variables. The signs for
    /// variables at their bounds follow the input objective sense.
    pub fn original_reduced_costs(&self, orig_y: &[f64]) -> Vec<f64> {
        assert_eq!(orig_y.len(), self.row_names.len());
        self.costs
            .iter()
            .enumerate()
            .map(|(j, &cost)| {
                let mut reduced = Sum::default();
                reduced.add(cost);
                for (i, a) in self.matrix.column(j) {
                    reduced.add(-a * orig_y[i]);
                }
                reduced.total()
            })
            .collect()
    }

    /// Evaluate only the linear part (some historical tables omit constants).
    pub fn linear_objective(&self, orig_x: &[f64]) -> f64 {
        self.objective_sum(orig_x).total()
    }

    /// Evaluate the full objective independently in original coordinates.
    pub fn evaluate(&self, orig_x: &[f64]) -> f64 {
        let mut sum = self.objective_sum(orig_x);
        sum.add(self.objective_offset);
        sum.total()
    }

    fn objective_sum(&self, orig_x: &[f64]) -> Sum {
        assert_eq!(orig_x.len(), self.costs.len());
        let mut sum = Sum::default();
        for (c, x) in self.costs.iter().zip(orig_x) {
            sum.add(c * x);
        }
        sum
    }

    /// Maximum absolute violation of any original constraint or variable bound.
    pub fn max_violation(&self, orig_x: &[f64]) -> f64 {
        assert_eq!(orig_x.len(), self.col_names.len());
        let mut max: f64 = 0.0;
        let mut activity = vec![Sum::default(); self.row_names.len()];
        for (j, &x) in orig_x.iter().enumerate() {
            if !x.is_finite() {
                return f64::INFINITY;
            }
            max = max.max(self.col_lower[j] - x).max(x - self.col_upper[j]);
            for (i, a) in self.matrix.column(j) {
                activity[i].add(a * x);
            }
        }
        for (i, v) in activity.into_iter().enumerate() {
            let v = v.total();
            if !v.is_finite() {
                return f64::INFINITY;
            }
            max = max.max(self.row_lower[i] - v).max(v - self.row_upper[i]);
        }
        max
    }

    fn from_input(input: Input<'_>) -> Result<Self, String> {
        let mut row_names = Vec::new();
        let mut row_lower = Vec::new();
        let mut row_upper = Vec::new();
        let mut row_map = vec![None; input.rows.len()];
        let mut objective = None;
        for (i, row) in input.rows.iter().enumerate() {
            if row.kind == b'N' {
                if objective.is_none() && input.objective.is_none_or(|name| name == row.name) {
                    objective = Some(i);
                }
                continue;
            }
            let (lower, upper) = row.bounds()?;
            row_map[i] = Some(row_names.len());
            row_names.push(row.name.to_owned());
            row_lower.push(lower);
            row_upper.push(upper);
        }
        if let Some(name) = input.objective {
            if objective.is_none() {
                return Err(format!("objective {name:?} is not an N row"));
            }
        }
        let objective_offset = objective.map_or(0.0, |i| -input.rows[i].rhs);
        let mut col_names = Vec::new();
        let mut col_lower = Vec::new();
        let mut col_upper = Vec::new();
        let mut costs = Vec::new();
        let mut entries = Vec::new();
        for (j, col) in input.cols.into_iter().enumerate() {
            let mut cost = Sum::default();
            for (i, a) in col.terms {
                if Some(i) == objective {
                    cost.add(a);
                } else if let Some(k) = row_map[i] {
                    entries.push((k, j, a));
                }
            }
            let cost = cost.total();
            if !cost.is_finite() {
                return Err(format!(
                    "non-finite objective coefficient for {:?}",
                    col.name
                ));
            }
            col_names.push(col.name.to_owned());
            // A negative UP with no explicit lower bound implies minus infinity.
            let default_lower = if col.upper < 0.0 {
                f64::NEG_INFINITY
            } else {
                0.0
            };
            col_lower.push(col.lower.unwrap_or(default_lower));
            col_upper.push(col.upper);
            costs.push(cost);
        }
        let matrix = CscMatrix::from_triplets(row_names.len(), col_names.len(), entries)?;
        let mut form = StandardForm {
            entries: Vec::with_capacity(matrix.elements.len()),
            shift_error: vec![0.0; row_names.len()],
            b: row_lower
                .iter()
                .zip(&row_upper)
                .map(|(&l, &u)| if u.is_finite() { u } else { l })
                .collect(),
            c: Vec::new(),
            boxes: Vec::new(),
            offset: Sum::default(),
        };
        form.offset.add(objective_offset);
        let mut variables = Vec::with_capacity(col_names.len());
        for j in 0..col_names.len() {
            variables.push(form.variable(&matrix, j, col_lower[j], col_upper[j], costs[j]));
        }
        for (i, (&l, &u)) in row_lower.iter().zip(&row_upper).enumerate() {
            if l != u {
                let slack = form.c.len();
                form.c.push(0.0);
                form.entries
                    .push((i, slack, if u.is_finite() { 1.0 } else { -1.0 }));
                if l.is_finite() && u.is_finite() {
                    form.boxes.push((slack, u - l));
                }
            }
        }
        let model = form.finish(input.maximize)?;
        Ok(Self {
            name: input.name.to_owned(),
            model,
            maximize: input.maximize,
            col_names,
            row_names,
            matrix,
            costs,
            objective_offset,
            col_lower,
            col_upper,
            row_lower,
            row_upper,
            variables,
        })
    }
}

/// Structural variables precede row slacks, followed by the upper-bound
/// constraints z + s = width. Each such slack occurs exactly once at zero cost.
struct StandardForm {
    entries: Vec<(usize, usize, f64)>,
    b: Vec<f64>,
    shift_error: Vec<f64>,
    c: Vec<f64>,
    boxes: Vec<(usize, f64)>,
    offset: Sum,
}

impl StandardForm {
    fn variable(&mut self, a: &CscMatrix, j: usize, l: f64, u: f64, cost: f64) -> Variable {
        let col = self.c.len();
        if !l.is_finite() && !u.is_finite() {
            self.c.extend([cost, -cost]);
            for (i, v) in a.column(j) {
                self.entries.extend([(i, col, v), (i, col + 1, -v)]);
            }
            return Variable::Free {
                plus: col,
                minus: col + 1,
            };
        }
        let (base, sign) = if l.is_finite() { (l, 1.0) } else { (u, -1.0) };
        self.offset.add(base * cost);
        for (i, v) in a.column(j) {
            if base != 0.0 {
                // When a fixed column disappears, decimal inputs such as
                // 0.3 - 3 * 0.1 must not leave a contradictory empty row.
                // Bound roundoff by the scale of the shifts, with no absolute
                // floor that could erase an independently small RHS.
                let old = self.b[i];
                let shifted = (-base).mul_add(v, old);
                self.shift_error[i] += 0.5 * f64::EPSILON * old.abs().max(shifted.abs());
                if shifted.is_finite() && shifted.abs() <= self.shift_error[i] {
                    self.b[i] = 0.0;
                    self.shift_error[i] = 0.0;
                } else {
                    self.b[i] = shifted;
                }
            }
            if l != u {
                self.entries.push((i, col, sign * v));
            }
        }
        if l == u {
            return Variable::Fixed(base);
        }
        self.c.push(sign * cost);
        if l.is_finite() && u.is_finite() {
            self.boxes.push((col, u - l));
        }
        Variable::Shift { base, col, sign }
    }

    fn finish(mut self, maximize: bool) -> Result<LpModel, String> {
        for (j, width) in self.boxes {
            let (row, slack) = (self.b.len(), self.c.len());
            self.entries.extend([(row, j, 1.0), (row, slack, 1.0)]);
            self.b.push(width);
            self.c.push(0.0);
        }
        let mut offset = self.offset.total();
        if maximize {
            offset = -offset;
            for cost in &mut self.c {
                *cost = -*cost;
            }
        }
        let model = LpModel {
            a: CscMatrix::from_triplets(self.b.len(), self.c.len(), self.entries)?,
            b: self.b,
            c: self.c,
            offset,
        };
        model.validate()?;
        Ok(model)
    }
}

#[derive(Default)]
struct Input<'a> {
    name: &'a str,
    maximize: bool,
    objective: Option<&'a str>,
    rows: Vec<Row<'a>>,
    cols: Vec<Column<'a>>,
}

struct Row<'a> {
    name: &'a str,
    kind: u8,
    rhs: f64,
    range: Option<f64>,
}

impl Row<'_> {
    fn bounds(&self) -> Result<(f64, f64), String> {
        let b = self.rhs;
        let Some(r) = self.range else {
            return Ok(match self.kind {
                b'L' => (f64::NEG_INFINITY, b),
                b'G' => (b, f64::INFINITY),
                _ => (b, b),
            });
        };
        let (l, u) = match self.kind {
            b'L' => (b - r.abs(), b),
            b'G' => (b, b + r.abs()),
            _ => (b + r.min(0.0), b + r.max(0.0)),
        };
        if !l.is_finite() || !u.is_finite() {
            return Err(format!("range overflow for row {:?}", self.name));
        }
        Ok((l, u))
    }
}

struct Column<'a> {
    name: &'a str,
    lower: Option<f64>,
    upper: f64,
    terms: Vec<(usize, f64)>,
}
