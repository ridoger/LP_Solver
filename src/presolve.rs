//! Sparse standard-form reductions and reverse reconstruction of primal and dual solutions.

use crate::data::{CscMatrix, LpModel, Sum};
use crate::Status;
use std::collections::VecDeque;

#[cfg(test)]
mod tests;

/// Keep small terms lost before a later cancellation, including the rounding
/// error of each product. Only actual substitutions contribute to the scale.
#[derive(Clone, Copy)]
struct Rhs {
    sum: Sum,
    scale: f64,
}

impl Rhs {
    fn new(value: f64) -> Self {
        let mut sum = Sum::default();
        sum.add(value);
        Self {
            sum,
            scale: value.abs(),
        }
    }

    fn subtract_product(&mut self, a: f64, value: f64) {
        let product = a * value;
        if product.is_finite() {
            self.sum.add(-product);
            self.sum.add((-a).mul_add(value, product));
        } else {
            // A fused subtraction can still be finite when the product alone overflows.
            *self = Self::new((-a).mul_add(value, self.sum.total()));
        }
        self.scale = self.scale.max(product.abs());
    }
}

/// All indices on the undo stack refer to the original, immutable model.
#[derive(Debug)]
enum Undo {
    EmptyRow(usize),
    EmptyColumn(usize),
    Singleton {
        row: usize,
        col: usize,
        pivot: f64,
        value: f64,
    },
    Forcing {
        row: usize,
        terms: Vec<(usize, f64)>,
    },
}

#[derive(Debug)]
pub struct Presolved {
    pub model: LpModel,
    rows: Vec<usize>,
    cols: Vec<usize>,
    stack: Vec<Undo>,
}

impl Presolved {
    /// Restore the original standard form. Call with the same model used for
    /// presolve, and primal and dual solutions of `self.model`.
    pub fn postsolve(
        &self,
        original: &LpModel,
        primal: &[f64],
        dual: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        assert_eq!(primal.len(), self.cols.len());
        assert_eq!(dual.len(), self.rows.len());
        let mut x = vec![0.0; original.n()];
        let mut y = vec![0.0; original.m()];
        for (&j, &v) in self.cols.iter().zip(primal) {
            x[j] = v;
        }
        for (&i, &v) in self.rows.iter().zip(dual) {
            y[i] = v;
        }

        // When a row is restored its multiplier is still zero. All other
        // entries in each newly restored column already have their prices.
        for undo in self.stack.iter().rev() {
            match *undo {
                Undo::EmptyRow(i) => y[i] = 0.0,
                Undo::EmptyColumn(j) => x[j] = 0.0,
                Undo::Singleton {
                    row,
                    col,
                    pivot,
                    value,
                } => {
                    x[col] = value;
                    let reduced_cost = original.c[col] - original.a.column_dot(col, &y);
                    // At zero, a nonnegative reduced cost is already feasible.
                    // Dividing it by a tiny pivot can needlessly overflow.
                    if value > 0.0 || reduced_cost < 0.0 {
                        y[row] = reduced_cost / pivot;
                    }
                }
                Undo::Forcing { row, ref terms } => {
                    // All eliminated variables are zero. Choose the price
                    // nearest zero satisfying a_ij y_i <= c_j - sum_{k!=i} a_kj y_k
                    // for every column. All bounds point in the same direction.
                    let mut price: f64 = 0.0;
                    for &(j, a) in terms {
                        let bound = (original.c[j] - original.a.column_dot(j, &y)) / a;
                        price = if a > 0.0 {
                            price.min(bound)
                        } else {
                            price.max(bound)
                        };
                    }
                    y[row] = price;
                }
            }
        }
        (x, y)
    }
}

/// Apply reductions to a fixed point. Each removed column updates just the
/// incident rows. Sign counts let us test a queued row in constant time and
/// scan its support only when it is eliminated.
///
/// A negative-cost empty column proves an improving ray. The caller must
/// still establish primal feasibility if it is unknown.
pub fn presolve(model: &LpModel, tol: f64) -> Result<Presolved, Status> {
    if !tol.is_finite() || tol < 0.0 || model.validate().is_err() {
        return Err(Status::NumericalError);
    }
    let (m, n) = (model.m(), model.n());
    let at = model.a.transpose();
    let mut rhs: Vec<_> = model.b.iter().copied().map(Rhs::new).collect();
    let mut offset = model.offset;
    let mut live_row = vec![true; m];
    let mut live_col = vec![true; n];
    let mut counts = vec![[0usize; 2]; m];
    for (&i, &a) in model.a.row_indices.iter().zip(&model.a.elements) {
        counts[i][usize::from(a > 0.0)] += 1;
    }
    let mut queue: VecDeque<_> = (0..m).collect();
    let mut queued = vec![true; m];
    let mut stack = Vec::new();
    while let Some(i) = queue.pop_front() {
        queued[i] = false;
        let [neg, pos] = counts[i];
        let b = rhs[i].sum.total();
        let row_tol = tol * rhs[i].scale.min(1.0);
        if neg + pos == 0 {
            if b.abs() > row_tol {
                return Err(Status::Infeasible);
            }
            live_row[i] = false;
            stack.push(Undo::EmptyRow(i));
            continue;
        }
        if neg > 0 && pos > 0 {
            continue;
        }
        let wrong_sign = (pos > 0 && b < 0.0) || (neg > 0 && b > 0.0);
        if wrong_sign && b.abs() > row_tol {
            return Err(Status::Infeasible);
        }
        // A tiny, sign-compatible RHS can correspond to a large variable.
        // Only force when the RHS is zero or rounded to the infeasible side.
        if neg + pos > 1 && b != 0.0 && !wrong_sign {
            continue;
        }

        live_row[i] = false;
        let mut terms = Vec::with_capacity(neg + pos);
        for (j, a) in at.column(i) {
            if live_col[j] {
                terms.push((j, a));
            }
        }
        let (value, remainder) = if terms.len() == 1 {
            let (j, a) = terms[0];
            let v = (b / a).max(0.0);
            if v == 0.0 && b != 0.0 && !wrong_sign {
                return Err(Status::NumericalError); // Positive value underflows f64.
            }
            offset = model.c[j].mul_add(v, offset);
            if !v.is_finite() || !offset.is_finite() {
                return Err(Status::NumericalError);
            }
            stack.push(Undo::Singleton {
                row: i,
                col: j,
                pivot: a,
                value: v,
            });
            // The exact quotient is v + (b - a*v)/a. Retain the remainder
            // in row units so proportional rows cancel even at large scales.
            let mut residual = rhs[i];
            residual.subtract_product(a, v);
            (v, if v == 0.0 { 0.0 } else { residual.sum.total() })
        } else {
            (0.0, 0.0)
        };
        for &(j, pivot) in &terms {
            live_col[j] = false;
            let quotient_error = remainder / pivot;
            for (k, a) in model.a.column(j) {
                if !live_row[k] {
                    continue;
                }
                counts[k][usize::from(a > 0.0)] -= 1;
                rhs[k].subtract_product(a, value);
                if remainder != 0.0 {
                    let ratio = a / pivot;
                    let correction = if ratio.is_normal() {
                        // Compensate the row ratio too. Even this second rounding
                        // can leave a large absolute residual on proportional rows.
                        let ratio_error = (-pivot).mul_add(ratio, a);
                        ratio.mul_add(remainder, ratio_error * quotient_error)
                    } else {
                        // Form the quotient first if the row ratio over/underflows.
                        quotient_error * a
                    };
                    rhs[k].sum.add(-correction);
                }
                if !rhs[k].sum.total().is_finite() {
                    return Err(Status::NumericalError);
                }
                if !queued[k] {
                    queued[k] = true;
                    queue.push_back(k);
                }
            }
        }
        if terms.len() > 1 {
            stack.push(Undo::Forcing { row: i, terms });
        }
    }

    // Every nonempty deleted row removed ALL its live columns. Consequently
    // no new empty column can appear and one scan suffices.
    for (j, live) in live_col.iter_mut().enumerate() {
        if model.a.column(j).len() == 0 {
            if model.c[j] < 0.0 {
                return Err(Status::Unbounded);
            }
            *live = false;
            stack.push(Undo::EmptyColumn(j));
        }
    }
    let rows: Vec<_> = (0..m).filter(|&i| live_row[i]).collect();
    let cols: Vec<_> = (0..n).filter(|&j| live_col[j]).collect();
    let mut new_index = vec![usize::MAX; m];
    for (index, &i) in rows.iter().enumerate() {
        new_index[i] = index;
    }
    let nnz = cols.iter().map(|&j| model.a.column(j).len()).sum();
    let mut a = CscMatrix {
        nrows: rows.len(),
        ncols: cols.len(),
        col_starts: Vec::with_capacity(cols.len() + 1),
        row_indices: Vec::with_capacity(nnz),
        elements: Vec::with_capacity(nnz),
    };
    a.col_starts.push(0);
    for &j in &cols {
        for (i, value) in model.a.column(j) {
            debug_assert!(live_row[i]);
            a.row_indices.push(new_index[i]);
            a.elements.push(value);
        }
        a.col_starts.push(a.elements.len());
    }
    let model = LpModel {
        a,
        b: rows.iter().map(|&i| rhs[i].sum.total()).collect(),
        c: cols.iter().map(|&j| model.c[j]).collect(),
        offset,
    };
    Ok(Presolved {
        model,
        rows,
        cols,
        stack,
    })
}
