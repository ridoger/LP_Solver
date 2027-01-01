//! Transformations confined to the simplex engine. All changes are reversible.

use crate::{CscMatrix, LpModel, Status, Vectors};

pub(super) struct Problem {
    pub a: CscMatrix,
    pub b: Vec<f64>,
    pub c: Vec<f64>,
    pub upper: Vec<f64>,
}

struct Bound {
    row: usize,
    variable: usize,
    slack: usize,
}

/// Map row and column indices of the working LP back to standard form.
pub(super) struct Mapping {
    rows: Vec<usize>,
    cols: Vec<usize>,
    row_scale: Vec<f64>,
    pub(super) col_scale: Vec<f64>,
    bounds: Vec<Bound>,
}

impl Mapping {
    pub fn prepare(lp: &LpModel, scaling: bool) -> Result<(Problem, Self, Vec<usize>), Status> {
        // A row x_j + s = u with a private zero-cost slack is a simple bound.
        // Keeping it out of B is especially important for large box-constrained LPs.
        let mut row_id = vec![usize::MAX; lp.m()];
        let mut upper = vec![f64::INFINITY; lp.n()];
        let mut skip = vec![false; lp.n()];
        let mut bounds = Vec::new();
        let mut rows = Vec::new();
        let at = lp.a.transpose();
        for (i, id) in row_id.iter_mut().enumerate() {
            let mut row = at.column(i);
            if row.len() == 2 && lp.b[i] >= 0.0 {
                let (j, a) = row.next().unwrap();
                let (k, b) = row.next().unwrap();
                if a == 1.0 && b == 1.0 {
                    let private = |j: usize| lp.c[j] == 0.0 && lp.a.column(j).len() == 1;
                    let (variable, slack) = if private(k) { (j, k) } else { (k, j) };
                    if private(slack) && !upper[variable].is_finite() {
                        skip[slack] = true;
                        upper[variable] = lp.b[i];
                        bounds.push(Bound {
                            row: i,
                            variable,
                            slack,
                        });
                        continue;
                    }
                }
            }
            *id = rows.len();
            rows.push(i);
        }
        let cols: Vec<_> = (0..lp.n()).filter(|&j| !skip[j]).collect();
        let mut a = CscMatrix {
            nrows: rows.len(),
            ncols: cols.len(),
            col_starts: vec![0],
            row_indices: Vec::with_capacity(lp.a.elements.len()),
            elements: Vec::with_capacity(lp.a.elements.len()),
        };
        for &j in &cols {
            for (i, v) in lp.a.column(j) {
                if row_id[i] != usize::MAX {
                    a.row_indices.push(row_id[i]);
                    a.elements.push(v);
                }
            }
            a.col_starts.push(a.elements.len());
        }
        let mut map = Self {
            row_scale: vec![1.0; rows.len()],
            col_scale: vec![1.0; cols.len()],
            rows,
            cols,
            bounds,
        };
        if scaling {
            map.equilibrate(&mut a);
        }
        // Overflow or underflow must not silently drop a constraint, change
        // a cost sign or turn a finite bound into an unbounded column.
        let scaled = |value: f64, multiplier: f64| {
            let product = value * multiplier;
            if product.is_finite() && (value == 0.0 || product != 0.0) {
                Ok(product)
            } else {
                Err(Status::NumericalError)
            }
        };
        if a.elements.iter().any(|v| !v.is_finite() || *v == 0.0) {
            return Err(Status::NumericalError);
        }
        let b = map
            .rows
            .iter()
            .zip(&map.row_scale)
            .map(|(&i, &s)| scaled(lp.b[i], s))
            .collect::<Result<_, _>>()?;
        let c = map
            .cols
            .iter()
            .zip(&map.col_scale)
            .map(|(&j, &s)| scaled(lp.c[j], s))
            .collect::<Result<_, _>>()?;
        let upper = map
            .cols
            .iter()
            .zip(&map.col_scale)
            .map(|(&j, &s)| {
                if upper[j].is_finite() {
                    scaled(upper[j], s.recip())
                } else {
                    Ok(f64::INFINITY)
                }
            })
            .collect::<Result<_, _>>()?;
        let mut work = Problem { a, b, c, upper };
        let basis = work.initial_basis();
        Ok((work, map, basis))
    }

    /// Alternating geometric mean scaling followed by max-norm equilibration.
    /// Powers of two avoid introducing rounding into the original coefficients.
    fn equilibrate(&mut self, a: &mut CscMatrix) {
        fn factor(min: f64, max: f64, finish: bool) -> f64 {
            if max == 0.0 {
                return 1.0;
            }
            let log = if finish {
                max.log2()
            } else {
                (min.log2() + max.log2()) * 0.5
            };
            2.0f64.powi((-log.round()).clamp(-100.0, 100.0) as i32)
        }
        let mut low = vec![0.0; a.nrows];
        let mut high = vec![0.0f64; a.nrows];
        for pass in 0..4 {
            low.fill(f64::INFINITY);
            high.fill(0.0);
            for (&i, &v) in a.row_indices.iter().zip(&a.elements) {
                low[i] = low[i].min(v.abs());
                high[i] = high[i].max(v.abs());
            }
            for i in 0..a.nrows {
                high[i] = factor(low[i], high[i], pass == 3);
                self.row_scale[i] *= high[i];
            }
            for j in 0..a.ncols {
                let mut min = f64::INFINITY;
                let mut max = 0.0f64;
                for k in a.col_starts[j]..a.col_starts[j + 1] {
                    a.elements[k] *= high[a.row_indices[k]];
                    min = min.min(a.elements[k].abs());
                    max = max.max(a.elements[k].abs());
                }
                let scale = factor(min, max, pass == 3);
                self.col_scale[j] *= scale;
                for v in &mut a.elements[a.col_starts[j]..a.col_starts[j + 1]] {
                    *v *= scale;
                }
            }
        }
    }

    pub fn restore(self, lp: &LpModel, x: &[f64], y: &[f64]) -> Vectors {
        let mut primal = vec![0.0; lp.n()];
        let mut dual = vec![0.0; lp.m()];
        for (k, j) in self.cols.into_iter().enumerate() {
            primal[j] = x[k] * self.col_scale[k];
        }
        for (k, i) in self.rows.into_iter().enumerate() {
            dual[i] = y[k] * self.row_scale[k];
        }
        for Bound {
            row,
            variable,
            slack,
        } in self.bounds
        {
            primal[slack] = lp.b[row] - primal[variable];
            // For an active upper bound the multiplier absorbs the negative
            // part of the free reduced cost. Its slack then has positive cost.
            dual[row] = (lp.c[variable] - lp.a.column_dot(variable, &dual)).min(0.0);
        }
        (primal, dual)
    }
}

impl Problem {
    /// Start with cost-free singleton columns. A row without one gets a
    /// fixed-zero logical variable, so even dependent equalities are valid.
    fn initial_basis(&mut self) -> Vec<usize> {
        let mut basis = vec![usize::MAX; self.a.nrows];
        let mut best = vec![0.0; self.a.nrows];
        for j in 0..self.a.ncols {
            let mut col = self.a.column(j);
            if self.c[j] == 0.0 && col.len() == 1 {
                let (i, value) = col.next().unwrap();
                if value.abs() > best[i] {
                    best[i] = value.abs();
                    basis[i] = j;
                }
            }
        }
        for (i, j) in basis.iter_mut().enumerate() {
            if *j == usize::MAX {
                *j = self.a.ncols;
                self.a.ncols += 1;
                self.a.row_indices.push(i);
                self.a.elements.push(1.0);
                self.a.col_starts.push(self.a.elements.len());
                self.c.push(0.0);
                self.upper.push(0.0);
            }
        }
        basis
    }

    /// Solve the coefficient of M separately from the constant RHS. Finite
    /// upper bounds have zero M coefficient. This gives the recession LP
    /// with one bounding row, so choosing M never caps the actual solution.
    pub fn homogeneous(&self, basis: &[usize]) -> Self {
        let mut basic = vec![false; self.a.ncols];
        for &j in basis {
            basic[j] = true;
        }
        let reserve = self.a.elements.len() + self.a.ncols - self.a.nrows + 1;
        let mut a = CscMatrix {
            nrows: self.a.nrows + 1,
            ncols: self.a.ncols + 1,
            col_starts: vec![0],
            row_indices: Vec::with_capacity(reserve),
            elements: Vec::with_capacity(reserve),
        };
        for (j, &is_basic) in basic.iter().enumerate() {
            for (i, v) in self.a.column(j) {
                a.row_indices.push(i);
                a.elements.push(v);
            }
            if !is_basic {
                a.row_indices.push(self.a.nrows);
                a.elements.push(1.0);
            }
            a.col_starts.push(a.elements.len());
        }
        a.row_indices.push(self.a.nrows);
        a.elements.push(1.0);
        a.col_starts.push(a.elements.len());
        let mut c = self.c.clone();
        c.push(0.0);
        let mut upper = self
            .upper
            .iter()
            .map(|&u| if u.is_finite() { 0.0 } else { u })
            .collect::<Vec<_>>();
        upper.push(f64::INFINITY);
        let mut b = vec![0.0; self.a.nrows];
        let max_cost = c.iter().fold(0.0f64, |s, v| s.max(v.abs()));
        b.push(100.0 * max_cost.clamp(1.0, 1e3));
        Self { a, b, c, upper }
    }
}
