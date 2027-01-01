//! Static, standard-form problem data and sparse work vectors.

/// Neumaier summation keeps terms lost between large, cancelling values.
/// Used for input assembly and solution checks, outside the iteration loop.
#[derive(Clone, Copy, Default)]
pub(crate) struct Sum {
    value: f64,
    correction: f64,
}

impl Sum {
    #[inline]
    pub fn add(&mut self, term: f64) {
        let next = self.value + term;
        self.correction += if self.value.abs() >= term.abs() {
            (self.value - next) + term
        } else {
            (term - next) + self.value
        };
        self.value = next;
    }

    #[inline]
    pub fn total(self) -> f64 {
        self.value + self.correction
    }
}

/// Zero-based compressed sparse columns. Each column uses increasing row indices.
#[derive(Debug, Clone)]
pub struct CscMatrix {
    pub nrows: usize,
    pub ncols: usize,
    pub col_starts: Vec<usize>,
    pub row_indices: Vec<usize>,
    pub elements: Vec<f64>,
}

impl CscMatrix {
    /// Assemble (row, column, value) entries. Merge duplicates and discard exact zeros.
    pub fn from_triplets(
        nrows: usize,
        ncols: usize,
        entries: impl IntoIterator<Item = (usize, usize, f64)>,
    ) -> Result<Self, String> {
        let limit = isize::MAX as usize / std::mem::size_of::<usize>();
        if nrows >= limit || ncols >= limit {
            return Err("matrix dimensions exceed addressable storage".into());
        }
        let mut entries = entries.into_iter().collect::<Vec<_>>();
        entries.sort_unstable_by_key(|&(i, j, _)| (j, i));
        let mut matrix = Self {
            nrows,
            ncols,
            col_starts: vec![0; ncols + 1],
            row_indices: Vec::with_capacity(entries.len()),
            elements: Vec::with_capacity(entries.len()),
        };
        let mut entries = entries.into_iter().peekable();
        while let Some((i, j, first)) = entries.next() {
            if i >= nrows || j >= ncols {
                return Err(format!("entry ({i}, {j}) outside {nrows} × {ncols} matrix"));
            }
            let mut sum = Sum::default();
            sum.add(first);
            while let Some((_, _, v)) = entries.next_if(|&(r, c, _)| (r, c) == (i, j)) {
                sum.add(v);
            }
            let value = sum.total();
            if !value.is_finite() {
                return Err(format!("non-finite coefficient at ({i}, {j})"));
            }
            if value != 0.0 {
                matrix.col_starts[j + 1] += 1;
                matrix.row_indices.push(i);
                matrix.elements.push(value);
            }
        }
        for j in 0..ncols {
            matrix.col_starts[j + 1] += matrix.col_starts[j];
        }
        Ok(matrix)
    }

    /// Check invariants when constructing a matrix from raw CSC arrays.
    pub fn validate(&self) -> Result<(), String> {
        if self.ncols.checked_add(1) != Some(self.col_starts.len())
            || self.col_starts.first() != Some(&0)
            || self.col_starts.last() != Some(&self.elements.len())
            || self.row_indices.len() != self.elements.len()
            || self.col_starts.windows(2).any(|s| s[0] > s[1])
        {
            return Err("inconsistent CSC column pointers or array lengths".into());
        }
        for j in 0..self.ncols {
            let mut prev = None;
            for (i, value) in self.column(j) {
                if i >= self.nrows || prev.is_some_and(|p| p >= i) {
                    return Err(format!("invalid or unsorted row indices in column {j}"));
                }
                if !value.is_finite() || value == 0.0 {
                    return Err(format!("non-finite or explicit zero entry at ({i}, {j})"));
                }
                prev = Some(i);
            }
        }
        Ok(())
    }

    #[inline]
    pub fn column(&self, j: usize) -> impl ExactSizeIterator<Item = (usize, f64)> + '_ {
        let span = self.col_starts[j]..self.col_starts[j + 1];
        self.row_indices[span.clone()]
            .iter()
            .copied()
            .zip(self.elements[span].iter().copied())
    }

    #[inline]
    pub fn column_dot(&self, j: usize, vector: &[f64]) -> f64 {
        self.column(j).map(|(i, a)| vector[i] * a).sum()
    }

    /// Construct row-wise access for sparse pivot row products.
    pub fn transpose(&self) -> Self {
        let mut result = Self {
            nrows: self.ncols,
            ncols: self.nrows,
            col_starts: vec![0; self.nrows + 1],
            row_indices: vec![0; self.elements.len()],
            elements: vec![0.0; self.elements.len()],
        };
        for &i in &self.row_indices {
            result.col_starts[i + 1] += 1;
        }
        for i in 0..self.nrows {
            result.col_starts[i + 1] += result.col_starts[i];
        }
        let mut next = result.col_starts.clone();
        for j in 0..self.ncols {
            for (i, v) in self.column(j) {
                let k = next[i];
                result.row_indices[k] = j;
                result.elements[k] = v;
                next[i] += 1;
            }
        }
        result
    }
}

/// Minimize cᵀx + offset subject to Ax = b and x ≥ 0.
#[derive(Debug, Clone)]
pub struct LpModel {
    pub a: CscMatrix,
    pub b: Vec<f64>,
    pub c: Vec<f64>,
    pub offset: f64,
}

impl LpModel {
    pub fn new(a: CscMatrix, b: Vec<f64>, c: Vec<f64>) -> Result<Self, String> {
        let model = Self {
            a,
            b,
            c,
            offset: 0.0,
        };
        model.validate()?;
        Ok(model)
    }

    pub fn m(&self) -> usize {
        self.a.nrows
    }

    pub fn n(&self) -> usize {
        self.a.ncols
    }

    pub fn validate(&self) -> Result<(), String> {
        self.a.validate()?;
        if self.m() != self.b.len() || self.n() != self.c.len() {
            return Err("matrix dimensions disagree with b or c".into());
        }
        if !self.offset.is_finite() || self.b.iter().chain(&self.c).any(|v| !v.is_finite()) {
            return Err("non-finite objective or right-hand side".into());
        }
        Ok(())
    }
}

/// Sparse accumulator with O(1) random access and O(number touched) reset.
/// An index stays active after cancellation until `compress` or `clear`.
#[derive(Debug, Clone)]
pub struct IndexedVector {
    pub values: Vec<f64>,
    pub indices: Vec<usize>,
    active: Vec<bool>,
}

impl IndexedVector {
    pub fn new(n: usize) -> Self {
        Self {
            values: vec![0.0; n],
            indices: Vec::with_capacity(n),
            active: vec![false; n],
        }
    }

    /// Prepare a new phase, retaining capacity if its dimension shrinks.
    pub(crate) fn reset(&mut self, n: usize) -> &mut Self {
        self.clear();
        self.values.resize(n, 0.0);
        self.active.resize(n, false);
        self.indices.reserve(n);
        self
    }

    #[inline]
    pub fn clear(&mut self) {
        for &i in &self.indices {
            self.values[i] = 0.0;
            self.active[i] = false;
        }
        self.indices.clear();
    }

    /// Mark indices written directly by a kernel after a clear.
    pub fn sync(&mut self) {
        for &i in &self.indices {
            self.active[i] = true;
        }
    }

    #[inline]
    pub fn set(&mut self, i: usize, value: f64) {
        if !self.active[i] {
            self.active[i] = true;
            self.indices.push(i);
        }
        self.values[i] = value;
    }

    #[inline]
    pub fn add(&mut self, i: usize, value: f64) {
        self.set(i, self.values[i] + value);
    }

    pub fn compress(&mut self, tol: f64) {
        self.indices.retain(|&i| {
            if self.values[i].abs() <= tol {
                self.values[i] = 0.0;
                self.active[i] = false;
                false
            } else {
                true
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assemble_and_transpose() {
        let a = CscMatrix::from_triplets(
            3,
            4,
            [
                (2, 2, 1.0),
                (0, 1, 2.0),
                (2, 2, 3.0),
                (0, 1, -2.0),
                (0, 2, 7.0),
            ],
        )
        .unwrap();
        assert_eq!(a.col_starts, [0, 0, 0, 2, 2]);
        assert_eq!(a.row_indices, [0, 2]);
        assert_eq!(a.elements, [7.0, 4.0]);
        let at = a.transpose();
        assert_eq!(at.col_starts, [0, 1, 1, 2]);
        assert_eq!(at.row_indices, [2, 2]);
        at.validate().unwrap();
    }

    #[test]
    fn invalid_matrix() {
        assert!(CscMatrix::from_triplets(1, usize::MAX, []).is_err());
        assert!(CscMatrix::from_triplets(2, 2, [(0, 2, 1.0)]).is_err());
        assert!(CscMatrix::from_triplets(2, 2, [(1, 1, f64::NAN)]).is_err());
        let mut a = CscMatrix::from_triplets(1, 1, [(0, 0, 1.0)]).unwrap();
        a.col_starts[0] = 2;
        assert!(a.validate().is_err());
    }

    #[test]
    fn sparse_cancellation_and_reuse() {
        let mut v = IndexedVector::new(8);
        v.add(3, 5.0);
        v.add(3, -5.0);
        v.add(3, 2.0);
        v.add(6, -1e-14);
        v.compress(1e-12);
        assert_eq!(v.indices, [3]);
        assert_eq!(v.values[3], 2.0);
        v.clear();
        assert!(v.indices.is_empty());
        assert_eq!(v.values, [0.0; 8]);
    }
}
