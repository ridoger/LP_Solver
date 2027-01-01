//! Sparse basis solves. A fresh factorization satisfies P B₀ Q = L U,
//! and the current basis is B = B₀ E₁ … Eₖ. Only refactorization consults A.

use crate::data::{CscMatrix, IndexedVector};
use xingo_sparse::{Lu, LuFactor, LuOptions, Perm, TolScale};

#[cfg(test)]
mod tests;

const MAX_UPDATES: usize = 100;

/// Strictly triangular entries in both directions of the substitution graph.
/// The unit diagonal of L is implicit. The diagonal of U is stored separately.
struct Triangle {
    cols: CscMatrix,
    transpose: CscMatrix,
}

impl Triangle {
    fn extract(source: xingo_sparse::CscMatrix, mut diag: Option<&mut Vec<f64>>) -> Self {
        let n = source.n_rows;
        let mut cols = CscMatrix {
            nrows: n,
            ncols: n,
            col_starts: Vec::with_capacity(n + 1),
            row_indices: Vec::with_capacity(source.nnz()),
            elements: Vec::with_capacity(source.nnz()),
        };
        cols.col_starts.push(0);
        for span in source.col_ptr.windows(2) {
            let mut end = span[1];
            if let Some(d) = &mut diag {
                // The last entry of each exported U column is its pivot.
                end -= 1;
                d.push(source.val[end]);
            }
            cols.row_indices
                .extend(source.row_idx[span[0]..end].iter().map(|&i| i as usize));
            cols.elements.extend_from_slice(&source.val[span[0]..end]);
            cols.col_starts.push(cols.elements.len());
        }
        Self {
            transpose: cols.transpose(),
            cols,
        }
    }
}

/// Gilbert–Peierls workspace, reused across both directions and both triangles.
/// Between calls, x and visited are zero everywhere, including inactive rows.
struct Workspace {
    x: Vec<f64>,
    active: Vec<usize>,
    visited: Vec<bool>,
    stack: Vec<(usize, usize)>,
    postorder: Vec<usize>,
}

impl Workspace {
    fn new(n: usize) -> Self {
        Self {
            x: vec![0.0; n],
            active: Vec::with_capacity(n),
            visited: vec![false; n],
            stack: Vec::with_capacity(n),
            postorder: Vec::with_capacity(n),
        }
    }

    /// Iterative DFS avoids a call stack proportional to the length of a chain.
    fn reach(&mut self, graph: &CscMatrix) {
        self.postorder.clear();
        for &root in &self.active {
            if self.visited[root] {
                continue;
            }
            self.visited[root] = true;
            let mut node = root;
            let mut start = graph.col_starts[root];
            // Scan a column contiguously. Save a cursor only on descent,
            // so edges to visited nodes never touch the stack.
            'visit: loop {
                let rows = &graph.row_indices[start..graph.col_starts[node + 1]];
                for (k, &i) in rows.iter().enumerate() {
                    if !self.visited[i] {
                        self.stack.push((node, start + k + 1));
                        self.visited[i] = true;
                        node = i;
                        start = graph.col_starts[i];
                        continue 'visit;
                    }
                }
                self.postorder.push(node);
                let Some(parent) = self.stack.pop() else {
                    break;
                };
                (node, start) = parent;
            }
        }
    }

    /// Scatter along the edges of a column only after all its predecessors.
    fn triangular_solve(&mut self, graph: &CscMatrix, diagonal: Option<&[f64]>) {
        if graph.elements.is_empty() {
            if let Some(d) = diagonal {
                for &i in &self.active {
                    self.x[i] /= d[i];
                }
            }
            return;
        }
        self.reach(graph);
        self.active.clear();
        for &j in self.postorder.iter().rev() {
            self.visited[j] = false;
            if self.x[j] == 0.0 {
                continue;
            }
            if let Some(d) = diagonal {
                self.x[j] /= d[j];
            }
            let y = self.x[j];
            for (i, a) in graph.column(j) {
                self.x[i] -= a * y;
            }
            self.active.push(j);
        }
    }

    fn gather(&mut self, v: &mut IndexedVector, perm: &Perm) {
        for &i in &v.indices {
            if v.values[i] != 0.0 {
                let j = perm.inv[i] as usize;
                self.active.push(j);
                self.x[j] = v.values[i];
            }
        }
        v.clear();
    }

    fn scatter(&mut self, v: &mut IndexedVector, perm: &Perm) {
        for &i in &self.active {
            v.set(perm.fwd[i] as usize, self.x[i]);
            self.x[i] = 0.0;
        }
        self.active.clear();
    }
}

/// One column of an eta matrix. The off-diagonal entries of all updates
/// occupy a single buffer, so appending an update avoids a per-pivot allocation.
struct Eta {
    row: usize,
    pivot: f64,
    entries: std::ops::Range<usize>,
    // Optional row-to-entry map for sparse right-hand sides in BTRAN.
    lookup: Option<usize>,
}

pub struct LpFactor {
    lower: Triangle,
    upper: Triangle,
    diagonal: Vec<f64>,
    rows: Perm,
    columns: Perm,
    work: Workspace,
    etas: Vec<Eta>,
    off_diagonal: Vec<(usize, f64)>,
    positions: Vec<u32>,
    fill_limit: usize,
    roundoff: f64,
}

/// Copy the selected columns in basis order. Inspection and storage are
/// proportional to the basis, even when A has many more columns than rows.
fn basis_matrix(a: &CscMatrix, basis: &[usize]) -> Result<xingo_sparse::CscMatrix, String> {
    let n = basis.len();
    if n != a.nrows || n > u32::MAX as usize {
        return Err("invalid basis dimension".into());
    }
    let mut b = xingo_sparse::CscMatrix::new(n, n);
    for (k, &j) in basis.iter().enumerate() {
        if j >= a.ncols || j + 1 >= a.col_starts.len() {
            return Err(format!("invalid basis column {j}"));
        }
        let start = a.col_starts[j];
        let end = a.col_starts[j + 1];
        if start >= end || end > a.row_indices.len() || end > a.elements.len() {
            return Err(format!("empty or invalid basis column {j}"));
        }
        for (i, value) in a.column(j) {
            if i >= n {
                return Err(format!("invalid basis row {i}"));
            }
            b.row_idx.push(i as u32);
            b.val.push(value);
        }
        b.col_ptr[k + 1] = b.val.len();
    }
    b.check_invariants().map_err(|e| e.to_string())?;
    Ok(b)
}

impl LpFactor {
    /// Factor A[:, basis] from scratch, dropping any earlier update history.
    pub fn new(a: &CscMatrix, basis: &[usize]) -> Result<Self, String> {
        Self::with_pivot_threshold(a, basis, 0.1)
    }

    /// Tighten Markowitz eligibility on a retry after inaccurate basis solves.
    pub(crate) fn with_pivot_threshold(
        a: &CscMatrix,
        basis: &[usize],
        threshold: f64,
    ) -> Result<Self, String> {
        let n = basis.len();
        let mut lu = Lu::<f64>::new(LuOptions {
            // Remove the four-line search cap. Markowitz can still stop
            // when its lower bound rules out any smaller eligible count.
            search_limit: usize::MAX,
            rel_pivot_tol: threshold,
            abs_pivot_tol: 1e-14,
            tol_scale: TolScale::Column,
            drop_tol: 0.0,
            ..Default::default()
        });
        lu.factorize(&basis_matrix(a, basis)?)
            .map_err(|e| format!("basis factorization failed: {e}"))?;
        let factors = lu.triangular_factors().ok_or("no triangular factors")?;
        let mut diagonal = Vec::with_capacity(n);
        let lower = Triangle::extract(factors.l, None);
        let upper = Triangle::extract(factors.u, Some(&mut diagonal));
        let fill = lower.cols.elements.len() + upper.cols.elements.len() + n;
        // Permit more updates for expensive factorizations. Reserve room for
        // one last full column crossing the threshold between two iterations.
        let fill_limit = (4 * fill).clamp(16 * n, 64 * n);
        Ok(Self {
            lower,
            upper,
            diagonal,
            rows: factors.row_perm,
            columns: factors.col_perm,
            work: Workspace::new(n),
            etas: Vec::with_capacity(MAX_UPDATES),
            off_diagonal: Vec::with_capacity(fill_limit + n),
            // Bound the optional index to one u32 per reserved ETA entry.
            positions: Vec::with_capacity(fill_limit + n),
            fill_limit,
            roundoff: 0.0,
        })
    }

    /// Solve B x = v in place. Apply each E⁻¹ in chronological order.
    pub fn ftran(&mut self, v: &mut IndexedVector) {
        self.work.gather(v, &self.rows);
        self.work.triangular_solve(&self.lower.cols, None);
        self.work
            .triangular_solve(&self.upper.cols, Some(&self.diagonal));
        self.work.scatter(v, &self.columns);
        for eta in &self.etas {
            if v.values[eta.row] == 0.0 {
                continue;
            }
            let pivot = v.values[eta.row] / eta.pivot;
            v.values[eta.row] = pivot;
            let entries = &self.off_diagonal[eta.entries.clone()];
            if v.indices.len() == v.values.len() {
                // All indices stay active until the final compression, even
                // if an intermediate update cancels a value exactly.
                for &(i, d) in entries {
                    v.values[i] -= d * pivot;
                }
            } else {
                for &(i, d) in entries {
                    v.add(i, -d * pivot);
                }
            }
        }
        if !self.etas.is_empty() {
            v.compress(0.0);
        }
    }

    /// Solve Bᵀ x = v in place. First unwind E⁻ᵀ in reverse order.
    pub fn btran(&mut self, v: &mut IndexedVector) {
        for eta in self.etas.iter().rev() {
            let mut value = v.values[eta.row];
            let entries = &self.off_diagonal[eta.entries.clone()];
            // When the RHS is much smaller than the column, look up just
            // its entries. Restore ETA order to preserve floating-point sums.
            if let Some(offset) = eta.lookup.filter(|_| 12 * v.indices.len() < entries.len()) {
                let order = &mut self.work.active;
                for &i in &v.indices {
                    let k = self.positions[offset + i];
                    if k != u32::MAX {
                        order.push(k as usize);
                    }
                }
                order.sort_unstable();
                for &k in order.iter() {
                    let (i, d) = entries[k];
                    value -= d * v.values[i];
                }
                order.clear();
            } else {
                for &(i, d) in entries {
                    value -= d * v.values[i];
                }
            }
            if value != 0.0 || v.values[eta.row] != 0.0 {
                v.set(eta.row, value / eta.pivot);
            }
        }
        self.work.gather(v, &self.columns);
        self.work
            .triangular_solve(&self.upper.transpose, Some(&self.diagonal));
        self.work.triangular_solve(&self.lower.transpose, None);
        self.work.scatter(v, &self.rows);
    }

    /// Replace basis column `row`, given d = B⁻¹ a_entering before the pivot.
    /// An invalid update leaves the factorization unchanged.
    pub fn update(&mut self, row: usize, d: &IndexedVector) -> Result<(), String> {
        if d.values.len() != self.diagonal.len() || row >= d.values.len() {
            return Err("invalid basis update dimensions".into());
        }
        let pivot = d.values[row];
        if pivot == 0.0 || !pivot.is_finite() {
            return Err("zero or non-finite eta pivot".into());
        }
        let start = self.off_diagonal.len();
        let mut norm = 1.0;
        for &i in &d.indices {
            let value = d.values[i];
            if !value.is_finite() {
                self.off_diagonal.truncate(start);
                return Err("non-finite eta coefficient".into());
            }
            if i != row && value != 0.0 {
                self.off_diagonal.push((i, value));
                norm += value.abs();
            }
        }
        // Index only long, dense columns. Once the reserved space is full,
        // subsequent updates keep using the ordinary sparse list.
        let n = self.diagonal.len();
        let entries = &self.off_diagonal[start..];
        let offset = self.positions.len();
        let lookup = if n >= 256
            && entries.len() >= n.div_ceil(2)
            && offset + n <= self.positions.capacity()
        {
            self.positions.resize(offset + n, u32::MAX);
            for (k, &(i, _)) in entries.iter().enumerate() {
                self.positions[offset + i] = k as u32;
            }
            Some(offset)
        } else {
            None
        };
        self.etas.push(Eta {
            row,
            pivot,
            entries: start..self.off_diagonal.len(),
            lookup,
        });
        // First-order estimate, weighted by the 1-norm of the changed
        // column of E⁻¹. Small pivots can exhaust the budget in one step.
        self.roundoff += f64::EPSILON * (norm / pivot.abs()).max(1.0);
        Ok(())
    }

    /// The caller rebuilds from the new basis heading and resets DSE weights.
    pub fn needs_refactor(&self) -> bool {
        self.etas.len() >= MAX_UPDATES
            || self.off_diagonal.len() > self.fill_limit
            || self.roundoff > 1e-8
    }
}
