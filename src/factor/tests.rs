use super::*;

fn identity(n: usize) -> CscMatrix {
    CscMatrix::from_triplets(n, n, (0..n).map(|i| (i, i, 1.0))).unwrap()
}

fn indexed(values: &[f64]) -> IndexedVector {
    let mut v = IndexedVector::new(values.len());
    for (i, &value) in values.iter().enumerate() {
        if value != 0.0 {
            v.set(i, value);
        }
    }
    v
}

/// Check both systems against the original columns, independently of the LU.
fn check_residuals(factor: &mut LpFactor, a: &CscMatrix, basis: &[usize], rhs: &[f64]) {
    for transpose in [false, true] {
        let mut v = indexed(rhs);
        let mut check = vec![0.0; a.nrows];
        if transpose {
            factor.btran(&mut v);
            for (k, &col) in basis.iter().enumerate() {
                check[k] = a.column_dot(col, &v.values);
            }
        } else {
            factor.ftran(&mut v);
            for (k, &col) in basis.iter().enumerate() {
                for (i, coeff) in a.column(col) {
                    check[i] += coeff * v.values[k];
                }
            }
        }
        for (actual, expected) in check.iter().zip(rhs) {
            assert!((actual - expected).abs() < 1e-10, "{actual} vs {expected}");
        }
        v.clear();
        assert!(v.values.iter().all(|&x| x == 0.0));
    }
}

#[test]
fn dfs_visits_only_reachable_columns() {
    // The five-node example from the manual, omitting L's unit diagonal.
    let l = CscMatrix::from_triplets(5, 5, [(2, 0, 2.0), (3, 1, 4.0), (4, 2, 5.0)]).unwrap();
    let mut work = Workspace::new(5);
    work.x[0] = 7.0;
    work.active.push(0);
    work.triangular_solve(&l, None);
    assert_eq!(work.postorder, [4, 2, 0]);
    assert_eq!(work.x, [7.0, 0.0, -14.0, 0.0, 70.0]);
    assert_eq!(work.active, [0, 2, 4]);
}

#[test]
fn dfs_resumes_after_shared_descendants_and_cancellation() {
    let graph = CscMatrix::from_triplets(
        8,
        8,
        [
            (2, 0, 1.0),
            (3, 0, 2.0),
            (3, 1, -1.0),
            (4, 1, 4.0),
            (4, 2, 3.0),
            (5, 2, 1.0),
            (4, 3, 2.0),
            (5, 3, 2.0),
            (5, 4, 3.0),
            (7, 6, 1.0),
        ],
    )
    .unwrap();
    let mut work = Workspace::new(8);
    work.x[..2].fill(1.0);
    work.active.extend([1, 0]);
    work.triangular_solve(&graph, None);
    assert_eq!(work.postorder, [5, 4, 3, 1, 2, 0]);
    assert_eq!(work.active, [0, 2, 1, 3, 4]);
    assert_eq!(work.x, [1.0, 1.0, -1.0, -1.0, 1.0, 0.0, 0.0, 0.0]);
    assert!(work.stack.is_empty() && !work.visited.contains(&true));
}

fn markowitz_example(x: f64) -> CscMatrix {
    // No singletons. The unique lowest-count entry can be made ineligible
    // without changing the sparsity pattern.
    let rows = [
        [x, 0., 1., 0., 0., 0., 0.],
        [1., 3., 1., 0., 1., 0., 1.],
        [0., 1., 3., 0., 0., 0., 0.],
        [0., 0., 1., 3., 1., 1., 0.],
        [0., 1., 0., 0., 3., 0., 0.],
        [0., 1., 0., 0., 1., 3., 0.],
        [1., 1., 0., 1., 0., 1., 3.],
    ];
    let entries = rows
        .into_iter()
        .enumerate()
        .flat_map(|(i, row)| row.into_iter().enumerate().map(move |(j, v)| (i, j, v)));
    CscMatrix::from_triplets(7, 7, entries).unwrap()
}

/// Compare the first pivot with every eligible entry in the original basis.
fn check_first_markowitz(a: &CscMatrix, factor: &LpFactor, threshold: f64) -> usize {
    let rows = a.transpose();
    let count = |i, j| (rows.column(i).len() - 1) * (a.column(j).len() - 1);
    let pivot = (factor.rows.fwd[0] as usize, factor.columns.fwd[0] as usize);
    let mut selected = None;
    let mut minimum = usize::MAX;
    for j in 0..a.ncols {
        let max_abs = a.column(j).map(|(_, v)| v.abs()).fold(0.0, f64::max);
        for (i, value) in a.column(j) {
            if value.abs() >= threshold * max_abs {
                minimum = minimum.min(count(i, j));
                if pivot == (i, j) {
                    selected = Some(count(i, j));
                }
            }
        }
    }
    assert_eq!(
        selected.expect("first pivot must pass the threshold"),
        minimum
    );
    minimum
}

#[test]
fn markowitz_finds_the_minimum_beyond_four_lines() {
    let a = markowitz_example(3.0);
    let factor = LpFactor::new(&a, &[0, 1, 2, 3, 4, 5, 6]).unwrap();
    assert_eq!(check_first_markowitz(&a, &factor, 0.1), 2);
}

#[test]
fn markowitz_filters_by_column_threshold_before_minimizing() {
    let a = markowitz_example(-0.1);
    for (threshold, expected) in [(0.1, 2), (0.5, 3)] {
        let factor = LpFactor::with_pivot_threshold(&a, &[0, 1, 2, 3, 4, 5, 6], threshold).unwrap();
        assert_eq!(check_first_markowitz(&a, &factor, threshold), expected);
    }
}

#[test]
fn random_sparse_and_dense_bases() {
    let mut seed = 619_u64;
    let mut random = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 32) as usize
    };
    for (n, stride) in [(0, 1), (1, 1), (12, 1), (40, 4), (100, 20)] {
        let mut entries = Vec::new();
        let mut basis: Vec<_> = (0..n).collect();
        for j in 0..n {
            basis.swap(j, random() % n);
            let mut diagonal = 1.0;
            for i in 0..n {
                if i != j && random() % stride == 0 {
                    let value = (random() % 31) as f64 - 15.0;
                    diagonal += value.abs();
                    entries.push((i, j, value));
                }
            }
            entries.push((j, j, diagonal));
        }
        let a = CscMatrix::from_triplets(n, n, entries).unwrap();
        let mut f = LpFactor::new(&a, &basis).unwrap();
        let rhs: Vec<_> = (0..n).map(|_| (random() % 41) as f64 - 20.0).collect();
        check_residuals(&mut f, &a, &basis, &rhs);
        for i in 0..n {
            let mut unit = vec![0.0; n];
            unit[i] = 1.0;
            check_residuals(&mut f, &a, &basis, &unit);
        }
    }
}

#[test]
fn permuted_lu_and_successive_column_exchanges() {
    let a = CscMatrix::from_triplets(
        4,
        6,
        [
            (0, 0, 2.0),
            (1, 0, 4.0),
            (2, 0, -2.0),
            (0, 1, 1.0),
            (1, 1, -6.0),
            (2, 1, 7.0),
            (0, 2, 1.0),
            (2, 2, 2.0),
            (3, 3, -3.0),
            (1, 3, -1.0),
            (3, 4, 1.0),
            (2, 4, -4.0),
            (0, 4, 8.0),
            (1, 5, 2.0),
            (3, 5, -1.0),
            (2, 5, 1.0),
        ],
    )
    .unwrap();
    let mut basis = [3, 2, 0, 1];
    let mut factor = LpFactor::new(&a, &basis).unwrap();
    assert!(!factor.rows.is_identity() || !factor.columns.is_identity());
    let rhs = [4.0, -2.0, 7.0, 0.0];
    check_residuals(&mut factor, &a, &basis, &rhs);
    for (row, entering) in [(1, 4), (3, 5), (1, 2)] {
        let mut d = IndexedVector::new(4);
        for (i, value) in a.column(entering) {
            d.set(i, value);
        }
        factor.ftran(&mut d);
        factor.update(row, &d).unwrap();
        basis[row] = entering;
        check_residuals(&mut factor, &a, &basis, &rhs);
        check_residuals(&mut factor, &a, &basis, &[0.0, 1.0, 0.0, 0.0]);
        check_residuals(&mut factor, &a, &basis, &[0.0; 4]);
    }
    let mut fresh = LpFactor::new(&a, &basis).unwrap();
    check_residuals(&mut fresh, &a, &basis, &rhs);
    assert!(fresh.etas.is_empty());
}

#[test]
fn eta_example_and_exact_cancellation() {
    let mut factor = LpFactor::new(&identity(3), &[0, 1, 2]).unwrap();
    let d = indexed(&[2.0, -4.0, 3.0]);
    factor.update(1, &d).unwrap();
    let mut rhs = indexed(&[10.0, 8.0, 12.0]);
    factor.ftran(&mut rhs);
    assert_eq!(rhs.values, [14.0, -2.0, 18.0]);
    let mut rhs = d;
    factor.ftran(&mut rhs);
    assert_eq!(rhs.indices, [1]);
    assert_eq!(rhs.values[1], 1.0);
    factor.btran(&mut rhs);
    assert_eq!(rhs.values, [0.0, -0.25, 0.0]);
}

#[test]
fn sparse_btran_uses_eta_order_for_a_dense_update() {
    let n = 256;
    let basis = (0..n).collect::<Vec<_>>();
    let mut factor = LpFactor::new(&identity(n), &basis).unwrap();
    let mut d = IndexedVector::new(n);
    for i in [0, 5, 2, 4].into_iter().chain(6..n) {
        d.set(i, 1.0);
    }
    d.set(3, 0.0);
    factor.update(0, &d).unwrap();
    assert!(factor.etas[0].lookup.is_some());

    // The unit term would be lost between the large terms in RHS order.
    let mut sparse = IndexedVector::new(n);
    for (i, value) in [(5, 1e16), (4, 1.0), (2, -1e16), (3, 2.0), (7, 0.0)] {
        sparse.set(i, value);
    }
    let mut dense = IndexedVector::new(n);
    for (i, &value) in sparse.values.iter().enumerate() {
        dense.set(i, value);
    }
    factor.btran(&mut sparse);
    factor.btran(&mut dense);
    assert_eq!(sparse.values[0], -1.0);
    assert_eq!(sparse.values, dense.values);
    assert!(factor.work.active.is_empty());
}

#[test]
fn dense_and_sparse_updates_share_storage_until_refactor() {
    let n = 256;
    let basis = (0..n).collect::<Vec<_>>();
    let mut factor = LpFactor::new(&identity(n), &basis).unwrap();
    let reserved = (factor.positions.capacity(), factor.off_diagonal.capacity());
    let mut column = vec![1.0; n];
    factor.update(0, &indexed(&column)).unwrap();
    let mut d = IndexedVector::new(n);
    d.set(0, 1.0);
    let mut sign = -1.0;
    while !factor.needs_refactor() {
        // The first ETA activates every row. Further updates alternately
        // cancel and restore half of the column, including within one FTRAN.
        for (i, x) in column.iter_mut().enumerate().take(n / 2 + 1).skip(1) {
            d.set(i, sign);
            *x += sign;
        }
        factor.update(0, &d).unwrap();
        sign = -sign;
        let mut unit = IndexedVector::new(n);
        unit.set(0, 1.0);
        factor.ftran(&mut unit);
        assert_eq!(unit.values[0], 1.0);
        assert_eq!(
            unit.indices.len(),
            column.iter().filter(|&&x| x != 0.0).count()
        );
        for (&actual, &stored) in unit.values.iter().zip(&column).skip(1) {
            assert_eq!(actual, -stored);
        }
    }
    assert!(factor.etas.first().unwrap().lookup.is_some());
    assert!(factor.etas.last().unwrap().lookup.is_none());
    assert_eq!(
        reserved,
        (factor.positions.capacity(), factor.off_diagonal.capacity())
    );
    let entries = (1..n)
        .map(|i| (i, i, 1.0))
        .chain(column.iter().enumerate().map(|(i, &x)| (i, 0, x)));
    let a = CscMatrix::from_triplets(n, n, entries).unwrap();
    let mut fresh = LpFactor::new(&a, &basis).unwrap();
    assert!(fresh.positions.is_empty() && !fresh.needs_refactor());
    let mut rhs = vec![0.0; n];
    rhs[1] = 2.0;
    rhs[n - 1] = -5.0;
    check_residuals(&mut factor, &a, &basis, &rhs);
    check_residuals(&mut fresh, &a, &basis, &rhs);
}

#[test]
fn rejects_singular_basis_and_invalid_updates() {
    let a = identity(3);
    for heading in [&[0, 0, 1][..], &[0, 1], &[3, 2, 1]] {
        assert!(LpFactor::new(&a, heading).is_err());
    }
    let mut f = LpFactor::new(&a, &[0, 1, 2]).unwrap();
    assert!(f.update(0, &indexed(&[0.0, 2.0, 1.0])).is_err());
    assert!(f.update(1, &indexed(&[1.0, 2.0, f64::NAN])).is_err());
    assert!(f.etas.is_empty() && f.off_diagonal.is_empty());
    check_residuals(&mut f, &a, &[0, 1, 2], &[1.0, 2.0, 3.0]);
}

#[test]
fn refactor_on_length_density_or_roundoff() {
    let new_factor = || LpFactor::new(&identity(3), &[0, 1, 2]).unwrap();
    let mut f = new_factor();
    let d = indexed(&[1.0, 0.0, 0.0]);
    for _ in 0..MAX_UPDATES {
        assert!(!f.needs_refactor());
        f.update(0, &d).unwrap();
    }
    assert!(f.needs_refactor());
    let mut f = new_factor();
    let dense = indexed(&[1.0, 1.0, 1.0]);
    for _ in 0..=f.fill_limit / 2 {
        f.update(0, &dense).unwrap();
    }
    assert!(f.etas.len() < MAX_UPDATES && f.needs_refactor());
    let mut f = new_factor();
    f.update(0, &indexed(&[1e-10, 1.0, 1.0])).unwrap();
    assert!(f.needs_refactor());
}
