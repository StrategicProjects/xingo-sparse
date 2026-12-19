//! Tests of Chapter 5: dense oracles, generators of simplex-like bases and
//! the property tests of tasks P1.1, P1.2 and L1.3 (step L5′, Algorithm R).

use proptest::prelude::*;

use crate::real::{approx_eq, is_exact_zero, le, lt};
use crate::{
    Col, ColumnRef, CscMatrix, KktSolver, Lu, LuError, LuFactor, LuOptions, PreOrder,
    RefactorReason, Row, Sign, SparseVec, TolScale, UpdateOutcome,
};

/// The factor of these tests: `f64`, Forrest–Tomlin.
type LuF64 = Lu<f64>;

/// Factorizes the basis `basis` of `a` (the first edition's
/// `Factor::factorize(&basis, &a)`).
fn fz(f: &mut LuF64, basis: &[ColumnRef], a: &CscMatrix) -> Result<(), LuError> {
    f.factorize(&(basis, a))
}

// ---------------------------------------------------------------------------
// Dense oracle (Gaussian elimination with partial pivoting).
// ---------------------------------------------------------------------------

type Dense = Vec<Vec<f64>>;

/// `B` as a dense row-major matrix.
fn dense_basis(basis: &[ColumnRef], a: &CscMatrix) -> Dense {
    let m = basis.len();
    let mut b = vec![vec![0.0; m]; m];
    for (k, c) in basis.iter().enumerate() {
        c.for_each_entry(a, |i, v| b[i as usize][k] += v);
    }
    b
}

fn transpose(b: &Dense) -> Dense {
    let m = b.len();
    (0..m).map(|j| (0..m).map(|i| b[i][j]).collect()).collect()
}

/// Solves `B x = rhs` by Gaussian elimination with partial pivoting; `None`
/// if a pivot is below `1e-9 · max |b_ij|`.
fn dense_solve(b: &Dense, rhs: &[f64]) -> Option<Vec<f64>> {
    let m = b.len();
    let mut a: Dense = b.clone();
    let mut x = rhs.to_vec();
    let scale = a
        .iter()
        .flatten()
        .fold(0.0_f64, |g, v| g.max(v.abs()))
        .max(1.0);
    for k in 0..m {
        let piv = (k..m).max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))?;
        if le(a[piv][k].abs(), 1e-9 * scale, 0.0) {
            return None;
        }
        a.swap(k, piv);
        x.swap(k, piv);
        let row_k = a[k].clone();
        for i in k + 1..m {
            let f = a[i][k] / row_k[k];
            if is_exact_zero(f) {
                continue;
            }
            for (a_ij, a_kj) in a[i][k..].iter_mut().zip(&row_k[k..]) {
                *a_ij -= f * a_kj;
            }
            x[i] -= f * x[k];
        }
    }
    for k in (0..m).rev() {
        let s: f64 = (k + 1..m).map(|j| a[k][j] * x[j]).sum();
        x[k] = (x[k] - s) / a[k][k];
    }
    Some(x)
}

/// `B⁻¹` by Gauss–Jordan elimination with partial pivoting (`None` if a
/// pivot is below `1e-12 · max |b_ij|`).
fn dense_inverse(b: &Dense) -> Option<Dense> {
    let m = b.len();
    let mut a: Dense = b.clone();
    let mut inv: Dense = (0..m)
        .map(|i| (0..m).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
        .collect();
    let scale = a
        .iter()
        .flatten()
        .fold(0.0_f64, |g, v| g.max(v.abs()))
        .max(1.0);
    for k in 0..m {
        let piv = (k..m).max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))?;
        if le(a[piv][k].abs(), 1e-12 * scale, 0.0) {
            return None;
        }
        a.swap(k, piv);
        inv.swap(k, piv);
        let d = a[k][k];
        for j in 0..m {
            a[k][j] /= d;
            inv[k][j] /= d;
        }
        let (row_a, row_i) = (a[k].clone(), inv[k].clone());
        for i in (0..m).filter(|&i| i != k) {
            let f = a[i][k];
            if is_exact_zero(f) {
                continue;
            }
            for j in 0..m {
                a[i][j] -= f * row_a[j];
                inv[i][j] -= f * row_i[j];
            }
        }
    }
    Some(inv)
}

/// Skeel's condition numbers of `B` for the solves with `B` and with `Bᵀ`:
/// `max(‖ |B⁻¹| |B| ‖∞, ‖ |B| |B⁻¹| ‖₁)`, the factor by which a
/// perturbation of the rounding order of the same elimination can move
/// the solution, relative to `m ε` (Higham 2002, §7.2 and Thm. 8.5).
fn skeel_condition(b: &Dense) -> f64 {
    let m = b.len();
    let Some(inv) = dense_inverse(b) else {
        return f64::INFINITY;
    };
    let abs = |d: &Dense| -> Dense {
        d.iter()
            .map(|r| r.iter().map(|v| v.abs()).collect())
            .collect()
    };
    let (ai, ab) = (abs(&inv), abs(b));
    let left = mat_mul(&ai, &ab); // |B⁻¹| |B|: rows for the ∞-norm
    let right = mat_mul(&ab, &ai); // |B| |B⁻¹|: columns for the 1-norm
    let norm_inf = left
        .iter()
        .map(|r| r.iter().sum::<f64>())
        .fold(0.0, f64::max);
    let norm_one = (0..m)
        .map(|j| (0..m).map(|i| right[i][j]).sum::<f64>())
        .fold(0.0, f64::max);
    norm_inf.max(norm_one).max(1.0)
}

/// Number of proptest cases: `default`, or `PROPTEST_CASES` when set (for
/// long stress runs).
fn cases(default: u32) -> u32 {
    std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn count(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap())
}

fn inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |g, x| g.max(x.abs()))
}

/// Normwise backward error `‖B x − b‖∞ / ((‖B‖∞ ‖x‖∞ + ‖b‖∞) m)`,
/// independent of the conditioning of `B`.
fn backward_err(b: &Dense, x: &[f64], rhs: &[f64]) -> f64 {
    let r: Vec<f64> = b
        .iter()
        .zip(rhs)
        .map(|(row, &bi)| row.iter().zip(x).map(|(a, xi)| a * xi).sum::<f64>() - bi)
        .collect();
    let norm_b = b
        .iter()
        .map(|row| row.iter().map(|v| v.abs()).sum::<f64>())
        .fold(0.0, f64::max);
    inf_norm(&r) / ((norm_b * inf_norm(x) + inf_norm(rhs)).max(1.0) * count(b.len().max(1)))
}

/// `‖x − y‖∞ / max(1, ‖y‖∞)`.
fn rel_err(x: &[f64], y: &[f64]) -> f64 {
    let d: Vec<f64> = x.iter().zip(y).map(|(a, b)| a - b).collect();
    inf_norm(&d) / inf_norm(y).max(1.0)
}

fn ftran_vec(f: &mut LuF64, b: &[f64]) -> Vec<f64> {
    let mut v = SparseVec::from_dense(b);
    f.ftran(&mut v);
    assert!(v.check_invariants().is_ok());
    v.values().to_vec()
}

fn btran_vec(f: &mut LuF64, c: &[f64]) -> Vec<f64> {
    let mut v = SparseVec::from_dense(c);
    f.btran(&mut v);
    v.values().to_vec()
}

/// Dense `L` and `U` in step order, and `P B Q`, from the stored factors.
fn dense_lu(f: &LuF64, b: &Dense) -> (Dense, Dense, Dense) {
    let f = &f.factors;
    let m = f.m;
    let mut l = vec![vec![0.0; m]; m];
    let mut u = vec![vec![0.0; m]; m];
    for (s, row) in l.iter_mut().enumerate() {
        row[s] = 1.0;
    }
    for (e, &p) in f.l_pivot.iter().enumerate() {
        let s = f.row_step[p as usize];
        for q in f.l_start[e]..f.l_start[e + 1] {
            l[f.row_step[f.l_index[q] as usize]][s] = f.l_value[q];
        }
    }
    for i in 0..m {
        let s = f.row_step[i];
        u[s][s] = f.diag[i];
        let (idx, val) = f.u_rows.line(i);
        for (&j, &v) in idx.iter().zip(val) {
            u[s][f.col_step[j as usize]] = v;
        }
    }
    let pbq: Dense = (0..m)
        .map(|s| {
            (0..m)
                .map(|t| b[f.step_row[s] as usize][f.step_col[t] as usize])
                .collect()
        })
        .collect();
    (l, u, pbq)
}

fn mat_mul(a: &Dense, b: &Dense) -> Dense {
    let m = a.len();
    (0..m)
        .map(|i| {
            (0..m)
                .map(|j| (0..m).map(|k| a[i][k] * b[k][j]).sum())
                .collect()
        })
        .collect()
}

/// Max-norm of `L U − P B Q` relative to `max(1, max |b_ij|, max |u_ij|)`,
/// divided by `m` — the backward error of Gaussian elimination is bounded
/// by a small multiple of `m ε` times the size of the factors (Higham 2002,
/// Thm. 9.3), so this should be a modest multiple of `ε`.
fn lu_residual(f: &LuF64, b: &Dense) -> f64 {
    let (l, u, pbq) = dense_lu(f, b);
    let lu = mat_mul(&l, &u);
    let scale = b
        .iter()
        .flatten()
        .fold(1.0_f64, |g, v| g.max(v.abs()))
        .max(f.stats().max_u)
        * count(f.m().max(1));
    lu.iter()
        .flatten()
        .zip(pbq.iter().flatten())
        .fold(0.0_f64, |g, (x, y)| g.max((x - y).abs()))
        / scale
}

// ---------------------------------------------------------------------------
// Generators of simplex-like bases.
// ---------------------------------------------------------------------------

/// xorshift64* — the proptest seed drives a deterministic generator.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        usize::try_from(self.next() % (n as u64)).unwrap()
    }
    /// `true` with probability `num / den`.
    fn chance(&mut self, num: usize, den: usize) -> bool {
        self.below(den) < num
    }
    /// A nonzero integer in `[-k, k]`.
    fn nonzero(&mut self, k: i32) -> f64 {
        let k = usize::try_from(k).unwrap();
        let v = i32::try_from(self.below(k) + 1).unwrap();
        f64::from(if self.chance(1, 2) { v } else { -v })
    }
    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i + 1);
            v.swap(i, j);
        }
    }
    fn dense_ints(&mut self, m: usize) -> Vec<f64> {
        (0..m)
            .map(|_| {
                if self.chance(1, 4) {
                    0.0
                } else {
                    self.nonzero(5)
                }
            })
            .collect()
    }
}

/// Shape of a generated basis.
#[derive(Clone, Copy, Debug)]
struct Shape {
    /// Probability (in percent) of an entry below the (permuted) diagonal.
    lower: usize,
    /// Probability (in percent) of an entry above it.
    upper: usize,
    /// Percentage of logical columns.
    logical: usize,
    /// Diagonal dominance (well-conditioned) or not (triangular tests).
    dominant: bool,
}

/// A basis `B = P M Qᵀ` mixing logicals and structurals, plus `extra`
/// additional sparse structural columns for the update tests. Logical
/// columns sit on rows `S`; the structural block on the other rows is
/// diagonally dominant by rows and columns when `shape.dominant`, so `B`
/// is block triangular with well-conditioned blocks, as simplex bases are.
fn gen_basis(rng: &mut Rng, m: usize, shape: Shape, extra: usize) -> (CscMatrix, Vec<ColumnRef>) {
    let mut rows: Vec<usize> = (0..m).collect();
    rng.shuffle(&mut rows);
    let n_log = m * shape.logical / 100;
    let (log_rows, str_rows) = rows.split_at(n_log);
    let s = str_rows.len();
    // Structural column c has its diagonal at row str_rows[c].
    let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); s];
    let mut row_sum = vec![0.0_f64; m];
    for (c, col) in cols.iter_mut().enumerate() {
        for (r, &i) in str_rows.iter().enumerate() {
            let pct = if r > c { shape.lower } else { shape.upper };
            if r != c && rng.chance(pct, 100) {
                let v = rng.nonzero(3);
                col.push((i, v));
                row_sum[i] += v.abs();
            }
        }
        for &i in log_rows {
            if rng.chance(shape.lower, 100) {
                col.push((i, rng.nonzero(3)));
            }
        }
    }
    for (c, col) in cols.iter_mut().enumerate() {
        let i = str_rows[c];
        let col_sum: f64 = col
            .iter()
            .filter(|(r, _)| !log_rows.contains(r))
            .map(|(_, v)| v.abs())
            .sum();
        let d = if shape.dominant {
            1.0 + row_sum[i].max(col_sum) + rng.nonzero(2).abs()
        } else {
            rng.nonzero(4)
        };
        col.push((i, if rng.chance(1, 2) { d } else { -d }));
    }
    // Extra columns: sparse integers with one larger entry.
    for _ in 0..extra {
        let mut col = Vec::new();
        let big = rng.below(m);
        for i in 0..m {
            if i == big {
                col.push((i, rng.nonzero(3) * 4.0));
            } else if rng.chance(15, 100) {
                col.push((i, rng.nonzero(2)));
            }
        }
        cols.push(col);
    }
    let triplets: Vec<(Row, Col, f64)> = cols
        .iter()
        .enumerate()
        .flat_map(|(j, col)| {
            col.iter()
                .map(move |&(i, v)| (Row::from_usize(i), Col::from_usize(j), v))
        })
        .collect();
    let a = CscMatrix::from_triplets(m, cols.len(), &triplets).unwrap();
    let mut basis: Vec<ColumnRef> = (0..s)
        .map(|j| ColumnRef::Structural(Col::from_usize(j)))
        .collect();
    for &i in log_rows {
        let sign = if rng.chance(1, 2) {
            Sign::Plus
        } else {
            Sign::Minus
        };
        basis.push(ColumnRef::Logical(Row::from_usize(i), sign));
    }
    rng.shuffle(&mut basis);
    (a, basis)
}

const SPARSE: Shape = Shape {
    lower: 25,
    upper: 25,
    logical: 30,
    dominant: true,
};
const DENSE: Shape = Shape {
    lower: 70,
    upper: 70,
    logical: 0,
    dominant: true,
};
const QUASI_TRIANGULAR: Shape = Shape {
    lower: 30,
    upper: 4,
    logical: 40,
    dominant: true,
};
const SLACK: Shape = Shape {
    lower: 0,
    upper: 0,
    logical: 100,
    dominant: true,
};
const TRIANGULAR: Shape = Shape {
    lower: 40,
    upper: 0,
    logical: 20,
    dominant: false,
};

fn shape_of(k: usize) -> Shape {
    [SPARSE, DENSE, QUASI_TRIANGULAR, SLACK][k % 4]
}

fn factor_ok(basis: &[ColumnRef], a: &CscMatrix) -> LuF64 {
    let mut f = LuF64::default();
    fz(&mut f, basis, a).unwrap();
    assert!(f.check_invariants().is_ok(), "{:?}", f.check_invariants());
    f
}

// ---------------------------------------------------------------------------
// P1.1 — factorization and solves.
// ---------------------------------------------------------------------------

#[test]
fn ex_5_1_slack_basis_is_free() {
    let m = 6;
    let a = CscMatrix::zeros(m, 0);
    let basis: Vec<ColumnRef> = (0..m)
        .map(|i| {
            let sign = if i % 2 == 0 { Sign::Plus } else { Sign::Minus };
            ColumnRef::Logical(Row::from_usize((i + 2) % m), sign)
        })
        .collect();
    let mut f = factor_ok(&basis, &a);
    let s = f.stats();
    assert_eq!(
        (s.nnz_l, s.nnz_u, s.markowitz_pivots, s.col_singletons),
        (0, m, 0, m)
    );
    assert!(approx_eq(s.growth, 1.0, 0.0));
    let b: Vec<f64> = (0..m)
        .map(|i| f64::from(u32::try_from(i).unwrap()) + 1.0)
        .collect();
    let x = ftran_vec(&mut f, &b);
    for (k, c) in basis.iter().enumerate() {
        let ColumnRef::Logical(i, sign) = *c else {
            unreachable!()
        };
        assert!(approx_eq(x[k], sign.value() * b[i.index()], 0.0));
    }
}

#[test]
fn ex_5_2_small_bump_by_hand() {
    // B = [[4, 1, 0], [1, 4, 1], [0, 1, 4]]: no singletons, a 3×3 bump.
    let t = [
        (0, 0, 4.0),
        (1, 0, 1.0),
        (0, 1, 1.0),
        (1, 1, 4.0),
        (2, 1, 1.0),
        (1, 2, 1.0),
        (2, 2, 4.0),
    ]
    .map(|(i, j, v)| (Row(i), Col(j), v));
    let a = CscMatrix::from_triplets(3, 3, &t).unwrap();
    let basis = [0, 1, 2].map(|j| ColumnRef::Structural(Col(j)));
    let mut f = factor_ok(&basis, &a);
    assert_eq!(f.stats().markowitz_pivots, 3);
    let b = dense_basis(&basis, &a);
    assert!(lu_residual(&f, &b) < 1e-15);
    let x = ftran_vec(&mut f, &[5.0, 6.0, 5.0]);
    for v in x {
        assert!(approx_eq(v, 1.0, 1e-14));
    }
}

#[test]
fn input_errors_are_reported() {
    let a = CscMatrix::zeros(2, 1);
    let mut f = LuF64::default();
    let e = fz(&mut f, &[ColumnRef::Structural(Col(0))], &a);
    assert!(matches!(e, Err(LuError::Structure(_))));
    let e = fz(
        &mut f,
        &[ColumnRef::Structural(Col(5)), ColumnRef::Structural(Col(0))],
        &a,
    );
    assert!(matches!(e, Err(LuError::Structure(_))));
    let e = fz(
        &mut f,
        &[
            ColumnRef::Logical(Row(2), Sign::Plus),
            ColumnRef::Structural(Col(0)),
        ],
        &a,
    );
    assert!(matches!(e, Err(LuError::Structure(_))));
    assert!(!f.is_valid());
    assert_eq!(f.update(0, 1.0), Err(LuError::NotFactorized));
    // m = 0 is a valid (empty) basis.
    fz(&mut f, &[], &CscMatrix::zeros(0, 0)).unwrap();
    assert!(f.is_valid());
}

/// Checks that `rows` repair the singular basis (invariant E1).
fn assert_repairable(basis: &[ColumnRef], a: &CscMatrix, e: &LuError, expected_def: usize) {
    let LuError::Singular {
        rank_deficiency,
        cols,
        rows,
    } = e
    else {
        panic!("expected Singular, got {e:?}");
    };
    assert_eq!(*rank_deficiency, expected_def);
    assert_eq!((cols.len(), rows.len()), (expected_def, expected_def));
    let mut repaired = basis.to_vec();
    for (&k, &i) in cols.iter().zip(rows) {
        repaired[k] = ColumnRef::Logical(i, Sign::Plus);
    }
    let f = factor_ok(&repaired, a);
    let b = dense_basis(&repaired, a);
    assert!(lu_residual(&f, &b) < 1e-15);
}

#[test]
fn ex_5_3_singular_bases_are_diagnosed() {
    let mut rng = Rng::new(7);
    let (a, basis) = gen_basis(&mut rng, 12, SPARSE, 0);
    let structural: Vec<usize> = (0..12)
        .filter(|&k| matches!(basis[k], ColumnRef::Structural(_)))
        .collect();
    let mut f = LuF64::default();

    // Duplicate column.
    let mut dup = basis.clone();
    dup[structural[0]] = dup[structural[1]];
    let e = fz(&mut f, &dup, &a).unwrap_err();
    assert_repairable(&dup, &a, &e, 1);

    // Empty column and zero row: B with a structurally zero column.
    let t = [(Row(0), Col(0), 1.0), (Row(1), Col(0), 2.0)];
    let z = CscMatrix::from_triplets(3, 2, &t).unwrap();
    let zb = [
        ColumnRef::Structural(Col(0)),
        ColumnRef::Structural(Col(1)),
        ColumnRef::Logical(Row(0), Sign::Minus),
    ];
    let e = fz(&mut f, &zb, &z).unwrap_err();
    assert_repairable(&zb, &z, &e, 1);

    // Two dependent combinations: b_k = Σ of two others, twice.
    let b = dense_basis(&basis, &a);
    let n = a.n_cols();
    let mut trip: Vec<(Row, Col, f64)> = Vec::new();
    for j in 0..n {
        let (rs, vs) = a.col(Col::from_usize(j));
        trip.extend(
            rs.iter()
                .zip(vs)
                .map(|(&i, &v)| (Row(i), Col::from_usize(j), v)),
        );
    }
    let (k0, k1, k2, k3) = (structural[0], structural[1], structural[2], structural[3]);
    for (extra, (x, y)) in [(k0, k1), (k2, k3)].into_iter().enumerate() {
        for (i, b_i) in b.iter().enumerate() {
            let v = b_i[x] + 2.0 * b_i[y];
            if !is_exact_zero(v) {
                trip.push((Row::from_usize(i), Col::from_usize(n + extra), v));
            }
        }
    }
    let a2 = CscMatrix::from_triplets(12, n + 2, &trip).unwrap();
    let mut dep = basis.clone();
    dep[structural[4]] = ColumnRef::Structural(Col::from_usize(n));
    dep[structural[5]] = ColumnRef::Structural(Col::from_usize(n + 1));
    let e = fz(&mut f, &dep, &a2).unwrap_err();
    assert_repairable(&dep, &a2, &e, 2);
    assert!(!f.is_valid());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(cases(96)))]

    /// P1.1: `L·U = P·B·Q` on random sparse, dense, quasi-triangular and
    /// slack bases; no growth above the threshold on these well-conditioned
    /// bases; FTRAN/BTRAN agree with the dense oracle.
    #[test]
    fn lu_equals_pbq_and_solves_match_oracle(m in 1_usize..40, kind in 0_usize..4, seed in any::<u64>()) {
        let mut rng = Rng::new(seed);
        let (a, basis) = gen_basis(&mut rng, m, shape_of(kind), 0);
        let mut f = factor_ok(&basis, &a);
        let b = dense_basis(&basis, &a);
        prop_assert!(lu_residual(&f, &b) < 1e-15, "residual {}", lu_residual(&f, &b));
        let s = *f.stats();
        prop_assert!(!s.growth_exceeded && s.growth < 1e6, "growth {}", s.growth);
        prop_assert_eq!(s.col_singletons + s.row_singletons + s.markowitz_pivots, m);
        prop_assert_eq!(s.fill_in, (s.nnz_l + s.nnz_u).saturating_sub(s.nnz_basis));

        let rhs = rng.dense_ints(m);
        let x = ftran_vec(&mut f, &rhs);
        let x_ref = dense_solve(&b, &rhs).unwrap();
        prop_assert!(rel_err(&x, &x_ref) < 1e-9, "ftran error {}", rel_err(&x, &x_ref));
        let tol_bw = 1e-14 * s.growth.max(1.0);
        prop_assert!(backward_err(&b, &x, &rhs) < tol_bw, "ftran residual {}", backward_err(&b, &x, &rhs));
        let y = btran_vec(&mut f, &rhs);
        let bt = transpose(&b);
        let y_ref = dense_solve(&bt, &rhs).unwrap();
        prop_assert!(rel_err(&y, &y_ref) < 1e-9, "btran error {}", rel_err(&y, &y_ref));
        prop_assert!(backward_err(&bt, &y, &rhs) < tol_bw, "btran residual {}", backward_err(&bt, &y, &rhs));
    }

    /// Singleton test: a basis that is triangular up to permutations is
    /// factorized by the triangular phase alone (no Markowitz pivot), and
    /// still satisfies `L·U = P·B·Q`.
    #[test]
    fn triangular_basis_needs_no_markowitz_pivot(m in 1_usize..50, seed in any::<u64>()) {
        let mut rng = Rng::new(seed);
        let (a, basis) = gen_basis(&mut rng, m, TRIANGULAR, 0);
        let f = factor_ok(&basis, &a);
        prop_assert_eq!(f.stats().markowitz_pivots, 0);
        let b = dense_basis(&basis, &a);
        prop_assert!(lu_residual(&f, &b) < 1e-15);
    }
}

// ---------------------------------------------------------------------------
// P1.2 — Forrest–Tomlin updates.
// ---------------------------------------------------------------------------

/// Task SX15, invariant (R3): over a long run of updates — through
/// relocations and compactions of the column file — the step records stay
/// equal to the reference arrays, and step F3 over them gives the bits of
/// step F3 over the separate arrays (`solve_u_reference`). Returns the
/// number of compactions of the column file.
fn records_run(m: usize, kind: usize, seed: u64) -> u64 {
    let mut rng = Rng::new(seed);
    let (a, mut basis) = gen_basis(&mut rng, m, shape_of(kind), m);
    let opts = LuOptions {
        refactor_interval: 100_000,
        fill_factor: 1e9,
        ..LuOptions::default()
    };
    let mut f = LuF64::new(opts);
    fz(&mut f, &basis, &a).unwrap();
    let mut compactions = 0;
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for _ in 0..(40 * m) {
        let cand = if rng.chance(3, 4) {
            ColumnRef::Structural(Col::from_usize(a.n_cols() - m + rng.below(m)))
        } else {
            ColumnRef::Logical(Row::from_usize(rng.below(m)), Sign::Plus)
        };
        if basis.iter().any(|c| match (c, &cand) {
            (ColumnRef::Logical(i, _), ColumnRef::Logical(j, _)) => i == j,
            _ => *c == cand,
        }) {
            continue;
        }
        let (r, out) = exchange(&mut f, &mut rng, &a, cand);
        if !matches!(out, Ok(UpdateOutcome::Updated)) {
            compactions += f.factors.u_cols.compactions();
            fz(&mut f, &basis, &a).unwrap();
            continue;
        }
        basis[r] = cand;
        assert!(
            f.factors.check_u_steps().is_ok(),
            "{:?}",
            f.factors.check_u_steps()
        );
        let rhs: Vec<f64> = (0..m)
            .map(|_| match rng.below(4) {
                0 => 0.0,
                1 => -0.0,
                _ => rng.nonzero(5),
            })
            .collect();
        let fs = &f.factors;
        let (mut y, mut x) = (rhs.clone(), vec![0.0; m]);
        fs.solve_u(&mut y, &mut x);
        let (mut y_ref, mut x_ref) = (rhs, vec![0.0; m]);
        fs.solve_u_reference(&mut y_ref, &mut x_ref);
        assert_eq!(bits(&y), bits(&y_ref));
    }
    compactions + f.factors.u_cols.compactions()
}

/// Task SX15: the runs of [`records_run`] do reach compactions of the
/// column file (the branch of step R2 that refreshes every record).
#[test]
fn step_records_runs_reach_compactions() {
    // Slack-heavy bases of order 30 compact (26 times over these seeds).
    let total: u64 = (0..8).map(|seed| records_run(30, 3, seed)).sum();
    assert!(total > 0, "no compaction in the runs");
}

/// Performs one valid exchange: enters candidate column `q` of `a` at a
/// position `r` with `|α_r| ≥ ½ ‖α‖∞`; returns `(r, outcome)`.
fn exchange(
    f: &mut LuF64,
    rng: &mut Rng,
    a: &CscMatrix,
    q: ColumnRef,
) -> (usize, Result<UpdateOutcome, LuError>) {
    let m = f.m();
    let mut col = vec![0.0; m];
    q.for_each_entry(a, |i, v| col[i as usize] = v);
    let mut v = SparseVec::from_dense(&col);
    f.ftran_for_update(&mut v);
    let alpha = v.values().to_vec();
    let amax = inf_norm(&alpha);
    let ok: Vec<usize> = (0..m)
        .filter(|&k| le(0.5 * amax, alpha[k].abs(), 0.0))
        .collect();
    let r = ok[rng.below(ok.len())];
    (r, f.update(r, alpha[r]))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(cases(64)))]

    /// P1.2: after k random valid exchanges, FTRAN and BTRAN of the updated
    /// factor agree with a fresh factorization of the same basis and with
    /// the dense oracle (relative error ≤ 1e-9).
    #[test]
    fn updates_match_refactorization(m in 2_usize..30, kind in 0_usize..4, k in 1_usize..25, seed in any::<u64>()) {
        let mut rng = Rng::new(seed);
        let (a, mut basis) = gen_basis(&mut rng, m, shape_of(kind), m);
        let opts = LuOptions { refactor_interval: 1000, fill_factor: 1e6, ..LuOptions::default() };
        let mut f = LuF64::new(opts);
        fz(&mut f, &basis, &a).unwrap();
        for step in 0..k {
            // Candidate: an extra column, or a logical, not in the basis.
            let cand = if rng.chance(3, 4) {
                ColumnRef::Structural(Col::from_usize(a.n_cols() - m + rng.below(m)))
            } else {
                ColumnRef::Logical(Row::from_usize(rng.below(m)), Sign::Plus)
            };
            if basis.iter().any(|c| match (c, &cand) {
                (ColumnRef::Logical(i, _), ColumnRef::Logical(j, _)) => i == j,
                _ => *c == cand,
            }) {
                continue;
            }
            let (r, out) = exchange(&mut f, &mut rng, &a, cand);
            let out = out.unwrap();
            prop_assert_eq!(out, UpdateOutcome::Updated, "step {}", step);
            basis[r] = cand;
            prop_assert!(f.check_invariants().is_ok(), "{:?}", f.check_invariants());

            let mut fresh = factor_ok(&basis, &a);
            let b = dense_basis(&basis, &a);
            let rhs = rng.dense_ints(m);
            let x = ftran_vec(&mut f, &rhs);
            let x_fresh = ftran_vec(&mut fresh, &rhs);
            let x_ref = dense_solve(&b, &rhs).unwrap();
            prop_assert!(rel_err(&x, &x_fresh) < 1e-9, "ftran vs fresh {}", rel_err(&x, &x_fresh));
            prop_assert!(rel_err(&x, &x_ref) < 1e-9, "ftran vs oracle {}", rel_err(&x, &x_ref));
            let y = btran_vec(&mut f, &rhs);
            let y_fresh = btran_vec(&mut fresh, &rhs);
            let y_ref = dense_solve(&transpose(&b), &rhs).unwrap();
            prop_assert!(rel_err(&y, &y_fresh) < 1e-9, "btran vs fresh {}", rel_err(&y, &y_fresh));
            prop_assert!(rel_err(&y, &y_ref) < 1e-9, "btran vs oracle {}", rel_err(&y, &y_ref));
        }
        prop_assert_eq!(f.update_stats().n_etas <= f.update_stats().updates, true);
    }

    /// Task SX12: steps F3 and B1 with the test before the division give
    /// the same bits as dividing first — signed zeros included — on fresh
    /// and updated factors, for right-hand sides full of `+0` and `−0`.
    #[test]
    fn zero_test_before_division_keeps_every_bit(m in 2_usize..30, kind in 0_usize..4, k in 0_usize..12, seed in any::<u64>()) {
        let mut rng = Rng::new(seed);
        let (a, mut basis) = gen_basis(&mut rng, m, shape_of(kind), m);
        let opts = LuOptions { refactor_interval: 1000, fill_factor: 1e6, ..LuOptions::default() };
        let mut f = LuF64::new(opts);
        fz(&mut f, &basis, &a).unwrap();
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for step in 0..=k {
            let rhs: Vec<f64> = (0..m)
                .map(|_| match rng.below(4) {
                    0 => 0.0,
                    1 => -0.0,
                    _ => rng.nonzero(5),
                })
                .collect();
            let fs = &f.factors;
            let (mut y, mut x) = (rhs.clone(), vec![0.0; m]);
            fs.solve_u(&mut y, &mut x);
            let (mut y_ref, mut x_ref) = (rhs.clone(), vec![0.0; m]);
            fs.solve_u_reference(&mut y_ref, &mut x_ref);
            prop_assert_eq!(bits(&y), bits(&y_ref), "F3, step {}", step);
            prop_assert_eq!(bits(&x), bits(&x_ref));
            let (mut c, mut w) = (rhs.clone(), vec![0.0; m]);
            fs.solve_ut(&mut c, &mut w);
            let (mut c_ref, mut w_ref) = (rhs.clone(), vec![0.0; m]);
            fs.solve_ut_reference(&mut c_ref, &mut w_ref);
            prop_assert_eq!(bits(&w), bits(&w_ref), "B1, step {}", step);
            prop_assert_eq!(bits(&c), bits(&c_ref));
            let cand = if rng.chance(3, 4) {
                ColumnRef::Structural(Col::from_usize(a.n_cols() - m + rng.below(m)))
            } else {
                ColumnRef::Logical(Row::from_usize(rng.below(m)), Sign::Plus)
            };
            if basis.iter().any(|c| match (c, &cand) {
                (ColumnRef::Logical(i, _), ColumnRef::Logical(j, _)) => i == j,
                _ => *c == cand,
            }) {
                continue;
            }
            let (r, out) = exchange(&mut f, &mut rng, &a, cand);
            prop_assert_eq!(out.unwrap(), UpdateOutcome::Updated);
            basis[r] = cand;
        }
    }

    /// Task SX15, invariant (R3): see [`records_run`].
    #[test]
    fn step_records_survive_updates_and_compactions(m in 8_usize..40, kind in 0_usize..4, seed in any::<u64>()) {
        records_run(m, kind, seed);
    }

    /// Task SX15, invariant (V4): `ftran_for_update_pair` gives the bits of
    /// `ftran_for_update` followed (when kept) by `ftran` — both results,
    /// signed zeros included — and leaves the statistics, the moving
    /// averages and (through the next update) the spike as the sequential
    /// calls do, on fresh and updated factors, dense and sparse
    /// right-hand sides, kept and discarded second vectors.
    #[test]
    fn fused_ftran_pair_keeps_every_bit(m in 2_usize..30, kind in 0_usize..4, k in 0_usize..12, seed in any::<u64>()) {
        let mut rng = Rng::new(seed);
        let (a, mut basis) = gen_basis(&mut rng, m, shape_of(kind), m);
        let opts = LuOptions { refactor_interval: 1000, fill_factor: 1e6, ..LuOptions::default() };
        let mut f = LuF64::new(opts);
        fz(&mut f, &basis, &a).unwrap();
        let mut g = f.clone();
        let bits = |v: &SparseVec<f64>| {
            (v.pattern().map(<[u32]>::to_vec), v.values().iter().map(|x| x.to_bits()).collect::<Vec<_>>())
        };
        for step in 0..=k {
            let gen_rhs = |rng: &mut Rng| -> SparseVec<f64> {
                if rng.chance(1, 2) {
                    let vals: Vec<f64> = (0..m)
                        .map(|_| match rng.below(4) {
                            0 => 0.0,
                            1 => -0.0,
                            _ => rng.nonzero(5),
                        })
                        .collect();
                    SparseVec::from_dense(&vals)
                } else {
                    // Sparse mode: few entries, for the hypersparse path.
                    let mut v = SparseVec::new(m);
                    v.set(u32::try_from(rng.below(m)).unwrap(), rng.nonzero(5));
                    v
                }
            };
            let (rhs_a, rhs_b) = (gen_rhs(&mut rng), gen_rhs(&mut rng));
            let keep = rng.chance(3, 4);
            let (mut a1, mut b1) = (rhs_a.clone(), rhs_b.clone());
            let kept = f.ftran_for_update_pair(&mut a1, &mut b1, |_| keep);
            prop_assert_eq!(kept, keep);
            let (mut a2, mut b2) = (rhs_a, rhs_b);
            g.ftran_for_update(&mut a2);
            if keep {
                g.ftran(&mut b2);
                prop_assert_eq!(bits(&b1), bits(&b2), "b, step {}", step);
            }
            prop_assert_eq!(bits(&a1), bits(&a2), "a, step {}", step);
            prop_assert_eq!(f.stats(), g.stats());
            prop_assert_eq!(
                f.expected_densities().map(f64::to_bits),
                g.expected_densities().map(f64::to_bits)
            );
            // The same exchange on both, from the α of the pair.
            let cand = if rng.chance(3, 4) {
                ColumnRef::Structural(Col::from_usize(a.n_cols() - m + rng.below(m)))
            } else {
                ColumnRef::Logical(Row::from_usize(rng.below(m)), Sign::Plus)
            };
            if basis.iter().any(|c| match (c, &cand) {
                (ColumnRef::Logical(i, _), ColumnRef::Logical(j, _)) => i == j,
                _ => *c == cand,
            }) {
                continue;
            }
            let mut dense_col = vec![0.0; m];
            cand.for_each_entry(&a, |i, v| dense_col[i as usize] = v);
            let col = SparseVec::from_dense(&dense_col);
            let (mut c1, mut c2) = (col.clone(), col);
            let mut tau = SparseVec::new(m);
            f.ftran_for_update_pair(&mut c1, &mut tau, |_| false);
            g.ftran_for_update(&mut c2);
            prop_assert_eq!(bits(&c1), bits(&c2));
            let alpha = c1.values().to_vec();
            let amax = inf_norm(&alpha);
            let ok: Vec<usize> = (0..m)
                .filter(|&i| le(0.5 * amax, alpha[i].abs(), 0.0))
                .collect();
            let r = ok[rng.below(ok.len())];
            let (o1, o2) = (f.update(r, alpha[r]), g.update(r, alpha[r]));
            prop_assert_eq!(o1.clone().unwrap(), UpdateOutcome::Updated);
            prop_assert_eq!(o1.unwrap(), o2.unwrap());
            basis[r] = cand;
        }
    }

    /// P1.2: an exchange that makes the basis singular is detected, and the
    /// factor still represents the old basis.
    #[test]
    fn singular_update_is_detected(m in 2_usize..25, kind in 0_usize..4, seed in any::<u64>()) {
        let mut rng = Rng::new(seed);
        let (a, basis) = gen_basis(&mut rng, m, shape_of(kind), 0);
        let mut f = factor_ok(&basis, &a);
        let b = dense_basis(&basis, &a);
        // a_q = B v with v_r = 0: a_q lies in the span of the other columns.
        let r = rng.below(m);
        let mut v = rng.dense_ints(m);
        v[r] = 0.0;
        let aq: Vec<f64> = (0..m).map(|i| (0..m).map(|k| b[i][k] * v[k]).sum()).collect();
        let mut w = SparseVec::from_dense(&aq);
        f.ftran_for_update(&mut w);
        let alpha_r = w.values()[r];
        let e = f.update(r, alpha_r).unwrap_err();
        let is_singular = matches!(e, LuError::Singular { rank_deficiency: 1, ref cols, .. } if cols == &vec![r]);
        prop_assert!(is_singular, "{:?}", e);
        // The factor still represents B: it solves exactly as a fresh
        // factorization does (the oracle itself differs by rounding, up to
        // ~1e-12 on these bases — a stress run found 1.1e-12 for both).
        let rhs = rng.dense_ints(m);
        let x = ftran_vec(&mut f, &rhs);
        let x_fresh = ftran_vec(&mut factor_ok(&basis, &a), &rhs);
        prop_assert!(rel_err(&x, &x_fresh) < 1e-12, "vs fresh {}", rel_err(&x, &x_fresh));
        prop_assert!(rel_err(&x, &dense_solve(&b, &rhs).unwrap()) < 1e-10);
    }
}

#[test]
fn unstable_update_is_refused_and_leaves_factor_intact() {
    let mut rng = Rng::new(11);
    let m = 10;
    let (a, basis) = gen_basis(&mut rng, m, SPARSE, m);
    let mut f = factor_ok(&basis, &a);
    let b = dense_basis(&basis, &a);
    let mut col = vec![0.0; m];
    ColumnRef::Structural(Col::from_usize(m)).for_each_entry(&a, |i, v| col[i as usize] = v);
    let mut v = SparseVec::from_dense(&col);
    f.ftran_for_update(&mut v);
    let r = (0..m)
        .max_by(|&i, &j| v.values()[i].abs().total_cmp(&v.values()[j].abs()))
        .unwrap();
    // A wrong α_r (as if FTRAN had been inaccurate) fails the stability test.
    let out = f.update(r, 2.0 * v.values()[r]).unwrap();
    assert_eq!(out, UpdateOutcome::RefactorNeeded(RefactorReason::Unstable));
    assert_eq!(f.update_stats().updates, 0);
    let rhs = rng.dense_ints(m);
    assert!(rel_err(&ftran_vec(&mut f, &rhs), &dense_solve(&b, &rhs).unwrap()) < 1e-12);
    // The spike is still recorded: the correct α_r now succeeds.
    assert!(f.has_spike());
    assert_eq!(f.update(r, v.values()[r]).unwrap(), UpdateOutcome::Updated);
    assert!(!f.has_spike());
    assert_eq!(f.update(r, 1.0), Err(LuError::NoSpike));
}

#[test]
fn refactor_interval_is_reported() {
    let mut rng = Rng::new(5);
    let m = 15;
    let (a, mut basis) = gen_basis(&mut rng, m, SPARSE, m);
    let opts = LuOptions {
        refactor_interval: 3,
        fill_factor: 1e6,
        ..LuOptions::default()
    };
    let mut f = LuF64::new(opts);
    fz(&mut f, &basis, &a).unwrap();
    let mut outcomes = Vec::new();
    for q in 0..3 {
        let cand = ColumnRef::Structural(Col::from_usize(m + q));
        let (r, out) = exchange(&mut f, &mut rng, &a, cand);
        basis[r] = cand;
        outcomes.push(out.unwrap());
    }
    assert_eq!(
        outcomes,
        vec![
            UpdateOutcome::Updated,
            UpdateOutcome::Updated,
            UpdateOutcome::RefactorNeeded(RefactorReason::UpdateLimit)
        ]
    );
    // The third update was applied: the factor matches the new basis.
    let b = dense_basis(&basis, &a);
    let rhs = rng.dense_ints(m);
    assert!(rel_err(&ftran_vec(&mut f, &rhs), &dense_solve(&b, &rhs).unwrap()) < 1e-10);
    assert_eq!(f.update_stats().updates, 3);
    // Refactorizing resets the counters.
    fz(&mut f, &basis, &a).unwrap();
    let u = f.update_stats();
    assert_eq!(
        (u.updates, u.n_etas, u.nnz_eta, f.stats().factorizations),
        (0, 0, 0, 2)
    );
}

#[test]
fn fill_growth_is_reported() {
    let mut rng = Rng::new(9);
    let m = 20;
    // A slack basis has nnz(L)+nnz(U) = m; dense entering columns fill U fast.
    let (a, mut basis) = gen_basis(&mut rng, m, SLACK, m);
    let opts = LuOptions {
        fill_factor: 1.5,
        ..LuOptions::default()
    };
    let mut f = LuF64::new(opts);
    fz(&mut f, &basis, &a).unwrap();
    let mut seen = false;
    for q in 0..m {
        let cand = ColumnRef::Structural(Col::from_usize(q));
        if basis.contains(&cand) {
            continue;
        }
        let (r, out) = exchange(&mut f, &mut rng, &a, cand);
        basis[r] = cand;
        if out.unwrap() == UpdateOutcome::RefactorNeeded(RefactorReason::FillGrowth) {
            seen = true;
            break;
        }
    }
    assert!(seen);
    let b = dense_basis(&basis, &a);
    let rhs = rng.dense_ints(m);
    assert!(rel_err(&ftran_vec(&mut f, &rhs), &dense_solve(&b, &rhs).unwrap()) < 1e-10);
}

/// The growth trigger measures the growth added by the updates (Chapter
/// 5.5): a factor whose fresh factorization is already above the limit
/// does not ask for a refactorization at every update (the loop that
/// stalled MAROS-R7), while updates that blow `U` up still do.
#[test]
fn growth_is_measured_from_the_fresh_factorization() {
    let m = 3;
    // Columns 0 and 1 form the bump [[1, 1], [1, −1]] (no singletons):
    // eliminating it gives u = −2, a fresh growth of 2 over max |b| = 1.
    let a = CscMatrix::from_triplets(
        m,
        5,
        &[
            (Row(0), Col(0), 1.0),
            (Row(1), Col(0), 1.0),
            (Row(0), Col(1), 1.0),
            (Row(1), Col(1), -1.0),
            (Row(2), Col(2), 1.0),
            (Row(0), Col(3), 0.5),
            (Row(2), Col(3), 1.0),
            (Row(0), Col(4), 1e6),
            (Row(2), Col(4), 1.0),
        ],
    )
    .unwrap();
    let structural = |j: usize| ColumnRef::Structural(Col::from_usize(j));
    let basis = vec![structural(0), structural(1), structural(2)];
    // A limit of 1.5 flags the fresh factor, as an unscaled MAROS-R7 basis
    // is flagged at 1e10.
    let opts = LuOptions {
        growth_limit: 1.5,
        fill_factor: 1e6,
        ..LuOptions::default()
    };
    let mut f = LuF64::new(opts);
    fz(&mut f, &basis, &a).unwrap();
    let s = *f.stats();
    assert!(s.growth_exceeded, "fresh growth {}", s.growth);
    assert!(approx_eq(s.growth, 2.0, 1e-12));
    assert!(le(f.update_stats().update_growth, 1.0, 0.0));
    // An exchange that does not grow U: column 3 replaces column 2.
    let mut v = SparseVec::new(m);
    let (rows, vals) = a.col(Col(3));
    v.scatter(1.0, rows, vals);
    f.ftran_for_update(&mut v);
    let r = 2;
    let out = f.update(r, v.get(2)).unwrap();
    assert_eq!(out, UpdateOutcome::Updated, "stats {:?}", f.stats());
    // An exchange that grows U by 5e5 relative to the fresh factor: the
    // default limit accepts it, a limit of 1e3 flags it.
    for (limit, want) in [
        (1e10, UpdateOutcome::Updated),
        (1e3, UpdateOutcome::RefactorNeeded(RefactorReason::Growth)),
    ] {
        let opts = LuOptions {
            growth_limit: limit,
            fill_factor: 1e6,
            ..LuOptions::default()
        };
        let mut f = LuF64::new(opts);
        fz(&mut f, &basis, &a).unwrap();
        assert!(!f.stats().growth_exceeded);
        let mut v = SparseVec::new(m);
        let (rows, vals) = a.col(Col(4));
        v.scatter(1.0, rows, vals);
        f.ftran_for_update(&mut v);
        let r = 2;
        let out = f.update(r, v.get(2)).unwrap();
        assert_eq!(out, want, "limit {limit}: stats {:?}", f.stats());
        assert!(lt(1e5, f.update_stats().update_growth));
    }
}

// ---------------------------------------------------------------------------
// P1.4 — hypersparse solves (Chapter 5.4).
// ---------------------------------------------------------------------------

/// Very sparse bases: the reach of a sparse right-hand side is a small part
/// of `0..m`.
const HYPER: Shape = Shape {
    lower: 3,
    upper: 2,
    logical: 50,
    dominant: true,
};

/// Options forcing the hypersparse algorithms (for a right-hand side in
/// sparse mode) or the dense ones.
fn mode(opts: LuOptions, hyper: bool) -> LuOptions {
    let d = if hyper { 2.0 } else { -1.0 };
    LuOptions {
        hyper_rhs_density: d,
        hyper_result_density: d,
        ..opts
    }
}

/// A right-hand side in sparse mode with `k` random nonzeros (and, now and
/// then, an explicit zero in the pattern).
fn sparse_rhs(rng: &mut Rng, m: usize, k: usize) -> SparseVec {
    let mut v = SparseVec::new(m);
    for _ in 0..k {
        let i = u32::try_from(rng.below(m)).unwrap();
        let x = if rng.chance(1, 10) {
            0.0
        } else {
            rng.nonzero(5)
        };
        v.set(i, x);
    }
    v
}

/// One solve of each kind in mode `hyper`; returns the dense values and
/// checks the invariants of the result.
fn solve_in(f: &mut LuF64, v: &SparseVec, hyper: bool, transposed: bool) -> Vec<f64> {
    let opts = *f.options();
    f.set_options(mode(opts, hyper));
    let mut w = v.clone();
    if transposed {
        f.btran(&mut w);
    } else {
        f.ftran(&mut w);
    }
    f.set_options(opts);
    assert!(w.is_sparse());
    assert!(w.check_invariants().is_ok(), "{:?}", w.check_invariants());
    w.values().to_vec()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(cases(64)))]

    /// P1.4: on fresh and updated factors of sparse and dense bases, the
    /// hypersparse FTRAN and BTRAN (Algorithms HF, HB) agree with the dense
    /// ones (Algorithms F, B) within `1e-12` relative (times `growth/100`
    /// when the growth factor exceeds 100, and times 10 on the 70%-dense
    /// bases) or, when that fixed tolerance is exceeded, within the
    /// first-order bound `2 m ε κ(B)` of a reordering of the same roundings
    /// (`κ` Skeel's condition number of the current basis; D-0087
    /// pendency (i): `m = 56`, `κ ≈ 1.2·10⁴`, error `1.2·10⁻¹²`), for
    /// right-hand sides
    /// of every density; the result is in sparse mode with a pattern that
    /// covers its support. The updates themselves record their spike with
    /// a randomly chosen algorithm, and the updated factor still agrees
    /// with a fresh factorization and the dense oracle.
    #[test]
    fn hypersparse_solves_match_dense(
        m in 1_usize..120,
        kind in 0_usize..5,
        k in 0_usize..30,
        seed in any::<u64>(),
    ) {
        let mut rng = Rng::new(seed);
        let shape = [HYPER, SPARSE, QUASI_TRIANGULAR, SLACK, DENSE][kind];
        let (a, mut basis) = gen_basis(&mut rng, m, shape, m);
        let opts = LuOptions { refactor_interval: 1000, fill_factor: 1e6, ..LuOptions::default() };
        let mut f = LuF64::new(opts);
        fz(&mut f, &basis, &a).unwrap();
        for _ in 0..=k {
            // The two algorithms differ only in the order of the roundings,
            // which the growth of the updated factors (and, on the 70%-dense
            // bases, the conditioning) amplifies; both stay equally close to
            // the dense oracle.
            let dense_shape = if kind == 4 { 10.0 } else { 1.0 };
            let tol_eq = 1e-12 * (f.stats().growth / 100.0).max(1.0) * dense_shape;
            // Solves of every density, both directions.
            for nnz in [1, 2, 1 + m / 20, 1 + m / 4, m] {
                let v = sparse_rhs(&mut rng, m, nnz);
                for transposed in [false, true] {
                    let xh = solve_in(&mut f, &v, true, transposed);
                    let xd = solve_in(&mut f, &v, false, transposed);
                    let err = rel_err(&xh, &xd);
                    // Above the fixed tolerance, the bound that follows the
                    // conditioning of the current basis decides (computed
                    // only then: it costs a dense inverse).
                    let tol = if le(err, tol_eq, 0.0) {
                        tol_eq
                    } else {
                        let kappa = skeel_condition(&dense_basis(&basis, &a));
                        tol_eq.max(2.0 * count(m) * f64::EPSILON * kappa)
                    };
                    prop_assert!(le(err, tol, 0.0),
                        "transposed {transposed}, nnz {nnz}: error {err} > {tol}");
                }
            }
            // One exchange with the spike recorded by either algorithm.
            let cand = if rng.chance(3, 4) {
                ColumnRef::Structural(Col::from_usize(a.n_cols() - m + rng.below(m)))
            } else {
                ColumnRef::Logical(Row::from_usize(rng.below(m)), Sign::Plus)
            };
            if basis.iter().any(|c| match (c, &cand) {
                (ColumnRef::Logical(i, _), ColumnRef::Logical(j, _)) => i == j,
                _ => *c == cand,
            }) {
                continue;
            }
            let mut col = SparseVec::new(m);
            cand.for_each_entry(&a, |i, v| col.add(i, v));
            let hyper = rng.chance(1, 2);
            f.set_options(mode(opts, hyper));
            f.ftran_for_update(&mut col);
            f.set_options(opts);
            prop_assert!(col.check_invariants().is_ok());
            let alpha = col.values().to_vec();
            let amax = inf_norm(&alpha);
            let ok: Vec<usize> = (0..m)
                .filter(|&r| le(0.5 * amax, alpha[r].abs(), 0.0))
                .collect();
            let r = ok[rng.below(ok.len())];
            // Step U4/U4′ may refuse the exchange on an updated factor with
            // growth (seed 3591491891958106088: `m = 86`, 70%-dense basis,
            // 21 exchanges). The refusal is transactional: the factor still
            // solves bit for bit as before, and the caller refactorizes the
            // new basis, as the simplex does.
            let probe = sparse_rhs(&mut rng, m, 1 + m / 4);
            let before = solve_in(&mut f.clone(), &probe, false, false);
            match f.update(r, alpha[r]).unwrap() {
                UpdateOutcome::Updated => basis[r] = cand,
                UpdateOutcome::RefactorNeeded(RefactorReason::Unstable) => {
                    let after = solve_in(&mut f.clone(), &probe, false, false);
                    prop_assert!(
                        before.iter().zip(&after).all(|(x, y)| x.to_bits() == y.to_bits()),
                        "a refused update changed the factor"
                    );
                    basis[r] = cand;
                    prop_assert!(fz(&mut f, &basis, &a).is_ok());
                }
                out @ UpdateOutcome::RefactorNeeded(_) => prop_assert!(false, "unexpected outcome {out:?}"),
            }
            prop_assert!(f.check_invariants().is_ok(), "{:?}", f.check_invariants());
        }
        // The updated factor against a fresh one and the oracle, both modes.
        // The updates may have added growth below `growth_limit` (no
        // refactorization is forced here), and the error of the updated
        // factor follows it: the tolerance of the loop above, never below
        // `1e-9` (seed 13147307922538458714: `κ ≈ 10³`, a fresh factor
        // within `3·10⁻¹³` of the oracle, growth `8.5·10⁶` after 22
        // updates and an error of `1.6·10⁻⁹ ≈ ε · growth`).
        let dense_shape = if kind == 4 { 10.0 } else { 1.0 };
        let tol = (1e-12 * (f.stats().growth / 100.0).max(1.0) * dense_shape).max(1e-9);
        let mut fresh = factor_ok(&basis, &a);
        let b = dense_basis(&basis, &a);
        let v = sparse_rhs(&mut rng, m, 1 + m / 10);
        let rhs = v.values().to_vec();
        let x_ref = dense_solve(&b, &rhs).unwrap();
        let y_ref = dense_solve(&transpose(&b), &rhs).unwrap();
        for hyper in [false, true] {
            let x = solve_in(&mut f, &v, hyper, false);
            let y = solve_in(&mut f, &v, hyper, true);
            prop_assert!(lt(rel_err(&x, &x_ref), tol), "ftran vs oracle {} > {tol}", rel_err(&x, &x_ref));
            prop_assert!(lt(rel_err(&y, &y_ref), tol), "btran vs oracle {} > {tol}", rel_err(&y, &y_ref));
            let xf = solve_in(&mut fresh, &v, hyper, false);
            prop_assert!(lt(rel_err(&x, &xf), tol), "ftran vs fresh {} > {tol}", rel_err(&x, &xf));
        }
    }
}

/// The alternation policy: sparse right-hand sides of a very sparse basis
/// go to the hypersparse algorithms, dense-mode ones to the dense
/// algorithms, and the statistics count both.
#[test]
fn alternation_policy_and_statistics() {
    let mut rng = Rng::new(3);
    let m = 400;
    let very_sparse = Shape {
        lower: 1,
        upper: 0,
        logical: 80,
        dominant: true,
    };
    let (a, basis) = gen_basis(&mut rng, m, very_sparse, 0);
    let mut f = factor_ok(&basis, &a);
    for _ in 0..10 {
        let mut v = sparse_rhs(&mut rng, m, 2);
        f.ftran(&mut v);
        let mut v = sparse_rhs(&mut rng, m, 2);
        f.btran(&mut v);
    }
    let s = *f.stats();
    assert_eq!((s.ftran.calls, s.btran.calls), (10, 10));
    assert_eq!((s.ftran.hyper_calls, s.btran.hyper_calls), (10, 10));
    assert!(s.ftran.mean_rhs_density() <= 2.0 / 400.0);
    assert!(s.ftran.mean_result_density() < 0.1 && s.btran.mean_result_density() < 0.1);
    // A right-hand side in dense mode always takes the dense path.
    let mut v = SparseVec::from_dense(&rng.dense_ints(m));
    v.make_dense();
    f.ftran(&mut v);
    assert_eq!(f.stats().ftran.hyper_calls, 10);
    assert!(approx_eq(
        f.stats().ftran.hyper_fraction(),
        10.0 / 11.0,
        1e-15
    ));
    // The statistics survive a refactorization.
    fz(&mut f, &basis, &a).unwrap();
    assert_eq!(f.stats().ftran.calls, 11);
    // Dense results push the expected density over the threshold.
    let (a2, basis2) = gen_basis(&mut rng, 50, DENSE, 0);
    let mut g = factor_ok(&basis2, &a2);
    for _ in 0..10 {
        let mut v = sparse_rhs(&mut rng, 50, 1);
        g.ftran(&mut v);
    }
    let s = g.stats().ftran;
    assert!(s.hyper_calls < s.calls, "{s:?}");
    assert!(g.expected_densities()[0] > 0.1);
}

// ---------------------------------------------------------------------------
// L1.3 — the COLAMD pre-order of the bump (step L5′) and Algorithm R.
// ---------------------------------------------------------------------------

/// A factor with the COLAMD pre-order of the bump.
fn colamd_lu() -> LuF64 {
    let mut f = LuF64::default();
    f.set_pre_order(Some(PreOrder::Colamd));
    assert_eq!(f.pre_order(), Some(PreOrder::Colamd));
    f
}

/// `a` with every value multiplied by a factor in `[1 − ρ, 1 + ρ]`: the
/// same pattern, new values.
fn perturbed(rng: &mut Rng, a: &CscMatrix, rho: f64) -> CscMatrix {
    let mut b = a.clone();
    for v in &mut b.val {
        let t = f64::from(u32::try_from(rng.below(2001)).unwrap()) / 1000.0 - 1.0;
        *v *= 1.0 + rho * t;
    }
    b
}

/// The factor is valid and agrees with the dense oracle.
fn assert_factor_matches(f: &mut LuF64, basis: &[ColumnRef], a: &CscMatrix, rng: &mut Rng) {
    assert!(f.check_invariants().is_ok(), "{:?}", f.check_invariants());
    let b = dense_basis(basis, a);
    let res = lu_residual(f, &b);
    assert!(res < 1e-14, "residual {res}");
    let rhs = rng.dense_ints(basis.len());
    let x = ftran_vec(f, &rhs);
    let x_ref = dense_solve(&b, &rhs).unwrap();
    assert!(
        rel_err(&x, &x_ref) < 1e-9,
        "ftran error {}",
        rel_err(&x, &x_ref)
    );
    let y = btran_vec(f, &rhs);
    let y_ref = dense_solve(&transpose(&b), &rhs).unwrap();
    assert!(
        rel_err(&y, &y_ref) < 1e-9,
        "btran error {}",
        rel_err(&y, &y_ref)
    );
}

#[test]
fn pre_order_defaults_to_none() {
    let f = LuF64::default();
    assert_eq!(f.pre_order(), None);
    assert_eq!(f.refactor_pivot_tol(), None);
    assert!(f.symbolic().is_none());
    assert_eq!(f.stats().symbolic_reuses + f.stats().symbolic_fallbacks, 0);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(cases(96)))]

    /// Step L5′: with the COLAMD pre-order the factorization satisfies
    /// `L U = P B Q` and solves like the dense oracle; its pivot sequence
    /// is recorded (invariant (R3)).
    #[test]
    fn preordered_factorization_is_valid(m in 1_usize..40, kind in 0_usize..4, seed in any::<u64>()) {
        let mut rng = Rng::new(seed);
        let (a, basis) = gen_basis(&mut rng, m, shape_of(kind), 0);
        let mut f = colamd_lu();
        fz(&mut f, &basis, &a).unwrap();
        assert_factor_matches(&mut f, &basis, &a, &mut rng);
        let s = *f.stats();
        prop_assert_eq!(s.col_singletons + s.row_singletons + s.markowitz_pivots, m);
        let sym = f.symbolic().unwrap().clone();
        prop_assert!(crate::Perm::from_fwd(sym.pivot_rows.clone()).is_ok());
        prop_assert!(crate::Perm::from_fwd(sym.pivot_cols.clone()).is_ok());
        prop_assert_eq!(sym.singletons, s.col_singletons + s.row_singletons);
        prop_assert_eq!((sym.nnz_l, sym.nnz_u), (s.nnz_l, s.nnz_u));
    }

    /// Algorithm R: the same values replay the sequence (never a
    /// fallback); new values on the same pattern replay it or fall back,
    /// and in every case the factor is valid and solves correctly;
    /// Forrest–Tomlin updates work on a refactorized factor.
    #[test]
    fn refactorization_reuses_the_sequence(m in 1_usize..40, kind in 0_usize..4, pre in any::<bool>(),
                                            rho in 0.0_f64..0.5, loose in any::<bool>(), seed in any::<u64>()) {
        let mut rng = Rng::new(seed);
        let (a, basis) = gen_basis(&mut rng, m, shape_of(kind), 4);
        let mut f = if pre { colamd_lu() } else { LuF64::default() };
        // A looser replay threshold (step R5) keeps every factor valid.
        if loose {
            f.set_refactor_pivot_tol(Some(1e-3));
        }
        fz(&mut f, &basis, &a).unwrap();
        let sym = f.symbolic().unwrap().clone();
        f.refactorize_same_pattern(&(&basis[..], &a)).unwrap();
        prop_assert_eq!((f.stats().symbolic_reuses, f.stats().symbolic_fallbacks), (1, 0));
        prop_assert_eq!(f.symbolic().unwrap().pivot_rows.clone(), sym.pivot_rows.clone());
        prop_assert_eq!(f.symbolic().unwrap().pivot_cols.clone(), sym.pivot_cols.clone());
        prop_assert_eq!(f.stats().factorizations, 2);
        assert_factor_matches(&mut f, &basis, &a, &mut rng);

        let a2 = perturbed(&mut rng, &a, rho);
        f.refactorize_same_pattern(&(&basis[..], &a2)).unwrap();
        let s = *f.stats();
        prop_assert_eq!(s.symbolic_reuses + s.symbolic_fallbacks, 2);
        assert_factor_matches(&mut f, &basis, &a2, &mut rng);

        // Updates on top of a replayed factor.
        let n = a2.n_cols();
        for step in 0..3.min(m) {
            let q = ColumnRef::Structural(Col::from_usize(n - 1 - step % 4));
            let (_, out) = exchange(&mut f, &mut rng, &a2, q);
            if !matches!(out, Ok(UpdateOutcome::Updated)) {
                break;
            }
            prop_assert!(f.check_invariants().is_ok());
        }
    }
}

/// Algorithm R falls back to Algorithm L without a sequence, with a
/// sequence of another order, and when a pivot fails the threshold test;
/// a singular basis is diagnosed as by `factorize` and drops the sequence.
#[test]
fn refactorization_falls_back() {
    let mut rng = Rng::new(17);
    let (a, basis) = gen_basis(&mut rng, 30, SPARSE, 0);
    let mut f = LuF64::default();
    // No sequence yet.
    f.refactorize_same_pattern(&(&basis[..], &a)).unwrap();
    assert_eq!(
        (f.stats().symbolic_reuses, f.stats().symbolic_fallbacks),
        (0, 1)
    );
    assert_factor_matches(&mut f, &basis, &a, &mut rng);
    // Another order.
    let (a3, basis3) = gen_basis(&mut rng, 12, DENSE, 0);
    f.refactorize_same_pattern(&(&basis3[..], &a3)).unwrap();
    assert_eq!(f.stats().symbolic_fallbacks, 2);
    assert_factor_matches(&mut f, &basis3, &a3, &mut rng);
    // A refused pivot: shrink the pivot entry of a bump step.
    let (a4, basis4) = gen_basis(&mut rng, 25, DENSE, 0);
    fz(&mut f, &basis4, &a4).unwrap();
    let sym = f.symbolic().unwrap().clone();
    assert!(sym.singletons < 25);
    let s = sym.singletons;
    let (p, k) = (sym.pivot_rows[s], sym.pivot_cols[s] as usize);
    let ColumnRef::Structural(j) = basis4[k] else {
        panic!("DENSE bases are structural");
    };
    let mut a5 = a4.clone();
    let r = a5.col_ptr[j.index()]..a5.col_ptr[j.index() + 1];
    let at = r
        .clone()
        .find(|&q| a5.row_idx[q] == p)
        .expect("the pivot is stored");
    a5.val[at] = 1e-9;
    f.refactorize_same_pattern(&(&basis4[..], &a5)).unwrap();
    assert_eq!(f.stats().symbolic_fallbacks, 3);
    assert_factor_matches(&mut f, &basis4, &a5, &mut rng);
    // A singular basis.
    let mut dep = basis4.clone();
    dep[1] = dep[0];
    let e = f.refactorize_same_pattern(&(&dep[..], &a4)).unwrap_err();
    assert!(matches!(e, LuError::Singular { .. }));
    assert!(f.symbolic().is_none() && !f.is_valid());
}

/// [`Lu::set_refactor_pivot_tol`] refuses a threshold outside `(0, 1]`.
#[test]
#[should_panic(expected = "outside (0, 1]")]
fn refactor_pivot_tol_is_checked() {
    LuF64::default().set_refactor_pivot_tol(Some(0.0));
}

// ---------------------------------------------------------------------------
// Rule P of Chapter 5.3 (task L1.8): the defaults for a scalar.
// ---------------------------------------------------------------------------

/// Invariant (O1): the identity for `f64`; for another scalar (the
/// test-only `f32`, `ρ = 2²⁹`) the three noise thresholds scaled by
/// exactly `ρ` and every other field equal; `Lu::<T>::default()` uses it.
#[test]
#[allow(clippy::float_cmp)] // the scalings are exact (powers of two)
fn for_scalar_scales_three_thresholds_and_nothing_else() {
    let d = LuOptions::default();
    assert_eq!(LuOptions::for_scalar::<f64>(), d);
    let p = LuOptions::for_scalar::<f32>();
    let rho = f64::from(f32::EPSILON) / f64::EPSILON;
    assert_eq!(rho, 2f64.powi(29));
    assert_eq!(p.drop_tol, d.drop_tol * rho);
    assert_eq!(p.abs_pivot_tol, d.abs_pivot_tol * rho);
    assert_eq!(p.update_stability_tol, d.update_stability_tol * rho);
    assert_eq!(
        LuOptions {
            drop_tol: d.drop_tol,
            abs_pivot_tol: d.abs_pivot_tol,
            update_stability_tol: d.update_stability_tol,
            ..p
        },
        d
    );
    assert_eq!(*LuFactor::options(&Lu::<f32>::default()), p);
    assert_eq!(*LuFactor::options(&LuF64::default()), d);
}

// ---------------------------------------------------------------------------
// Step U4′ of Chapter 5.5 (task L1.8): the multiplier limit.
// ---------------------------------------------------------------------------

/// The pilot of the L1.8 contract, in `f64`: 90 exchanges on a random
/// basis of order 150, every third entering column the column it replaces
/// times `weak` plus a combination of two other basis columns. Returns the
/// largest quotient, over the applied updates, of the scaled FTRAN
/// residual of the updated factor over that of a fresh factorization of
/// the same basis (floored at 1), and the number of updates refused by
/// step U4′.
#[allow(clippy::too_many_lines)] // the pilot's sequence in one place
fn multiplier_pilot(weak: f64, limit: f64) -> (f64, usize) {
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 11
        }
        #[allow(clippy::cast_precision_loss)] // 53 random bits
        fn unit(&mut self) -> f64 {
            (self.next() as f64) / (1_u64 << 52) as f64 - 1.0
        }
        fn below(&mut self, n: usize) -> usize {
            usize::try_from(self.next() % n as u64).unwrap()
        }
    }
    let (n, exchanges) = (150, 90);
    let mut rng = Lcg(97);
    let mut base = Vec::new();
    for j in 0..n {
        let d = 3.0 + rng.unit();
        base.push((j, j, if rng.next().is_multiple_of(2) { d } else { -d }));
        for _ in 0..3 {
            let i = rng.below(n);
            if i != j {
                base.push((i, j, rng.unit()));
            }
        }
    }
    let mut entries = base.clone();
    let mut rng = Lcg(0x55);
    for k in 0..exchanges {
        let j = n + k;
        let r = (7 * k + 3) % n;
        if k % 3 == 2 {
            let (o1, o2) = ((r + 1) % n, (r + 5) % n);
            for &(i, c, v) in &base {
                if c == o1 {
                    entries.push((i, j, v));
                }
                if c == o2 {
                    entries.push((i, j, -0.5 * v));
                }
                if c == r {
                    entries.push((i, j, v * weak));
                }
            }
        } else {
            for _ in 0..4 {
                entries.push((rng.below(n), j, rng.unit()));
            }
            entries.push((r, j, 2.0 + rng.unit()));
        }
    }
    let mut t = crate::Triplets::new(n, n + exchanges);
    for &(i, j, v) in &entries {
        t.push(u32::try_from(i).unwrap(), u32::try_from(j).unwrap(), v);
    }
    let a: CscMatrix = t.to_csc().unwrap();
    let amax = a.val.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let norm = |v: &[f64]| v.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let quality = |lu: &mut LuF64, heading: &[ColumnRef]| {
        #[allow(clippy::cast_precision_loss)] // small integers
        let b: Vec<f64> = (0..n).map(|i| ((i * 37) % 11) as f64 - 5.0).collect();
        let mut x = SparseVec::from_dense(&b);
        lu.ftran(&mut x);
        let xv = x.values();
        let mut r: Vec<f64> = b.iter().map(|&v| -v).collect();
        for (k, c) in heading.iter().enumerate() {
            c.for_each_entry(&a, |i, v| r[i as usize] = v.mul_add(xv[k], r[i as usize]));
        }
        norm(&r) / (f64::EPSILON * (amax * norm(xv) + norm(&b)))
    };
    let opts = LuOptions {
        refactor_interval: 1000,
        fill_factor: 1e9,
        update_multiplier_limit: limit,
        ..LuOptions::default()
    };
    let unlimited = LuOptions {
        update_multiplier_limit: f64::INFINITY,
        ..opts
    };
    let mut heading: Vec<ColumnRef> = (0..n)
        .map(|j| ColumnRef::Structural(Col::from_usize(j)))
        .collect();
    let mut lu = LuF64::new(opts);
    fz(&mut lu, &heading, &a).unwrap();
    let (mut worst, mut refused) = (0.0_f64, 0);
    for k in 0..exchanges {
        let r = (7 * k + 3) % n;
        let entering = ColumnRef::Structural(Col::from_usize(n + k));
        let mut alpha = SparseVec::new(n);
        entering.for_each_entry(&a, |i, v| alpha.set(i, alpha.get(i) + v));
        lu.ftran_for_update(&mut alpha);
        let alpha_r = alpha.get(u32::try_from(r).unwrap());
        let mut trial = heading.clone();
        trial[r] = entering;
        let mut fresh = LuF64::new(opts);
        let regular = fz(&mut fresh, &trial, &a).is_ok();
        let before = lu.clone();
        match lu.update(r, alpha_r) {
            Ok(UpdateOutcome::Updated) if regular => {
                heading = trial;
                assert!(!lt(limit, lu.update_stats().max_multiplier), "(F4)");
                let q = quality(&mut lu, &heading);
                let q0 = quality(&mut fresh, &heading);
                worst = worst.max(q / q0.max(1.0));
            }
            out => {
                if out == Ok(UpdateOutcome::RefactorNeeded(RefactorReason::Unstable)) {
                    let mut probe = before;
                    probe.set_options(unlimited);
                    if probe.update(r, alpha_r) == Ok(UpdateOutcome::Updated) {
                        refused += 1;
                    }
                }
                if out.is_ok() && regular {
                    heading = trial;
                }
                fz(&mut lu, &heading, &a).unwrap();
            }
        }
    }
    (worst, refused)
}

/// Step U4′ (task L1.8): on the sequence with `α_r ≈ 10⁻⁸` of the pilot
/// the updated factor ends up more than `10⁷` times less accurate than a
/// fresh one without the limit (`5.5·10⁹` measured), and within `10⁴` of
/// it with the default limit, which refuses some updates (an infinite
/// limit refuses none). Invariant (F4) is checked after every applied
/// update.
#[test]
fn multiplier_limit_bounds_the_loss_of_the_update() {
    assert_eq!(
        LuOptions::default().update_multiplier_limit.to_bits(),
        1e6_f64.to_bits()
    );
    let (off, none) = multiplier_pilot(1e-8, f64::INFINITY);
    let (on, refused) = multiplier_pilot(1e-8, LuOptions::default().update_multiplier_limit);
    assert!(off > 1e7, "without the limit: {off:e}");
    assert!(on < 1e4, "with the default limit: {on:e}");
    assert_eq!(none, 0);
    assert!(refused > 0);
}

// ---------------------------------------------------------------------------
// The scale of the tolerances (Chapter 5.3; issue #2): `TolScale`.
// ---------------------------------------------------------------------------

/// `opts` with `TolScale::Column`.
fn column_scaled(opts: LuOptions) -> LuOptions {
    LuOptions {
        tol_scale: TolScale::Column,
        ..opts
    }
}

/// The default is `Absolute`, and Rule P keeps the scale (P2).
#[test]
fn tol_scale_defaults_to_absolute() {
    assert_eq!(LuOptions::default().tol_scale, TolScale::Absolute);
    assert_eq!(TolScale::default(), TolScale::Absolute);
    assert_eq!(LuOptions::for_scalar::<f32>().tol_scale, TolScale::Absolute);
    let column = column_scaled(LuOptions::default());
    let f = Lu::<f32>::new(LuOptions {
        tol_scale: TolScale::Column,
        ..LuOptions::for_scalar::<f32>()
    });
    assert_eq!(LuFactor::options(&f).tol_scale, column.tol_scale);
}

/// A convection–diffusion matrix on a `k × k` grid (nonsymmetric,
/// diagonally dominant, so nonsingular), as triplets `(i, j, v)`.
fn grid(k: usize) -> Vec<(usize, usize, f64)> {
    let id = |a: usize, b: usize| a * k + b;
    let mut t = Vec::new();
    for a in 0..k {
        for b in 0..k {
            let i = id(a, b);
            t.push((i, i, 4.5 + 0.3 * count(i * 7 % 5)));
            if a > 0 {
                t.push((i, id(a - 1, b), -1.3));
            }
            if a + 1 < k {
                t.push((i, id(a + 1, b), -0.7));
            }
            if b > 0 {
                t.push((i, id(a, b - 1), -1.1));
            }
            if b + 1 < k {
                t.push((i, id(a, b + 1), -0.9));
            }
        }
    }
    t
}

/// The square matrix of order `n` with triplets `t`.
fn square(n: usize, t: &[(usize, usize, f64)]) -> CscMatrix {
    let tt: Vec<_> = t
        .iter()
        .map(|&(i, j, v)| (Row::from_usize(i), Col::from_usize(j), v))
        .collect();
    CscMatrix::from_triplets(n, n, &tt).unwrap()
}

/// The dense form of a square `CscMatrix`.
fn dense_of(a: &CscMatrix) -> Dense {
    let n = a.n_rows;
    let mut d = vec![vec![0.0; n]; n];
    for (j, col) in (0..n).map(|j| (j, a.col(Col::from_usize(j)))) {
        for (&i, &v) in col.0.iter().zip(col.1) {
            d[i as usize][j] = v;
        }
    }
    d
}

/// The normwise backward error of FTRAN with `f` for `B x = B·(1, 2, …)`.
fn ftran_backward_err(f: &mut LuF64, a: &CscMatrix) -> f64 {
    let b = dense_of(a);
    let xs: Vec<f64> = (0..a.n_rows).map(|i| 1.0 + count(i % 7)).collect();
    let rhs: Vec<f64> = b
        .iter()
        .map(|row| row.iter().zip(&xs).map(|(v, x)| v * x).sum())
        .collect();
    let x = ftran_vec(f, &rhs);
    backward_err(&b, &x, &rhs)
}

/// Issue #2: a nonsingular matrix whose columns are 40 % tiny (largest
/// entry `10⁻¹⁰`, the shape of sherman3's inactive cells) is singular
/// with the absolute tolerance and factorizes, accurately, with
/// `TolScale::Column` — by Algorithm L, with the COLAMD pre-order (L5′)
/// and by a replay (Algorithm R).
#[test]
fn column_scale_factorizes_tiny_columns() {
    let k = 12;
    let n = k * k;
    let base = grid(k);
    let mut beta = vec![0.0_f64; n];
    for &(_, j, v) in &base {
        beta[j] = beta[j].max(v.abs());
    }
    let tiny = |j: usize| j * 2_654_435_761 % 5 < 2;
    let t: Vec<_> = base
        .iter()
        .map(|&(i, j, v)| (i, j, if tiny(j) { v * (1e-10 / beta[j]) } else { v }))
        .collect();
    let a = square(n, &t);
    match LuF64::default().factorize(&a) {
        Err(LuError::Singular {
            rank_deficiency, ..
        }) => assert!(rank_deficiency > 0),
        other => panic!("absolute: {other:?}"),
    }
    for pre in [None, Some(PreOrder::Colamd)] {
        let mut f = LuF64::new(column_scaled(LuOptions::default()));
        f.set_pre_order(pre);
        f.factorize(&a).unwrap();
        assert!(f.check_invariants().is_ok());
        let err = ftran_backward_err(&mut f, &a);
        assert!(err < 1e-13, "{pre:?}: backward error {err:e}");
        f.refactorize_same_pattern(&a).unwrap();
        assert_eq!(f.stats().symbolic_reuses, 1, "{pre:?}");
        let err = ftran_backward_err(&mut f, &a);
        assert!(err < 1e-13, "{pre:?}, replayed: backward error {err:e}");
    }
    // The drop tolerance follows the column: the same matrix times 1e-12
    // keeps its accuracy.
    let t: Vec<_> = base.iter().map(|&(i, j, v)| (i, j, v * 1e-12)).collect();
    let a = square(n, &t);
    let mut f = LuF64::new(column_scaled(LuOptions::default()));
    f.factorize(&a).unwrap();
    let err = ftran_backward_err(&mut f, &a);
    assert!(err < 1e-13, "times 1e-12: backward error {err:e}");
}

/// An exactly singular matrix (a duplicated column) and a numerically
/// singular one (a column equal to another up to relative perturbations
/// of `10⁻¹⁵`) are singular with `TolScale::Column` whatever the
/// magnitude of the matrix; the absolute tolerance accepts the
/// numerically singular one once its columns are large (a pivot of
/// rounding noise), which is the other half of issue #2.
#[test]
fn column_scale_keeps_singular_matrices_singular() {
    let k = 8;
    let n = k * k;
    let base = grid(k);
    let column3: Vec<_> = base.iter().filter(|e| e.1 == 3).copied().collect();
    for scale in [1.0, 1e8, 1e-10] {
        for (label, rel) in [("exact", 0.0), ("numerical", 1e-15)] {
            let mut t: Vec<_> = base
                .iter()
                .filter(|e| e.1 != 7)
                .map(|&(i, j, v)| (i, j, v * scale))
                .collect();
            for (q, &(i, _, v)) in column3.iter().enumerate() {
                t.push((i, 7, v * scale * (1.0 + rel * (count(q) - 1.5))));
            }
            let a = square(n, &t);
            let column = LuF64::new(column_scaled(LuOptions::default())).factorize(&a);
            assert!(
                matches!(
                    column,
                    Err(LuError::Singular {
                        rank_deficiency: 1,
                        ..
                    })
                ),
                "column, {label}, scale {scale:e}: {column:?}"
            );
            let absolute = LuF64::default().factorize(&a);
            let accepted = label == "numerical" && approx_eq(scale, 1e8, 0.0);
            assert_eq!(
                absolute.is_ok(),
                accepted,
                "absolute, {label}, scale {scale:e}"
            );
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(cases(96)))]

    /// Invariant (O2): with `TolScale::Column`, scaling the columns of `A`
    /// by powers of two changes nothing in the factorization but the
    /// scale: the same pivot sequence, the same `L` bit for bit, `U D`,
    /// and FTRAN returns `D⁻¹ x` exactly — for Algorithm L, step L5′ and a
    /// replay by Algorithm R. A dependent basis loses the same columns.
    #[test]
    fn column_scale_is_invariant_under_column_scaling(m in 1_usize..40, kind in 0_usize..4,
                                                      pre in any::<bool>(), singular in any::<bool>(),
                                                      seed in any::<u64>()) {
        let mut rng = Rng::new(seed);
        let (a, mut basis) = gen_basis(&mut rng, m, shape_of(kind), 0);
        if singular && m >= 2 {
            let first = basis[0];
            basis[1] = first;
        }
        let d: Vec<f64> = (0..a.n_cols())
            .map(|_| 2f64.powi(i32::try_from(rng.below(121)).unwrap() - 60))
            .collect();
        let mut ad = a.clone();
        for (j, &dj) in d.iter().enumerate() {
            let (start, end) = (ad.col_ptr[j], ad.col_ptr[j + 1]);
            for v in &mut ad.val[start..end] {
                *v *= dj;
            }
        }
        let scale_of = |c: &ColumnRef| match c {
            ColumnRef::Structural(j) => d[j.index()],
            ColumnRef::Logical(..) => 1.0,
        };
        let opts = column_scaled(LuOptions::default());
        let mut f = LuF64::new(opts);
        let mut g = LuF64::new(opts);
        if pre {
            f.set_pre_order(Some(PreOrder::Colamd));
            g.set_pre_order(Some(PreOrder::Colamd));
        }
        let rf = fz(&mut f, &basis, &a);
        let rg = fz(&mut g, &basis, &ad);
        match (&rf, &rg) {
            (Ok(()), Ok(())) => {}
            (Err(LuError::Singular { cols: cf, .. }), Err(LuError::Singular { cols: cg, .. })) => {
                prop_assert_eq!(cf, cg);
                return Ok(());
            }
            _ => prop_assert!(false, "{:?} vs {:?}", rf, rg),
        }
        for replay in [false, true] {
            if replay {
                f.refactorize_same_pattern(&(&basis[..], &a)).unwrap();
                g.refactorize_same_pattern(&(&basis[..], &ad)).unwrap();
                prop_assert_eq!(f.stats().symbolic_reuses, g.stats().symbolic_reuses);
            }
            prop_assert_eq!(&f.factors.step_row, &g.factors.step_row);
            prop_assert_eq!(&f.factors.step_col, &g.factors.step_col);
            prop_assert_eq!(&f.factors.l_value, &g.factors.l_value);
            prop_assert_eq!(&f.factors.l_index, &g.factors.l_index);
            prop_assert_eq!((f.stats().nnz_l, f.stats().nnz_u), (g.stats().nnz_l, g.stats().nnz_u));
            let rhs = rng.dense_ints(m);
            let x = ftran_vec(&mut f, &rhs);
            let y = ftran_vec(&mut g, &rhs);
            for (k, c) in basis.iter().enumerate() {
                prop_assert_eq!((x[k] / scale_of(c)).to_bits(), y[k].to_bits(), "position {}", k);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Issue #6 — reading the factors: `Lu::triangular_factors` (Chapter 5.3,
// "Reading the factors", Algorithm X, invariants (T1)–(T3)).
// ---------------------------------------------------------------------------

/// The exported factors as dense `L` (unit diagonal added) and `U`.
fn dense_triangular(t: &crate::TriangularFactors) -> (Dense, Dense) {
    let mut l = dense_of(&t.l);
    for (s, row) in l.iter_mut().enumerate() {
        row[s] = 1.0;
    }
    (l, dense_of(&t.u))
}

/// The entrywise oracle of (T2):
/// `|fl(L U) − P B Q|_st ≤ 3 γ_m (|L| |U|)_st + m ε_{q_t}`. Higham (2002, Thm. 9.3) bounds the backward error of the
/// elimination by `γ_m |L| |U|` for any pivot order (the Markowitz order is
/// one); the product formed here in `f64` adds at most `γ_m |L| |U|`, and
/// the third `γ_m` absorbs the rounding of `|L| |U|` itself. Step L6 drops
/// partial values `|s_ij| ≤ ε_j` (`ε_j = ε_drop`, or `ε_drop β_j` with
/// `TolScale::Column`), at most one per entry and step. Returns the largest
/// ratio of the deviation to the bound (`≤ 1` passes) and checks that the
/// export agrees with the internal factors entry by entry.
fn export_ratio(f: &LuF64, b: &Dense) -> f64 {
    let t = f.triangular_factors().expect("a fresh, valid factor");
    assert_eq!(t.check_invariants(), Ok(()));
    let m = t.order();
    let (l, u) = dense_triangular(&t);
    // The export is the stored factor, value for value.
    let (l0, u0, pbq0) = dense_lu(f, b);
    for s in 0..m {
        for c in 0..m {
            assert_eq!(l[s][c].to_bits(), l0[s][c].to_bits(), "L[{s}][{c}]");
            assert_eq!(u[s][c].to_bits(), u0[s][c].to_bits(), "U[{s}][{c}]");
        }
    }
    let pbq: Dense = (0..m)
        .map(|s| {
            (0..m)
                .map(|c| b[t.row_perm.fwd[s] as usize][t.col_perm.fwd[c] as usize])
                .collect()
        })
        .collect();
    assert_eq!(pbq, pbq0);
    let opts = f.options();
    let eps_col = |c: usize| {
        let j = t.col_perm.fwd[c] as usize;
        match opts.tol_scale {
            TolScale::Absolute => opts.drop_tol,
            TolScale::Column => opts.drop_tol * (0..m).fold(0.0_f64, |g, i| g.max(b[i][j].abs())),
        }
    };
    let unit = f64::EPSILON / 2.0;
    let gamma = count(m) * unit / (1.0 - count(m) * unit);
    let lu = mat_mul(&l, &u);
    let abs = |d: &Dense| -> Dense {
        d.iter()
            .map(|r| r.iter().map(|v| v.abs()).collect())
            .collect()
    };
    let mag = mat_mul(&abs(&l), &abs(&u));
    let mut worst = 0.0_f64;
    for s in 0..m {
        for c in 0..m {
            let dev = (lu[s][c] - pbq[s][c]).abs();
            let bound = 3.0 * gamma * mag[s][c] + count(m) * eps_col(c);
            if dev > 0.0 {
                worst = worst.max(if bound > 0.0 {
                    dev / bound
                } else {
                    f64::INFINITY
                });
            }
        }
    }
    worst
}

/// FTRAN with the exported factors, mirroring Algorithm F of Chapter 5.4
/// (steps F1 and F3, exact zeros skipped as there): column-oriented forward
/// substitution with `l`, backward with `u`.
fn ftran_by_export(t: &crate::TriangularFactors, rhs: &[f64]) -> Vec<f64> {
    let m = t.order();
    let mut y: Vec<f64> = t.row_perm.fwd.iter().map(|&p| rhs[p as usize]).collect();
    for s in 0..m {
        let ys = y[s];
        if is_exact_zero(ys) {
            continue;
        }
        let (rows, vals) = t.l.col(Col::from_usize(s));
        for (&i, &v) in rows.iter().zip(vals) {
            y[i as usize] -= v * ys;
        }
    }
    let mut x = vec![0.0; m];
    for s in (0..m).rev() {
        let (rows, vals) = t.u.col(Col::from_usize(s));
        let k = rows.len() - 1;
        let z = y[s] / vals[k];
        x[t.col_perm.fwd[s] as usize] = z;
        if is_exact_zero(z) {
            continue;
        }
        for (&i, &v) in rows[..k].iter().zip(&vals[..k]) {
            y[i as usize] -= v * z;
        }
    }
    x
}

/// (T2), second half: the substitutions with the export give the dense
/// FTRAN of the factor bit for bit.
fn assert_export_solves_like_ftran(f: &mut LuF64, rng: &mut Rng) {
    let t = f.triangular_factors().unwrap();
    let opts = *f.options();
    f.set_options(mode(opts, false));
    for _ in 0..3 {
        let rhs = rng.dense_ints(f.m());
        let x = ftran_vec(f, &rhs);
        let xe = ftran_by_export(&t, &rhs);
        let same = x.iter().zip(&xe).all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(same, "dense FTRAN {x:?} vs export {xe:?}");
    }
    f.set_options(opts);
}

/// (T3): a clone that exported its factors solves exactly as one that did
/// not, in both solve algorithms, through the alternation policy.
fn assert_export_changes_nothing(f: &LuF64, rng: &mut Rng) {
    let mut a = f.clone();
    let mut b = f.clone();
    let before = b.triangular_factors();
    assert!(before.is_some());
    let m = f.m();
    for k in 0..6 {
        let v = if k % 2 == 0 {
            SparseVec::from_dense(&rng.dense_ints(m))
        } else {
            sparse_rhs(rng, m, 1 + m / 8)
        };
        let (mut va, mut vb) = (v.clone(), v);
        if k % 3 == 2 {
            a.btran(&mut va);
            b.btran(&mut vb);
        } else {
            a.ftran(&mut va);
            b.ftran(&mut vb);
        }
        let same = va
            .values()
            .iter()
            .zip(vb.values())
            .all(|(x, y)| x.to_bits() == y.to_bits());
        assert!(same, "solve {k} changed after the export");
    }
    assert_eq!(b.triangular_factors(), before);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(cases(96)))]

    /// Issue #6, (T1)–(T3) on random sparse, dense, quasi-triangular, slack
    /// and triangular bases, with both scales of the tolerances and both
    /// bump orders: the export is the stored factor, `L U` reconstructs
    /// `P B Q` within the bound of `export_ratio`, the substitutions with it
    /// are the dense FTRAN bit for bit, and exporting changes nothing.
    #[test]
    fn triangular_factors_reconstruct_pbq(m in 1_usize..40, kind in 0_usize..5,
                                          column in any::<bool>(), pre in any::<bool>(),
                                          seed in any::<u64>()) {
        let mut rng = Rng::new(seed);
        let shape = if kind == 4 { TRIANGULAR } else { shape_of(kind) };
        let (a, basis) = gen_basis(&mut rng, m, shape, 0);
        let opts = if column { column_scaled(LuOptions::default()) } else { LuOptions::default() };
        let mut f = LuF64::new(opts);
        f.set_pre_order(pre.then_some(PreOrder::Colamd));
        fz(&mut f, &basis, &a).unwrap();
        let b = dense_basis(&basis, &a);
        let r = export_ratio(&f, &b);
        prop_assert!(r <= 1.0, "deviation / bound = {}", r);
        assert_export_solves_like_ftran(&mut f, &mut rng);
        assert_export_changes_nothing(&f, &mut rng);
        // After a replay of the sequence (Algorithm R) the factor is fresh too.
        f.refactorize_same_pattern(&(basis.as_slice(), &a)).unwrap();
        let r = export_ratio(&f, &b);
        prop_assert!(r <= 1.0, "replayed: deviation / bound = {}", r);
    }
}

/// Issue #6 on the fixtures of the crate: the bump of Example 5.2, the
/// slack basis of Example 5.1, the convection–diffusion grid with tiny
/// columns of issue #2 (`TolScale::Column`, both bump orders), and a
/// matrix whose elimination drops a partial value (`δ = 10⁻¹³ ≤ ε_drop`).
#[test]
fn triangular_factors_on_fixtures() {
    let mut rng = Rng::new(6);
    // Example 5.2.
    let t = [
        (0, 0, 4.0),
        (1, 0, 1.0),
        (0, 1, 1.0),
        (1, 1, 4.0),
        (2, 1, 1.0),
        (1, 2, 1.0),
        (2, 2, 4.0),
    ];
    let a = square(3, &t);
    let mut f = LuF64::default();
    f.factorize(&a).unwrap();
    assert!(export_ratio(&f, &dense_of(&a)) <= 1.0);
    assert_export_solves_like_ftran(&mut f, &mut rng);
    // Example 5.1: L empty, U = diag(±1).
    let basis: Vec<ColumnRef> = (0..6)
        .map(|i| ColumnRef::Logical(Row::from_usize((i + 2) % 6), Sign::Minus))
        .collect();
    let z = CscMatrix::zeros(6, 0);
    let f = factor_ok(&basis, &z);
    let tf = f.triangular_factors().unwrap();
    assert_eq!((tf.l.nnz(), tf.u.nnz(), tf.order()), (0, 6, 6));
    assert!(tf.u.val.iter().all(|&v| approx_eq(v, -1.0, 0.0)));
    // The grid with 40 % tiny columns, relative tolerances.
    let k = 10;
    let base = grid(k);
    let n = k * k;
    let mut beta = vec![0.0_f64; n];
    for &(_, j, v) in &base {
        beta[j] = beta[j].max(v.abs());
    }
    let tiny = |j: usize| j * 2_654_435_761 % 5 < 2;
    let t: Vec<_> = base
        .iter()
        .map(|&(i, j, v)| (i, j, if tiny(j) { v * (1e-10 / beta[j]) } else { v }))
        .collect();
    let a = square(n, &t);
    for pre in [None, Some(PreOrder::Colamd)] {
        let mut f = LuF64::new(column_scaled(LuOptions::default()));
        f.set_pre_order(pre);
        f.factorize(&a).unwrap();
        let r = export_ratio(&f, &dense_of(&a));
        assert!(r <= 1.0, "{pre:?}: {r}");
        assert_export_solves_like_ftran(&mut f, &mut rng);
        assert_export_changes_nothing(&f, &mut rng);
    }
    // A dropped partial value: the pivot (0, 0) has the least Markowitz
    // merit, and eliminating it leaves `0.5 + δ − 0.5 = δ` at (1, 1),
    // below ε_drop = 10⁻¹².
    let delta = 1e-13;
    let t = [
        (0, 0, 2.0),
        (1, 0, 1.0),
        (0, 1, 1.0),
        (1, 1, 0.5 + delta),
        (2, 1, 1.0),
        (3, 1, 1.0),
        (1, 2, 1.0),
        (2, 2, 2.0),
        (3, 2, 0.3),
        (1, 3, 1.0),
        (2, 3, 0.5),
        (3, 3, 3.0),
    ];
    let a = square(4, &t);
    let mut f = LuF64::default();
    f.factorize(&a).unwrap();
    let r = export_ratio(&f, &dense_of(&a));
    // The dropped `δ` is the deviation, `δ / (4 ε_drop) = 0.025` of the
    // bound: the drop term of (T2) is needed and suffices.
    assert!(r <= 1.0 && r > 0.02, "with a drop: {r}");
}

/// Issue #6, step X1: `None` before any factorization, after a singular
/// one and after a Forrest–Tomlin update; `Some` again after a fresh
/// factorization; an update refused as singular leaves the factor — and
/// its export — as it was.
#[test]
fn triangular_factors_only_for_a_fresh_factor() {
    assert!(LuF64::default().triangular_factors().is_none());
    let mut rng = Rng::new(66);
    let m = 12;
    let (a, mut basis) = gen_basis(&mut rng, m, SPARSE, m);
    let mut f = LuF64::default();
    // Singular: a duplicated column.
    let mut dup = basis.clone();
    dup[1] = dup[0];
    assert!(fz(&mut f, &dup, &a).is_err());
    assert!(f.triangular_factors().is_none());
    fz(&mut f, &basis, &a).unwrap();
    let fresh = f.triangular_factors().unwrap();
    // A refused (singular) update: the factor is unchanged.
    let b = dense_basis(&basis, &a);
    let r = 3;
    let mut v = rng.dense_ints(m);
    v[r] = 0.0;
    let aq: Vec<f64> = (0..m)
        .map(|i| (0..m).map(|k| b[i][k] * v[k]).sum())
        .collect();
    let mut w = SparseVec::from_dense(&aq);
    f.ftran_for_update(&mut w);
    assert!(f.update(r, w.values()[r]).is_err());
    assert_eq!(f.triangular_factors().as_ref(), Some(&fresh));
    // An applied update.
    let cand = ColumnRef::Structural(Col::from_usize(a.n_cols() - 1));
    let (r, out) = exchange(&mut f, &mut rng, &a, cand);
    assert_eq!(out.unwrap(), UpdateOutcome::Updated);
    basis[r] = cand;
    assert_eq!(f.update_stats().updates, 1);
    assert!(f.triangular_factors().is_none());
    // Refactorized: fresh again, and it is the factor of the new basis.
    fz(&mut f, &basis, &a).unwrap();
    assert!(export_ratio(&f, &dense_basis(&basis, &a)) <= 1.0);
}

/// (T1): `check_invariants` refuses the mutations a consumer could make by
/// hand — a permutation that is not one, an entry of `L` on the diagonal,
/// a missing diagonal of `U`, an order that does not match.
#[test]
fn triangular_factors_invariants_catch_mutations() {
    let mut rng = Rng::new(7);
    let (a, basis) = gen_basis(&mut rng, 15, DENSE, 0);
    let f = factor_ok(&basis, &a);
    let t = f.triangular_factors().unwrap();
    assert_eq!(t.check_invariants(), Ok(()));
    let mut bad = t.clone();
    bad.row_perm.fwd.swap(0, 1); // inv no longer matches
    assert!(bad.check_invariants().is_err());
    let mut bad = t.clone();
    // Column 0 of L gets an entry at row 0 (on the diagonal).
    bad.l.row_idx.insert(0, 0);
    bad.l.val.insert(0, 1.0);
    for p in bad.l.col_ptr.iter_mut().skip(1) {
        *p += 1;
    }
    assert!(bad.check_invariants().is_err());
    let mut bad = t.clone();
    // The diagonal of column 0 of U removed.
    bad.u.row_idx.remove(0);
    bad.u.val.remove(0);
    for p in bad.u.col_ptr.iter_mut().skip(1) {
        *p -= 1;
    }
    assert!(bad.check_invariants().is_err());
    let mut bad = t;
    bad.u.n_rows += 1;
    assert!(bad.check_invariants().is_err());
}

// ---------------------------------------------------------------------------
// Issue #1 — the condition estimate of a factor: `KktSolver::condition_estimate`
// (Chapter 5.14, Algorithm H, (H1′) and (H2′)).
// ---------------------------------------------------------------------------

/// The dense symmetric matrix of the lower triangle `k`.
fn dense_sym(k: &CscMatrix) -> Dense {
    let n = k.n_rows;
    let mut d = vec![vec![0.0; n]; n];
    for j in 0..n {
        let (rows, vals) = k.col(Col::from_usize(j));
        for (&i, &v) in rows.iter().zip(vals) {
            let i = i as usize;
            if i >= j {
                d[i][j] = v;
                d[j][i] = v;
            }
        }
    }
    d
}

fn norm1_dense(m: &Dense) -> f64 {
    (0..m.len())
        .map(|j| m.iter().map(|r| r[j].abs()).sum::<f64>())
        .fold(0.0, f64::max)
}

/// The counts of a run of [`condition_case`]: cases, estimates within a
/// factor 3 and 10 of `‖K⁻¹‖₁`.
#[derive(Default)]
struct WithinCounts {
    cases: usize,
    within3: usize,
    within10: usize,
}

/// One unregularized `LBLᵀ` of `k` (inertia from the dense inverse's
/// absence of failure is not needed: the declared form is the found one)
/// and its estimate against `‖K⁻¹‖₁` by the dense inverse. `None` if `k`
/// does not factorize or is numerically singular for the dense oracle.
fn condition_case<S: KktSolver<f64>>(
    s: &S,
    k: &CscMatrix,
    n_primal: usize,
) -> Option<(f64, f64, f64)> {
    let n = k.n_rows;
    let form = crate::KktForm::Augmented {
        n_primal,
        n_dual: n - n_primal,
    };
    let sym = s.analyze(&k.pattern(), form, &crate::Amd::default()).ok()?;
    let (num, _) = s.factorize(&sym, k, crate::Regularization::none()).ok()?;
    let d = dense_sym(k);
    let exact = norm1_dense(&dense_inverse(&d)?);
    let c = s.condition_estimate(&num, k);
    assert!(
        approx_eq(c.norm, norm1_dense(&d), 1e-15),
        "{} vs {}",
        c.norm,
        norm1_dense(&d)
    );
    Some((c.inverse_norm, exact, c.rcond()))
}

/// (H1′) on the random KKT systems of the backends' tests (start and
/// middle regimes of `D`, `A` of full row rank where it factorizes), with
/// the unregularized `LBLᵀ` of `SupernodalLdl`: the estimate never exceeds
/// `‖K⁻¹‖₁` beyond the first-order difference `κ₁(K) u` between `K⁻¹` and
/// the inverse the solves apply (`F̂ = K + E`, with a margin of 10³), and is
/// within a factor 10 in at least 99 % of the cases.
#[test]
fn condition_estimate_bounds_the_inverse_from_below() {
    use crate::tests::kkt_gen::kkt;
    let s = crate::SupernodalLdl::<f64>::default();
    let mut w = WithinCounts::default();
    for seed in 0..600_u64 {
        let m = 1 + usize::try_from(seed % 12).unwrap();
        let n = m + usize::try_from(seed % 7).unwrap();
        let spread = [0.0, 2.0, 4.0][usize::try_from(seed % 3).unwrap()];
        let (aug, _, _) = kkt(m, n, spread, seed.wrapping_mul(0x9E37_79B9) + 1);
        let Some((est, exact, rcond)) = condition_case(&s, &aug, n) else {
            continue;
        };
        let kappa = exact * norm1_dense(&dense_sym(&aug));
        let slack = 1.0 + 1e3 * kappa * f64::EPSILON;
        assert!(
            est <= exact * slack,
            "seed {seed}: estimate {est} > ‖K⁻¹‖₁ {exact} (κ {kappa:e})"
        );
        assert!(rcond > 0.0 && rcond <= 1.0);
        w.cases += 1;
        w.within3 += usize::from(est * 3.0 >= exact);
        w.within10 += usize::from(est * 10.0 >= exact);
    }
    assert!(w.cases >= 300, "only {} factorized", w.cases);
    assert!(
        w.within10 * 100 >= w.cases * 99,
        "{} of {} within 10",
        w.within10,
        w.cases
    );
    assert!(w.within3 <= w.within10);
}

/// `rcond` follows a planted small eigenvalue: `K = G Λ Gᵀ` (order 12,
/// `G` a product of 40 Givens rotations, `Λ = ±(1 + u_i)` but one
/// eigenvalue `10⁻ᵏ`), factorized by the unregularized `LBLᵀ` with its
/// inertia declared. The estimate of `‖K⁻¹‖₁` is within a factor 10 of the
/// dense one, so `rcond` is within a factor 10 above the true `1/κ₁(K)`,
/// itself at most `10⁻ᵏ` (`‖K‖₁ ≥ ‖K‖₂ ≥ 1`, `‖K⁻¹‖₁ ≥ 10ᵏ`).
#[test]
fn condition_estimate_tracks_a_planted_eigenvalue() {
    let n = 12;
    let mut rng = Rng::new(1);
    let s = crate::SupernodalLdl::<f64>::default();
    for k in [1, 2, 4, 6, 8, 10, 12] {
        let mut g: Dense = (0..n)
            .map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
            .collect();
        for _ in 0..40 {
            let (p, q) = (rng.below(n), rng.below(n));
            if p == q {
                continue;
            }
            let t = count(rng.below(1000) + 1) / 1000.0 * std::f64::consts::PI;
            let (c, sn) = (t.cos(), t.sin());
            for row in &mut g {
                let (a, b) = (row[p], row[q]);
                row[p] = c * a - sn * b;
                row[q] = sn * a + c * b;
            }
        }
        let lambda: Vec<f64> = (0..n)
            .map(|i| {
                if i == 0 {
                    10f64.powi(-k)
                } else {
                    let v = 1.0 + count(rng.below(100)) / 100.0;
                    if i % 2 == 0 { v } else { -v }
                }
            })
            .collect();
        let negative = lambda.iter().filter(|&&v| v < 0.0).count();
        let mut t = Vec::new();
        for i in 0..n {
            for j in 0..=i {
                let v: f64 = (0..n).map(|l| g[i][l] * lambda[l] * g[j][l]).sum();
                if v != 0.0 {
                    t.push((Row::from_usize(i), Col::from_usize(j), v));
                }
            }
        }
        let kk = CscMatrix::from_triplets(n, n, &t).unwrap();
        let (est, exact, rcond) = condition_case(&s, &kk, negative).expect("factorizes");
        let truth = 1.0 / (exact * norm1_dense(&dense_sym(&kk)));
        assert!(
            est * 10.0 >= exact && est <= exact * (1.0 + 1e-3),
            "k = {k}: {est} vs {exact}"
        );
        assert!(
            rcond >= truth * (1.0 - 1e-3) && rcond <= truth * 10.0,
            "k = {k}: rcond {rcond:e}, 1/κ₁ {truth:e}"
        );
        assert!(rcond <= 10f64.powi(1 - k), "k = {k}: rcond {rcond:e}");
    }
}

/// Issue #1: `K` singular only numerically. `K = [−D, Aᵀ; A, 0]` with
/// `A = B C + η E` (`8 × 12`; `B` of `8 × 7`, `C` of `7 × 12`, `E` dense,
/// all entries non-dyadic, so `A` is structurally of full rank and its
/// smallest singular value is of the order of `η`; `κ(K) ~ η⁻²`).
/// With `η = 10⁻⁷` (`κ ~ 10¹⁴`, past the dense oracle's pivot test) most
/// seeds factorize without an error under the unregularized `LBLᵀ` — the
/// case of the issue — and every one that does shows `rcond ≤ 100 u`;
/// with `η = 10⁻⁴` (`κ ~ 10⁹–10¹⁰`) all factorize and `rcond` is within
/// a factor 10 above the dense `1/κ₁(K)`.
#[test]
#[allow(clippy::needless_range_loop)] // matrix notation
fn condition_estimate_flags_numerically_singular_systems() {
    let s = crate::SupernodalLdl::<f64>::default();
    let (m, n) = (8, 12);
    let form = crate::KktForm::Augmented {
        n_primal: n,
        n_dual: m,
    };
    let system = |seed: u64, eta: f64| {
        let mut rng = Rng::new(2 * seed + 1);
        let mut unit = || count(rng.below(1_000_000) + 1) / 999_983.0 - 0.5;
        let b: Dense = (0..m)
            .map(|_| (0..m - 1).map(|_| unit()).collect())
            .collect();
        let c: Dense = (0..m - 1)
            .map(|_| (0..n).map(|_| unit()).collect())
            .collect();
        let mut t = Vec::new();
        for j in 0..n {
            t.push((
                Row::from_usize(j),
                Col::from_usize(j),
                -10f64.powf(2.0 * unit()),
            ));
        }
        for (i, bi) in b.iter().enumerate() {
            for j in 0..n {
                let v = (0..m - 1).map(|l| bi[l] * c[l][j]).sum::<f64>() + eta * unit();
                t.push((Row::from_usize(n + i), Col::from_usize(j), v));
            }
        }
        CscMatrix::from_triplets(n + m, n + m, &t).unwrap()
    };
    let rc = |k: &CscMatrix| {
        let sym = s
            .analyze(&k.pattern(), form, &crate::Amd::default())
            .unwrap();
        s.factorize(&sym, k, crate::Regularization::none())
            .ok()
            .map(|(num, _)| s.condition_estimate(&num, k).rcond())
    };
    let mut silent = 0;
    for seed in 1..=20_u64 {
        if let Some(r) = rc(&system(seed, 1e-7)) {
            assert!(
                r <= 100.0 * f64::EPSILON,
                "seed {seed}, η = 1e-7: rcond {r:e}"
            );
            silent += 1;
        }
        let k = system(seed, 1e-4);
        let r = rc(&k).expect("η = 1e-4 factorizes");
        let d = dense_sym(&k);
        let truth = 1.0 / (norm1_dense(&dense_inverse(&d).unwrap()) * norm1_dense(&d));
        assert!(
            r >= truth * (1.0 - 1e-2) && r <= truth * 10.0,
            "seed {seed}, η = 1e-4: rcond {r:e}, 1/κ₁ {truth:e}"
        );
    }
    assert!(
        silent >= 5,
        "only {silent} numerically singular systems factorized"
    );
}

/// (H2′): the estimate only solves — the factor solves exactly as before —
/// and the regularized factor is estimated against `F = K_reg` (here
/// `K + S⁻¹ Σ S⁻¹`, the default shifts in the equilibrated matrix, no
/// bump on these systems): never above its `‖F⁻¹‖₁`. With `faer`, the
/// `FaerLdl` backend inherits the same method and agrees on the
/// unregularized estimate to rounding.
#[test]
fn condition_estimate_reads_the_factor_only() {
    use crate::tests::kkt_gen::{kkt, rhs};
    use crate::{Amd, Regularization, SupernodalLdl};
    let s = SupernodalLdl::<f64>::default();
    for seed in 1..40_u64 {
        let (m, n) = (6, 9);
        let (aug, _, form) = kkt(m, n, 2.0, seed);
        let sym = s.analyze(&aug.pattern(), form, &Amd::default()).unwrap();
        let reg = Regularization::default();
        let (num, _) = s.factorize(&sym, &aug, reg).unwrap();
        let b = rhs(n + m, seed);
        let mut x0 = b.clone();
        s.solve(&num, &mut x0);
        let c = s.condition_estimate(&num, &aug);
        let mut x1 = b.clone();
        s.solve(&num, &mut x1);
        assert!(x0.iter().zip(&x1).all(|(a, b)| a.to_bits() == b.to_bits()));
        // F = K + S⁻¹ Σ S⁻¹ (Algorithm K, ShiftScale::Equilibrated).
        let mut f = dense_sym(&aug);
        for (j, &sj) in num.scale().iter().enumerate() {
            f[j][j] += if j < n { -reg.primal } else { reg.dual } / (sj * sj);
        }
        let exact = norm1_dense(&dense_inverse(&f).unwrap());
        assert!(
            c.inverse_norm <= exact * (1.0 + 1e-6),
            "seed {seed}: {} > {exact}",
            c.inverse_norm
        );
        #[cfg(feature = "faer")]
        {
            let fl = crate::FaerLdl::default();
            if let (Some((a, _, _)), Some((b, _, _))) =
                (condition_case(&s, &aug, n), condition_case(&fl, &aug, n))
            {
                assert!(
                    approx_eq(a, b, 1e-6),
                    "seed {seed}: supernodal {a} vs faer {b}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// SX13 — the triangular phase and the work arrays: the same factors, bit for bit.
// ---------------------------------------------------------------------------

/// Everything a factorization stores, as bits and in its storage order:
/// the pivot sequence, `L` (etas in order), the diagonal, `U` by rows and
/// by columns (each line in its order), and the counts of the phases. Two
/// factors with the same fingerprint solve with the same bits.
fn fingerprint(f: &LuF64) -> Vec<u64> {
    let fs = &f.factors;
    let mut out: Vec<u64> = Vec::new();
    let s = f.stats();
    out.extend(
        [
            s.m,
            s.nnz_basis,
            s.col_singletons,
            s.row_singletons,
            s.markowitz_pivots,
            s.nnz_l,
            s.nnz_u,
        ]
        .map(|n| n as u64),
    );
    out.extend([s.max_basis.to_bits(), s.max_u.to_bits(), s.growth.to_bits()]);
    out.extend(fs.step_row.iter().map(|&p| u64::from(p)));
    out.extend(fs.step_col.iter().map(|&q| u64::from(q)));
    out.extend(fs.l_start.iter().map(|&k| k as u64));
    out.extend(fs.l_pivot.iter().map(|&p| u64::from(p)));
    out.extend(fs.l_index.iter().map(|&i| u64::from(i)));
    out.extend(fs.l_value.iter().map(|v| v.to_bits()));
    out.extend(fs.diag.iter().map(|v| v.to_bits()));
    for store in [&fs.u_rows, &fs.u_cols] {
        for l in 0..fs.m {
            let (idx, val) = store.line(l);
            out.push(idx.len() as u64);
            out.extend(idx.iter().map(|&i| u64::from(i)));
            out.extend(val.iter().map(|v| v.to_bits()));
        }
    }
    out
}

/// The outcome of a factorization: the fingerprint, or the error (with
/// the dead positions and the rows without pivot) and the counts.
fn outcome(f: &LuF64, r: Result<(), LuError>) -> (Result<Vec<u64>, LuError>, [usize; 3]) {
    let s = f.stats();
    let counts = [s.col_singletons, s.row_singletons, s.markowitz_pivots];
    (r.map(|()| fingerprint(f)), counts)
}

/// A basis that exercises every branch of Algorithm L: the generated
/// shapes, plus (by `twist`) a duplicated column (structurally singular),
/// a column scaled below `τ_abs` (dead in L3 or in the search), entries
/// below `ε_drop` (the `tiny` columns) and a row whose only entry is too
/// small to be a row singleton.
fn sx13_matrix(rng: &mut Rng, m: usize, kind: usize, twist: usize) -> CscMatrix {
    let shape = [SPARSE, DENSE, QUASI_TRIANGULAR, SLACK, TRIANGULAR][kind % 5];
    let (a, basis) = gen_basis(rng, m, shape, 0);
    let mut t: Vec<(Row, Col, f64)> = Vec::new();
    for (k, c) in basis.iter().enumerate() {
        c.for_each_entry(&a, |i, v| {
            t.push((Row::from_usize(i as usize), Col::from_usize(k), v));
        });
    }
    if m >= 2 {
        let (p, q) = (rng.below(m), rng.below(m));
        match twist % 5 {
            1 if p != q => {
                // Column q becomes a copy of column p.
                t.retain(|&(_, j, _)| j.index() != q);
                let copy: Vec<_> = t
                    .iter()
                    .filter(|&&(_, j, _)| j.index() == p)
                    .map(|&(i, _, v)| (i, Col::from_usize(q), v))
                    .collect();
                t.extend(copy);
            }
            2 => {
                // Column p below the absolute pivot tolerance.
                for e in &mut t {
                    if e.1.index() == p {
                        e.2 *= 1e-12;
                    }
                }
            }
            3 => {
                // Some entries below the drop tolerance.
                for e in &mut t {
                    if rng.chance(1, 6) {
                        e.2 *= 1e-16;
                    }
                }
            }
            4 => {
                // Row p: tiny everywhere.
                for e in &mut t {
                    if e.0.index() == p {
                        e.2 *= 1e-12;
                    }
                }
            }
            _ => {}
        }
    }
    CscMatrix::from_triplets(m, m, &t).unwrap()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(cases(96)))]

    /// SX13: the work arrays kept between factorizations change nothing.
    /// One factor that has already factorized other matrices (of other
    /// orders, singular ones included) gives, bit for bit, the factors and
    /// the errors of a fresh factor, with either pre-order of the bump.
    #[test]
    fn reused_work_arrays_give_the_same_factors(
        seed in any::<u64>(),
        sizes in proptest::collection::vec((1_usize..45, 0_usize..5, 0_usize..5), 1..6),
        colamd in any::<bool>(),
    ) {
        let mut rng = Rng::new(seed);
        let pre = colamd.then_some(PreOrder::Colamd);
        let mut reused = LuF64::default();
        reused.set_pre_order(pre);
        for &(m, kind, twist) in &sizes {
            let a = sx13_matrix(&mut rng, m, kind, twist);
            let mut fresh = LuF64::default();
            fresh.set_pre_order(pre);
            let r_fresh = fresh.factorize(&a);
            let r_reused = reused.factorize(&a);
            prop_assert_eq!(outcome(&fresh, r_fresh), outcome(&reused, r_reused));
        }
    }

    /// SX13: the triangular phase on the windows leaves the elimination in
    /// the state the file-based phase of before left it — the same files,
    /// line by line in the same order, the same count lists bucket by
    /// bucket in the same order, the same steps, `L` and `U` rows — and the
    /// whole factorization gives the same factors and the same errors, bit
    /// for bit, with either pre-order of the bump and either scale of the
    /// tolerances.
    #[test]
    fn window_triangular_phase_matches_the_files(
        m in 1_usize..60,
        kind in 0_usize..5,
        twist in 0_usize..5,
        seed in any::<u64>(),
        colamd in any::<bool>(),
        column in any::<bool>(),
    ) {
        let mut rng = Rng::new(seed);
        let a = sx13_matrix(&mut rng, m, kind, twist);
        let opts = if column { column_scaled(LuOptions::default()) } else { LuOptions::default() };
        let (new, old) = crate::factor::triangular_snapshots::<f64, _>(&a, opts);
        prop_assert_eq!(new, old);
        let pre = colamd.then_some(PreOrder::Colamd);
        let mut f_new = LuF64::new(opts);
        f_new.set_pre_order(pre);
        let mut f_old = LuF64::new(opts);
        f_old.set_pre_order(pre);
        let r_new = f_new.factorize(&a);
        let r_old = f_old.factorize_reference(&a);
        prop_assert_eq!(outcome(&f_new, r_new), outcome(&f_old, r_old));
    }
}

/// SX13 on simplex-like bases with logicals and extra columns (the
/// `(heading, A)` source of the simplex method), including bases with a
/// repeated column: the new triangular phase against the old one.
#[test]
fn window_triangular_phase_matches_the_files_on_headings() {
    for seed in 1..200_u64 {
        let mut rng = Rng::new(seed);
        let m = 1 + rng.below(80);
        let shape = shape_of(rng.below(4));
        let (a, mut basis) = gen_basis(&mut rng, m, shape, 4);
        if seed % 3 == 0 && m > 1 {
            let (p, q) = (rng.below(m), rng.below(m));
            basis[p] = basis[q];
        }
        let (new, old) =
            crate::factor::triangular_snapshots::<f64, _>(&(&basis[..], &a), LuOptions::default());
        assert_eq!(new, old, "seed {seed}");
        let mut f_new = LuF64::default();
        let mut f_old = LuF64::default();
        let r_new = f_new.factorize(&(&basis[..], &a));
        let r_old = f_old.factorize_reference(&(&basis[..], &a));
        assert_eq!(
            outcome(&f_new, r_new),
            outcome(&f_old, r_old),
            "seed {seed}"
        );
    }
}

/// LU2: a matrix whose bump has a dense core — `core` rows and columns
/// filled with probability `dens`/8 — inside a sparse, diagonally
/// dominated rest, with values drawn from a few powers of two (`ties`:
/// many equal magnitudes, so the column maximum is attained more than
/// once and removals of the maximum happen) or from a continuum.
fn lu2_matrix(rng: &mut Rng, m: usize, core: usize, dens: usize, ties: bool) -> CscMatrix {
    let val = |rng: &mut Rng| {
        let sign = if rng.chance(1, 2) { -1.0 } else { 1.0 };
        if ties {
            sign * [0.25, 0.5, 1.0, 2.0][rng.below(4)]
        } else {
            sign * (0.1 + f64::from(u32::try_from(rng.below(1 << 20)).unwrap()) / 1_048_576.0)
        }
    };
    let core = core.min(m);
    let mut t: Vec<(Row, Col, f64)> = Vec::new();
    for j in 0..m {
        let mut rows: Vec<usize> = Vec::new();
        if j < core {
            for i in 0..core {
                if i == j || rng.chance(dens, 8) {
                    rows.push(i);
                }
            }
        } else {
            rows.push(j);
        }
        for _ in 0..rng.below(3) {
            let i = rng.below(m);
            if !rows.contains(&i) {
                rows.push(i);
            }
        }
        for i in rows {
            t.push((Row::from_usize(i), Col::from_usize(j), val(rng)));
        }
    }
    CscMatrix::from_triplets(m, m, &t).unwrap()
}

/// LU2: the factorization with the column maxima of Algorithm G against
/// the pass of before (`Scan::Reference`), bit for bit: the fingerprint
/// (steps, `L`, `U` by rows and by columns in storage order, statistics)
/// or the error.
fn assert_lu2_same(
    a: &CscMatrix,
    opts: LuOptions,
    pre: Option<PreOrder>,
) -> Result<(), TestCaseError> {
    use crate::factor::{Scan, with_scan};
    let run = |mode: Scan| {
        with_scan(mode, || {
            let mut f = LuF64::new(opts);
            f.set_pre_order(pre);
            let r = f.factorize(a);
            outcome(&f, r)
        })
    };
    prop_assert_eq!(run(Scan::Auto), run(Scan::Reference));
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(cases(96)))]

    /// LU2: Algorithm G changes no bit of the factors, on bases with a
    /// dense core (ties or no ties at the column maxima), with either
    /// pre-order of the bump and either scale of the tolerances.
    #[test]
    fn cached_column_maxima_give_the_same_factors(
        m in 2_usize..70,
        core in 2_usize..40,
        dens in 1_usize..8,
        ties in any::<bool>(),
        seed in any::<u64>(),
        colamd in any::<bool>(),
        column in any::<bool>(),
    ) {
        let mut rng = Rng::new(seed);
        let a = lu2_matrix(&mut rng, m, core, dens, ties);
        let opts = if column { column_scaled(LuOptions::default()) } else { LuOptions::default() };
        assert_lu2_same(&a, opts, colamd.then_some(PreOrder::Colamd))?;
    }

    /// LU2: the same on the bases of task SX13 (singular, dead and
    /// negligible columns, every shape).
    #[test]
    fn cached_column_maxima_on_sx13_bases(
        m in 1_usize..60,
        kind in 0_usize..5,
        twist in 0_usize..5,
        seed in any::<u64>(),
        column in any::<bool>(),
    ) {
        let mut rng = Rng::new(seed);
        let a = sx13_matrix(&mut rng, m, kind, twist);
        let opts = if column { column_scaled(LuOptions::default()) } else { LuOptions::default() };
        assert_lu2_same(&a, opts, None)?;
    }
}

/// LU2: larger bases with a dense core, where the cache is hit, dropped
/// by updates and by removals of the maximum many times per pivot.
#[test]
fn cached_column_maxima_on_large_cores() {
    for seed in 1..13_u64 {
        let mut rng = Rng::new(seed);
        let m = 150 + rng.below(150);
        let (core, dens) = (60 + rng.below(60), 1 + rng.below(3));
        let a = lu2_matrix(&mut rng, m, core, dens, seed % 2 == 0);
        assert_lu2_same(&a, LuOptions::default(), None).unwrap();
    }
}

// ---------------------------------------------------------------------------
// Generators of KKT systems (Chapters 5.15 and 5.17).
// ---------------------------------------------------------------------------

/// Random KKT systems for the tests of the backends (task L1.6a; the
/// generator of the `FaerLdl` tests of L1.5, shared).
pub(crate) mod kkt_gen {
    use crate::real::is_exact_zero;
    use crate::{Col, CscMatrix, KktForm, Row};

    /// xorshift in `[0, 1)`.
    pub(crate) struct Rng(pub(crate) u64);
    impl Rng {
        pub(crate) fn unit(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            #[allow(clippy::cast_precision_loss)]
            let u = (self.0 >> 11) as f64 / (1_u64 << 53) as f64;
            u
        }
    }

    /// A random sparse `m × n` matrix with a nonzero in every row (full
    /// row rank with probability one) and the KKT systems built from it
    /// with `D = 10^{±spread·u}`: the lower triangles of the augmented
    /// system and of the normal equations, and the augmented form.
    pub(crate) fn kkt(
        m: usize,
        n: usize,
        spread: f64,
        seed: u64,
    ) -> (CscMatrix, CscMatrix, KktForm) {
        let mut r = Rng(seed | 1);
        let mut a = Vec::new();
        for i in 0..m {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                clippy::cast_precision_loss
            )]
            let j = (r.unit() * n as f64) as usize % n;
            a.push((i, j, 1.0 + r.unit()));
            for jj in 0..n {
                if jj != j && r.unit() < 0.2 {
                    a.push((i, jj, 2.0 * r.unit() - 1.0));
                }
            }
        }
        let d: Vec<f64> = (0..n)
            .map(|_| 10f64.powf(spread * (2.0 * r.unit() - 1.0)))
            .collect();
        let mut t = Vec::new();
        for (j, &dj) in d.iter().enumerate() {
            t.push((Row::from_usize(j), Col::from_usize(j), -dj));
        }
        for &(i, j, v) in &a {
            t.push((Row::from_usize(n + i), Col::from_usize(j), v));
        }
        let aug = CscMatrix::from_triplets(n + m, n + m, &t).unwrap();
        let mut dense = vec![vec![0.0; m]; m];
        for &(i, j, v) in &a {
            for &(p, q, w) in &a {
                if q == j && p <= i {
                    dense[i][p] += v * d[j] * w;
                }
            }
        }
        let mut tn = Vec::new();
        for (i, row) in dense.iter().enumerate() {
            for (p, &v) in row.iter().enumerate() {
                if !is_exact_zero(v) {
                    tn.push((Row::from_usize(i), Col::from_usize(p), v));
                }
            }
        }
        let normal = CscMatrix::from_triplets(m, m, &tn).unwrap();
        (
            aug,
            normal,
            KktForm::Augmented {
                n_primal: n,
                n_dual: m,
            },
        )
    }

    /// A random vector in `[-1, 1)^n`.
    pub(crate) fn rhs(n: usize, seed: u64) -> Vec<f64> {
        let mut r = Rng(seed | 3);
        (0..n).map(|_| 2.0 * r.unit() - 1.0).collect()
    }
}

// ---------------------------------------------------------------------------
// LU1 — the dense tail of the bump (step L5″, Algorithm K).
// ---------------------------------------------------------------------------

/// The dense tail without the gate of task LU3 (`n_min = 0`): the test
/// bases are far below the default order 300.
fn dense_tail(delta: f64) -> LuF64 {
    LuF64::new(LuOptions {
        dense_tail_density: delta,
        dense_tail_min_order: 0,
        ..LuOptions::default()
    })
}

/// Off by default, kept by Rule P, and only a non-negative, non-NaN `δ`
/// is valid.
#[test]
fn dense_tail_density_defaults_to_off() {
    assert!(LuOptions::default().dense_tail_density.is_infinite());
    assert!(
        LuOptions::for_scalar::<f32>()
            .dense_tail_density
            .is_infinite()
    );
    // With δ = ∞ the factors are those of the default, bit for bit (K1).
    let mut rng = Rng::new(11);
    let (a, basis) = gen_basis(&mut rng, 30, DENSE, 0);
    let f0 = factor_ok(&basis, &a);
    let mut f1 = dense_tail(f64::INFINITY);
    fz(&mut f1, &basis, &a).unwrap();
    let (t0, t1) = (
        f0.triangular_factors().unwrap(),
        f1.triangular_factors().unwrap(),
    );
    assert_eq!(t0.row_perm.fwd, t1.row_perm.fwd);
    assert_eq!(t0.col_perm.fwd, t1.col_perm.fwd);
    let bits = |m: &CscMatrix| m.val.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&t0.l), bits(&t1.l));
    assert_eq!(bits(&t0.u), bits(&t1.u));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(cases(96)))]

    /// (K2) and (F4) with the dense tail: `L U = P B Q`, the solves agree
    /// with the dense oracle, every pivot of the bump is taken (or the
    /// basis is reported singular exactly when the sparse path says so).
    #[test]
    fn dense_tail_equals_pbq_and_solves_match_oracle(
        m in 1_usize..40, kind in 0_usize..4, which in 0_usize..3, seed in any::<u64>()
    ) {
        let delta = [0.0, 0.3, 0.7][which];
        let mut rng = Rng::new(seed);
        let (a, basis) = gen_basis(&mut rng, m, shape_of(kind), 0);
        let mut f = dense_tail(delta);
        fz(&mut f, &basis, &a).unwrap();
        prop_assert!(f.check_invariants().is_ok(), "{:?}", f.check_invariants());
        let b = dense_basis(&basis, &a);
        prop_assert!(lu_residual(&f, &b) < 1e-15, "residual {}", lu_residual(&f, &b));
        let s = *f.stats();
        prop_assert!(!s.growth_exceeded && s.growth < 1e6, "growth {}", s.growth);
        prop_assert_eq!(s.col_singletons + s.row_singletons + s.markowitz_pivots, m);
        let rhs = rng.dense_ints(m);
        let x = ftran_vec(&mut f, &rhs);
        let x_ref = dense_solve(&b, &rhs).unwrap();
        prop_assert!(rel_err(&x, &x_ref) < 1e-9, "ftran error {}", rel_err(&x, &x_ref));
        let y = btran_vec(&mut f, &rhs);
        let y_ref = dense_solve(&transpose(&b), &rhs).unwrap();
        prop_assert!(rel_err(&y, &y_ref) < 1e-9, "btran error {}", rel_err(&y, &y_ref));
    }

    /// The updates work on a factor with a dense tail as on any other.
    #[test]
    fn dense_tail_updates_match_refactorization(m in 2_usize..30, kind in 0_usize..4, k in 1_usize..20, seed in any::<u64>()) {
        let mut rng = Rng::new(seed);
        let (a, mut basis) = gen_basis(&mut rng, m, shape_of(kind), 0);
        let mut f = dense_tail(0.0);
        fz(&mut f, &basis, &a).unwrap();
        for _ in 0..k {
            let r = rng.below(m);
            let i = rng.below(m);
            let entering = ColumnRef::Logical(Row::from_usize(i), Sign::Plus);
            if basis.contains(&entering) {
                continue;
            }
            let mut alpha = SparseVec::new(m);
            entering.for_each_entry(&a, |i, v| alpha.set(i, v));
            f.ftran_for_update(&mut alpha);
            let alpha_r = alpha.get(u32::try_from(r).unwrap());
            if alpha_r.abs() < 1e-3 {
                continue;
            }
            basis[r] = entering;
            if f.update(r, alpha_r) != Ok(UpdateOutcome::Updated) {
                fz(&mut f, &basis, &a).unwrap();
            }
            let b = dense_basis(&basis, &a);
            let rhs = rng.dense_ints(m);
            let x = ftran_vec(&mut f, &rhs);
            prop_assert!(backward_err(&b, &x, &rhs) < 1e-9, "ftran residual {}", backward_err(&b, &x, &rhs));
        }
    }
}

/// The bits of `L` and `U` and the permutations of a factor.
fn factor_bits(f: &LuF64) -> (Vec<u32>, Vec<u32>, Vec<u64>, Vec<u64>) {
    let t = f.triangular_factors().unwrap();
    let bits = |m: &CscMatrix| m.val.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    (
        t.row_perm.fwd.clone(),
        t.col_perm.fwd.clone(),
        bits(&t.l),
        bits(&t.u),
    )
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(cases(96)))]

    /// (K1) with the gate of task LU3: when `n_min` exceeds the order of
    /// the bump the gate refuses and the factors are those of `δ = ∞`, bit
    /// for bit, for any finite `δ`; with `n_min = 0` they are those of the
    /// density test alone; and in between the factor is a valid one.
    #[test]
    fn dense_gate_refuses_bit_for_bit(
        m in 1_usize..40, kind in 0_usize..4, which in 0_usize..3, gate in 0_usize..12, seed in any::<u64>()
    ) {
        let delta = [0.0, 0.3, 0.7][which];
        let mut rng = Rng::new(seed);
        let (a, basis) = gen_basis(&mut rng, m, shape_of(kind), 0);
        let gated = |n_min: usize| {
            let mut f = LuF64::new(LuOptions { dense_tail_density: delta, dense_tail_min_order: n_min, ..LuOptions::default() });
            fz(&mut f, &basis, &a).unwrap();
            f
        };
        let off = factor_ok(&basis, &a);
        let ungated = {
            let mut f = dense_tail(delta);
            fz(&mut f, &basis, &a).unwrap();
            f
        };
        prop_assert_eq!(factor_bits(&gated(m + 1)), factor_bits(&off));
        prop_assert_eq!(factor_bits(&gated(0)), factor_bits(&ungated));
        let f = gated(gate);
        prop_assert!(f.check_invariants().is_ok(), "{:?}", f.check_invariants());
        let b = dense_basis(&basis, &a);
        prop_assert!(lu_residual(&f, &b) < 1e-15, "residual {}", lu_residual(&f, &b));
        // Every factor is either the gated-off one or the ungated one: the
        // gate decides once, at the first round where the density test
        // passes (n_r and n_c only shrink).
        let g = factor_bits(&f);
        prop_assert!(g == factor_bits(&off) || g == factor_bits(&ungated));
    }
}

/// The gate is off by default (`n_min = 0`: the density test alone) and
/// kept by Rule P.
#[test]
fn dense_gate_default_and_rule_p() {
    assert_eq!(
        LuOptions::default().dense_tail_min_order,
        LuOptions::for_scalar::<f32>().dense_tail_min_order
    );
}

/// Singular bases are diagnosed with the same deficiency by the dense
/// tail (the dead columns of step K3) and repairable as before.
#[test]
fn dense_tail_diagnoses_singular_bases() {
    let mut rng = Rng::new(7);
    let (a, basis) = gen_basis(&mut rng, 12, DENSE, 0);
    let structural: Vec<usize> = (0..12)
        .filter(|&k| matches!(basis[k], ColumnRef::Structural(_)))
        .collect();
    assert!(structural.len() >= 2);
    let mut dup = basis.clone();
    dup[structural[0]] = dup[structural[1]];
    for delta in [0.0, 0.3] {
        let mut f = dense_tail(delta);
        let e = fz(&mut f, &dup, &a).unwrap_err();
        let mut g = LuF64::default();
        let e0 = fz(&mut g, &dup, &a).unwrap_err();
        let (
            LuError::Singular {
                rank_deficiency: d, ..
            },
            LuError::Singular {
                rank_deficiency: d0,
                ..
            },
        ) = (&e, &e0)
        else {
            panic!("expected Singular, got {e:?} / {e0:?}");
        };
        assert_eq!(d, d0);
        assert_repairable(&dup, &a, &e, *d);
        assert!(!f.is_valid());
    }
}
