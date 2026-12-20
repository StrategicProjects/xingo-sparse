//! # Chapter 5.10 — Fill-reducing orderings: [`Natural`], [`Amd`], [`Colamd`]
//!
//! *New with task L1.3 (PLAN.md trilha L; D-0080, decision D10: the
//! orderings are our own from v0.1, no C, no GPL/LGPL).*
//!
//! ## Purpose
//! The cost of a sparse factorization is decided before the first flop, by
//! the order of elimination. An [`Ordering`] looks at a [`Pattern`]
//! (Chapter 5.9) and returns a [`Perm`]; it never sees values. Two targets
//! ([`OrderingTarget`]):
//!
//! * [`OrderingTarget::Symmetric`] — a symmetric order `P (S + Sᵀ) Pᵀ` for
//!   Cholesky or `LDLᵀ` (the KKT systems of the interior-point method,
//!   L1.5): the permutation of the rows *and* columns;
//! * [`OrderingTarget::Columns`] — a column order `S Q` for an LU with row
//!   pivoting (or a QR): it reduces the fill of the Cholesky factor of
//!   `QᵀSᵀSQ`, which bounds the `U` of every row-pivoted LU of `S Q`
//!   (George & Ng 1987), without forming `SᵀS`.
//!
//! Three orderings, stateless policies:
//!
//! * [`Natural`] — the identity (the reference of every table);
//! * [`Amd`] — approximate minimum degree on the graph of `S + Sᵀ`
//!   (Amestoy, Davis & Duff 1996), with aggressive absorption, mass
//!   elimination, supervariables and dense-row detection; for the
//!   `Columns` target it orders the graph of `SᵀS`, formed explicitly;
//! * [`Colamd`] — column approximate minimum degree (Davis, Gilbert,
//!   Larimore & Ng 2004): the same process on the quotient graph of `SᵀS`
//!   started from the rows of `S`, never forming `SᵀS`; for the `Symmetric`
//!   target, the SYMAMD construction (every off-diagonal pair `{i, j}` of
//!   `S + Sᵀ` is a row with two entries, whose `MᵀM` has the pattern of
//!   `S + Sᵀ`).
//!
//! Both run Algorithm Q of Chapter 5.11; this chapter is their setup.
//!
//! ## Notation
//! `S` is `m × n`; `r_i` and `c_j` are its row and column counts.
//! `κ(α, N) = max(16, ⌊α √N⌋)` is the *dense threshold* (SuiteSparse's
//! rule); a negative `α` disables dense detection. Excluded (dense or
//! empty) indices are ordered last, in increasing index order.
//!
//! ## Algorithm A (AMD)
//! A1. [Graph.] `G ← S + Sᵀ` without its diagonal (Algorithm S of Chapter
//!     5.9; for `Columns`, the graph of `SᵀS` by Algorithm G). An error
//!     unless `S` is square for `Symmetric`. Step A1′ below avoids the merge
//!     when it is not needed; the lists are the same either way (sorted,
//!     the diagonal dropped).
//! A1′. [Already symmetric?] Form `T = Sᵀ` (Algorithm T of Chapter 5.8)
//!     and compare its arrays with those of `S`. If they are equal, `S + Sᵀ
//!     = S` and `G` is `S` without its diagonal, copied column by column;
//!     otherwise merge the columns of `S` and `T`. The KKT solvers pass
//!     `L₀ + L₀ᵀ` (step A2 of the analyses of `SupernodalLdl` and
//!     `FaerLdl`), so their patterns always take the copy. *Measured (task T09, sparse#4):* on the twenty KKT
//!     patterns of the ten largest Netlib LPs the ordering takes 0.93× the
//!     time with the copy (geometric mean of medians, 6 interleaved runs;
//!     0.67–1.00), with the same permutations bit for bit; testing symmetry without `T`, by a cursor per column,
//!     was tried and rejected: its reads jump across the whole pattern and
//!     made the densest case (fit2p's normal equations, 9 M entries) 1.3×
//!     slower, where the transpose only scatters writes.
//! A2. [Dense rows.] With `δ = κ(dense, n)` (`dense` default 10), every
//!     node of degree `> δ` is excluded: ordering it in the middle would
//!     cost as much as it fills, and its presence would spoil every
//!     degree it touches.
//! A2′. [Multiple elimination.] Only when `Σ_i d_i²` over the other nodes
//!     (`d_i` the degree) is at least `PRE_WORK`. That sum measures the
//!     scans of Algorithm Q when nodes of large degree have neighbours of
//!     small degree that are pivots one at a time: every such pivot scans
//!     the whole list of each large neighbour (Chapter 5.11,
//!     "Complexity"). It is the shape of the augmented system of a linear
//!     program with many more rows than columns: on neos-3402454-bohle of
//!     MIPLIB 2017 (5.8 million nodes, columns of up to 9 934 rows)
//!     Algorithm Q alone takes 111 s. Then, as in the multiple minimum
//!     degree of Liu (1985), two sets of nodes are eliminated before any
//!     degree is updated:
//!     (a) every node of degree 1 whose neighbour is not one of them
//!         already (in increasing index): it fills nothing;
//!     (b) in the graph left, the nodes of degree at most `PRE_DEGREE`
//!         taken in increasing degree (ties: increasing index), each
//!         unless a neighbour was taken before — an independent set, so
//!         its nodes fill the same in any order. Node `v` of the set
//!         leaves the element `L_v` = its neighbours.
//!     This is kept only if the nodes left are at most `1 / PRE_REST` of
//!     the nodes: otherwise the greedy choice of Algorithm Q matters and
//!     is not replaced (measured: with a third of the nodes left the fill
//!     went from −49 % to +375 % on five models). The order is (a), (b),
//!     then A3 on the rest.
//! A3. [Order.] Algorithm Q with `A_i = G`'s adjacency, no initial
//!     elements (after A2′: the edges among the nodes left and the
//!     elements of (b)), the bound `min(d̄_i, δ_i)`, AMD's conventions
//!     (largest index first among equal degrees, the postorder Q8 as
//!     output); aggressive absorption as asked (default on).
//! A4. Append the excluded nodes. Return the [`Perm`] (`fwd` = pivot order).
//!
//! ## Algorithm C (COLAMD)
//! C1. [Dense columns.] With `κ_c = κ(dense_col, min(m, n))` (default
//!     `dense_col = 10`), exclude every column with `c_j > κ_c`.
//! C2. [Dense rows.] With `κ_r = κ(dense_row, n)` (default 10), drop every
//!     row with more than `κ_r` entries in non-excluded columns: a dense row
//!     makes `SᵀS` dense and says nothing useful about the order.
//! C3. [Null columns.] Exclude every column left without a row (they are
//!     ordered last, before the dense columns, as COLAMD does).
//! C4. [Order.] Algorithm Q with no `A_i`, the surviving rows as initial
//!     elements, COLAMD's score `δ_i` (no `min` with the previous score) and
//!     COLAMD's conventions (smallest index first among ties, initial rows
//!     before pivot rows in Q3, the pivot order Q8′ as output); aggressive
//!     absorption on.
//! C5. Append the null columns, then the dense ones.
//!
//! For `Symmetric` (SYMAMD): exclude the nodes of `S + Sᵀ` of degree
//! `> κ(dense_col, n)`; every edge `{i, j}` (`i < j`) between the others is
//! an initial element `{i, j}`; then C4–C5 with the excluded nodes.
//!
//! ## Invariants
//! (O1) Every ordering returns a [`Perm`] of `n` (the number of columns)
//!      satisfying (P1) of Chapter 5.9, and fails only on an input error
//!      (a non-square pattern for `Symmetric`, (P2) violated).
//! (O2) [`Natural`] is the identity; the others are deterministic
//!      functions of the pattern.
//!
//! ## Defaults and their source
//! `Amd { dense: None (= 10), aggressive: true }` and `Colamd { dense_row:
//! None (= 10), dense_col: None (= 10) }` are SuiteSparse's `AMD_DENSE`,
//! `AMD_AGGRESSIVE`, `COLAMD_DENSE_ROW` and `COLAMD_DENSE_COL` defaults
//! (AMD 2.x and COLAMD 2.x user guides).
//!
//! ## References
//! Amestoy, Davis & Duff, SIAM J. Matrix Anal. Appl. 17(4), 1996, and
//! Algorithm 837 (AMD), ACM TOMS 30(3), 2004; Davis, Gilbert, Larimore &
//! Ng, "A column approximate minimum degree ordering algorithm" and
//! Algorithm 836 (COLAMD), ACM TOMS 30(3), 2004; George & Ng (1987); the
//! contract of the crate (`Ordering`, `OrderingTarget`, `Natural`, `Amd`,
//! `Colamd`).

use crate::factor::count_f64;
use crate::perm::idx32;
use crate::qgraph::{self, Input};
use crate::real::lt;
use crate::{Pattern, Perm, SparseError};

/// What an ordering is asked to reduce fill for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderingTarget {
    /// A symmetric order of a square pattern (Cholesky, `LDLᵀ`): rows and
    /// columns are permuted alike.
    Symmetric,
    /// A column order for an LU with row pivoting (or a QR): the pattern
    /// of `SᵀS`, without forming it (COLAMD).
    Columns,
}

/// Fill-reducing orderings. Implementations are stateless policies
/// (invariants (O1)–(O2)).
pub trait Ordering {
    /// A permutation of the columns of `pattern` (for `Symmetric`, of its
    /// rows and columns alike).
    fn order(&self, pattern: &Pattern, target: OrderingTarget) -> Result<Perm, SparseError>;
    /// A short name for logs and tables.
    fn name(&self) -> &'static str;
}

/// The identity ordering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Natural;

/// Approximate minimum degree (Amestoy, Davis & Duff 1996), Algorithm A:
/// quotient graph with element absorption, approximate external degrees,
/// mass elimination of indistinguishable nodes and dense-row detection.
/// Our own implementation (D10); SuiteSparse AMD is the oracle in tests.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Amd {
    /// Nodes of degree above `max(16, dense · √n)` are ordered last
    /// (`None`: AMD's default `10`; negative: no dense detection).
    pub dense: Option<f64>,
    /// Aggressive absorption of elements (AMD's default: on).
    pub aggressive: bool,
}

impl Default for Amd {
    fn default() -> Self {
        Self {
            dense: None,
            aggressive: true,
        }
    }
}

/// Column approximate minimum degree (Davis, Gilbert, Larimore & Ng 2004),
/// Algorithm C: the AMD idea applied to the pattern of `SᵀS` without
/// forming it, for an LU with row pivoting. Our own implementation (D10).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Colamd {
    /// Rows with more than `max(16, dense_row · √n)` entries are ignored
    /// (`None`: COLAMD's default `10`; negative: none is).
    pub dense_row: Option<f64>,
    /// Columns with more than `max(16, dense_col · √min(m, n))` entries
    /// are ordered last (`None`: COLAMD's default `10`; negative: none
    /// is).
    pub dense_col: Option<f64>,
}

/// The default dense knob of AMD and COLAMD.
const DENSE_DEFAULT: f64 = 10.0;

/// The least dense threshold (SuiteSparse's `16`).
const DENSE_MIN: usize = 16;

/// `κ(α, N) = max(16, ⌊α √N⌋)`; `usize::MAX` (never dense) for `α < 0`.
pub(crate) fn dense_threshold(alpha: Option<f64>, big_n: usize) -> usize {
    let a = alpha.unwrap_or(DENSE_DEFAULT);
    if lt(a, 0.0) {
        return usize::MAX;
    }
    floor_usize(a * count_f64(big_n).sqrt()).max(DENSE_MIN)
}

/// `⌊x⌋` for a finite `x ≥ 0` (saturating, as `as` is).
#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // x ≥ 0, saturating
fn floor_usize(x: f64) -> usize {
    x as usize
}

/// A square check for the `Symmetric` target.
pub(crate) fn square(pattern: &Pattern) -> Result<usize, SparseError> {
    let n = pattern.n_cols();
    if pattern.n_rows == n {
        Ok(n)
    } else {
        Err(SparseError::Dimension {
            what: "pattern (a symmetric ordering needs a square one)",
            expected: n,
            found: pattern.n_rows,
        })
    }
}

/// Compressed lists: `idx[ptr[i]..ptr[i + 1]]` is list `i`.
pub(crate) type Lists = (Vec<usize>, Vec<u32>);

/// The off-diagonal adjacency of a symmetric pattern.
pub(crate) fn adjacency(g: &Pattern) -> Lists {
    let n = g.n_cols();
    let mut ptr = Vec::with_capacity(n + 1);
    let mut idx = Vec::with_capacity(g.nnz());
    ptr.push(0);
    for j in 0..n {
        idx.extend(g.col(j).iter().copied().filter(|&i| i as usize != j));
        ptr.push(idx.len());
    }
    (ptr, idx)
}

/// The off-diagonal adjacency of `S + Sᵀ` for a square `S` (Algorithm S of
/// Chapter 5.9 straight into the lists the engine takes: one transpose
/// and one merge per column, no intermediate pattern), or, when `Sᵀ = S`
/// (step A1′), the off-diagonal entries of `S` without the merge.
pub(crate) fn sym_adjacency(s: &Pattern) -> Lists {
    let t = s.transpose();
    if t.row_idx == s.row_idx && t.col_ptr == s.col_ptr {
        adjacency(s)
    } else {
        merge_adjacency(s, &t)
    }
}

/// Algorithm S into lists: one transpose and one merge per column.
#[cfg(test)]
fn merged_adjacency(s: &Pattern) -> Lists {
    merge_adjacency(s, &s.transpose())
}

/// The merge of Algorithm S, column by column, of `S` and `T = Sᵀ`.
fn merge_adjacency(s: &Pattern, t: &Pattern) -> Lists {
    let n = s.n_cols();
    let mut ptr = Vec::with_capacity(n + 1);
    let mut out = Vec::with_capacity(2 * s.nnz());
    ptr.push(0);
    for j in 0..n {
        let (a, b) = (s.col(j), t.col(j));
        let jj = idx32(j);
        let (mut p, mut q) = (0, 0);
        while p < a.len() && q < b.len() {
            let (x, y) = (a[p], b[q]);
            let next = x.min(y);
            p += usize::from(x == next);
            q += usize::from(y == next);
            if next != jj {
                out.push(next);
            }
        }
        out.extend(a[p..].iter().chain(&b[q..]).copied().filter(|&i| i != jj));
        ptr.push(out.len());
    }
    (ptr, out)
}

/// No lists at all (`n` empty ones).
fn no_lists(n: usize) -> Lists {
    (vec![0; n + 1], Vec::new())
}

/// `fwd` = `ordered`, then the excluded indices of each group in order.
pub(crate) fn finish(n: usize, mut fwd: Vec<u32>, groups: &[&[bool]]) -> Perm {
    for g in groups {
        fwd.extend((0..n).filter(|&j| g[j]).map(idx32));
    }
    debug_assert_eq!(fwd.len(), n);
    let p = Perm::from_fwd(fwd).expect("(O1): the ordering is a permutation");
    debug_assert_eq!(p.check_invariants(), Ok(()));
    p
}

impl Ordering for Natural {
    fn order(&self, pattern: &Pattern, target: OrderingTarget) -> Result<Perm, SparseError> {
        pattern.check_invariants()?;
        let n = match target {
            OrderingTarget::Symmetric => square(pattern)?,
            OrderingTarget::Columns => pattern.n_cols(),
        };
        Ok(Perm::identity(n))
    }
    fn name(&self) -> &'static str {
        "natural"
    }
}

/// Step A2′: `Σ d_i²` from which the multiple elimination is tried. A size
/// of work, not a numerical threshold (as the two constants below).
const PRE_WORK: u64 = 1 << 32;
/// Step A2′ (b): the largest degree of a node of the independent set.
const PRE_DEGREE: usize = 16;
/// Step A2′: the multiple elimination is kept when at most one node in
/// `PRE_REST` is left.
const PRE_REST: usize = 16;

/// The outcome of step A2′: the nodes eliminated, in order, and the
/// quotient graph of the rest.
struct Prelude {
    first: Vec<u32>,
    adj_ptr: Vec<usize>,
    adj_idx: Vec<u32>,
    elem_ptr: Vec<usize>,
    elem_idx: Vec<u32>,
    /// The nodes Algorithm Q does not order: `first` and the dense ones.
    excluded: Vec<bool>,
}

/// Step A2′ on the graph `adj` without the nodes `excluded`; `None` when
/// the rule does not take it.
fn prelude(adj_ptr: &[usize], adj_idx: &[u32], excluded: &[bool], work: u64) -> Option<Prelude> {
    let n = excluded.len();
    let nb = |i: usize| &adj_idx[adj_ptr[i]..adj_ptr[i + 1]];
    let active = excluded.iter().filter(|&&e| !e).count();
    let sum = (0..n).filter(|&i| !excluded[i]).fold(0_u64, |s, i| {
        let d = nb(i).len() as u64;
        s.saturating_add(d.saturating_mul(d))
    });
    if sum < work {
        return None;
    }
    // (a)
    let mut gone = vec![false; n];
    let mut first = Vec::new();
    for v in 0..n {
        if !excluded[v] && nb(v).len() == 1 && !gone[nb(v)[0] as usize] {
            gone[v] = true;
            first.push(idx32(v));
        }
    }
    // (b)
    let live = |j: u32| !gone[j as usize] && !excluded[j as usize];
    let degree = |i: usize| nb(i).iter().filter(|&&j| live(j)).count();
    let mut low: Vec<(usize, u32)> = (0..n)
        .filter(|&i| !gone[i] && !excluded[i])
        .map(|i| (degree(i), idx32(i)))
        .filter(|&(d, _)| d <= PRE_DEGREE)
        .collect();
    low.sort_unstable();
    let mut taken = vec![false; n];
    let mut blocked = vec![false; n];
    let mut elem_ptr = vec![0];
    let mut elem_idx = Vec::new();
    for &(_, v) in &low {
        if blocked[v as usize] {
            continue;
        }
        taken[v as usize] = true;
        first.push(v);
        for &j in nb(v as usize) {
            if live(j) {
                blocked[j as usize] = true;
                elem_idx.push(j);
            }
        }
        elem_ptr.push(elem_idx.len());
    }
    if (active - first.len()).saturating_mul(PRE_REST) > active {
        return None;
    }
    let mut out = excluded.to_vec();
    let mut a_ptr = Vec::with_capacity(n + 1);
    let mut a_idx = Vec::new();
    a_ptr.push(0);
    for i in 0..n {
        if gone[i] || taken[i] {
            out[i] = true;
        } else {
            a_idx.extend(
                nb(i)
                    .iter()
                    .copied()
                    .filter(|&j| !gone[j as usize] && !taken[j as usize]),
            );
        }
        a_ptr.push(a_idx.len());
    }
    Some(Prelude {
        first,
        adj_ptr: a_ptr,
        adj_idx: a_idx,
        elem_ptr,
        elem_idx,
        excluded: out,
    })
}

impl Ordering for Amd {
    fn order(&self, pattern: &Pattern, target: OrderingTarget) -> Result<Perm, SparseError> {
        self.order_above(pattern, target, PRE_WORK)
    }
    fn name(&self) -> &'static str {
        "amd"
    }
}

impl Amd {
    /// Algorithm A with step A2′ tried from `Σ d_i² ≥ work`.
    fn order_above(
        self,
        pattern: &Pattern,
        target: OrderingTarget,
        work: u64,
    ) -> Result<Perm, SparseError> {
        pattern.check_invariants()?;
        // A1.
        let (adj_ptr, adj_idx) = match target {
            OrderingTarget::Symmetric => {
                square(pattern)?;
                sym_adjacency(pattern)
            }
            OrderingTarget::Columns => adjacency(&pattern.ata()),
        };
        let n = adj_ptr.len() - 1;
        // A2.
        let delta = dense_threshold(self.dense, n);
        let excluded: Vec<bool> = (0..n)
            .map(|i| adj_ptr[i + 1] - adj_ptr[i] > delta)
            .collect();
        // A2′.
        if let Some(pre) = prelude(&adj_ptr, &adj_idx, &excluded, work) {
            // The engine works on the graph of the rest: the whole one is
            // not kept beside it.
            drop((adj_ptr, adj_idx));
            let mut fwd = pre.first;
            fwd.extend(qgraph::order(Input {
                n,
                adj_ptr: pre.adj_ptr,
                adj_idx: pre.adj_idx,
                elem_ptr: pre.elem_ptr,
                elem_idx: pre.elem_idx,
                excluded: pre.excluded,
                aggressive: self.aggressive,
                previous_degree: true,
                column_order: false,
            }));
            return Ok(finish(n, fwd, &[excluded.as_slice()]));
        }
        // A3.
        let (elem_ptr, elem_idx) = no_lists(0);
        let fwd = qgraph::order(Input {
            n,
            adj_ptr,
            adj_idx,
            elem_ptr,
            elem_idx,
            excluded: excluded.clone(),
            aggressive: self.aggressive,
            previous_degree: true,
            column_order: false,
        });
        // A4.
        Ok(finish(n, fwd, &[excluded.as_slice()]))
    }
}

impl Ordering for Colamd {
    fn order(&self, pattern: &Pattern, target: OrderingTarget) -> Result<Perm, SparseError> {
        pattern.check_invariants()?;
        match target {
            OrderingTarget::Columns => Ok(self.columns(pattern)),
            OrderingTarget::Symmetric => {
                square(pattern)?;
                Ok(self.symmetric(&pattern.symmetric()?))
            }
        }
    }
    fn name(&self) -> &'static str {
        "colamd"
    }
}

impl Colamd {
    /// Algorithm C.
    fn columns(self, s: &Pattern) -> Perm {
        let (m, n) = (s.n_rows, s.n_cols());
        // C1.
        let kc = dense_threshold(self.dense_col, m.min(n));
        let dense: Vec<bool> = (0..n).map(|j| s.col(j).len() > kc).collect();
        // C2.
        let t = s.transpose();
        let kr = dense_threshold(self.dense_row, n);
        let mut elem_ptr = Vec::with_capacity(m + 1);
        let mut elem_idx = Vec::with_capacity(s.nnz());
        elem_ptr.push(0);
        let mut has_row = vec![false; n];
        for i in 0..m {
            let start = elem_idx.len();
            elem_idx.extend(t.col(i).iter().copied().filter(|&j| !dense[j as usize]));
            let row = &elem_idx[start..];
            if row.is_empty() || row.len() > kr {
                elem_idx.truncate(start);
                continue;
            }
            for &j in row {
                has_row[j as usize] = true;
            }
            elem_ptr.push(elem_idx.len());
        }
        // C3.
        let null: Vec<bool> = (0..n).map(|j| !dense[j] && !has_row[j]).collect();
        let excluded: Vec<bool> = (0..n).map(|j| dense[j] || null[j]).collect();
        // C4.
        let (adj_ptr, adj_idx) = no_lists(n);
        let fwd = qgraph::order(Input {
            n,
            adj_ptr,
            adj_idx,
            elem_ptr,
            elem_idx,
            excluded,
            aggressive: true,
            previous_degree: false,
            column_order: true,
        });
        // C5.
        finish(n, fwd, &[null.as_slice(), dense.as_slice()])
    }

    /// SYMAMD: Algorithm C on the edge rows of the symmetric pattern `g`.
    fn symmetric(self, g: &Pattern) -> Perm {
        let n = g.n_cols();
        let (aptr, aidx) = adjacency(g);
        let kc = dense_threshold(self.dense_col, n);
        let dense: Vec<bool> = (0..n).map(|j| aptr[j + 1] - aptr[j] > kc).collect();
        let mut elem_ptr = vec![0_usize];
        let mut elem_idx = Vec::new();
        for j in 0..n {
            if dense[j] {
                continue;
            }
            for &i in &aidx[aptr[j]..aptr[j + 1]] {
                if (i as usize) < j && !dense[i as usize] {
                    elem_idx.push(i);
                    elem_idx.push(idx32(j));
                    elem_ptr.push(elem_idx.len());
                }
            }
        }
        let (adj_ptr, adj_idx) = no_lists(n);
        let fwd = qgraph::order(Input {
            n,
            adj_ptr,
            adj_idx,
            elem_ptr,
            elem_idx,
            excluded: dense.clone(),
            aggressive: true,
            previous_degree: false,
            column_order: true,
        });
        finish(n, fwd, &[dense.as_slice()])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// xorshift64*.
    struct Rng(u64);
    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed | 1)
        }
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            usize::try_from(self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) % (n as u64)).unwrap()
        }
        fn shuffle(&mut self, v: &mut [u32]) {
            for i in (1..v.len()).rev() {
                let j = self.below(i + 1);
                v.swap(i, j);
            }
        }
    }

    /// A pattern from `(i, j)` pairs (duplicates collapse).
    fn pat(m: usize, n: usize, e: &[(usize, usize)]) -> Pattern {
        let mut cols: Vec<Vec<u32>> = vec![Vec::new(); n];
        for &(i, j) in e {
            cols[j].push(idx32(i));
        }
        let mut col_ptr = vec![0];
        let mut row_idx = Vec::new();
        for mut c in cols {
            c.sort_unstable();
            c.dedup();
            row_idx.extend(c);
            col_ptr.push(row_idx.len());
        }
        Pattern::from_raw_parts(m, col_ptr, row_idx).unwrap()
    }

    /// The symmetric pattern of an undirected graph given by its edges,
    /// relabelled by `label`.
    fn graph(n: usize, edges: &[(usize, usize)], label: &[u32]) -> Pattern {
        let mut e: Vec<(usize, usize)> = (0..n).map(|i| (i, i)).collect();
        for &(a, b) in edges {
            let (a, b) = (label[a] as usize, label[b] as usize);
            e.push((a, b));
            e.push((b, a));
        }
        pat(n, n, &e)
    }

    fn random_label(rng: &mut Rng, n: usize) -> Vec<u32> {
        let mut l: Vec<u32> = (0..n).map(idx32).collect();
        rng.shuffle(&mut l);
        l
    }

    /// A random tree on `n` nodes.
    fn tree_edges(rng: &mut Rng, n: usize) -> Vec<(usize, usize)> {
        (1..n).map(|i| (i, rng.below(i))).collect()
    }

    /// Step A1′: the lists of the copy equal those of the merge, on random
    /// patterns of every kind (symmetric with and without a full diagonal,
    /// one entry moved to another row of its column — the counts per
    /// column unchanged —, a triangle, a general one, the empty one).
    #[test]
    fn symmetric_shortcut_gives_the_merged_lists() {
        let mut rng = Rng::new(0x7090_2026);
        let mut symmetric = 0;
        for case in 0..400 {
            let n = 1 + rng.below(40);
            let m = rng.below(4 * n);
            let mut e = Vec::new();
            for _ in 0..m {
                let (i, j) = (rng.below(n), rng.below(n));
                match case % 4 {
                    0 | 1 => {
                        e.push((i, j));
                        e.push((j, i));
                    }
                    2 => e.push((i.max(j), i.min(j))),
                    _ => e.push((i, j)),
                }
            }
            if case % 4 == 1 {
                e.extend((0..n).map(|i| (i, i)));
            }
            let mut s = pat(n, n, &e);
            if case % 8 == 0 && n > 2 && s.nnz() > 0 {
                // Move one entry to another row of its column (same
                // counts per column, no longer symmetric unless by luck).
                let k = rng.below(s.nnz());
                let j = (0..n).find(|&j| s.col_ptr[j + 1] > k).unwrap();
                let mut col: Vec<u32> = s.col(j).to_vec();
                let fresh = (0..n).map(idx32).find(|r| !col.contains(r));
                if let Some(r) = fresh {
                    col[k - s.col_ptr[j]] = r;
                    col.sort_unstable();
                    let mut row_idx = s.row_idx.clone();
                    row_idx[s.col_ptr[j]..s.col_ptr[j + 1]].copy_from_slice(&col);
                    s = Pattern::from_raw_parts(n, s.col_ptr.clone(), row_idx).unwrap();
                }
            }
            let t = s.transpose();
            if t.col_ptr == s.col_ptr && t.row_idx == s.row_idx {
                symmetric += 1;
            }
            assert_eq!(sym_adjacency(&s), merged_adjacency(&s), "case {case}");
        }
        // Both branches of A1′ were taken.
        assert!(symmetric > 100 && symmetric < 350, "{symmetric}");
        let empty = pat(3, 3, &[]);
        assert_eq!(sym_adjacency(&empty), merged_adjacency(&empty));
    }

    /// The `k × k` grid graph in its natural (row-major) numbering.
    fn grid_edges(k: usize) -> Vec<(usize, usize)> {
        let mut e = Vec::new();
        for r in 0..k {
            for c in 0..k {
                let v = r * k + c;
                if c + 1 < k {
                    e.push((v, v + 1));
                }
                if r + 1 < k {
                    e.push((v, v + k));
                }
            }
        }
        e
    }

    /// The edge–node incidence pattern (`|E| × n`): its `MᵀM` is the graph.
    fn incidence(n: usize, edges: &[(usize, usize)], label: &[u32]) -> Pattern {
        let mut e = Vec::new();
        for (r, &(a, b)) in edges.iter().enumerate() {
            e.push((r, label[a] as usize));
            e.push((r, label[b] as usize));
        }
        pat(edges.len().max(1), n, &e)
    }

    fn fill(s: &Pattern, p: &Perm) -> usize {
        s.cholesky_nnz(p).unwrap()
    }

    // -----------------------------------------------------------------
    // Naive references.
    // -----------------------------------------------------------------

    /// Exact minimum degree on the explicit elimination graph (ties: the
    /// smallest index) — the classical algorithm AMD approximates.
    fn exact_minimum_degree(s: &Pattern) -> Perm {
        let n = s.n_cols();
        let g = s.symmetric().unwrap();
        let mut adj: Vec<Vec<bool>> = vec![vec![false; n]; n];
        // `g` is symmetric: column j lists the neighbours of j.
        for (j, row) in adj.iter_mut().enumerate() {
            for &i in g.col(j) {
                if i as usize != j {
                    row[i as usize] = true;
                }
            }
        }
        let mut alive = vec![true; n];
        let mut fwd = Vec::with_capacity(n);
        for _ in 0..n {
            let degree = |v: usize| (0..n).filter(|&w| alive[w] && adj[v][w]).count();
            let p = (0..n)
                .filter(|&v| alive[v])
                .min_by_key(|&v| (degree(v), v))
                .unwrap();
            let nb: Vec<usize> = (0..n).filter(|&w| alive[w] && adj[p][w]).collect();
            for &a in &nb {
                for &b in &nb {
                    if a != b {
                        adj[a][b] = true;
                    }
                }
            }
            alive[p] = false;
            fwd.push(idx32(p));
        }
        Perm::from_fwd(fwd).unwrap()
    }

    /// The least fill over all `n!` orders (brute force, `n ≤ 7`).
    fn optimal_fill(s: &Pattern) -> usize {
        fn rec(k: usize, v: &mut Vec<u32>, s: &Pattern, best: &mut usize) {
            if k == v.len() {
                let f = s.cholesky_nnz(&Perm::from_fwd(v.clone()).unwrap()).unwrap();
                *best = (*best).min(f);
                return;
            }
            for i in k..v.len() {
                v.swap(k, i);
                rec(k + 1, v, s, best);
                v.swap(k, i);
            }
        }
        let mut v: Vec<u32> = (0..s.n_cols()).map(idx32).collect();
        let mut best = usize::MAX;
        rec(0, &mut v, s, &mut best);
        best
    }

    fn random_graph(rng: &mut Rng, n: usize, pct: usize) -> Pattern {
        let mut e = Vec::new();
        for a in 0..n {
            for b in a + 1..n {
                if rng.below(100) < pct {
                    e.push((a, b));
                }
            }
        }
        let id: Vec<u32> = (0..n).map(idx32).collect();
        graph(n, &e, &id)
    }

    // -----------------------------------------------------------------
    // Examples and properties.
    // -----------------------------------------------------------------

    #[test]
    fn natural_and_errors() {
        let s = pat(2, 3, &[(0, 0), (1, 2)]);
        assert!(
            Natural
                .order(&s, OrderingTarget::Columns)
                .unwrap()
                .is_identity()
        );
        assert!(Natural.order(&s, OrderingTarget::Symmetric).is_err());
        assert!(Amd::default().order(&s, OrderingTarget::Symmetric).is_err());
        assert!(
            Colamd::default()
                .order(&s, OrderingTarget::Symmetric)
                .is_err()
        );
        assert_eq!(
            Amd::default()
                .order(&s, OrderingTarget::Columns)
                .unwrap()
                .len(),
            3
        );
        assert_eq!(
            Colamd::default()
                .order(&s, OrderingTarget::Columns)
                .unwrap()
                .len(),
            3
        );
        let empty = Pattern::empty(0, 0);
        for o in [
            &Natural as &dyn Ordering,
            &Amd::default(),
            &Colamd::default(),
        ] {
            assert!(
                o.order(&empty, OrderingTarget::Symmetric)
                    .unwrap()
                    .is_empty()
            );
            assert_ne!(o.name(), "");
        }
        assert_eq!(dense_threshold(None, 100), 100);
        assert_eq!(dense_threshold(Some(1.0), 4), DENSE_MIN);
        assert_eq!(dense_threshold(Some(-1.0), 4), usize::MAX);
    }

    /// A path long enough that the flag of step Q4 (`n + 1` per pivot, in
    /// `u32`) restarts (Chapter 5.11, "Constant factors"): the order is
    /// still perfect (`nnz(L) = 2n − 1`).
    #[test]
    fn long_path_restarts_the_flag_and_stays_perfect() {
        let n = 100_000;
        let edges: Vec<(usize, usize)> = (1..n).map(|i| (i, i - 1)).collect();
        let s = pat(n, n, &edges).symmetric().unwrap();
        for o in [&Amd::default() as &dyn Ordering, &Colamd::default()] {
            let p = o.order(&s, OrderingTarget::Symmetric).unwrap();
            assert_eq!(s.cholesky_nnz(&p).unwrap(), 2 * n - 1, "{}", o.name());
        }
    }

    /// Example 5.10.1: the arrowhead with its hub first fills completely
    /// in the natural order; AMD and COLAMD order the hub last (by degree —
    /// mass-eliminated with the last leaf — for small `n`, as a dense node
    /// for large `n`) and fill nothing.
    #[test]
    fn ex_5_10_1_arrowhead() {
        for n in [8_usize, 30, 400] {
            let edges: Vec<(usize, usize)> = (1..n).map(|i| (0, i)).collect();
            let id: Vec<u32> = (0..n).map(idx32).collect();
            let s = graph(n, &edges, &id);
            let nat = fill(&s, &Natural.order(&s, OrderingTarget::Symmetric).unwrap());
            assert_eq!(nat, n * (n + 1) / 2);
            for o in [&Amd::default() as &dyn Ordering, &Colamd::default()] {
                let p = o.order(&s, OrderingTarget::Symmetric).unwrap();
                assert_eq!(fill(&s, &p), 2 * n - 1, "{} n = {n}", o.name());
                // Last, or mass-eliminated with the last leaf (Q5).
                assert!(
                    p.inv[0] as usize + 2 >= n,
                    "{}: hub at {}",
                    o.name(),
                    p.inv[0]
                );
            }
            let m = incidence(n, &edges, &id);
            let p = Colamd::default()
                .order(&m, OrderingTarget::Columns)
                .unwrap();
            assert_eq!(fill(&s, &p), 2 * n - 1);
        }
    }

    /// Example 5.10.2: on a `k × k` grid, AMD (on a random relabelling)
    /// fills less than the natural band order.
    #[test]
    fn ex_5_10_2_grids_beat_the_band() {
        let mut rng = Rng::new(7);
        for k in [6_usize, 10, 20, 30] {
            let n = k * k;
            let e = grid_edges(k);
            let id: Vec<u32> = (0..n).map(idx32).collect();
            let band = fill(&graph(n, &e, &id), &Perm::identity(n));
            let label = random_label(&mut rng, n);
            let s = graph(n, &e, &label);
            let amd = fill(
                &s,
                &Amd::default().order(&s, OrderingTarget::Symmetric).unwrap(),
            );
            let sym = fill(
                &s,
                &Colamd::default()
                    .order(&s, OrderingTarget::Symmetric)
                    .unwrap(),
            );
            let m = incidence(n, &e, &label);
            let col = fill(
                &s,
                &Colamd::default()
                    .order(&m, OrderingTarget::Columns)
                    .unwrap(),
            );
            assert!(
                amd <= band && sym <= band && col <= band,
                "k {k}: band {band}, amd {amd}, symamd {sym}, colamd {col}"
            );
        }
    }

    /// Brute force: on every small random graph the fill of AMD is at
    /// least the optimum (a check of the counter) and, summed over the
    /// sample, within 10 % of exact minimum degree and of 1.25× the
    /// optimum; the same for COLAMD on the incidence pattern.
    #[test]
    fn brute_force_against_minimum_degree_and_optimum() {
        let mut rng = Rng::new(2026);
        let (mut amd_s, mut col_s, mut md_s, mut opt_s) = (0, 0, 0, 0);
        for case in 0..300 {
            let n = 2 + case % 6;
            let s = random_graph(&mut rng, n, 20 + case % 50);
            let opt = optimal_fill(&s);
            let amd = fill(
                &s,
                &Amd::default().order(&s, OrderingTarget::Symmetric).unwrap(),
            );
            let mut edges = Vec::new();
            for j in 0..n {
                for &i in s.col(j) {
                    if (i as usize) < j {
                        edges.push((i as usize, j));
                    }
                }
            }
            let id: Vec<u32> = (0..n).map(idx32).collect();
            let m = incidence(n, &edges, &id);
            let col = fill(
                &s,
                &Colamd::default()
                    .order(&m, OrderingTarget::Columns)
                    .unwrap(),
            );
            let md = fill(&s, &exact_minimum_degree(&s));
            assert!(amd >= opt && col >= opt && md >= opt);
            amd_s += amd;
            col_s += col;
            md_s += md;
            opt_s += opt;
        }
        let r = |a: usize, b: usize| count_f64(a) / count_f64(b);
        assert!(r(amd_s, md_s) <= 1.10, "AMD/MD {}", r(amd_s, md_s));
        assert!(r(col_s, md_s) <= 1.10, "COLAMD/MD {}", r(col_s, md_s));
        assert!(r(amd_s, opt_s) <= 1.25 && r(col_s, opt_s) <= 1.25);
    }

    /// Larger graphs: AMD within 10 % of exact minimum degree in total.
    #[test]
    fn amd_tracks_exact_minimum_degree() {
        let mut rng = Rng::new(11);
        let (mut amd_s, mut md_s) = (0, 0);
        for case in 0..40 {
            let n = 20 + case;
            let s = random_graph(&mut rng, n, 3 + case % 8);
            amd_s += fill(
                &s,
                &Amd::default().order(&s, OrderingTarget::Symmetric).unwrap(),
            );
            md_s += fill(&s, &exact_minimum_degree(&s));
        }
        assert!(
            count_f64(amd_s) <= 1.10 * count_f64(md_s),
            "AMD {amd_s} MD {md_s}"
        );
    }

    proptest! {
        /// (O1): every ordering is a bijection, for both targets, on random
        /// rectangular patterns with empty and dense lines.
        #[test]
        fn orderings_are_permutations(m in 1_usize..40, n in 1_usize..40,
                                      e in prop::collection::vec((0_usize..40, 0_usize..40), 0..300),
                                      dense_line in 0_usize..3, knob in -1.0_f64..2.0) {
            let mut e: Vec<(usize, usize)> = e.into_iter().map(|(i, j)| (i % m, j % n)).collect();
            if dense_line == 1 {
                e.extend((0..n).map(|j| (0, j)));
            } else if dense_line == 2 {
                e.extend((0..m).map(|i| (i, 0)));
            }
            let s = pat(m, n, &e);
            let sq = pat(n, n, &e.iter().map(|&(i, j)| (i % n, j)).collect::<Vec<_>>());
            let orderings: [&dyn Ordering; 5] = [
                &Natural,
                &Amd::default(),
                &Amd { dense: Some(knob), aggressive: false },
                &Colamd::default(),
                &Colamd { dense_row: Some(knob), dense_col: Some(knob) },
            ];
            for o in orderings {
                let p = o.order(&s, OrderingTarget::Columns).unwrap();
                prop_assert_eq!(p.len(), n);
                prop_assert!(p.check_invariants().is_ok());
                let q = o.order(&sq, OrderingTarget::Symmetric).unwrap();
                prop_assert_eq!(q.len(), n);
                prop_assert!(q.check_invariants().is_ok());
                prop_assert_eq!(o.order(&sq, OrderingTarget::Symmetric).unwrap(), q);
            }
        }

        /// Trees (relabelled at random) are eliminated without fill by AMD
        /// and SYMAMD, and COLAMD on their incidence pattern; the natural
        /// order of the relabelled tree is never better.
        #[test]
        fn trees_have_no_fill(n in 1_usize..120, seed in any::<u64>()) {
            let mut rng = Rng::new(seed);
            let e = tree_edges(&mut rng, n);
            let label = random_label(&mut rng, n);
            let s = graph(n, &e, &label);
            let none = 2 * n - 1;
            prop_assert!(fill(&s, &Perm::identity(n)) >= none);
            prop_assert_eq!(fill(&s, &Amd::default().order(&s, OrderingTarget::Symmetric).unwrap()), none);
            prop_assert_eq!(fill(&s, &Colamd::default().order(&s, OrderingTarget::Symmetric).unwrap()), none);
            let m = incidence(n, &e, &label);
            prop_assert_eq!(fill(&s, &Colamd::default().order(&m, OrderingTarget::Columns).unwrap()), none);
            prop_assert_eq!(fill(&s, &Amd::default().order(&m, OrderingTarget::Columns).unwrap()), none);
        }

        /// Structured matrices: a block-arrow (dense border of width `w`
        /// first, then independent diagonal blocks) relabelled at random —
        /// the orderings never fill more than the natural order of the
        /// unrelabelled matrix, which puts the border first and so turns
        /// all the blocks into one clique. (With one block the natural
        /// order has no fill at all, and a minimum-degree tie can cost one
        /// entry: the case is excluded, it is not a property; so are borders
        /// whose nodes have no more neighbours than the block nodes.)
        #[test]
        fn block_arrows_beat_the_natural_order(blocks in 2_usize..8, size in 2_usize..6,
                                               w in 1_usize..4, seed in any::<u64>()) {
            // The block nodes must be the ones of least degree
            // (`size − 1 + w < blocks · size`), else minimum degree may
            // start on the border as the natural order does.
            prop_assume!(size + w <= blocks * size);
            let mut rng = Rng::new(seed);
            let n = w + blocks * size;
            let mut e = Vec::new();
            for b in 0..blocks {
                let base = w + b * size;
                for x in 0..size {
                    for y in x + 1..size {
                        e.push((base + x, base + y));
                    }
                    for c in 0..w {
                        e.push((c, base + x));
                    }
                }
            }
            let id: Vec<u32> = (0..n).map(idx32).collect();
            let nat = fill(&graph(n, &e, &id), &Perm::identity(n));
            let label = random_label(&mut rng, n);
            let s = graph(n, &e, &label);
            for o in [&Amd::default() as &dyn Ordering, &Colamd::default()] {
                let f = fill(&s, &o.order(&s, OrderingTarget::Symmetric).unwrap());
                prop_assert!(f <= nat, "{}: {} > natural {}", o.name(), f, nat);
            }
        }
    }

    // -----------------------------------------------------------------
    // Step A2′.
    // -----------------------------------------------------------------

    /// The augmented system of a tall linear program: `c` columns, `m`
    /// rows of three columns each, one slack per row. Nodes: the columns,
    /// then the rows, then the slacks.
    fn tall(c: usize, m: usize) -> Pattern {
        let mut e = Vec::new();
        let mut x = 0x9e37_79b9_u64;
        for r in 0..m {
            for _ in 0..3 {
                x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                e.push(((x >> 33) as usize % c, c + r));
            }
            e.push((c + r, c + m + r));
        }
        let id: Vec<u32> = (0..c + 2 * m).map(idx32).collect();
        graph(c + 2 * m, &e, &id)
    }

    /// Step A2′ on the shape it is for: the slacks, then the rows (an
    /// independent set), and Algorithm Q on the columns alone — with the
    /// fill of Algorithm Q on everything.
    #[test]
    fn a2_prime_on_a_tall_augmented_system() {
        let (c, m) = (12, 400);
        let s = tall(c, m);
        let amd = Amd::default();
        let (adj_ptr, adj_idx) = sym_adjacency(&s);
        let none = vec![false; c + 2 * m];
        // Below the work: not tried.
        assert!(prelude(&adj_ptr, &adj_idx, &none, u64::MAX).is_none());
        let pre = prelude(&adj_ptr, &adj_idx, &none, 0).expect("a twelfth is left");
        assert_eq!(pre.first.len(), 2 * m);
        assert!(pre.first[..m].iter().all(|&v| v as usize >= c + m));
        assert!(
            pre.first[m..]
                .iter()
                .all(|&v| (c..c + m).contains(&(v as usize)))
        );
        assert_eq!(pre.elem_ptr.len(), m + 1);
        assert_eq!(pre.adj_idx.len(), 0);
        let with = amd.order_above(&s, OrderingTarget::Symmetric, 0).unwrap();
        let without = amd
            .order_above(&s, OrderingTarget::Symmetric, u64::MAX)
            .unwrap();
        assert_eq!(with.check_invariants(), Ok(()));
        assert_eq!(fill(&s, &with), fill(&s, &without));
        // The public entry is the rule: this graph is far below `PRE_WORK`.
        assert_eq!(amd.order(&s, OrderingTarget::Symmetric).unwrap(), without);
    }

    /// Step A2′ is not kept when much of the graph is left: on a grid
    /// (degree 4, an independent set of half the nodes) the order is that
    /// of Algorithm Q alone.
    #[test]
    fn a2_prime_is_not_kept_when_much_is_left() {
        let k = 12;
        let id: Vec<u32> = (0..k * k).map(idx32).collect();
        let s = graph(k * k, &grid_edges(k), &id);
        let (adj_ptr, adj_idx) = sym_adjacency(&s);
        assert!(prelude(&adj_ptr, &adj_idx, &vec![false; k * k], 0).is_none());
        let amd = Amd::default();
        assert_eq!(
            amd.order_above(&s, OrderingTarget::Symmetric, 0).unwrap(),
            amd.order(&s, OrderingTarget::Symmetric).unwrap()
        );
    }

    proptest! {
        /// Step A2′ forced on stars of stars (hubs, each with many nodes
        /// of small degree around, some with leaves, a few edges among the
        /// hubs): a permutation, with every invariant of Algorithm Q
        /// checked on the way, and a fill within twice that of Algorithm
        /// Q alone.
        #[test]
        fn a2_prime_orders_every_node(
            hubs in 2_usize..6,
            spokes in proptest::collection::vec((0_usize..6, 0_usize..6, 0_usize..6, any::<bool>()), 100..160),
            links in proptest::collection::vec((0_usize..6, 0_usize..6), 0..4),
            dense in any::<bool>(),
        ) {
            let m = spokes.len();
            let leaves = spokes.iter().filter(|s| s.3).count();
            let n = hubs + m + leaves;
            let mut e = Vec::new();
            let mut leaf = hubs + m;
            for (r, &(a, b, c, l)) in spokes.iter().enumerate() {
                for h in [a, b, c] {
                    e.push((h % hubs, hubs + r));
                }
                if l {
                    e.push((hubs + r, leaf));
                    leaf += 1;
                }
            }
            for &(a, b) in &links {
                if a % hubs != b % hubs {
                    e.push((a % hubs, b % hubs));
                }
            }
            let id: Vec<u32> = (0..n).map(idx32).collect();
            let s = graph(n, &e, &id);
            let amd = Amd { dense: dense.then_some(0.5), ..Amd::default() };
            let with = amd.order_above(&s, OrderingTarget::Symmetric, 0).unwrap();
            let without = amd.order_above(&s, OrderingTarget::Symmetric, u64::MAX).unwrap();
            prop_assert_eq!(with.check_invariants(), Ok(()));
            prop_assert!(fill(&s, &with) <= 2 * fill(&s, &without));
        }
    }
}
