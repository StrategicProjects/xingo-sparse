//! # Chapter 5.16.1 — Register-blocked `f64` kernels of `NaiveDense`
//!
//! *New with task NV3 (issue xingo-sparse#3); Algorithms V′ and W′ with
//! task NV4.*
//!
//! ## Purpose
//! The loops of Algorithms G, S and T of Chapter 5.16 are column `axpy`s:
//! every step of the summation index `k` reads and writes a whole column
//! of `C`, so the kernel is bound by loads and stores, not by arithmetic.
//! This chapter computes **the same results bit for bit** with a tile of
//! `C` held in registers while `k` runs, on four-lane vectors. It is the
//! `f64` path of [`NaiveDense`](crate::NaiveDense)'s `gemm_sub`,
//! `syrk_sub` and `trsm_lower(…, true)` (the two kernels of the
//! factorization of Chapter 5.17, plus `syrk_sub`), and of its block
//! solves `solve_unit_lower` and `solve_unit_lower_t` (Algorithms V′ and
//! W′ below, the same bits as Algorithms V and W of Chapter 5.16); every
//! other scalar type and every other kernel keeps the loops of Chapter
//! 5.16.
//!
//! ## Notation
//! Column-major operands with a leading dimension: `x[i + k·ld]`. `W = 4`
//! lanes; a *quad* is four `f64` values, and an operation on quads is the
//! `f64` operation on each lane, correctly rounded. The *statement* of the
//! kernels of Chapter 5.16 is, for each entry `c_ij` of the result,
//!
//! `c_ij ← RN(c_ij − RN(a_ik · b_jk))` for `k = 0, 1, …, K − 1`, in this order,
//!
//! a multiplication followed by a subtraction (never fused: Rust does not
//! contract `x − a·t`). `MR = 2W = 8` rows and `NR = 4` columns form a
//! *tile* of `C`.
//!
//! ## Algorithm R (register-blocked `C ← C − A Bᵀ`; `m × n`, inner `K`)
//! R0. \[Small.\] With fewer than `SMALL_WORK` multiply-subtract pairs
//!     (`m·n·K`; for Algorithms Y and Z the pairs of the triangle), run the
//!     loop of Chapter 5.16 instead (the same bits, by (N1)).
//! R1. \[Cache blocks.\] For row blocks `[i₀, i₁)` of
//!     [`GEMM_BLOCK_ROWS`](crate::dense::GEMM_BLOCK_ROWS) rows and, inside,
//!     `k` blocks `[k₀, k₁)` of [`GEMM_BLOCK_K`](crate::dense::GEMM_BLOCK_K)
//!     — the blocking of Algorithm G, in increasing `k₀`:
//! R2′. \[Pack `A`.\] If the block has full tiles, copy `A[i₀.., k₀..k₁]`
//!     by panels of `MR` rows (panel `p`, step `k`: `MR` consecutive
//!     values), so the tiles read it contiguously.
//! R2″. \[Pack `B`.\] For each column tile `j₀..j₀+NR`, copy
//!     `B[j₀..j₀+NR, k₀..k₁]` (`NR` consecutive values per `k`).
//! R2. \[Tiles.\] For each panel (`MR` rows `i..i+MR` inside the row
//!     block): load the tile into eight quads (two per column), then for `k
//!     = k₀, …, k₁ − 1`: load the two quads of `A[i..i+MR, k]`, and for each
//!     column `j` of the tile splat `b_jk` and apply the statement on the
//!     two quads; store the tile.
//! R3. \[Edges.\] The rows of the row block below the last full panel, and
//!     the columns after the last full column tile, run the statement by
//!     the scalar loop of Algorithm G over the same `[k₀, k₁)`, on the
//!     unpacked operands.
//!
//! Packing copies values and changes no operation. Every entry of `C` is
//! in exactly one tile or one edge per `(row block, k block)` pair and
//! receives the statement for `k ∈ [k₀, k₁)` in increasing order; the `k`
//! blocks come in increasing order; between two `k` blocks the entry is
//! stored as an `f64`, which is what the scalar loop holds there too.
//! Lanes are distinct entries of `C`, never terms of one sum. Hence (N1)
//! below.
//!
//! ## Algorithm Y (`syrk_sub`: `C ← C − A Aᵀ`, lower triangle)
//! Y1. For `k` blocks `[k₀, k₁)` as in R1, and diagonal blocks `[j_b, j_b′)`
//!     of `SYRK_BLOCK` columns, for each column tile `[j₀, j₁)` of `NR`
//!     columns (the last one possibly narrower) inside the block:
//! Y2. the triangle `i ∈ [j₀, j₁)`, `i ≥ j`, by the scalar loop;
//! Y3. the rectangle `i ∈ [j₁, j_b′)` by Algorithm R on `B = A[j₀..j₁, :]`;
//! Y4. after the tiles of the block, the rectangle `i ∈ [j_b′, n)`, `j ∈
//!     [j_b, j_b′)` by Algorithm R on `B = A[j_b..j_b′, :]`.
//!
//! Each entry `(i, j)`, `i ≥ j`, is in exactly one of Y2–Y4 per `k` block.
//!
//! ## Algorithm Z (`trsm_lower(L, B, true)`: `X Lᵀ = B`, `B` is `m × n`)
//! For blocks `[j_b, j_b′)` of `TRSM_BLOCK` columns, in increasing `j_b`:
//! Z1. \[Rectangle.\] `X[:, j_b..j_b′] ← X[:, j_b..j_b′] − X[:, 0..j_b]
//!     L[j_b..j_b′, 0..j_b]ᵀ` by Algorithm R (inner index `k < j_b`; those
//!     columns are final).
//! Then, for column tiles `[j₀, j₁)` of `NR` columns inside the block:
//! Z1′. `X[:, j₀..j₁] ← X[:, j₀..j₁] − X[:, j_b..j₀] L[j₀..j₁, j_b..j₀]ᵀ` by
//!     Algorithm R;
//! Z2. \[Triangle.\] for `j = j₀, …, j₁ − 1`: for `k = j₀, …, j − 1`,
//!     `x_j ← x_j − x_k · l_jk` (column `axpy`), then `x_j ← x_j / l_jj`
//!     (a division, as in Algorithm T, never a multiplication by `1/l_jj`).
//!
//! Each entry of column `j` receives the statement for `k = 0, …, j_b − 1`
//! (Z1), `k = j_b, …, j₀ − 1` (Z1′) and `k = j₀, …, j − 1` (Z2), then the
//! division: the order of Algorithm T. `SYRK_BLOCK` and `TRSM_BLOCK` are
//! cost choices, like the blocks of R1; no result depends on them.
//!
//! ## Algorithm V′ (`solve_unit_lower`: Algorithm V, four columns at a time)
//! `L` is `n_r × n_c`, `o_j = j + 1 + [skip_j]`. For column blocks `[j₀,
//! j₀ + 4)` while `j₀ + 4 ≤ n_c`:
//! V1′. \[Triangle.\] For `j = j₀, …, j₀ + 3`: `y_i ← y_i − l_ij · y_j` for
//!      `i = o_j, …, r − 1`, with `r = min(j₀ + 5, n_r)` (column `axpy`s,
//!      the order of Algorithm V).
//! V2′. \[Rectangle.\] With `x_c = y_{j₀+c}` (final: every column before
//!      `j₀ + c` has updated it, in V1′ or in an earlier block), for the
//!      rows `i ≥ r` by quads: `y_i ← y_i − l_{i,j₀+c} · x_c` for `c = 0, 1,
//!      2, 3` in this order, the quad of `y` loaded once and stored once;
//!      the rows of the last incomplete quad by the same statements in
//!      scalar code.
//! V3′. The last `n_c mod 4` columns by the loop of Algorithm V.
//!
//! Every `y_i` receives the updates of the columns `j < i` (`o_j ≤ i`) in
//! increasing `j`, each `RN(y − RN(l · x))`: those of Algorithm V. Rows `i
//! ≥ j₀ + 5` lie below every `o_j` of the block (`o_j ≤ j + 2 ≤ j₀ + 5`), so
//! V2′ needs no mark; the slot `(j + 1, j)` of a pair is always in V1′.
//!
//! ## Algorithm W′ (`solve_unit_lower_t`: Algorithm W, four columns at a time)
//! For column groups `[j_l, j_h)` of four, `j_h` from `n_c` down (the last
//! group, at `j_l = 0`, possibly narrower):
//! W1′. \[Outer dots.\] For a group of four, `b_c ← D(l_{n_c.., j_l+c},
//!      y_{n_c..})` for the four columns together: one quad accumulator per
//!      column over the chunks of four rows from `n_c` (lane `k` of the
//!      accumulator is the partial sum `a_k` of step D), the quad of `y`
//!      loaded once for the four; the tail and the combination `((a₀ + a₁)
//!      + (a₂ + a₃)) + t` as in step D. `y_{n_c..}` is not written by W, so
//!      the four dots are independent. A narrower group takes step D.
//! W2′. For `j = j_h − 1, …, j_l`: `a ← D(l_{o_j..n_c, j}, y_{o_j..n_c})`
//!      (step D), `y_j ← y_j − (a + b_{j−j_l})`.
//!
//! Each `b` is step D's sum with the same partial sums in the same order,
//! each `a` is step D itself: the bits of Algorithm W.
//!
//! The scalar `y` is read through `Real::to_f64` and written through
//! `Real::from_f64`: these algorithms run only when `T` is `f64`, where both
//! are the identity (invariant R4 of Chapter 5.6), so no slice is
//! reinterpreted and nothing is `unsafe`.
//!
//! ## The vector arithmetic: `Lanes`
//! Algorithms R, Y and Z are written once, over the internal trait
//! `Lanes` (a quad type, `splat`, `load`, `store` and the statement
//! `sub_mul(c, a, t) = RN(c − RN(a · t))`, and for Algorithm W′
//! `add_mul(s, a, b) = RN(s + RN(a · b))`), with two implementations:
//! `Portable` (`[f64; 4]` in plain code, always compiled; the compiler
//! maps it to the vectors of the target's baseline — two SSE2 registers on
//! x86_64, two NEON registers on `aarch64`) and, with the feature `simd`
//! (on by default), `X4` on `pulp::x86::V3` (one AVX2 register),
//! selected at run time. `X4::sub_mul` is `pulp`'s `mul_f64s` followed by
//! `sub_f64s`; `pulp`'s fused `mul_add_*` is not used. Everything
//! evaluated inside `pulp`'s `vectorize` is `#[inline(always)]` and is
//! reached through types, never through a closure: code left out of line
//! there is compiled without AVX2 (task DD8, D-0175). No `unsafe`.
//!
//! ## Invariants
//! (N1) For finite or infinite operands, the result of every kernel of this
//!      chapter is bit for bit that of the scalar loop of Chapter 5.16, on
//!      every target, with and without the feature `simd`, and for every
//!      implementation of `Lanes` (signed zeros included). Where the
//!      scalar loop yields a NaN, so does this chapter (NaN payloads are
//!      not specified by Rust).
//! (N2) The strict upper triangle of a square `C` (Algorithm Y) and the
//!      entries of `B` outside the result are untouched (invariant (D3)).
//!
//! Both are tested against the loops of Chapter 5.16 kept as the generic
//! reference, on shapes with 0, 1 and tail rows and columns, inner
//! dimensions across `GEMM_BLOCK_K`, and special values.
//!
//! ## References
//! Goto & van de Geijn, "Anatomy of high-performance matrix
//! multiplication", ACM TOMS 34(3), 2008 (register tiles, cache blocks);
//! Chapter 11.6 of `xingo-extprec` (the `Lanes` pattern and the rule on
//! `vectorize`); `pulp` 0.22.3 (`Simd`, `x86::V3`; the API, read).

// Everything here runs inside `pulp`'s `vectorize` (see the chapter).
#![allow(clippy::inline_always)]

use crate::dense::{GEMM_BLOCK_K, GEMM_BLOCK_ROWS};
use crate::real::Real;

/// `W`, the lanes of a quad.
const LANES: usize = 4;
/// Rows of a register tile (two quads).
const MR: usize = 2 * LANES;
/// Columns of a register tile.
const NR: usize = 4;
/// Columns of `C` per diagonal block of Algorithm Y (a cost choice: the
/// triangles of the tiles run in scalar code).
const SYRK_BLOCK: usize = 64;
/// Below this many multiply-subtract pairs a call runs the loops of
/// Chapter 5.16 directly (step R0; a cost choice: the packing and the
/// dispatch cost more than they save on a block this small).
const SMALL_WORK: usize = 4096;

/// Step R0: whether a call with `work` multiply-subtract pairs takes the
/// register-blocked path (otherwise the loops of Chapter 5.16 run; the
/// bits are the same either way).
pub(crate) fn worth(work: usize) -> bool {
    work >= SMALL_WORK
}

/// Columns of `X` per block of Algorithm Z (a cost choice: the part of a
/// block above its own columns runs on narrow tiles).
const TRSM_BLOCK: usize = 16;

/// Four `f64` lanes and the statement of the kernels (the chapter).
pub(crate) trait Lanes: Copy {
    /// A quad.
    type V: Copy;
    /// `(x, x, x, x)`.
    fn splat(self, x: f64) -> Self::V;
    /// The quad `s[0..4]`.
    fn load(self, s: &[f64]) -> Self::V;
    /// `s[0..4] ← v`.
    fn store(self, v: Self::V, s: &mut [f64]);
    /// `RN(c − RN(a · t))` on each lane, not fused.
    fn sub_mul(self, c: Self::V, a: Self::V, t: Self::V) -> Self::V;
    /// `RN(s + RN(a · b))` on each lane, not fused (step D of Algorithm W).
    fn add_mul(self, s: Self::V, a: Self::V, b: Self::V) -> Self::V;
    /// The lanes of `v`.
    fn lanes(self, v: Self::V) -> [f64; LANES];
    /// The quad with lanes `a`.
    fn quad(self, a: [f64; LANES]) -> Self::V;
}

/// Quads as `[f64; 4]` in plain code (every target).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Portable;

impl Lanes for Portable {
    type V = [f64; LANES];

    #[inline(always)]
    fn splat(self, x: f64) -> Self::V {
        [x; LANES]
    }
    #[inline(always)]
    fn load(self, s: &[f64]) -> Self::V {
        let mut v = [0.0; LANES];
        v.copy_from_slice(&s[..LANES]);
        v
    }
    #[inline(always)]
    fn store(self, v: Self::V, s: &mut [f64]) {
        s[..LANES].copy_from_slice(&v);
    }
    #[inline(always)]
    fn sub_mul(self, c: Self::V, a: Self::V, t: Self::V) -> Self::V {
        let mut r = c;
        for l in 0..LANES {
            r[l] = c[l] - a[l] * t[l];
        }
        r
    }
    #[inline(always)]
    fn add_mul(self, s: Self::V, a: Self::V, b: Self::V) -> Self::V {
        let mut r = s;
        for l in 0..LANES {
            r[l] = s[l] + a[l] * b[l];
        }
        r
    }
    #[inline(always)]
    fn lanes(self, v: Self::V) -> [f64; LANES] {
        v
    }
    #[inline(always)]
    fn quad(self, a: [f64; LANES]) -> Self::V {
        a
    }
}

/// A quad in one AVX2 register (`pulp::x86::V3`).
#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct X4(pub(crate) pulp::x86::V3);

#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
impl Lanes for X4 {
    type V = pulp::f64x4;

    #[inline(always)]
    fn splat(self, x: f64) -> Self::V {
        pulp::Simd::splat_f64s(self.0, x)
    }
    #[inline(always)]
    fn load(self, s: &[f64]) -> Self::V {
        let mut v = [0.0; LANES];
        v.copy_from_slice(&s[..LANES]);
        pulp::cast(v)
    }
    #[inline(always)]
    fn store(self, v: Self::V, s: &mut [f64]) {
        let v: [f64; LANES] = pulp::cast(v);
        s[..LANES].copy_from_slice(&v);
    }
    #[inline(always)]
    fn sub_mul(self, c: Self::V, a: Self::V, t: Self::V) -> Self::V {
        let s = self.0;
        pulp::Simd::sub_f64s(s, c, pulp::Simd::mul_f64s(s, a, t))
    }
    #[inline(always)]
    fn add_mul(self, acc: Self::V, a: Self::V, b: Self::V) -> Self::V {
        let s = self.0;
        pulp::Simd::add_f64s(s, acc, pulp::Simd::mul_f64s(s, a, b))
    }
    #[inline(always)]
    fn lanes(self, v: Self::V) -> [f64; LANES] {
        pulp::cast(v)
    }
    #[inline(always)]
    fn quad(self, a: [f64; LANES]) -> Self::V {
        pulp::cast(a)
    }
}

/// Runs `$body` with `$lanes` bound to the best `Lanes` of the machine:
/// `X4` inside `pulp`'s `vectorize` when the feature `simd` is on and the
/// processor has AVX2 (and FMA, which `V3` requires and nothing here
/// uses), `Portable` otherwise.
macro_rules! dispatch {
    (|$lanes:ident| $body:expr) => {{
        #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
        if let Some(token) = pulp::x86::V3::try_new() {
            let $lanes = X4(token);
            return pulp::Simd::vectorize(
                token,
                #[inline(always)]
                || $body,
            );
        }
        let $lanes = Portable;
        $body
    }};
}

/// A column-major operand: `data[off + i + k·ld]` is entry `(i, k)`.
#[derive(Clone, Copy)]
struct Mat<'a> {
    data: &'a [f64],
    off: usize,
    ld: usize,
}

/// Packed copies of the operands of one cache block (steps R2′, R2″):
/// copies, so the arithmetic and its order are unchanged.
#[derive(Default)]
struct Pack {
    /// `A[i₀.., k₀..k₁]` by panels of `MR` rows: panel `p`, step `k` at
    /// `(p·kc + k − k₀)·MR`.
    a: Vec<f64>,
    /// `B[j₀..j₀+NR, k₀..k₁]`: step `k` at `(k − k₀)·NR`.
    b: Vec<f64>,
}

impl Pack {
    /// Room for the blocks of an `m`-row operand with inner dimension
    /// `kk`, allocated once per kernel call.
    fn new(m: usize, kk: usize) -> Self {
        let kc = kk.min(GEMM_BLOCK_K);
        Self {
            a: Vec::with_capacity(m.min(GEMM_BLOCK_ROWS) * kc),
            b: Vec::with_capacity(NR * kc),
        }
    }
}

/// Step R2 on the tile at `C[ci + i, j]` (`i < MR`, `j < NR`) from a
/// packed panel `ap` of `A` and `bp` of `B` (the same number of steps).
#[inline(always)]
fn tile<L: Lanes>(l: L, ap: &[f64], bp: &[f64], c: &mut [f64], ldc: usize, ci: usize) {
    // (No closure here: see the chapter on `vectorize`.)
    let mut acc = [[l.splat(0.0); 2]; NR];
    for (j, q) in acc.iter_mut().enumerate() {
        let s = &c[ci + j * ldc..ci + j * ldc + MR];
        *q = [l.load(&s[..LANES]), l.load(&s[LANES..])];
    }
    for (ak, bk) in ap.as_chunks::<MR>().0.iter().zip(bp.as_chunks::<NR>().0) {
        let (a0, a1) = (l.load(&ak[..LANES]), l.load(&ak[LANES..]));
        for (q, &t) in acc.iter_mut().zip(bk) {
            let t = l.splat(t);
            q[0] = l.sub_mul(q[0], a0, t);
            q[1] = l.sub_mul(q[1], a1, t);
        }
    }
    for (j, q) in acc.iter().enumerate() {
        let s = &mut c[ci + j * ldc..ci + j * ldc + MR];
        l.store(q[0], &mut s[..LANES]);
        l.store(q[1], &mut s[LANES..]);
    }
}

/// The scalar statement on `C[i, j]` for `i ∈ [r0, r1)`, `j ∈ [c0, c1)`,
/// `k ∈ [k0, k1)` — the loop of Algorithm G (step R3).
#[inline(always)]
fn edge(
    a: Mat<'_>,
    b: Mat<'_>,
    c: &mut [f64],
    ldc: usize,
    (r0, r1): (usize, usize),
    (c0, c1): (usize, usize),
    (k0, k1): (usize, usize),
) {
    if r0 >= r1 {
        return;
    }
    for j in c0..c1 {
        let cj = &mut c[r0 + j * ldc..r1 + j * ldc];
        for k in k0..k1 {
            let t = b.data[b.off + j + k * b.ld];
            let ak = &a.data[a.off + r0 + k * a.ld..a.off + r1 + k * a.ld];
            for (x, &av) in cj.iter_mut().zip(ak) {
                *x -= av * t;
            }
        }
    }
}

/// Algorithm R: `C[0..m, 0..n] ← C − A[0..m, k0..k1] B[0..n, k0..k1]ᵀ`,
/// `C` with leading dimension `ldc`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn gemm_r<L: Lanes>(
    l: L,
    a: Mat<'_>,
    b: Mat<'_>,
    c: &mut [f64],
    ldc: usize,
    (m, n): (usize, usize),
    (k0, k1): (usize, usize),
    pack: &mut Pack,
) {
    let nf = n - n % NR;
    // R1.
    let mut i0 = 0;
    while i0 < m {
        let i1 = (i0 + GEMM_BLOCK_ROWS).min(m);
        let np = (i1 - i0) / MR;
        let mf = i0 + np * MR;
        let mut p0 = k0;
        while p0 < k1 {
            let p1 = (p0 + GEMM_BLOCK_K).min(k1);
            let kc = p1 - p0;
            if np > 0 && nf > 0 {
                // R2′: pack the panels of A.
                pack.a.clear();
                for p in 0..np {
                    for k in p0..p1 {
                        let s = a.off + i0 + p * MR + k * a.ld;
                        pack.a.extend_from_slice(&a.data[s..s + MR]);
                    }
                }
                let mut j0 = 0;
                while j0 < nf {
                    // R2″: pack the rows j0..j0 + NR of B.
                    pack.b.clear();
                    for k in p0..p1 {
                        let s = b.off + j0 + k * b.ld;
                        pack.b.extend_from_slice(&b.data[s..s + NR]);
                    }
                    // R2.
                    for (p, ap) in pack.a.chunks_exact(kc * MR).enumerate() {
                        tile(l, ap, &pack.b, &mut c[j0 * ldc..], ldc, i0 + p * MR);
                    }
                    j0 += NR;
                }
            }
            // R3.
            edge(a, b, c, ldc, (mf, i1), (0, nf), (p0, p1));
            edge(a, b, c, ldc, (i0, i1), (nf, n), (p0, p1));
            p0 = p1;
        }
        i0 = i1;
    }
}

/// `C ← C − A Bᵀ` on `f64` (Algorithm R); dimensions checked by the caller.
pub(crate) fn gemm_sub(a: &[f64], (m, kk): (usize, usize), b: &[f64], n: usize, c: &mut [f64]) {
    let a = Mat {
        data: a,
        off: 0,
        ld: m,
    };
    let b = Mat {
        data: b,
        off: 0,
        ld: n,
    };
    let pack = &mut Pack::new(m, kk);
    dispatch!(|lanes| gemm_r(lanes, a, b, c, m, (m, n), (0, kk), pack));
}

/// `C ← C − A Aᵀ` (lower triangle of the `n × n` `C`) on `f64` (Algorithm
/// Y); dimensions checked by the caller.
pub(crate) fn syrk_sub(a: &[f64], (n, kk): (usize, usize), c: &mut [f64]) {
    let pack = &mut Pack::new(n, kk);
    dispatch!(|lanes| syrk_y(lanes, a, n, kk, c, pack));
}

#[inline(always)]
fn syrk_y<L: Lanes>(l: L, a: &[f64], n: usize, kk: usize, c: &mut [f64], pack: &mut Pack) {
    let mut k0 = 0;
    while k0 < kk {
        let k1 = (k0 + GEMM_BLOCK_K).min(kk);
        let mut jb = 0;
        while jb < n {
            let jb1 = (jb + SYRK_BLOCK).min(n);
            let mut j0 = jb;
            while j0 < jb1 {
                let j1 = (j0 + NR).min(jb1);
                // Y2: the triangle of the tile.
                lower_edge(a, n, c, j0, j1, (k0, k1));
                // Y3: rows j1..jb1 of the diagonal block.
                rect(l, a, n, c, (j1, jb1), (j0, j1), (k0, k1), pack);
                j0 = j1;
            }
            // Y4: rows jb1.. under the diagonal block.
            rect(l, a, n, c, (jb1, n), (jb, jb1), (k0, k1), pack);
            jb = jb1;
        }
        k0 = k1;
    }
}

/// Algorithm R on `C[r0..r1, c0..c1] −= A[r0..r1, k] A[c0..c1, k]ᵀ` (one
/// rectangle of Algorithm Y; `C` and `A` are `n` rows high).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn rect<L: Lanes>(
    l: L,
    a: &[f64],
    n: usize,
    c: &mut [f64],
    (r0, r1): (usize, usize),
    (c0, c1): (usize, usize),
    ks: (usize, usize),
    pack: &mut Pack,
) {
    if r0 >= r1 || c0 >= c1 {
        return;
    }
    let am = Mat {
        data: a,
        off: r0,
        ld: n,
    };
    let bm = Mat {
        data: a,
        off: c0,
        ld: n,
    };
    gemm_r(
        l,
        am,
        bm,
        &mut c[r0 + c0 * n..],
        n,
        (r1 - r0, c1 - c0),
        ks,
        pack,
    );
}

/// The scalar statement of Algorithm S on the columns `[c0, c1)` of `C`,
/// rows `i ≥ j` up to `c1` (Y2) or to `n` (Y4, `c1 = n`).
#[inline(always)]
fn lower_edge(a: &[f64], n: usize, c: &mut [f64], c0: usize, c1: usize, (k0, k1): (usize, usize)) {
    for j in c0..c1 {
        let cj = &mut c[j * n + j..j * n + c1];
        for k in k0..k1 {
            let t = a[j + k * n];
            let ak = &a[k * n + j..k * n + c1];
            for (x, &av) in cj.iter_mut().zip(ak) {
                *x -= av * t;
            }
        }
    }
}

/// `X Lᵀ = B` in place (Algorithm Z): `B` is `rows × n`, `L` is `n × n`
/// non-unit lower triangular; dimensions checked by the caller.
pub(crate) fn trsm_lower_t(l: &[f64], n: usize, b: &mut [f64], rows: usize) {
    let pack = &mut Pack::new(rows, n);
    dispatch!(|lanes| trsm_z(lanes, l, n, b, rows, pack));
}

#[inline(always)]
fn trsm_z<L: Lanes>(lanes: L, l: &[f64], n: usize, b: &mut [f64], rows: usize, pack: &mut Pack) {
    let mut jb = 0;
    while jb < n {
        // Z0: a block of TRSM_BLOCK columns.
        let jb1 = (jb + TRSM_BLOCK).min(n);
        let (done, block) = b.split_at_mut(jb * rows);
        // Z1: X[:, jb..jb1] −= X[:, ..jb] L[jb..jb1, ..jb]ᵀ.
        let am = Mat {
            data: done,
            off: 0,
            ld: rows,
        };
        let bm = Mat {
            data: l,
            off: jb,
            ld: n,
        };
        gemm_r(lanes, am, bm, block, rows, (rows, jb1 - jb), (0, jb), pack);
        let mut j0 = jb;
        while j0 < jb1 {
            let j1 = (j0 + NR).min(jb1);
            let (prev, rest) = block.split_at_mut((j0 - jb) * rows);
            // Z1′: X[:, j0..j1] −= X[:, jb..j0] L[j0..j1, jb..j0]ᵀ.
            let am = Mat {
                data: prev,
                off: 0,
                ld: rows,
            };
            let bm = Mat {
                data: l,
                off: j0 + jb * n,
                ld: n,
            };
            gemm_r(
                lanes,
                am,
                bm,
                rest,
                rows,
                (rows, j1 - j0),
                (0, j0 - jb),
                pack,
            );
            // Z2.
            for j in j0..j1 {
                let (tri, cur) = rest.split_at_mut((j - j0) * rows);
                let xj = &mut cur[..rows];
                for k in j0..j {
                    let t = l[j + k * n];
                    for (x, &y) in xj
                        .iter_mut()
                        .zip(&tri[(k - j0) * rows..(k - j0 + 1) * rows])
                    {
                        *x -= y * t;
                    }
                }
                let d = l[j + j * n];
                for x in xj {
                    *x /= d;
                }
            }
            j0 = j1;
        }
        jb = jb1;
    }
}

/// Column block of Algorithms V′ and W′.
const SB: usize = 4;

/// `o_j = j + 1 + [skip_j]` (Algorithms V and W).
#[inline(always)]
fn offset(skip: &[bool], j: usize) -> usize {
    j + 1 + usize::from(skip.get(j).copied().unwrap_or(false))
}

/// The quad `y[i..i + 4]` as `f64` (`T = f64`: the identity, R4).
#[inline(always)]
fn load_t<L: Lanes, T: Real>(l: L, y: &[T]) -> L::V {
    l.quad([y[0].to_f64(), y[1].to_f64(), y[2].to_f64(), y[3].to_f64()])
}

/// `y[i..i + 4] ← v`.
#[inline(always)]
fn store_t<L: Lanes, T: Real>(l: L, v: L::V, y: &mut [T]) {
    let a = l.lanes(v);
    for (yi, &x) in y[..LANES].iter_mut().zip(&a) {
        *yi = T::from_f64(x);
    }
}

/// `y_i ← y_i − l_i · x` for `i ∈ [r0, r1)` (column `axpy`, scalar).
#[inline(always)]
fn axpy_t<T: Real>(col: &[f64], x: f64, y: &mut [T], (r0, r1): (usize, usize)) {
    for (yi, &l) in y[r0..r1].iter_mut().zip(&col[r0..r1]) {
        *yi = T::from_f64(yi.to_f64() - l * x);
    }
}

/// Step D of Algorithm W on `u` (`f64`) and `v` (`T = f64`).
#[inline(always)]
fn dot4_t<T: Real>(u: &[f64], v: &[T]) -> f64 {
    let mut acc = [0.0_f64; LANES];
    let (cu, ru) = u.as_chunks::<LANES>();
    let (cv, rv) = v.as_chunks::<LANES>();
    for (pu, pv) in cu.iter().zip(cv) {
        for k in 0..LANES {
            acc[k] += pu[k] * pv[k].to_f64();
        }
    }
    let mut tail = 0.0;
    for (&p, q) in ru.iter().zip(rv) {
        tail += p * q.to_f64();
    }
    (acc[0] + acc[1]) + (acc[2] + acc[3]) + tail
}

/// Algorithm V′: `y ← L⁻¹ y` with the unit lower trapezoidal `L` (`data`,
/// `nr × nc`); arguments checked by the caller.
pub(crate) fn solve_fwd<T: Real>(
    data: &[f64],
    (nr, nc): (usize, usize),
    skip: &[bool],
    y: &mut [T],
) {
    dispatch!(|lanes| solve_v(lanes, data, (nr, nc), skip, y));
}

#[inline(always)]
fn solve_v<L: Lanes, T: Real>(
    l: L,
    data: &[f64],
    (nr, nc): (usize, usize),
    skip: &[bool],
    y: &mut [T],
) {
    let mut j0 = 0;
    while j0 + SB <= nc {
        // V1′.
        let r = (j0 + SB + 1).min(nr);
        for j in j0..j0 + SB {
            let x = y[j].to_f64();
            let o = offset(skip, j);
            if o < r {
                axpy_t(&data[j * nr..(j + 1) * nr], x, y, (o, r));
            }
        }
        // V2′.
        let x = [
            y[j0].to_f64(),
            y[j0 + 1].to_f64(),
            y[j0 + 2].to_f64(),
            y[j0 + 3].to_f64(),
        ];
        let cols = [
            &data[j0 * nr..(j0 + 1) * nr],
            &data[(j0 + 1) * nr..(j0 + 2) * nr],
            &data[(j0 + 2) * nr..(j0 + 3) * nr],
            &data[(j0 + 3) * nr..(j0 + 4) * nr],
        ];
        let t = [l.splat(x[0]), l.splat(x[1]), l.splat(x[2]), l.splat(x[3])];
        let mut i = r;
        while i + LANES <= nr {
            let mut v = load_t(l, &y[i..i + LANES]);
            for c in 0..SB {
                v = l.sub_mul(v, l.load(&cols[c][i..i + LANES]), t[c]);
            }
            store_t(l, v, &mut y[i..i + LANES]);
            i += LANES;
        }
        while i < nr {
            let mut v = y[i].to_f64();
            for c in 0..SB {
                v -= cols[c][i] * x[c];
            }
            y[i] = T::from_f64(v);
            i += 1;
        }
        j0 += SB;
    }
    // V3′.
    for j in j0..nc {
        let x = y[j].to_f64();
        let o = offset(skip, j);
        if o < nr {
            axpy_t(&data[j * nr..(j + 1) * nr], x, y, (o, nr));
        }
    }
}

/// Algorithm W′: `y_{..nc} ← L₁₁⁻ᵀ (y_{..nc} − L₂₁ᵀ y_{nc..})`; arguments
/// checked by the caller.
pub(crate) fn solve_bwd<T: Real>(
    data: &[f64],
    (nr, nc): (usize, usize),
    skip: &[bool],
    y: &mut [T],
) {
    dispatch!(|lanes| solve_w(lanes, data, (nr, nc), skip, y));
}

#[inline(always)]
fn solve_w<L: Lanes, T: Real>(
    l: L,
    data: &[f64],
    (nr, nc): (usize, usize),
    skip: &[bool],
    y: &mut [T],
) {
    let mut jh = nc;
    while jh > 0 {
        let jl = jh.saturating_sub(SB);
        let mut b = [0.0_f64; SB];
        if jh - jl == SB {
            // W1′.
            let cols = [
                &data[jl * nr + nc..(jl + 1) * nr],
                &data[(jl + 1) * nr + nc..(jl + 2) * nr],
                &data[(jl + 2) * nr + nc..(jl + 3) * nr],
                &data[(jl + 3) * nr + nc..(jl + 4) * nr],
            ];
            let m = nr - nc;
            let mf = m - m % LANES;
            let mut acc = [l.splat(0.0); SB];
            let mut i = 0;
            while i < mf {
                let v = load_t(l, &y[nc + i..nc + i + LANES]);
                for c in 0..SB {
                    acc[c] = l.add_mul(acc[c], l.load(&cols[c][i..i + LANES]), v);
                }
                i += LANES;
            }
            for c in 0..SB {
                let a = l.lanes(acc[c]);
                let mut tail = 0.0;
                for (&p, q) in cols[c][mf..].iter().zip(&y[nc + mf..nr]) {
                    tail += p * q.to_f64();
                }
                b[c] = (a[0] + a[1]) + (a[2] + a[3]) + tail;
            }
        } else {
            for (c, bc) in b.iter_mut().enumerate().take(jh - jl) {
                let j = jl + c;
                *bc = dot4_t(&data[j * nr + nc..(j + 1) * nr], &y[nc..nr]);
            }
        }
        // W2′.
        for j in (jl..jh).rev() {
            let o = offset(skip, j).min(nc);
            let a = dot4_t(&data[j * nr + o..j * nr + nc], &y[o..nc]);
            y[j] = T::from_f64(y[j].to_f64() - (a + b[j - jl]));
        }
        jh = jl;
    }
}

/// The name of the `Lanes` that [`gemm_sub`] and the others run on this
/// machine (`"avx2"` or `"portable"`), for the tests.
#[cfg(test)]
pub(crate) fn backend() -> &'static str {
    #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
    if pulp::x86::V3::try_new().is_some() {
        return "avx2";
    }
    "portable"
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dense::{DenseBlock, DenseKernel, NaiveDense, loops};
    use proptest::prelude::*;

    /// A deterministic pseudo-random block (xorshift) in `[−1, 1)`, with
    /// about one entry in `special` replaced by a special value (signed
    /// zeros, infinities, NaN, subnormals, huge values).
    fn block(rows: usize, cols: usize, seed: u64, special: u64) -> DenseBlock {
        const SPECIAL: [f64; 8] = [
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::MIN_POSITIVE / 4.0,
            1e300,
            -1e-300,
        ];
        let mut s = seed | 1;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let data = (0..rows * cols)
            .map(|_| {
                let r = next();
                if special > 0 && r % special == 0 {
                    #[allow(clippy::cast_possible_truncation)]
                    SPECIAL[(r >> 20) as usize % SPECIAL.len()]
                } else {
                    #[allow(clippy::cast_precision_loss)]
                    let u = (r >> 11) as f64 / (1_u64 << 53) as f64;
                    2.0 * u - 1.0
                }
            })
            .collect();
        DenseBlock { rows, cols, data }
    }

    /// Bit for bit, a NaN matching any NaN (invariant (N1)).
    fn same(x: &DenseBlock, y: &DenseBlock) -> bool {
        x.data.len() == y.data.len()
            && x.data
                .iter()
                .zip(&y.data)
                .all(|(p, q)| p.to_bits() == q.to_bits() || (p.is_nan() && q.is_nan()))
    }

    /// A lower triangular `n × n` factor with a diagonal away from zero
    /// (or with special values, then anything goes, NaN included).
    fn factor(n: usize, seed: u64, special: u64) -> DenseBlock {
        let mut l = block(n, n, seed, special);
        for j in 0..n {
            let d = l.get(j, j);
            if d.is_finite() {
                l.set(j, j, 2.0 + d.abs());
            }
            for i in 0..j {
                l.set(i, j, 7.0); // never read
            }
        }
        l
    }

    /// Every `Lanes` of the machine, on Algorithms R, Y, Z, plus the public
    /// path of `NaiveDense`, against the loops of Chapter 5.16.
    fn check(m: usize, n: usize, kk: usize, seed: u64, special: u64) -> Result<(), String> {
        let a = block(m, kk, seed, special);
        let b = block(n, kk, seed ^ 0x5bd1, special);
        let c0 = block(m, n, seed ^ 0x2545, special);
        let mut want = c0.clone();
        loops::gemm_sub(&a, &b, &mut want);
        let am = Mat {
            data: &a.data,
            off: 0,
            ld: m,
        };
        let bm = Mat {
            data: &b.data,
            off: 0,
            ld: n,
        };
        let mut got = c0.clone();
        gemm_r(
            Portable,
            am,
            bm,
            &mut got.data,
            m,
            (m, n),
            (0, kk),
            &mut Pack::default(),
        );
        if !same(&got, &want) {
            return Err(format!("gemm portable {m}x{n}x{kk} seed {seed}"));
        }
        let mut got = c0.clone();
        gemm_sub(&a.data, (m, kk), &b.data, n, &mut got.data);
        if !same(&got, &want) {
            return Err(format!(
                "gemm dispatched {} {m}x{n}x{kk} seed {seed}",
                backend()
            ));
        }
        let mut got = c0.clone();
        NaiveDense.gemm_sub(&a, &b, &mut got);
        if !same(&got, &want) {
            return Err(format!("gemm {} {m}x{n}x{kk} seed {seed}", backend()));
        }
        // syrk on an m × m C (strict upper triangle must stay).
        let s0 = block(m, m, seed ^ 0x77, special);
        let mut want = s0.clone();
        loops::syrk_sub(&a, &mut want);
        let mut got = s0.clone();
        syrk_y(
            Portable,
            &a.data,
            m,
            kk,
            &mut got.data,
            &mut Pack::default(),
        );
        if !same(&got, &want) {
            return Err(format!("syrk portable {m}x{kk} seed {seed}"));
        }
        let mut got = s0.clone();
        syrk_sub(&a.data, (m, kk), &mut got.data);
        if !same(&got, &want) {
            return Err(format!(
                "syrk dispatched {} {m}x{kk} seed {seed}",
                backend()
            ));
        }
        let mut got = s0.clone();
        NaiveDense.syrk_sub(&a, &mut got);
        if !same(&got, &want) {
            return Err(format!("syrk {} {m}x{kk} seed {seed}", backend()));
        }
        for j in 0..m {
            for i in 0..j {
                if got.get(i, j).to_bits() != s0.get(i, j).to_bits() {
                    return Err(format!("syrk (N2) at ({i}, {j})"));
                }
            }
        }
        // trsm: B is m × n against an n × n factor.
        let l = factor(n, seed ^ 0x99, special);
        let mut want = c0.clone();
        loops::trsm_lower_t(&l, &mut want);
        let mut got = c0.clone();
        trsm_z(Portable, &l.data, n, &mut got.data, m, &mut Pack::default());
        if !same(&got, &want) {
            return Err(format!("trsm portable {m}x{n} seed {seed}"));
        }
        let mut got = c0.clone();
        trsm_lower_t(&l.data, n, &mut got.data, m);
        if !same(&got, &want) {
            return Err(format!("trsm dispatched {} {m}x{n} seed {seed}", backend()));
        }
        let mut got = c0.clone();
        NaiveDense.trsm_lower(&l, &mut got, true);
        if !same(&got, &want) {
            return Err(format!("trsm {} {m}x{n} seed {seed}", backend()));
        }
        Ok(())
    }

    /// Shapes around every edge of Algorithms R, Y, Z: 0 and 1, the tile
    /// sizes and their tails, and inner dimensions across `GEMM_BLOCK_K`;
    /// finite and special values.
    #[test]
    fn same_bits_as_the_loops_on_edge_shapes() {
        let dims = [0, 1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 31, 33];
        let inner = [0, 1, 2, 5, 63, 64, 65, 130];
        let mut seed = 1;
        for &m in &dims {
            for &n in &dims {
                for &kk in &inner {
                    for special in [0, 7] {
                        seed += 1;
                        check(m, n, kk, seed, special).unwrap();
                    }
                }
            }
        }
    }

    /// Large blocks: more than one row block (`GEMM_BLOCK_ROWS`) and many
    /// `k` blocks.
    #[test]
    fn same_bits_as_the_loops_on_large_blocks() {
        check(GEMM_BLOCK_ROWS + 37, 45, 3 * GEMM_BLOCK_K + 5, 11, 0).unwrap();
        check(2 * GEMM_BLOCK_ROWS + 8, 12, GEMM_BLOCK_K, 12, 0).unwrap();
        check(300, 300, 33, 13, 0).unwrap();
        check(301, 98, 70, 14, 997).unwrap();
    }

    /// The comparison can tell a policy (b) kernel apart: the same loops
    /// with the statement fused (`c − a·t` in one rounding) differ in some
    /// bit from the loops on random blocks, so a kernel that fused — or
    /// reordered — would fail the tests above.
    #[test]
    fn a_fused_statement_has_other_bits() {
        let (m, n, kk) = (16, 8, 40);
        let a = block(m, kk, 3, 0);
        let b = block(n, kk, 4, 0);
        let c0 = block(m, n, 5, 0);
        let mut want = c0.clone();
        loops::gemm_sub(&a, &b, &mut want);
        let mut fused = c0.clone();
        for j in 0..n {
            for k in 0..kk {
                let t = b.get(j, k);
                for i in 0..m {
                    let x = fused.get(i, j);
                    fused.set(i, j, (-a.get(i, k)).mul_add(t, x));
                }
            }
        }
        assert!(!same(&fused, &want));
    }

    /// The machine's backend, printed for the log (`"avx2"` on an x86 with
    /// the feature `simd`, `"portable"` otherwise).
    #[test]
    fn reports_the_backend() {
        let b = backend();
        println!("dense_f64 backend: {b}");
        assert!(b == "avx2" || b == "portable");
    }

    /// Pair marks for `nc` columns: the first column of each `2×2` pivot,
    /// pairs disjoint and inside the block (none, or pseudo-random).
    fn marks(nc: usize, seed: u64, pairs: bool) -> Vec<bool> {
        if !pairs {
            return Vec::new();
        }
        let mut m = vec![false; nc];
        let mut s = seed | 1;
        let mut j = 0;
        while j + 1 < nc {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            if s.is_multiple_of(3) {
                m[j] = true;
                j += 2;
            } else {
                j += 1;
            }
        }
        m
    }

    /// Algorithms V′ and W′ (every `Lanes`, the dispatched path and the
    /// public methods) against Algorithms V and W of Chapter 5.16.
    fn check_solve(
        nr: usize,
        nc: usize,
        seed: u64,
        special: u64,
        pairs: bool,
    ) -> Result<(), String> {
        let l = block(nr, nc, seed, special);
        let skip = marks(nc, seed ^ 0x3c, pairs);
        let y0 = block(nr, 1, seed ^ 0x51, special).data;
        let as_block = |d: Vec<f64>| DenseBlock {
            rows: d.len(),
            cols: 1,
            data: d,
        };
        // Forward.
        let mut want = y0.clone();
        loops::solve_unit_lower(&l, &skip, &mut want);
        let want = as_block(want);
        let mut got = y0.clone();
        solve_v(Portable, &l.data, (nr, nc), &skip, &mut got);
        if !same(&as_block(got), &want) {
            return Err(format!("fwd portable {nr}x{nc} seed {seed} pairs {pairs}"));
        }
        let mut got = y0.clone();
        solve_fwd(&l.data, (nr, nc), &skip, &mut got);
        if !same(&as_block(got), &want) {
            return Err(format!("fwd {} {nr}x{nc} seed {seed}", backend()));
        }
        let mut got = y0.clone();
        NaiveDense.solve_unit_lower(&l, &skip, &mut got);
        if !same(&as_block(got), &want) {
            return Err(format!("fwd naive {nr}x{nc} seed {seed}"));
        }
        // Backward.
        let mut want = y0.clone();
        loops::solve_unit_lower_t(&l, &skip, &mut want);
        let want = as_block(want);
        let mut got = y0.clone();
        solve_w(Portable, &l.data, (nr, nc), &skip, &mut got);
        if !same(&as_block(got), &want) {
            return Err(format!("bwd portable {nr}x{nc} seed {seed} pairs {pairs}"));
        }
        let mut got = y0.clone();
        solve_bwd(&l.data, (nr, nc), &skip, &mut got);
        if !same(&as_block(got), &want) {
            return Err(format!("bwd {} {nr}x{nc} seed {seed}", backend()));
        }
        let mut got = y0.clone();
        NaiveDense.solve_unit_lower_t(&l, &skip, &mut got);
        if !same(&as_block(got), &want) {
            return Err(format!("bwd naive {nr}x{nc} seed {seed}"));
        }
        Ok(())
    }

    /// Block solves on edge shapes: `n_c` from 0 to past two column
    /// blocks, `n_r − n_c` 0, 1 and across the quads; with and without
    /// pair marks; finite and special values.
    #[test]
    fn block_solves_have_the_bits_of_the_loops_on_edge_shapes() {
        let mut seed = 7;
        for nc in [0, 1, 2, 3, 4, 5, 7, 8, 9, 12, 13, 17] {
            for extra in [0, 1, 2, 3, 4, 5, 7, 8, 9, 31, 64, 65] {
                for (special, pairs) in [(0, false), (0, true), (5, false), (5, true)] {
                    seed += 1;
                    check_solve(nc + extra, nc, seed, special, pairs).unwrap();
                }
            }
        }
        check_solve(700, 300, 99, 0, true).unwrap();
        check_solve(513, 64, 98, 0, false).unwrap();
    }

    /// The dispatch of `solve_min_rows`: `f64` takes the kernel path from
    /// `NAIVE_SOLVE_MIN_ROWS` rows, every other type keeps the loops.
    #[test]
    fn naive_solve_min_rows_is_for_f64_only() {
        assert!(<NaiveDense as DenseKernel<f64>>::solve_min_rows(&NaiveDense) < usize::MAX);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]
        /// (N1) and (N2) on random shapes and values.
        #[test]
        fn same_bits_as_the_loops(
            m in 0_usize..40,
            n in 0_usize..40,
            kk in 0_usize..80,
            seed in any::<u64>(),
            special in prop_oneof![Just(0_u64), 3_u64..50],
        ) {
            prop_assert_eq!(check(m, n, kk, seed, special), Ok(()));
        }

        /// Algorithms V′ and W′ on random shapes, marks and values.
        #[test]
        fn block_solves_have_the_bits_of_the_loops(
            nc in 0_usize..40,
            extra in 0_usize..70,
            seed in any::<u64>(),
            special in prop_oneof![Just(0_u64), 3_u64..50],
            pairs in any::<bool>(),
        ) {
            prop_assert_eq!(check_solve(nc + extra, nc, seed, special, pairs), Ok(()));
        }
    }
}
