//! # Chapter 5 — `xingo-sparse`: sparse linear algebra for optimization
//!
//! *Second edition (PLAN.md trilha L, task L1.2; D-0080 and its two
//! addenda).* The first edition of this chapter was the crate
//! `xingo-linalg`: the LU factorization of the simplex basis with
//! Forrest–Tomlin updates and hypersparse solves. This edition moves it,
//! together with the compressed containers of `xingo-core` (formerly
//! Chapter 1.2), into a crate that does not depend on the solver and can
//! be published on its own. **The migration has no numerical effect**:
//! instantiated with `f64`, every operation below performs the same
//! floating-point operations in the same order as the first edition, so
//! the solver's results are bit for bit those of before (checked on the
//! MIPLIB anchors and the `nl9` set, D-0080 addendum 2).
//!
//! ## 5.A The layer inversion
//! Before: `xingo-linalg → xingo-core` (the factorization borrowed the
//! containers, the typed indices, the error type and the tolerances of
//! the solver's core). Now: `xingo-core → xingo-sparse`, and
//! `xingo-sparse` depends on nothing in the workspace. Each borrowed item
//! received a home here:
//!
//! | first edition (in `xingo-core`)          | second edition (here)                         |
//! |------------------------------------------|-----------------------------------------------|
//! | `CscMatrix`, `CsrMatrix`, `SparseVec`     | [`CscMatrix<T>`], [`CsrMatrix<T>`], [`SparseVec<T>`] (§5.8), `T = f64` by default |
//! | `Col`, `Row` (Chapter 1.1)                | [`Col`], [`Row`] (§5.7), the same newtypes      |
//! | `CoreError`                               | [`SparseError`] (containers) and [`LuError`] (factorization), §5.0 |
//! | `Tolerances::{markowitz, zero}`           | [`LuOptions::rel_pivot_tol`], [`LuOptions::drop_tol`] |
//! | `Tolerances::{lt, approx_eq, is_zero, …}` | the comparison helpers of §5.6 (crate-private)  |
//!
//! `xingo-core` re-exports the containers at their old paths as the `f64`
//! instances (`xingo_core::CscMatrix = xingo_sparse::CscMatrix<f64>`, and
//! so on), re-exports [`Col`] and [`Row`], and converts [`SparseError`] and
//! [`LuError`] into its `CoreError`; the solver maps its `Tolerances` into
//! [`LuOptions`] when it creates a factor.
//!
//! ## 5.B Scalars and genericity
//! Every container and the factorization are generic in the scalar
//! `T: `[`Real`] (§5.6), with `T = f64` the default type parameter, so
//! `CscMatrix` written without parameters is `CscMatrix<f64>`. [`Real`] is
//! the small trait a threshold-pivoting LU needs — the field operations, a
//! total order on the values that occur (`PartialOrd`, NaN excluded by
//! contract), `abs`, `max`, `is_finite`, conversion from and to `f64` —
//! and is implemented here for `f64` only; `xingo-extprec` (trilha L2)
//! will implement it for double-double and quad-double. Intervals are not
//! `Real` (no total order, no single rounding; D-0080, Q2).
//!
//! *Genericity costs nothing* (D-0080, addendum 2): the code is generic
//! by monomorphization only — no trait objects in the kernels — and every
//! method of [`Real`] for `f64` is an `#[inline]` call of the inherent
//! `f64` method, so `Lu<f64>` compiles to the same machine operations as
//! the first edition's `Factor`. Options and statistics stay in `f64`
//! (they are thresholds and counters, not data); a threshold enters the
//! kernels through [`Real::from_f64`], the identity for `f64`.
//!
//! ## 5.C Comparisons
//! The rule of the solver — "never compare `f64` outside
//! `xingo_core::Tolerances`" — cannot hold in a crate below `xingo-core`.
//! Its equivalent here: **every comparison of floating-point values goes
//! through the helpers of §5.6** (`lt`, `le`, `approx_eq`, `is_zero`,
//! `is_exact_zero`, the same definitions as `Tolerances`, generic in `T`),
//! and every *threshold* of the factorization is a field of [`LuOptions`]
//! — never a bare literal in a kernel. The two constants that remain are
//! policy, documented where they are defined: the clearing fraction of
//! [`SparseVec::clear`] (`0.3`, Chapter 5.8.3) and the moving-average
//! weight [`HYPER_HISTORY_WEIGHT`] (Chapter 5.4).
//!
//! ## 5.D Contract and implementation
//! The approved contract (`contracts/xingo-sparse/src/lib.rs`, L1.1) is the
//! specification of the whole v0.1. This edition realizes the part listed
//! for L1.2; its divergences from the contract are recorded in the cycle's
//! decisions and listed for ratification.
//!
//! | contract                         | here                                                    |
//! |----------------------------------|---------------------------------------------------------|
//! | `Real`                           | [`Real`] (adds `Sum`, needed for bit-identical sums)     |
//! | `CscMatrix<T>`, `CsrMatrix<T>`, `SparseVec<T>` | the same layouts; first-edition methods kept |
//! | `Triplets<T>`, `BlockPartition` | [`Triplets`] (§5.8.4; `to_csc` keeps (C3): a zero *sum* is not stored, zero *inputs* are legal; + `from_csc`, `len`, `is_empty`, `clear`, `reserve`, `check_invariants`), [`BlockPartition`] (§5.8.5; + `new`, `from_sizes`, `check_invariants` and the block accessors) (L1.7a) |
//! | `SparseError`, `LuError`         | [`SparseError`], [`LuError`] (variants of the first edition, see §5.0) |
//! | `ColumnRef`, `Sign`, `ColumnSource<T>` | [`ColumnRef`], [`Sign`], [`ColumnSource`] (static dispatch) |
//! | `LuOptions`, `LuStats`, `SolveStats`, `UpdateStats` | [`LuOptions`] (+ `drop_tol`), [`LuStats`], [`SolveStats`], [`UpdateStats`] |
//! | `Lu<T, U = ForrestTomlin<T>>`, `LuFactor<T>`, `Factors<T>` | [`Lu`], [`LuFactor`], [`Factors`] |
//! | `BasisUpdate<T>`, `ForrestTomlin<T>` | [`BasisUpdate`], [`ForrestTomlin`]                  |
//! | `UpdateOutcome`, `RefactorReason` | [`UpdateOutcome`], [`RefactorReason`] (unchanged)      |
//! | `Pattern`, `Perm`, `CscMatrix::{pattern, symmetric_pattern}` | [`Pattern`] (+ `transpose`, `symmetric`, `ata`, `cholesky_nnz`), [`Perm`] (L1.3) |
//! | `Ordering`, `OrderingTarget`, `Natural`, `Amd`, `Colamd` | the same (L1.3; `Amd::default()` has aggressive absorption on) |
//! | `PreOrder`, `LuOptions::pre_order`, `SymbolicLu`, `LuStats::symbolic_reuses` | [`PreOrder`], `Lu::{set_pre_order, pre_order}` (not an `LuOptions` field: see [`Lu::set_pre_order`]), [`SymbolicLu`] (+ `singletons`), `LuStats::{symbolic_reuses, symbolic_fallbacks}` (L1.3) |
//! | `LuFactor::{refactorize_same_pattern, symbolic}` | the same (L1.3); the replay threshold `Lu::{set_refactor_pivot_tol, refactor_pivot_tol}` (L1.5b, default = `rel_pivot_tol`) |
//! | `Equilibration`, `Scaling<T>` | [`Equilibration`], [`Scaling`] (+ `check_invariants`; §5.13, L1.5) |
//! | `Inertia`, `Regularization<T>`, `Refinement<T>`, `RefineReport<T>`, `KktForm`, `KktSolver<T>`, `KktError` | the same (§5.14, L1.5), plus `Default` for the option structs, `Regularization::{none, relative_to, is_quasi_definite}`, `KktForm::expected_inertia`, `KktError::Structure`, [`EQUILIBRATION_PASSES`]; the augmented inertia reads `{positive: m, negative: n}`; L1.5b: `Regularization::scale` with [`ShiftScale`] (shifts in the equilibrated matrix by default), `KktError::NotFinite`, [`RefineWorkspace`] and `KktSolver::solve_refined_with`, refinement by GMRES; issue #8: `KktForm::Indefinite` (inertia reported, not checked), `KktForm::expected_inertia` returning `Option<Inertia>`, `KktForm` and `KktError` `#[non_exhaustive]` |
//! | `FaerLdl`, `FaerSymbolic`, `FaerNumeric<T>` (feature `faer`) | the same (§5.15, L1.5), plus read-only accessors |
//! | `DenseBlock<T>`, `DenseKernel<T>`, `NaiveDense`, `FaerDense`, `DenseError` | the same (§5.16, L1.5); `sytrf` also returns its permutation and `2×2` marks |
//! | `SupernodalOptions`, `SymbolicLdl`, `NumericLdl<T>`, `SupernodalLdl<T, K>` | the same (§5.17, L1.6a), plus `SupernodalOptions::supernodal_switch` (the simplicial/supernodal switch), the accessors `SymbolicLdl::{n_supernodes, relaxation_zeros, is_simplicial, check_invariants}` and `NumericLdl::{order, n_supernodes, perm, scale}`, `SupernodalLdl::kernel`, the constants `PANEL` and `RELAX_CUTOFFS`; the structs carry private fields the solves need (a numeric factor solves after its symbolic phase is dropped), and `diag`/`blocks` hold the factor of `P K_reg Pᵀ` in the caller's units. L1.6b: `SupernodalOptions::{zero_pivot_tol, pivot_threshold}`, `NumericLdl::{is_pivoted, delayed, supernodes, rows}` and `NumericLdl::perm` as the pivot order, for the `LBLᵀ` of the unregularized augmented system (Algorithm M, with delayed pivots: not in the contract, which foresaw intranodal pivots only) |
//!
//! ## 5.E What the tasks add
//! * **L1.3** (done) — [`Perm`] and [`Pattern`] (§5.9), the orderings
//!   [`Natural`], [`Amd`] and [`Colamd`] behind [`Ordering`] (§5.10, our
//!   own; their engine, Algorithm Q, in §5.11), the reusable pivot
//!   sequence [`SymbolicLu`] with [`LuFactor::refactorize_same_pattern`]
//!   and the COLAMD pre-order of the bump [`Lu::set_pre_order`] (§5.12,
//!   step L5′ of §5.3). With `pre_order = None` (the default) Algorithm L
//!   is unchanged, bit for bit; the simplex uses none of it yet.
//! * **L1.4** (after P3.9) — `BartelsGolub<T>`, the second
//!   [`BasisUpdate`]; the trait already separates the update policy from
//!   the stored factors ([`Factors`]), so the simplex will not change.
//! * **L1.5** (done) — row/column scaling [`Scaling`] by the policies of
//!   [`Equilibration`] (§5.13); the KKT interface [`KktSolver`] with the
//!   regularization policy and the iterative refinement shared by every
//!   backend (§5.14); the optional backend [`FaerLdl`] over faer's sparse
//!   `LDLᵀ`/`LBLᵀ` ordered by our [`Amd`] (§5.15, feature `faer`; since
//!   0.2.0 the recommended backend is the own [`SupernodalLdl`], §5.17,
//!   D-0099); and the
//!   dense kernels [`DenseKernel`], [`NaiveDense`] and `FaerDense`
//!   (§5.16). The simplex uses none of it, and faer is not in the
//!   solver's build: the workspace depends on this crate without default
//!   features.
//! * **L1.5b** (done) — before 0.1.0: a default regularization that holds
//!   at the end of an interior-point method (shifts in the equilibrated
//!   matrix, §5.14), refinement by right-preconditioned GMRES with
//!   reusable work vectors, non-finite factors reported, solves without
//!   allocation and exact bump counts (§5.15), the elimination-tree
//!   postorder before faer's supernodes (§5.9, Algorithm P), a faster
//!   Algorithm Q (§5.11), and the replay threshold of Algorithm R (§5.12).
//! * **L1.7a** (done) — what 0.1.0 ships besides the code: the last two
//!   containers of the contract, the coordinate builder [`Triplets`]
//!   (§5.8.4, Algorithm C′) and [`BlockPartition`] (§5.8.5, Algorithm B);
//!   the crate's README, CHANGELOG and three runnable examples
//!   (`examples/`: a basis LU with a Forrest–Tomlin update, the orderings
//!   against the natural order, one KKT step of an interior-point method);
//!   complete item documentation. No solver path changes (nothing uses the
//!   two new types yet).
//! * **L1.6a** (done) — the own [`SupernodalLdl`] (§5.17): elimination
//!   tree and relaxed supernodes on top of the postorder of §5.9, a
//!   left-looking supernodal `LDLᵀ` with `1×1` pivots, the bumping of
//!   step K3 with the sign each block expects and an exact count of the
//!   bumped pivots, generic in `T` with the dense kernels of §5.16, solves
//!   without allocation; the engine of §5.11 rewritten over one
//!   garbage-collected workspace (same output). `FaerLdl` stays as the
//!   optional backend and the oracle.
//! * **L1.6b** (done) — the `LBLᵀ` of the unregularized augmented system in
//!   [`SupernodalLdl`] (§5.17, Algorithm M): Bunch–Kaufman `1×1`/`2×2`
//!   pivots inside each supernode through `DenseKernel::sytrf`, delayed
//!   pivots to the parent supernode (MA57's scheme) for the columns with
//!   no acceptable pivot, a zero pivot at a root reported as a singular
//!   matrix; the regularized path untouched bit for bit. [`NaiveDense`]
//!   with contiguous blocked loops (§5.16). Measured and not adopted:
//!   nested dissection (our AMD's fill is 0.97× METIS's on average), a strided `DenseKernel`, `PANEL = 64`.
//! * **ND5** (0.6.1; issue #5) — [`NestedDissection`] (§5.18), the
//!   nested dissection that L1.6b measured against METIS and left out,
//!   now our own and opt-in: no default changes.
//! * **NV3, NV4** (0.6.1; issue #3) — register-tiled `f64` kernels of
//!   [`NaiveDense`] for the factorization and the supernode solves
//!   (§5.16.1), AVX2 with the default feature `simd`; the same bits as the
//!   loops of 0.6.0.
//!
//! ## Purpose (the first edition, unchanged)
//! The revised simplex method (Chapter 6) works with the basis matrix `B`
//! only through three operations: factorize `B`, solve with `B` or `Bᵀ`,
//! and replace one column of `B`. This crate provides them
//! (`PLAN.md` §5 items 1–2, tasks P1.1–P1.2):
//!
//! * §5.0 [`error`] — [`SparseError`], [`LuError`], [`KktError`] and
//!   [`DenseError`];
//! * §5.1 [`basis`] — how the basis is named: [`ColumnRef`] into `[A | ±I]`,
//!   and the general [`ColumnSource`];
//! * §5.2 (private) — dynamic row/column files and count lists;
//! * §5.3 [`factor`] — [`Lu`] and [`LuFactor::factorize`], Algorithm L:
//!   singleton (triangular) phase, then Markowitz pivoting with a relative
//!   threshold on the bump (Suhl & Suhl 1990); the copy of a fresh factor
//!   in step numbering, [`Lu::triangular_factors`] → [`TriangularFactors`]
//!   (Algorithm X, issue #6);
//! * §5.4 [`solve`] — [`LuFactor::ftran`] and [`LuFactor::btran`]: the
//!   dense Algorithms F and B and the hypersparse Algorithms HF and HB
//!   (Gilbert–Peierls reach), chosen per call by the density policy of
//!   Hall & McKinnon (task P1.4);
//! * §5.5 [`update`] — [`LuFactor::update`] through the [`BasisUpdate`]
//!   policy, the Forrest–Tomlin update [`ForrestTomlin`] (Algorithm U), and
//!   the refactorization policy ([`UpdateOutcome`]);
//! * §5.6 [`real`] — the scalar trait [`Real`] and the comparisons;
//! * §5.7 [`index`] — the typed indices [`Col`] and [`Row`];
//! * §5.8 [`compressed`], [`csc`], [`csr`], [`vector`] — the containers
//!   (Algorithms T, C and S; Chapter 1.2 of the first edition); [`triplets`]
//!   — the coordinate builder [`Triplets`] (Algorithm C′); [`partition`] —
//!   [`BlockPartition`] (Algorithm B);
//! * §5.9 [`perm`] — [`Perm`] and [`Pattern`], and the Cholesky count of an
//!   ordering (Algorithm E);
//! * §5.10 [`ordering`] — [`Ordering`], [`Natural`], [`Amd`] (Algorithm A),
//!   [`Colamd`] (Algorithm C);
//! * §5.11 (private) — approximate minimum degree on a quotient graph
//!   (Algorithm Q), the engine of both;
//! * §5.12 [`symbolic`] — [`SymbolicLu`] and Algorithm R
//!   ([`LuFactor::refactorize_same_pattern`]);
//! * §5.13 [`scaling`] — [`Equilibration`] and [`Scaling`] (Algorithms G,
//!   R and I);
//! * §5.14 [`kkt`] — [`KktSolver`] and its shared policy: regularization
//!   (Algorithm K) and iterative refinement (Algorithm F); the condition
//!   estimate on request, [`KktSolver::condition_estimate`] →
//!   [`ConditionEstimate`] (Algorithm H, issue #1);
//! * §5.15 `faer_ldl` (feature `faer`) — [`FaerLdl`] (Algorithms A, N, S);
//! * §5.16 [`dense`] — [`DenseKernel`], [`NaiveDense`], `FaerDense`
//!   (Algorithms P, B, T, G, S); §5.16.1 (private) — the register-blocked
//!   `f64` kernels of `NaiveDense` (Algorithms R, Y, Z; feature `simd` for
//!   AVX2; issue #3);
//! * §5.17 [`supernodal`] — [`SupernodalLdl`], our own supernodal `LDLᵀ`
//!   (Algorithms A, N, U, D, S);
//! * §5.18 [`nested`] — [`NestedDissection`], nested dissection with
//!   multilevel vertex separators (Algorithms N, B, F, F′; issue #5).
//!
//! ## Notation
//! `B ∈ R^{m×m}`; *rows* `i` and basis *positions* `k` both range over
//! `0..m` but are distinct index spaces. `P B Q = L U` with `P`, `Q`
//! permutations, `L` unit lower and `U` upper triangular; after `t`
//! updates `B = Pᵀ L R₁⁻¹ ⋯ R_t⁻¹ U Qᵀ` with row etas `R_e` and updated
//! `P`, `Q`, `U`. Identifiers follow the chapters: `l_ic`, `u_pj`, `mu`
//! (`μ`), `alpha_r` (`α_r`), `tau` (`τ`), `sigma` (`σ`). Indices are `u32`
//! in the stored arrays, pointers `usize` (PLAN.md §3.2; D-0080, Q3).
//!
//! ## Contract with the simplex method
//! 1. `lu.factorize(&(&heading[..], &a))` (a [`ColumnSource`]); on
//!    [`LuError::Singular`] replace each `cols[k]` by
//!    `ColumnRef::Logical(rows[k], _)` and factorize again.
//! 2. `ftran(&mut v)` maps a row-indexed `v` to the position-indexed
//!    `B⁻¹ v`; `btran(&mut v)` maps a position-indexed `v` to the
//!    row-indexed `B⁻ᵀ v`. Both take `&mut self`: the factor owns the work
//!    arrays of the solves and the density statistics that choose between
//!    the dense and the hypersparse algorithms. Give the right-hand side in
//!    sparse mode with a correct pattern to allow the hypersparse
//!    algorithms; the result comes back in sparse mode, its pattern a
//!    superset of its support (Chapter 5.4, invariant (V1)).
//! 3. To pivot position `r` out for column `a_q`:
//!    `ftran_for_update(&mut a_q)` (giving `α_q`), then
//!    `update(r, α_q[r])`. On [`UpdateOutcome::RefactorNeeded`] (or any
//!    error) refactorize with the new heading; the factor never does so on
//!    its own (D-0016).
//!
//! ## Safety
//! Per D-0006 this is the one crate where `unsafe` is permitted (audited,
//! `// SAFETY:` comments, Miri where executable). This edition, like the
//! first, uses none; optimized kernels wait for measurements (task P1.10).
//! The `faer` feature (L1.5) brings faer's own `unsafe` kernels in as a
//! dependency, and the `simd` feature (NV3) `pulp`'s safe run-time
//! dispatch; the code of this crate stays free of `unsafe`.
//!
//! ## References
//! Suhl & Suhl (1990); Forrest & Tomlin (1972); Maros, *Computational
//! Techniques of the Simplex Method* (2003), ch. 5 and 8; Davis, *Direct
//! Methods for Sparse Linear Systems* (2006); Duff, Erisman & Reid (1986);
//! Koberstein (2005), ch. 5; Gilbert & Peierls (1988); Hall & McKinnon
//! (2005); Gustavson (1978); Amestoy, Davis & Duff (1996); Davis, Gilbert,
//! Larimore & Ng (2004); the contract of the crate
//! (`contracts/xingo-sparse`, D-0080).

// Without `faer`, the chapter text still names FaerLdl/FaerDense.
#![cfg_attr(not(feature = "faer"), allow(rustdoc::broken_intra_doc_links))]

pub mod basis;
pub mod compressed;
pub mod csc;
pub mod csr;
pub mod dense;
mod dense_f64;
pub mod error;
pub mod factor;
#[cfg(feature = "faer")]
pub mod faer_ldl;
pub mod index;
pub mod kkt;
pub mod nested;
pub mod ordering;
pub mod partition;
pub mod perm;
mod qgraph;
pub mod real;
pub mod scaling;
pub mod solve;
mod store;
pub mod supernodal;
pub mod symbolic;
pub mod triplets;
pub mod update;
pub mod vector;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_indefinite;

/// The code blocks of the crate's README, compiled and run as doc-tests
/// (`cargo test --doc`) so that the README never drifts from the API. The
/// README is not the root documentation — this chapter is. (Since L1.6a
/// the KKT snippet runs on `SupernodalLdl`, so no feature is needed.)
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

pub use basis::{ColumnRef, ColumnSource, Sign};
pub use csc::CscMatrix;
pub use csr::CsrMatrix;
#[cfg(feature = "faer")]
pub use dense::FaerDense;
pub use dense::{DenseBlock, DenseKernel, NaiveDense};
pub use error::{DenseError, KktError, LuError, SparseError};
pub use factor::{
    Factors, Lu, LuFactor, LuOptions, LuStats, PreOrder, TolScale, TriangularFactors,
};
#[cfg(feature = "faer")]
pub use faer_ldl::{FaerLdl, FaerNumeric, FaerSymbolic};
pub use index::{Col, Row};
pub use kkt::{
    CONDITION_ESTIMATE_STEPS, ConditionEstimate, EQUILIBRATION_PASSES, Inertia, KktForm, KktSolver,
    RefineReport, RefineWorkspace, Refinement, Regularization, ShiftScale,
};
pub use nested::NestedDissection;
pub use ordering::{Amd, Colamd, Natural, Ordering, OrderingTarget};
pub use partition::BlockPartition;
pub use perm::{Pattern, Perm};
pub use real::Real;
pub use scaling::{Equilibration, Scaling};
pub use solve::{HYPER_HISTORY_WEIGHT, SolveStats};
pub use supernodal::{NumericLdl, SupernodalLdl, SupernodalOptions, SymbolicLdl};
pub use symbolic::SymbolicLu;
pub use triplets::Triplets;
pub use update::{BasisUpdate, ForrestTomlin, RefactorReason, UpdateOutcome, UpdateStats};
pub use vector::SparseVec;
