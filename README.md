# xingo-sparse

[![crates.io](https://img.shields.io/crates/v/xingo-sparse.svg)](https://crates.io/crates/xingo-sparse)
[![docs.rs](https://docs.rs/xingo-sparse/badge.svg)](https://docs.rs/xingo-sparse)
![MSRV 1.90](https://img.shields.io/badge/MSRV-1.90-blue.svg)
![license: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24095312.svg)](https://doi.org/10.5281/zenodo.24095312)

**Website:** <https://strategicprojects.github.io/xingo-sparse/> (overview, measured results, API reference).

Sparse linear algebra **for optimization solvers**, in pure Rust: the
factorizations a simplex method and an interior-point method need, over
compressed sparse containers generic in the scalar type. It is the linear
algebra layer of [Xingó](https://github.com/StrategicProjects/xingo), a
linear and mixed-integer programming solver, and depends on nothing in it:
the solver depends on this crate, never the other way round.

It is **not** a general sparse or dense linear algebra library. There is no
sparse matrix product, no QR or SVD, no eigenvalues, no iterative solvers,
no complex scalars (see "Scope" below); [faer](https://crates.io/crates/faer),
[nalgebra](https://crates.io/crates/nalgebra) and
[ndarray](https://crates.io/crates/ndarray) cover that ground. What is here
is what those do not offer and an optimization solver cannot do without.

## Three entry points

**1. The basis of a simplex method** — a dynamic LU with threshold Markowitz
pivoting (Suhl & Suhl 1990), **Forrest–Tomlin updates** when one column of
the basis changes, and **hypersparse** FTRAN/BTRAN (Gilbert–Peierls reach,
Hall–McKinnon density policy). The basis is never formed: it is a list of
references into `[A | ±I]` plus the constraint matrix `A`.

```rust
use xingo_sparse::{Col, ColumnRef, Lu, LuFactor, Row, Sign, SparseVec, Triplets, UpdateOutcome};

// A 2 × 3 constraint matrix by coordinates, then its CSC form.
let mut t = Triplets::new(2, 3);
for (i, j, v) in [(0, 0, 2.0), (0, 2, 1.0), (1, 1, 1.0), (1, 2, 3.0)] {
    t.push(i, j, v);
}
let a = t.to_csc()?;

// A basis: column a_0 at position 0, the slack of row 1 at position 1.
let mut heading = vec![ColumnRef::Structural(Col(0)), ColumnRef::Logical(Row(1), Sign::Plus)];
let mut lu = Lu::<f64>::default(); // Forrest–Tomlin is the default update policy
lu.factorize(&(heading.as_slice(), &a))?;

// FTRAN: x = B⁻¹ b (row-indexed in, position-indexed out).
let mut x = SparseVec::from_dense(&[4.0, 5.0]);
lu.ftran(&mut x);
assert_eq!(x.values(), &[2.0, 5.0]);

// Exchange: a_2 enters at position 1. `ftran_for_update` records the spike.
let mut alpha = SparseVec::new(2);
ColumnRef::Structural(Col(2)).for_each_entry(&a, |i, v| alpha.set(i, v));
lu.ftran_for_update(&mut alpha);
assert_eq!(lu.update(1, alpha.get(1))?, UpdateOutcome::Updated);
heading[1] = ColumnRef::Structural(Col(2));

// The factor never refactorizes on its own; it asks (`RefactorNeeded`) and
// the caller, who owns the columns, calls `factorize` again.
# Ok::<(), Box<dyn std::error::Error>>(())
```

**2. Fill-reducing orderings** — our own `Amd` (Amestoy, Davis & Duff 1996)
and `Colamd` (Davis, Gilbert, Larimore & Ng 2004) behind the `Ordering`
trait, on a value-free `Pattern`; `Pattern::cholesky_nnz` counts the fill an
ordering yields. Fill within 1.05× of SuiteSparse's on Netlib and
Harwell–Boeing (331 comparisons, worst 1.029×). Since 0.6.1, also our own `NestedDissection` (George 1973; multilevel vertex
separators after Karypis & Kumar 1998, AMD on the small subgraphs, and a
guard that keeps AMD on a subgraph where it fills less): opt-in, passed
where `Amd` is. On pds-20's normal equations its `nnz(L)` is 0.594× our
AMD's; over 40 KKT systems and 7 grids 0.877× (geometric mean, none
above 1.0×), at 5–40× the ordering time of AMD.

```rust
use xingo_sparse::{Amd, Natural, Ordering, OrderingTarget, Triplets};

// The arrowhead: a dense first row and column plus the diagonal.
let n = 20;
let mut t = Triplets::new(n, n);
for i in 0..n as u32 {
    t.push(i, i, 4.0);
    if i > 0 {
        t.push(0, i, -1.0);
        t.push(i, 0, -1.0);
    }
}
let s = t.to_csc()?.pattern();
let band = s.cholesky_nnz(&Natural.order(&s, OrderingTarget::Symmetric)?)?;
let amd = s.cholesky_nnz(&Amd::default().order(&s, OrderingTarget::Symmetric)?)?;
assert_eq!(band, n * (n + 1) / 2); // pivoting on the hub first fills everything
assert_eq!(amd, 2 * n - 1);        // minimum degree leaves it for last
# Ok::<(), Box<dyn std::error::Error>>(())
```

**3. The KKT systems of an interior-point method** — the `KktSolver` trait
in the CHOLMOD shape (analyze once, factorize many, solve), with the
**regularization** policy (static shifts `ρ, δ` in the equilibrated matrix
plus dynamic pivot bumping, Altman & Gondzio 1999) and **iterative
refinement** (right-preconditioned GMRES, best iterate kept) in the trait's
provided methods, so every backend shares them. The **recommended
backend is our own `SupernodalLdl`** — a supernodal LDLᵀ (elimination
tree, relaxed supernodes, left-looking blocks on dense kernels, exact bump
counts), generic in the scalar and with no dependency; `FaerLdl`, faer's
sparse LDLᵀ/LBLᵀ (feature `faer`), remains as an alternative and as the
oracle of the test suite. Both are ordered by our AMD. For a general
symmetric indefinite matrix whose inertia is the unknown — `A − σI` of a
shift-invert eigensolver — `KktForm::Indefinite` factorizes it once with
the pivoted LBLᵀ of `SupernodalLdl` and reports the inertia instead of
checking it (`FaerLdl` refuses this form).

```rust
use xingo_sparse::{Amd, BlockPartition, KktForm, KktSolver, Refinement, Regularization, SupernodalLdl, Triplets};

// K = [−D Aᵀ; A δI] for A = [1 1 0; 0 1 1], D = diag(1, 2, 3): lower triangle.
let (n, m) = (3, 2);
let part = BlockPartition::from_sizes(&[n, m], &[n, m])?; // primal block, then dual
let dual = part.row_block(1).start as u32;
let mut t = Triplets::new(n + m, n + m);
for (j, d) in [1.0, 2.0, 3.0].into_iter().enumerate() {
    t.push(j as u32, j as u32, -d);
}
for (i, j) in [(0, 0), (0, 1), (1, 1), (1, 2)] {
    t.push(dual + i, j, 1.0);
}
let k = t.to_csc()?;
let form = KktForm::Augmented { n_primal: n, n_dual: m };

let solver = SupernodalLdl::<f64>::default(); // the recommended backend; `FaerLdl` is the alternative
let sym = solver.analyze(&k.pattern(), form, &Amd::default())?; // once per pattern
let (num, inertia) = solver.factorize(&sym, &k, Regularization::default())?; // every iteration
assert_eq!(Some(inertia), form.expected_inertia(n + m)); // m positive, n negative pivots
let b = [1.0, 1.0, 1.0, -1.0, -1.0];
let mut x = [0.0; 5];
// Refine against the unregularized K: the shifts' bias is removed.
let report = solver.solve_refined(&num, &k, &b, &mut x, Refinement::default());
assert!(report.residual <= 1e-12);
# Ok::<(), Box<dyn std::error::Error>>(())
```

The three programs in [`examples/`](examples/) run these end to end
(`cargo run -p xingo-sparse --example basis_lu`, `ordering`,
`kkt_ipm_step`), each ending in a check of its result.

## Features

* `faer` (default) — brings in [faer](https://crates.io/crates/faer) 0.24
  (pure Rust, MIT; no `rayon`: the factorizations run sequentially and the
  results do not depend on threads) for the KKT backend `FaerLdl` and the
  dense kernel `FaerDense`.
* `simd` (default) — brings in [pulp](https://crates.io/crates/pulp) 0.22
  (pure Rust, MIT; the version faer already uses) so that the `f64`
  kernels of `NaiveDense` run on AVX2 when the processor has it, chosen at
  run time, in safe code. The results are the same bits as without it;
  without it (and on other processors) the same kernels run on the
  baseline vectors of the target (SSE2 on x86_64; on aarch64 NEON is the
  baseline, and the feature changes no code). New in 0.6.1: on the Xeon
  of "Known limitations" the factorization takes 0.76× the time of 0.6.0
  with it and 0.96× without it (geometric means).
* `parallel` (off by default; new in 0.7.0) — brings in
  [rayon](https://crates.io/crates/rayon) 1.11 (pure Rust, MIT or
  Apache-2.0). With `SupernodalOptions::threads` above 1, the numeric phase
  of `SupernodalLdl` runs the column panels of its updates on that many
  threads. The factor is the one of a single thread, bit for bit, for every
  number of threads: a panel is the work of one thread and does the same
  arithmetic as before. On the augmented systems of an interior-point
  method almost all the work is in one dense supernode at the root, so
  this is where the threads go (pds-20, whole method, Apple M2 Pro: 44.7 s
  on one thread, 15.9 s on eight with 0.7.1, which shares out all the
  updates of a supernode by ranges of its columns); the subtrees of the elimination tree
  were measured too and gave nothing. The backward half of a solve runs
  on the threads too, below the top of the supernodal tree, with the same
  bits (ken-18: 6.1 → 5.7 s on eight). On the `LBLᵀ` path the updates
  of a supernode and the dense pivoted factorization of its wide blocks
  run on the threads, its solves do not; the LU and the forward half of
  the solves stay sequential. Without the feature
  `threads` is ignored.
* Without both (`default-features = false`) the crate has no dependency at
  all: the containers, the LU with its updates and solves, the orderings,
  the scaling, the `KktSolver` trait with its regularization and
  refinement, the own backend `SupernodalLdl` on the reference dense
  kernel `NaiveDense` — a complete KKT solver — remain. The Xingó solver
  builds it this way: the simplex side never touches faer.

## Scope

In: CSC/CSR containers and a sparse work vector, generic in `T: Real`
(`f64` today; double-double and quad-double are planned in a sibling
crate); the coordinate builder `Triplets` and `BlockPartition`; row/column
scaling (geometric in powers of two, Curtis–Reid, ∞-norm); the dynamic LU
with a reusable pivot sequence (`SymbolicLu`) for refactorizations of the
same pattern; Forrest–Tomlin updates; AMD, COLAMD and nested dissection; the regularized,
refined KKT solver with the own supernodal LDLᵀ and the faer backend.

Out, by decision: a complete dense library; sparse matrix products, QR,
SVD, eigenvalues; iterative solvers and preconditioners beyond the
refinement loop; complex scalars; METIS or any C binding (the nested
dissection is our own); GPU.
Bartels–Golub updates are specified in the crate's contract and scheduled
next.

## Known limitations

Measured, not guessed (the decision log of the solver records each). The
ones that can be closed have an issue.

1. `SupernodalLdl` factorizes the two *regularized* systems with `1×1`
   pivots (they are quasi-definite and need none) and an *unregularized*
   augmented system (`Regularization::none()`) with the `LBLᵀ` of
   Chapter 5.17, Algorithm M: Bunch–Kaufman `1×1`/`2×2` pivots inside each
   supernode and *delayed pivots* to the parent supernode when a column has
   no acceptable pivot (MA57's scheme). Its zero test (`zero_pivot_tol`) and
   growth threshold (`pivot_threshold`, `u = 10⁻⁸`) were calibrated on the
   Netlib LPs: of the 279 unregularized augmented systems, 49 are
   nonsingular (κ ≤ 10¹² by scipy) and all 49 factorize with the expected
   inertia and a residual ≤ 10⁻¹⁰; the others are singular to working
   precision (raw Netlib has dependent and empty rows) and get an explicit
   `ZeroPivot`/`WrongInertia` or a small residual, never a silent infinity.
   The delays pile up where the system is singular anyway (the end of an
   interior-point method without regularization: up to 15 352 delayed
   pivots in one system); the regularized path, which a running method
   should use there, is untouched bit for bit. `FaerLdl`'s intranodal
   Bunch–Kaufman has no delays and fails on 246 of the 279 systems, and
   `FaerLdl` refuses `KktForm::Indefinite` (`Backend`): without delays it
   returned the wrong inertia, in silence, for 20 of 23 005 random
   matrices; use `SupernodalLdl` for that form.
   Since 0.4.0 a *structurally* singular `K` (no perfect matching on its
   nonzero entries) is always refused (step M7); a `K` that is singular only
   numerically, with full structural rank, can still be factorized without
   an error: a backward-stable `LBLᵀ` is the exact factor of a nearby
   nonsingular matrix. Since 0.6.0 `KktSolver::condition_estimate` estimates
   its reciprocal condition (Hager–Higham, a lower bound of `‖F⁻¹‖₁`, not a
   certificate): on the 279 Netlib systems `rcond ≤ 10³u` separated the 17
   singular ones that factorize from the 49 nonsingular ones — a measured
   result, not a threshold the crate applies.
2. The default regularization (`ρ = 10⁻⁶`, `δ = 10⁻⁸` in the equilibrated
   matrix) was calibrated on the 93 Netlib LPs at three stages of an
   interior-point method (558 systems, plus 3 × 558 with other random
   diagonals): residual against the unregularized `K` at most `10⁻¹⁰` with
   the default refinement in all but one case (that one at `1.6·10⁻¹⁰`). A
   running interior-point method will review `ρ, δ`.
3. Our `Amd` takes about 1.16× the time of faer's AMD (geometric mean on the
   twenty KKT patterns of the ten largest Netlib LPs, 1.25× before the
   symmetric-input shortcut of 0.6.1), with the same fill
   ([#4](https://github.com/StrategicProjects/xingo-sparse/issues/4)): the
   scans of the quotient graph visit as many entries as faer's, and the
   largest known part of what is left is the bounds checks of their
   random accesses (about 11 % of the time when measured once, in an
   earlier version), which this crate keeps: it has no `unsafe`. Against METIS's nested
   dissection (`ndmetis` 5.1.0, run once as an external tool) its fill was
   0.97× on average over 40 KKT systems, from 0.43× to 1.63× (pds-20's
   normal equations), the ratios recorded in
   [#5](https://github.com/StrategicProjects/xingo-sparse/issues/5). For
   such systems 0.6.1 adds our own `NestedDissection`
   (0.594× our AMD's fill on pds-20's normal equations); it orders in
   5–40× the CPU time of `Amd`, its defaults were chosen on 18 of the 47
   cases measured (0.924× on the other 29), and it has not yet been
   measured inside an interior-point method. METIS itself was not run
   again.
4. `SupernodalLdl<f64, NaiveDense>` (no dependency) factorizes the twenty
   KKT systems of the ten largest Netlib LPs in 1.23× the time of
   `FaerLdl` on an Apple M2 Pro (NEON; 1.40× with 0.6.0) and in 1.33× on
   a Xeon E5-2699 v4 with the default feature `simd` (AVX2; 1.61× without
   it, 1.72× with 0.6.0), geometric means: 0.6.1 holds register tiles on
   packed panels in its `f64` kernels, with the same bits as plain loops.
   Its solves are now faster than `FaerLdl`'s on both machines (0.87× on
   the M2, 0.69× on the Xeon with `simd`), but on the Xeon two small
   systems solve slower than with 0.6.0 (fit2p and fit2d augmented, about
   1.2× without `simd`; fit2d augmented about 1.1× with it): their
   supernodes have few columns, and a criterion on the columns would
   change the `DenseKernel` trait
   ([#3](https://github.com/StrategicProjects/xingo-sparse/issues/3)).
   With `FaerDense` the factorization ratio is 1.00×.
5. `FaerLdl`'s count of bumped pivots is exact for the simplicial
   structure; for the supernodal one, negative-sign bumps are counted by
   value and may be overcounted (faer counts only the positive ones;
   reported upstream). `SupernodalLdl` counts both signs exactly.
6. By default the LU measures its pivot and drop tolerances in the units
   of the matrix, so it declares singular a column whose entries are all
   at or below `10⁻¹⁰` (the Harwell–Boeing matrix sherman3); set
   `LuOptions::tol_scale = TolScale::Column` to measure them against each
   column (the factorization then does not depend on the scaling of the
   columns), or scale first. Badly scaled *rows* still need `Scaling`
   ([#2](https://github.com/StrategicProjects/xingo-sparse/issues/2)).
   Refactorization with a reused pivot sequence speeds up dense factors
   less than 1.5× (it saves the analysis, not the arithmetic). The replay
   threshold defaults to the Markowitz threshold `u`; `u/10` is available.
7. `Triplets::to_csc` does not store an entry whose sum is exactly zero
   (the containers forbid explicit zeros); zeros are accepted as input.

## Design notes

* **Literate.** Every module is a chapter: notation, the algorithm in
  numbered steps, invariants (each a `debug_assert!` or a
  `check_invariants()`), references. The crate documentation *is* the
  text; start at the crate root on docs.rs, or read Chapter 5 of the
  solver's book, which includes these sources verbatim.
* **Read, not copied.** HiGHS (`HFactor`, `HVector`), SuiteSparse (AMD,
  COLAMD, CHOLMOD) and faer were studied as references and oracles; the
  code here is written from the papers. No GPL or LGPL code is used or
  linked; faer (MIT) and pulp (MIT) are the only dependencies, and only
  with the `faer` and `simd` features.
* **Deterministic.** Same input, same options ⇒ same result, bit for bit:
  no hashing, no threads, no allocation-order dependence anywhere in the
  numerical paths.
* **Errors, not panics**, on data: malformed containers, singular bases,
  wrong inertia and non-finite factors are reported with what the caller
  needs to recover. Panics are reserved for contract violations (a vector
  of the wrong length).
* **No `unsafe`** in this crate (faer has its own, audited, kernels).
* **Two KKT backends, one policy.** `SupernodalLdl` (ours, generic, no
  dependency; recommended) and `FaerLdl` (faer; alternative and oracle)
  share the regularization and the refinement of the trait; on the 558
  Netlib systems both give the expected inertia and a residual against the
  unregularized `K` at most `10⁻¹⁰`. Under the same ordering,
  `SupernodalLdl` stores exactly faer's factor on the 84 supernodal
  systems and a smaller one on the 474 simplicial ones, and factorizes in
  1.02× of faer's time (geometric mean, ten largest Netlib) with faer's
  dense kernels.

## Repository, issues and citation

The crate is developed inside the Xingó monorepo
([StrategicProjects/xingo](https://github.com/StrategicProjects/xingo),
directory `crates/sparse`), where every change is validated together with
the solver that uses it. This stand-alone repository,
[StrategicProjects/xingo-sparse](https://github.com/StrategicProjects/xingo-sparse),
is a read-only mirror of that directory (`git subtree split`, full history),
updated at every release; it exists so that the library can be archived and
cited on its own. Issues and pull requests about the crate are welcome in
either repository. Each release of the mirror is archived on Zenodo: the
concept DOI [10.5281/zenodo.24095312](https://doi.org/10.5281/zenodo.24095312)
always resolves to the latest version, each release has its own DOI on its
release page, and `CITATION.cff` has the citation metadata.

## Authorship, credits and disclaimer

`xingo-sparse` is written and maintained by **André Leite** as the linear
algebra layer of the [Xingó](https://github.com/StrategicProjects/xingo)
solver, developed at [StrategicProjects](https://github.com/StrategicProjects).

The algorithms are those of their authors, implemented here from the
published papers: Suhl & Suhl (LU for simplex bases), Forrest & Tomlin
(basis updates), Gilbert & Peierls and Hall & McKinnon (hypersparse solves),
Amestoy, Davis & Duff (AMD), Davis, Gilbert, Larimore & Ng (COLAMD), George,
Karypis & Kumar, Ashcraft & Liu, Fiduccia & Mattheyses and Hopcroft & Karp
(nested dissection and its separators), Liu (elimination trees), Bunch & Kaufman and Duff & Reid (symmetric indefinite
pivoting and delayed pivots; MA57), Altman & Gondzio and Arioli, Duff,
Gratton & Pralet (regularization and refinement). [HiGHS](https://highs.dev),
[SuiteSparse](https://github.com/DrTimothyAldenDavis/SuiteSparse) (AMD,
COLAMD, CHOLMOD) and [faer](https://crates.io/crates/faer) were studied as
references and used as oracles in the tests; faer (MIT) is also the optional
dense-kernel dependency. Each chapter of the sources lists its references.

This is an independent project: it is not affiliated with, maintained by or
endorsed by the HiGHS, SuiteSparse, HSL or faer authors, and it includes no
code from them (faer is linked only through the optional `faer` feature).
All names and trademarks belong to their owners. The software is provided
"as is", without warranty of any kind, under the licenses below.

## Minimum supported Rust version

1.90 (edition 2024), tested in CI together with stable.

## License

Licensed under either of the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0)
or the [MIT license](https://opensource.org/licenses/MIT), at your option.
