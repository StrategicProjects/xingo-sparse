# Changelog

All notable changes to `xingo-sparse` are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the crate
follows [Semantic Versioning](https://semver.org/); before 1.0, a minor
version may change the public API.

## [Unreleased]

## [0.7.3] — 2026-12-20

### Changed

- `Amd` and `Colamd` use less memory: the counts of the quotient graph are
  kept in 32 bits, the input lists become the workspace instead of being
  copied (AMD without step A2′), and the graph given to step A2′ is not
  kept beside the reduced one. On an augmented system of 5.76 M nodes and
  23 M entries, the live bytes at the peak of `Amd::order` go from 919 MB
  to 650 MB (the caller's pattern, 132 MB, included). The permutations
  are the same.

## [0.7.2] — 2026-12-20

The `LBLᵀ` path of `SupernodalLdl` (the unregularized augmented system and
`KktForm::Indefinite`), faster and lighter: on an augmented system of
60 000 rows with a band (root block of 3 587 columns, Apple M2 Pro) the
factorization goes from 13.6 s and 946 MB to 3.0 s and 462 MB on one
thread, and to 1.0 s on eight; on one of 150 000 rows, from 21.5 s to
1.8 s and 0.9 s. No public item changes; every factor, permutation,
inertia and solution of 0.7.1 is unchanged bit for bit, with any number of
threads. No new `unsafe`.

### Changed

- `NaiveDense::sytrf` (Bunch–Kaufman, the pivoting of the `LBLᵀ` path of
  `SupernodalLdl`) works on the lower triangle, with `L` in the place of
  the eliminated columns, instead of a full symmetric copy written twice
  and a separate `L`. The same factor, permutation and inertia, bit for bit
  (the old code is kept as the oracle of a test). An `LBLᵀ` factorization
  with a root block of 3 587 columns: 13.6 → 6.8 s; one of 1 898: 0.96 →
  0.33 s (Apple M2 Pro).
- The structural check of the `LBLᵀ` path (step M7, the maximum matching)
  starts from a paired assignment — a column without a diagonal entry and
  a free neighbour take each other's row — before MC21's augmenting paths,
  which were left one path per dual row of an augmented system. The same
  answer, and the same column reported when the pattern is deficient. The
  `LBLᵀ` factorization of an augmented system of 150 000 rows with a band:
  21.5 → 1.95 s; of 60 000 rows: 6.8 → 4.4 s.
- Less memory on the `LBLᵀ` path: `NaiveDense::sytrf` factors in the block
  it is given, with no working copy, and a pivoted block is copied back
  instead of taking the buffer of the scratch (which left every block the
  capacity of the largest one before it for the life of the factor). Peak
  of the factorization with a root block of 3 587 columns: 946 → 800 MB;
  of an augmented system of 150 000 rows with a band: 553 → 433 MB.
- `NaiveDense::sytrf` in panels: the update of the trailing block by a
  pivot stays pending (at most 32 pivots) and is applied one column at a
  time, in the order of the pivots; a row swap applies the panel first.
  The same bits. The `LBLᵀ` factorization with a root block of 3 587
  columns: 4.4 → 3.3 s; of 1 898: 0.33 → 0.21 s.
- `LBLᵀ` path of `SupernodalLdl`: the updates of a supernode by its
  descendants run by panels of bounded scratch, as the `LDLᵀ` ones (they
  gathered whole operands: 136 MB beside 199 MB of blocks), and, with the
  feature `parallel` and `threads > 1`, on the threads, shared out by
  ranges of columns. The root block is pivoted where it is, without the two
  copies of it. The same bits, for every number of threads. Augmented
  system of 60 000 rows with a band (root of 3 587 columns): peak 800 →
  461 MB, 3.3 → 2.95 s on one thread and 1.8 s on eight; of 150 000 rows:
  1.85 → 0.9 s on eight.
- `NaiveDense::sytrf` called inside a pool of `rayon` (feature `parallel`)
  shares the large flushes of its panels among the threads of that pool;
  `SupernodalLdl` calls it so for the blocks of 256 columns or more of the
  `LBLᵀ` path. The same bits. On eight threads: 1.8 → 1.0 s with a root
  block of 3 587 columns, 0.18 → 0.08 s with one of 1 898.

## [0.7.1] — 2026-12-20

More of `SupernodalLdl` on the threads of the feature `parallel`: all the
updates of a supernode, and the backward half of the solves. No public item
changes; with one thread, and without the feature, every factor and every
solution of 0.7.0 is unchanged bit for bit, and so are they with any number
of threads. No new `unsafe`.

### Changed

- `SupernodalLdl` with the feature `parallel`: all the updates of a
  supernode run on the threads, its columns shared out in ranges (step
  N3b), instead of the panels of each large update alone. Same bits. On
  the augmented systems of an interior-point method the root supernode
  receives thousands of small updates, which were sequential: pds-20
  20.7 → 16.4 s, pds-10 3.84 → 3.14 s, dfl001 3.65 → 3.22 s on 8 threads
  (Apple M2 Pro, time of the whole method).
- `SupernodalLdl` with the feature `parallel`: the backward half of a solve
  (`L̂ᵀ y = y`) runs on the threads below the top of the supernodal tree —
  a supernode reads its ancestors and writes its own entries, so subtrees
  are independent (step S3′; the cut of the tree is Algorithm C, computed
  by `analyze` when `threads` is not 1). Same bits as one thread. It pays
  where the factor is many small supernodes under a small top: ken-18
  6.13 → 5.68 s and pds-20 16.4 → 15.9 s on 8 threads, the 14 Kennington
  problems 32.1 → 31.2 s (36.1 → 34.2 s on 4); Netlib unchanged. The
  forward half stays sequential: a row of the top receives the updates of
  every column below it in increasing order, and the rounding makes that
  order part of the result. `SupernodalOptions::threads` now documents the
  solve too; with several threads the solve itself still allocates
  nothing, but the thread pool it hands the tasks to may (invariant (L5)).

## [0.7.0] — 2026-12-19

The numeric phase of `SupernodalLdl` on several threads, and a faster `Amd`
on augmented systems with many more rows than columns. Also what
entered since 0.6.3: refactorization in place for the KKT solvers, a
bounded scratch in the supernodal updates, and a faster pivot search and an
optional dense tail in the LU. A minor release before 1.0: four public
items change (below). With the default options and one thread every factor
of 0.6.3 is unchanged bit for bit. No new `unsafe`.

### Added

- Feature `parallel` (off by default; brings `rayon`): with
  `SupernodalOptions::threads > 1` the column panels of the updates between
  supernodes (step U0) and of the trailing update of a supernode (step D3)
  run on that many threads. The factor is the one of a single thread, bit
  for bit, for every number of threads. Measured on the augmented systems
  of an interior-point method (time of the whole method, 1 → 8 threads):
  pds-20 46.1 → 21.3 s, dfl001 7.6 → 3.7 s, pds-10 6.0 → 4.0 s (Apple M2
  Pro). Each thread keeps one scratch for the whole factorization, and the
  scratch of all of them together is the one of a single thread.
- `SupernodalOptions::threads` (`1` by default, `0`: one per CPU; ignored
  without the feature).
- `Amd`, step A2′: when `Σ dᵢ²` over the nodes is at least `2³²` and at
  most one node in 16 would be left, the nodes of degree 1 and an
  independent set of nodes of degree at most 16 are eliminated before
  Algorithm Q runs on the rest. Every other pattern is ordered as before.
  On the augmented system of neos-3402454-bohle (5.8 million nodes) the
  ordering goes from 111 s to 5 s with the same predicted factor.
- `KktSolver::refactorize` (provided method): factorizes into the storage
  of a factor of the same symbolic phase. `SupernodalLdl` reuses the
  blocks, `Δ`, the work vector and the scratch; the default implementation
  calls `factorize` and replaces the factor.
- `LuOptions::dense_tail_density` and `dense_tail_min_order`: when the
  active submatrix of the bump reaches that density with at least that
  order left, the rest is eliminated in a dense array with partial
  pivoting. Off by default (`dense_tail_density = ∞`).

### Changed

- `SupernodalLdl`: the update of a supernode by a descendant is done by
  panels, with a scratch of at most `2²⁰` scalars per operand instead of
  one of the size of the update. Same bits.
- `Lu`: the largest entry of each column is cached in the Markowitz search
  and the `U` row is gathered before the removals of the elimination step.
  Same pivots and same factors, bit for bit.

### Changed (breaking)

- `SupernodalOptions` has the new public field `threads` and `LuOptions`
  the new public fields `dense_tail_density` and `dense_tail_min_order`: a
  struct literal without `..Default::default()` no longer compiles.
- `Real` requires `Send + Sync` and `DenseKernel` requires `Sync` (every
  type of this crate, `f32`, `f64` and the double-double of `xingo-extprec`
  satisfy them).

## [0.6.3] — 2026-12-05

Faster LU factorization and solves in the simplex pattern of use. Every
result of 0.6.2 is unchanged bit for bit, including the sign of zeros; no
public item is removed or changed, so this is a patch release: code that
builds with 0.6.2 builds with 0.6.3. No new `unsafe`.

### Performance

* `SparseVec::scatter` no longer has a data-dependent branch (same
  pattern, same order).
* `solve_u` and `solve_ut` (Chapter 5.4) test the numerator before the
  division and write `y_p · u_pq` for a zero numerator, which keeps the
  sign of zeros.
* The work arrays of Algorithm L are kept between factorizations of the
  same `Lu`, with no allocation per pivot.
* The triangular phase of the factorization runs over windows of a static
  copy of the basis matrix; the dynamic row and column files are built
  for the nucleus only.
* `U` is read in step F3 through contiguous step records (pivot row and
  position, diagonal, extent of the column) instead of four parallel
  arrays.
* A hidden entry point for the Xingó dual simplex,
  `Lu::ftran_for_update_pair` (`#[doc(hidden)]`, not part of the
  documented API and free to change), solves the entering column and a
  second right-hand side in one pass over the factors (Algorithm FF),
  with the results of two separate `ftran` calls bit for bit.

  Measured through the Xingó dual simplex (Apple M2 Pro, one run at a
  time, CPU time, median of 3, same iterations and same bits). The first
  four items together with pieces of the simplex itself: triptim1
  128.01 s → 120.96 s (0.945×); relaxation of satellites2-60-fs 4.95 s →
  4.25 s (0.859×); 20 000 iterations of neos-2075418-temuka 113.92 s →
  103.39 s (0.908×); total of the 93 Netlib LPs 19.19 s → 19.09 s. The
  last two items, on top of those: triptim1 118.07 s → 106.56 s (0.903×);
  satellites2-60-fs 4.18 s → 3.94 s (0.943×); temuka 98.19 s → 97.29 s;
  Netlib 18.45 s → 17.38 s (0.942×). Results identical to the previous
  code on x86_64 as well; time not measured there.

## [0.6.2] — 2026-12-01

A faster `SparseVec::rebuild_pattern`. Every result of 0.6.1 is unchanged
bit for bit; no public item is added, removed or changed, so this is a
patch release: code that builds with 0.6.1 builds with 0.6.2.

### Performance

* `SparseVec::rebuild_pattern` (the `O(size)` scan that rebuilds the
  pattern of a vector after a dense solve or a dense sweep; Chapter 5.8.3)
  no longer has a data-dependent branch: each position is written at the
  next free slot of the pattern, whose length grows only past a nonzero,
  and the mark receives that same test. The pattern is the same, in the
  same increasing order, and so are the marks; no `unsafe`. On vectors of
  mixed density (a third to two thirds nonzero, the usual dense results
  of the simplex method) the branch of the plain scan was mispredicted
  about half of the time. Measured through the Xingó dual simplex, which
  calls it after every dense FTRAN, BTRAN and pivot row (Apple M2 Pro,
  one run at a time, same iterations and same bits): total time of the 93
  Netlib LPs 21.25 s → 19.34 s (0.911×); dfl001 9.07 s → 7.50 s (0.83×);
  d2q06c 0.800 s → 0.735 s; pilot87 6.36 s → 6.24 s. Not measured on
  x86_64.

### Tests

* The property test `hypersparse_solves_match_dense` now accepts an
  update refused as `RefactorNeeded(Unstable)` (it checks that the factor
  still solves bit for bit as before the refusal, refactorizes and goes
  on) instead of assuming that every random exchange is stable. The
  library is unchanged by this.

## [0.6.1] — 2026-11-29

An own nested-dissection ordering, register-tiled `f64` kernels for
`NaiveDense` (factorization and supernode solves) with optional AVX2
through the new default feature `simd`, and a faster `Amd` on symmetric
input. Every result of 0.6.0 is unchanged bit for bit (see
"Compatibility"); no public item is removed or changed, so this is a patch
release of the 0.6 line: code that builds with 0.6.0 builds with 0.6.1.

### Added

* `NestedDissection` (module `nested`, Chapter 5.18; issue
  [#5](https://github.com/StrategicProjects/xingo-sparse/issues/5)): a
  nested-dissection ordering of our own behind the `Ordering` trait, off
  unless a caller passes it where it passes `Amd`. Multilevel vertex
  separators (heavy-edge matching sorted by degree, greedy growing, FM, a
  vertex cover of the cut refined on every level, three coarsening
  targets per dissection), AMD on the small subgraphs, and a guard that
  keeps the AMD of a dissected subgraph when that fills less. Deterministic,
  no `unsafe`; every threshold is a public field (`#[non_exhaustive]`;
  create it with `NestedDissection::new()` or `Default`).
  Fill (`nnz(L)`, an exact count) against our `Amd`: 0.594× on pds-20's
  normal equations (symbolic flops 0.313×); 0.877× over 40 KKT systems
  (ten largest Netlib, five Kennington, five MIPLIB 2017 root LPs,
  augmented and normal) and 7 2D/3D grids, geometric mean, none above
  1.0×; 0.924× on the 29 cases not used to choose the defaults. Ordering
  time 5–40× `Amd`'s (CPU, measured on a loaded machine; not optimized).
  Not yet measured inside an interior-point method.
* Feature `simd`, **on by default** (`default = ["faer", "simd"]`), and the
  optional dependency [`pulp`](https://crates.io/crates/pulp) 0.22.3 (MIT,
  `default-features = false`, features `std` and `x86-v3`) behind it: on
  x86_64 the `f64` kernels of `NaiveDense` below run on AVX2 when the
  processor has it, chosen at run time through `pulp`'s safe dispatch. It
  is the version `faer` 0.24.4 already brings, so the default build gains
  no crate. On aarch64 (NEON is the baseline there) and on every other
  target the feature changes no code. The results are the same bits with
  and without it.

### Performance

* `NaiveDense::{gemm_sub, syrk_sub, trsm_lower(…, true)}` on `f64` hold a
  tile of the result in registers while the inner index runs, on packed
  panels (Algorithms R, Y, Z of Chapter 5.16.1; issue
  [#3](https://github.com/StrategicProjects/xingo-sparse/issues/3)). Each
  entry receives the same multiplications and subtractions in the same
  order (no fused multiply-add, no reordered sum), so the factors of
  `SupernodalLdl<f64, NaiveDense>` do not change. Calls of fewer than
  4 096 multiply-subtract pairs keep the loops of 0.6.0. Numeric
  factorization of the twenty KKT systems (augmented and normal) of the
  ten largest Netlib LPs, geometric mean of the time over 0.6.0's:

  | machine | without `simd` | with `simd` | `SupernodalLdl<f64, NaiveDense>` / `FaerLdl`, 0.6.0 → 0.6.1 |
  |---|---|---|---|
  | Xeon E5-2699 v4, AVX2 (shared server, 5 interleaved rounds) | 0.96× (0.81–1.36) | 0.76× (0.49–1.14) | 1.72× → 1.61× without, 1.33× with |
  | Apple M2 Pro, NEON (load-gated, 3 interleaved rounds) | 0.86× (0.63–1.01) | 0.87× (0.65–1.03) | 1.40× → 1.23× |

  On the Xeon the ratios above 1 with `simd` are on systems of at most
  20 ms whose ranges overlap 0.6.0's; the largest (dfl001) take 0.49–0.50×.
  On the M2 the worst is 1.03× (fit2p augmented, 3 ms).
* The solves of `SupernodalLdl<f64, NaiveDense>` take the kernel path
  (step S0′ of Chapter 5.17) for supernodes of at least 24 rows:
  `NaiveDense` now overrides `solve_unit_lower` and `solve_unit_lower_t`
  for `f64` with Algorithms V′ and W′ (Chapter 5.16.1: four columns at a
  time, the quad of the solution loaded once for the four, AVX2 with
  `simd`), and its `solve_min_rows` is 24 for `f64` (still `usize::MAX`
  for every other scalar type, so double-double keeps its path). The
  threshold is a cost switch, chosen on a per-block probe and a sweep of
  the whole solve (flat from 1 to 128 rows). One solve (forward and
  backward) of the same twenty systems, geometric mean of the time over
  0.6.0's:

  | machine | without `simd` | with `simd` | over `FaerLdl`'s solve, 0.6.0 → 0.6.1 |
  |---|---|---|---|
  | Xeon E5-2699 v4, AVX2 (shared server, 5 interleaved rounds) | 0.86× (0.53–1.20) | 0.80× (0.49–1.13) | 0.85× → 0.69× with `simd` |
  | Apple M2 Pro, NEON (load-gated, 3 interleaved rounds) | 0.77× (0.49–0.94) | 0.78× (0.50–0.98) | 1.11× → 0.87× |

  Slower than 0.6.0, on the Xeon only: without `simd`, fit2p augmented
  (1.20×) and fit2d augmented (1.19×), with disjoint ranges; with `simd`,
  fit2d augmented in an independent check (0.69–0.78 → 0.80–0.84 ms,
  about 1.1×). Without `simd` the cause is their supernodes of few
  columns and at least 24 rows, which pay the dispatch without gaining on
  SSE2; a criterion on the columns would change the `DenseKernel` trait
  and was not made. On the M2 no
  system is slower (fit2d augmented 0.93×).
* `Amd` on a structurally symmetric pattern (the `L₀ + L₀ᵀ` that
  `SupernodalLdl` and `FaerLdl` hand it) copies the off-diagonal entries
  instead of merging `S` with `Sᵀ` (step A1′ of Chapter 5.10; issue
  [#4](https://github.com/StrategicProjects/xingo-sparse/issues/4)). On
  the twenty KKT patterns of the ten largest Netlib LPs: 0.93× the time
  (geometric mean; 0.67–1.00), 1.16× faer's AMD instead of 1.25× (Apple
  M2 Pro, 6 interleaved rounds).

### Compatibility

* **The same bits as 0.6.0.** The permutations of every AMD, SYMAMD and
  COLAMD ordering of the 93 Netlib and 14 Kennington LPs (1 070 compared
  after the `Amd` change, 1 120 after `NestedDissection`), the factors and
  the solutions of `SupernodalLdl<f64, NaiveDense>` on the twenty systems
  above (hashed in every round, with and without `simd`, on x86_64 and on
  aarch64), and the outputs of the kernels (unit tests against the loops
  of 0.6.0, bit for bit, special values included) are those of 0.6.0.
  Only the time changes.
* **`default-features = false`** (how the Xingó solver, `xingo-extprec`
  and `xingo-statla` ask for this crate) still has no dependency at all.
  It gets the register-tiled kernels and the new solves on the baseline
  vectors of the target (SSE2 on x86_64, NEON on aarch64), with the same
  bits; only AVX2 needs `simd`. To keep `faer` without `pulp`, ask for
  `default-features = false, features = ["faer"]`.
* With the default features, `pulp` is a direct dependency now; it was
  already in the tree through `faer` (the same 0.22.3), and it builds on
  the MSRV, Rust 1.90.
* Behaviour that changes without changing a result: `NaiveDense` now
  overrides the provided methods `solve_unit_lower`, `solve_unit_lower_t`
  and `solve_min_rows` of `DenseKernel` (the trait is unchanged), and its
  `solve_min_rows()` returns 24 for `f64` instead of `usize::MAX`.

### Not measured

* The Xeon is a shared server (load 2.5–4.2 during the runs, gated below
  3 before each); an idle x86_64 was not measured.
* `NestedDissection` inside an interior-point method, and its ordering
  time on an idle machine.

## [0.6.0] — 2026-11-27

A symmetric indefinite form whose inertia is reported instead of checked,
read access to the LU factors, a condition estimate for the KKT factors,
and a fix of the `faer` dense kernel on the `LBLᵀ` path. The new enum
variant and the new return type of `expected_inertia` are breaking
changes (see "Changed (breaking)" and "Migration").

### Added

* `Lu::triangular_factors() -> Option<TriangularFactors<T>>` (issue
  [#6](https://github.com/StrategicProjects/xingo-sparse/issues/6)): a
  copy, in CSC and in the index of the elimination steps, of `L` (strictly
  lower, unit diagonal implicit), `U` (diagonal as the last entry of each
  column) and the row and column permutations of a fresh factorization, so
  that `P B Q = L U` up to the rounding of the elimination and the entries
  it dropped (Algorithm X of Chapter 5.3, invariants (T1)–(T3)). `None`
  for an invalid factor or after a Forrest–Tomlin update. The new type
  `TriangularFactors` is `#[non_exhaustive]` and has `order()` and
  `check_invariants()`. Exporting does not change later solves; a triangular
  solve with the exported factors gives the same bits as `ftran` (a test).
  This is what `xingo-extprec` 0.2's `verify::forward_error_bound_lu`
  reads.
* `KktSolver::condition_estimate(&numeric, &k) -> ConditionEstimate<T>`
  (issue [#1](https://github.com/StrategicProjects/xingo-sparse/issues/1)):
  a provided method (existing implementations inherit it) with the
  Hager–Higham estimate of `‖F⁻¹‖₁` (Algorithm H of Chapter 5.14, the
  shape of LAPACK's `xSYCON`), `F` the matrix the factor's solves invert;
  it costs only when called (4 to 11 solves; 1 for `N = 1`) and
  allocates three vectors of order `N`, nothing else (a test). The new type
  `ConditionEstimate` (`#[non_exhaustive]`) holds `norm`, `inverse_norm`
  (a lower bound of `‖F⁻¹‖₁`, so `rcond()` can only be too large) and
  `solves`, with `rcond()`; the constant `CONDITION_ESTIMATE_STEPS = 5`
  bounds the iterations. Measured: never above the exact value on 1 999
  dense operators and 529 random KKT systems, within a factor 3 of it. On
  the 279 unregularized Netlib KKT systems, `rcond ≤ 10³u` separated the 17
  singular ones that factorize from the 49 nonsingular ones; this is a
  measured result, documented as such, not a default or a behaviour of the
  crate. A numerically singular `K` still factorizes without an error
  (see "Known limitations" in the README); the estimate lets a caller
  detect it, without certifying anything.
* `KktForm::Indefinite` (issue
  [#8](https://github.com/StrategicProjects/xingo-sparse/issues/8)): a
  symmetric matrix of unknown inertia. `SupernodalLdl::factorize` takes
  the pivoted `LBLᵀ` (Algorithm M, with delayed pivots), with no
  regularization, and *reports* the inertia it finds instead of checking
  it: it never fails with `WrongInertia`. A zero pivot is `ZeroPivot`; any
  regularization other than `Regularization::none()` is `Structure`. With
  `Regularization::none()` the factor equals, bit for bit, the factor of
  `Augmented { n_primal: i.negative, n_dual: i.positive }` (`i` the
  inertia found; invariant (L11), a property test): a caller that
  factorized twice to learn the inertia now factorizes once, with the same
  results. `FaerLdl` refuses the form with `Backend` on every structure:
  faer's intranodal `LBLᵀ`, which cannot delay a pivot, returned a factor
  with the wrong inertia, in silence, for 20 of 23 005 random nonsingular
  matrices (with `Augmented` of the true inertia it fails with
  `WrongInertia`, as before).

### Changed (breaking)

* `KktForm::expected_inertia` returns `Option<Inertia>`: `Some` for
  `NormalEquations` and `Augmented` (the values of 0.5), `None` for
  `Indefinite`.
* `KktForm` and `KktError` are `#[non_exhaustive]`: a `match` on them
  outside this crate needs a wildcard arm (so that a later variant is not
  a breaking change).

Migration:

```text
form.expected_inertia(n)            ->  form.expected_inertia(n) (an Option)
assert_eq!(inertia, form.expected_inertia(n))
                                    ->  assert_eq!(Some(inertia), form.expected_inertia(n))
match form { NormalEquations => .., Augmented { .. } => .. }
                                    ->  add `_ => ..` (also for `match` on `KktError`)
try Augmented, refactor on WrongInertia { found }
                                    ->  KktForm::Indefinite with Regularization::none(), once
```

Nothing else changes for code that uses the existing forms: their
factors, inertias, errors and solves are the same bit for bit (with
`FaerDense` as the dense kernel, see "Fixed").

### Fixed

* `FaerDense::sytrf` (feature `faer`) no longer returns a singular or
  unstable `2×2` pivot (issue
  [#9](https://github.com/StrategicProjects/xingo-sparse/issues/9)). It
  asked faer 0.24.4 for Bunch–Kaufman with *partial* pivoting, which
  states the test `|a_kk| σ ≥ α λ²` as `|a_kk| λ ≥ α σ²` (`λ` and `σ`
  exchanged; reported as
  [faer-rs#288](https://github.com/sarah-quinones/faer-rs/issues/288)), so
  it could take `E = [1 2; 2 4]` in `[1 2 0; 2 4 8; 0 8 0]` and write NaNs
  into the factor; `SupernodalLdl<f64, FaerDense>` then refused
  nonsingular, well-conditioned indefinite matrices on the `LBLᵀ` path
  (`ZeroPivot` or `NotFinite`; a panic in debug builds) — 55 of 9 015
  factorizations of random `L₀ Δ₀ L₀ᵀ`, none now. The kernel now asks for
  faer's *rook* pivoting, whose test is right, and keeps a check of every
  `2×2` block against Bunch–Kaufman's test, refactorizing the block with
  `NaiveDense` if one fails (Algorithm B′ of Chapter 5.16; it did not
  trigger in the measurements). The pivots change: of the 8 960
  factorizations that succeeded before, 2 203 give another factor (the
  same inertia). Measured time of the `LBLᵀ` path with `FaerDense`, 7
  interleaved rounds: 1.00–1.09 of 0.5.0 (1.09 on one matrix with a front
  of 1 898 columns, where the unchanged definite controls varied
  0.98–1.06). `NaiveDense` and the definite paths are unchanged. A
  sentinel test asserts faer's raw `Partial` output on the reproducer, so
  that a fix upstream is noticed.

## [0.5.0] — 2026-11-19

### Added

* `LuOptions::tol_scale: TolScale` (issue
  [#2](https://github.com/StrategicProjects/xingo-sparse/issues/2)): the
  scale against which the factorization (Algorithms L, L5′ and R) measures
  `abs_pivot_tol` and `drop_tol`. `TolScale::Absolute`, the default, is
  the behaviour of 0.4.1 bit for bit. `TolScale::Column` multiplies both
  tolerances, column by column, by the largest magnitude of the column of
  `B`: a nonsingular matrix with tiny columns (sherman3's shape)
  factorizes without scaling, a column that cancels to rounding noise is
  singular whatever its magnitude, and scaling the columns by powers of
  two changes the factor only by that scaling (invariant (O2) of Chapter
  5.3, a property test). The Forrest–Tomlin update and the solves are
  unchanged; badly scaled rows still need `Scaling`.

### Changed

* `LuOptions` has one more public field: a struct literal without
  `..LuOptions::default()` no longer compiles (a breaking change; the
  next version is 0.5.0).

### Fixed

* `KktSolver::solve` allocates nothing from its first call on a factor
  (issue [#7](https://github.com/StrategicProjects/xingo-sparse/issues/7)):
  where the standard library's mutex is a lazily boxed `pthread_mutex_t`
  (macOS), the first lock of the mutex around a factor's solve buffer
  allocated its box. The factorization (and `Clone` of a `NumericLdl`)
  now takes and releases that lock once, so the box is allocated there.
  No public signature and no result changes. The new test
  `tests/kkt_no_alloc.rs` counts allocations (a counting global
  allocator, the only `unsafe` of the crate's tests) and checks the first
  solve, a second one, a solve with a clone of the factor and a refined
  solve with a reused `RefineWorkspace`, for `SupernodalLdl` and
  `FaerLdl`.

## [0.4.1] — 2026-11-18

### Changed

* Documentation only: in the README (and the landing page) each known
  limitation that can be closed links to its issue in the repository, and
  the list is numbered in order; the section "Authorship, credits and
  disclaimer" of the page lists the credits one per line. The workflows of
  the mirror pin third-party actions to a commit and give the build job
  read-only permissions. No change to the code.

## [0.4.0] — 2026-11-17

Scalars other than `f64` (task L1.8 of the Xingó plan, D-0113): the
defaults follow the scalar, the solves of `SupernodalLdl` can run in the
dense kernel, and the Forrest–Tomlin update bounds the multipliers of its
row etas. In `f64` every solver path is unchanged where a default is
unchanged; see "Breaking" for what is not.

### Added

* `LuOptions::for_scalar::<T>()`: the defaults for the scalar `T` (Rule P,
  Chapter 5.3) — `drop_tol`, `abs_pivot_tol` and `update_stability_tol`,
  the three thresholds that are magnitudes of rounding noise, multiplied by
  `ε_T / ε₆₄`; the identity for `f64` (invariant (O1)).
* `LuOptions::update_multiplier_limit` (default `1e6`) and step U4′ of the
  Forrest–Tomlin update (Chapter 5.5): an update whose row eta needs a
  multiplier `|μ_k|` above the limit is not applied and returns
  `RefactorNeeded(RefactorReason::Unstable)`. The stability test of step
  U4 compares two orders of summation of the same terms and does not see
  large multipliers: measured in `f64` with the 0.3.x defaults, updated
  factors up to `5.5·10⁹` times less accurate than fresh ones
  (`4·10¹⁶` in double-double); with the default limit `3.6·10⁷` and
  `8.7·10⁷` on the same grid (the experiment is in the documentation of
  the field). `f64::INFINITY` restores the 0.3.x update exactly.
* `UpdateStats::max_multiplier`: the largest `|μ_k|` stored since the last
  factorization (invariant (F4)).
* `DenseKernel::{solve_min_rows, solve_unit_lower, solve_unit_lower_t}`,
  provided methods (Algorithms V and W of Chapter 5.16): the two halves of
  a supernode's solve, which `SupernodalLdl` sends through the kernel for
  the blocks of at least `solve_min_rows()` rows (step S0′ of Chapter
  5.17; `usize::MAX`, the default, keeps the loops). The provided methods
  return the bits of the 0.3.x solve (invariant (D4)); a kernel that
  overrides them should too. `NaiveDense` and `FaerDense` do not override
  them. Supernodes of one column of the `LDLᵀ` path keep their loops.

### Changed

* `Lu::<T>::default()` uses `LuOptions::for_scalar::<T>()` (for `f64`,
  `LuOptions::default()` as before). `LuOptions::default()` itself is
  unchanged and stays calibrated for `f64`.
* `Regularization::<T>::default()` and `Refinement::<T>::default()` follow
  the scalar (Chapter 5.14): the shifts and the bump times `√(ε_T/ε₆₄)`,
  the pivot tolerance and the refinement target times `ε_T/ε₆₄`. The
  `f64` values are those of 0.3.x, bit for bit (invariant (K2)).
  `SupernodalOptions` does not change (Chapter 5.17).
* `NaiveDense::potrf` runs by columns (left-looking, Algorithm P of
  Chapter 5.16: `a_ij ← a_ij − l_ik · l_jk` term by term instead of a sum
  formed apart): vectorizable with the same bits. Its factor differs from
  0.3.x's in rounding from the third column on (and possibly in the sign
  of a zero); no bound changes. Nothing in the crate calls `potrf`, so no
  factorization or solve of the crate changes.
* The work vector of `SupernodalLdl`'s solve has `N + max_s n_r(s)`
  entries (allocated by the factorization, as before: the solve still
  allocates nothing).
* Documentation: requirement (R1) of `Real` asks for operations with a
  relative error of at most `c_T · ε_T`, `c_T ≤ 4`, deterministic — not
  correctly rounded ones (the double-double of `xingo-extprec` is faithful
  with proven bounds; D-0109, E2).

### Breaking

* `LuOptions` and `UpdateStats` have a new public field each
  (`update_multiplier_limit`, `max_multiplier`): a struct literal without
  `..Default::default()` and an exhaustive destructuring no longer compile.
* The default multiplier limit changes the behaviour of `Lu` in `f64`: an
  update with a multiplier above `10⁶` now asks for a refactorization
  instead of being applied. A caller that needs the 0.3.x sequence of
  updates sets `update_multiplier_limit: f64::INFINITY` (the simplex method
  of `xingo-simplex` does: on 7 of the 93 Netlib problems the limit would
  refuse updates, 126 in all, and every refusal changes its path).
* For a scalar other than `f64`, `Lu::default()`, `Regularization::default()`
  and `Refinement::default()` return other values than in 0.3.x.

### Fixed

* `SupernodalLdl` with `Regularization::none()` (the `LBLᵀ` path, Algorithm
  M of Chapter 5.17): on the kernel path of step M2 (supernodes of at least
  `SupernodalOptions::min_supernode_cols` columns) the reference scale of
  a diagonal was the *sum* of each descendant's update, not its largest
  term as on the simplicial path. A pair of a primal column and a dual
  leaf delayed into its block cancels exactly on every other dual row
  coupled to the primal, the sum is then rounding noise, and a singular
  matrix (rank-deficient `A`) was factorized with the expected inertia
  instead of returning `KktError::ZeroPivot`. The kernel path now records
  the same terms as the simplicial path (invariant (L10)); the factor of
  every matrix the old scale did not misjudge is unchanged bit for bit.
  Present since 0.3.0; found by the crate's property test (`m = 10`,
  `n = 10`, seed `15906914706389704250`, every supernode on the kernel
  path), kept as a deterministic test with a `5 × 5` test of the structure.

* `SupernodalLdl`, `LBLᵀ` path: a structurally singular `K` (no perfect
  matching on the nonzero entries — for an augmented system, `A` of
  structural rank below its row count) is refused with
  `KktError::ZeroPivot` even when the numerical test of step M3 let every
  pivot through (new step M7 of Chapter 5.17, after N6; an error the
  numerical steps report keeps its kind and its row, and a factor that
  passes is unchanged bit for bit). All 557 singular systems of 20 000
  random cases of the property test are structurally singular; before this
  step 11 of them were factorized with the expected inertia. The saved
  regression line `cc b6aceb…` (L1.9; relaxed supernodes) is in the
  regression file, and 16 seeds are a deterministic test.

### Known limitations

* The `LBLᵀ` path can still factorize a singular matrix without an error
  when `K` is structurally nonsingular and numerically singular (the
  Netlib `A` of etamacro: full structural rank, rank 399 of 400 by SVD),
  the zero pivot comes out as rounding noise above
  `SupernodalOptions::zero_pivot_tol` times its reference scale and with
  the sign the inertia expects. This is not a defect of the scale that a
  better scale removes: a backward-stable `LBLᵀ` is the exact factor of
  `K + E` with `E` on the pattern of the factor, and `K + E` is in general
  nonsingular (measured: a computed factor that is, to four digits, the
  exact factor of a nonsingular matrix `0.95 u` away from `K` in one dual
  diagonal entry; task L1.10). Four stronger scales (first-order error
  bounds through the rows of `L⁻¹`, the uncertainty of a noise diagonal of
  a `2×2` block, rook pivoting, a stricter `pivot_threshold`) catch more
  but each makes nonsingular Netlib systems fail with `ZeroPivot`, and
  were not adopted. The default regularization is not affected.

## [0.3.2] — 2026-11-14

### Changed

* Documentation only: the README (and the landing page) gain the section
  "Authorship, credits and disclaimer" — who writes the crate, the authors
  of the algorithms it implements and of the projects studied as
  references, and that this is an independent project provided "as is".
  No change to the code; 0.3.1 was released on GitHub and Zenodo but not
  on crates.io, so this is the version that carries its fix there.

## [0.3.1] — 2026-11-14

### Fixed

* `SupernodalLdl`, `LBLᵀ` path (`Regularization::none()`): a delayed
  column now carries, in its reference scale, the terms of the Schur
  complement formed when it is handed to the parent supernode (Chapter
  5.17, step M5). The pivots a supernode takes *after* flagging a column
  could cancel in that sum, and the rounding noise left (`4·10⁻¹⁶` beside
  terms of order one) was judged against a scale of zero and taken as a
  pivot: on a singular augmented system — two singleton rows of `A` on the
  same column — the factorization returned the expected inertia instead of
  `KktError::ZeroPivot`, for one of the three option sets the tests
  exercise. Found by the random KKT systems of the test suite; the seed is
  now a saved regression case. Factors of nonsingular systems are
  unchanged.

### Changed

* Tests only: the final oracle check of `hypersparse_solves_match_dense`
  follows the growth the updates added (the tolerance its loop already
  used), never below `10⁻⁹` — after 22 Forrest–Tomlin updates with growth
  `8.5·10⁶`, below `growth_limit`, an error of `1.6·10⁻⁹ ≈ ε · growth` on a
  basis with `κ ≈ 10³` is the expected accuracy, not a defect.
* `CITATION.cff` lists the two licenses as CFF 1.2.0 requires and a
  `.zenodo.json` carries the archive metadata (releases 0.2.0 and 0.3.0
  were not archived by Zenodo: "Citation metadata load failed").

## [0.3.0] — 2026-11-10

### Added

* `SupernodalLdl` factorizes the **unregularized augmented system**
  (`Regularization::none()`) with an `LBLᵀ` (Chapter 5.17, Algorithm M):
  Bunch–Kaufman `1×1`/`2×2` pivots inside each supernode through
  `DenseKernel::sytrf`, and *delayed pivots* — a column with no acceptable
  pivot in its supernode (a dual leaf of the elimination tree, or a pivot
  that is rounding noise or would make `L` grow past `1/u`) moves to the
  parent supernode and is pivoted there, as in MA57. A zero pivot at a root
  means the matrix is singular to working precision: `KktError::ZeroPivot`,
  never a silent infinity. New options `SupernodalOptions::zero_pivot_tol`
  (`10⁻¹⁴`, relative to the largest term that produced the pivot) and
  `SupernodalOptions::pivot_threshold` (`u = 10⁻⁸`); new accessors
  `NumericLdl::{is_pivoted, delayed, supernodes, rows}`, and
  `NumericLdl::perm` returns the pivot order of the factor. `pivot_2x2` is
  `true` on both columns of a `2×2` block; its off-diagonal is stored in
  the block at `(k + 1, k)`. The regularized systems take the `LDLᵀ` of
  0.2.0 unchanged (bit for bit on the 558 Netlib systems with `FaerDense`).
* `NaiveDense::{gemm_sub, trsm_lower, syrk_sub}` run contiguous blocked
  loops (`GEMM_BLOCK_ROWS`, `GEMM_BLOCK_K`) instead of per-entry sums:
  `SupernodalLdl<f64, NaiveDense>` factorizes the ten largest Netlib
  systems in 1.37× the time of `FaerLdl` (was 3.3×; worst 3.3×,
  was 14.5×). The rounding of the naive kernels changes; the faer kernels
  do not.

### Measured, not changed

* Fill of our `Amd` against METIS nested dissection (external tool) on 40
  KKT systems: 0.97× on average (D11 of the solver's plan closed without
  a nested dissection of our own).
* A `DenseKernel` with a leading dimension (to avoid the scratch copies of
  the supernodal kernel path) and `PANEL = 64` were measured and not
  adopted: the scratch copies of the kernel path take 22–28 % of the factorization time with `FaerDense` on dfl001, fit2p and pilot87 (13 % with `NaiveDense`), an upper bound on what a strided kernel could save, and the change is a new public method of `DenseKernel`; left for L2 with the measurement. `PANEL = 64` gains 17 % on fit2p with faer's kernels and loses 11 % with the naive ones.

## [0.2.0] — 2026-11-10

`SupernodalLdl` becomes the recommended KKT backend; `FaerLdl` stays as the
alternative and the oracle of the test suite.

### Added

* `SupernodalLdl<T, K>`, our own supernodal LDLᵀ behind `KktSolver`, with
  no dependency: elimination tree and relaxed supernodes (CHOLMOD's
  amalgamation rule, `SupernodalOptions::relax_zeros`), a left-looking
  supernodal factorization with `1×1` pivots on the dense kernels
  (`NaiveDense` always, `FaerDense` with the `faer` feature), the pivot
  bumping of the regularization policy with the sign each block expects
  and an **exact** count of the bumped pivots of both signs, the
  simplicial/supernodal switch of CHOLMOD (`supernodal_switch`), solves
  without allocation, generic in the scalar `T`. The symbolic
  (`SymbolicLdl`) and numeric (`NumericLdl`) factors expose the
  permutation, the supernode partition, the row patterns and the blocks.
  `FaerLdl` stays as the optional backend and is the oracle of the tests.
* The `KktSolver` documentation and the `kkt_ipm_step` example run on
  `SupernodalLdl` (and, with `faer`, on `FaerLdl` too); the example no
  longer requires the `faer` feature.
* `CITATION.cff` and the Zenodo DOI (concept 10.5281/zenodo.24095312;
  0.1.0 is 10.5281/zenodo.24095313) in the README.

### Changed

* The approximate-minimum-degree engine behind `Amd` and `Colamd` keeps
  its lists in one garbage-collected workspace (as SuiteSparse's AMD does)
  instead of one vector per node, and the orderings hand it compressed
  lists: no allocation per node. The output is unchanged bit for bit
  (checked by a hash of the permutations on the 93 Netlib LPs, three
  patterns each); the ordering time is reported in the decision log.

### Known limitations

* `SupernodalLdl` factorizes the two *regularized* systems (`1×1`
  pivots); the Bunch–Kaufman `2×2` pivots for an unregularized augmented
  system are the next step (`pivot_2x2` is all `false`).

## [0.1.0] — 2026-11-09

The first release: the sparse linear algebra of the Xingó solver, split
out as a crate that depends on nothing in the solver.

### Added

* Containers generic in the scalar `T: Real` (`f64` by default, `u32`
  indices): `CscMatrix`, `CsrMatrix`, the work vector `SparseVec` with an
  explicit pattern, the coordinate builder `Triplets` (duplicates summed in
  insertion order), the value-free `Pattern`, `BlockPartition`, and the
  typed indices `Col`/`Row`.
* The dynamic LU `Lu<T, U>` behind `LuFactor`: singleton phase and
  threshold Markowitz pivoting (Suhl & Suhl 1990), dense and hypersparse
  FTRAN/BTRAN chosen per call by a density policy (Gilbert & Peierls 1988;
  Hall & McKinnon 2005), the Forrest–Tomlin update as the `BasisUpdate`
  policy, transactional updates and a refactorization policy that only
  *asks* (`UpdateOutcome::RefactorNeeded`).
* A reusable pivot sequence `SymbolicLu` with
  `LuFactor::refactorize_same_pattern` (left-looking replay with the
  threshold test; fallback to a fresh factorization), an optional COLAMD
  pre-order of the bump (`Lu::set_pre_order`) and a replay threshold
  (`Lu::set_refactor_pivot_tol`).
* Fill-reducing orderings behind `Ordering`: `Natural`, `Amd` (Amestoy,
  Davis & Duff 1996) and `Colamd` (Davis, Gilbert, Larimore & Ng 2004),
  on one approximate-minimum-degree engine over a quotient graph; the
  elimination-tree postorder (heaviest child last); `Pattern::cholesky_nnz`
  to measure fill.
* Row/column scaling `Scaling` by the policies of `Equilibration`
  (geometric in powers of two, Curtis–Reid, ∞-norm).
* The KKT interface `KktSolver` (analyze/factorize/solve) with the
  regularization policy (static shifts in the equilibrated matrix, dynamic
  pivot bumping, inertia check) and iterative refinement by
  right-preconditioned GMRES as provided methods, with reusable work
  vectors (`RefineWorkspace`); the backend `FaerLdl` over faer 0.24's
  sparse LDLᵀ/LBLᵀ (feature `faer`, default); dense kernels `DenseKernel`
  with `NaiveDense` and `FaerDense`.
* Three runnable examples (`basis_lu`, `ordering`, `kkt_ipm_step`) and the
  crate README.

### Known limitations

See "Known limitations of 0.1.0" in the README: `FaerLdl` is `f64`-only
and pivots only in the unregularized augmented case; the default
regularization was calibrated on Netlib; our AMD is ~1.25× slower than
faer's with the same fill; supernodal bump counts may overcount by value;
the LU's absolute pivot tolerance declares unscaled tiny columns singular;
`solve` allocates once per factor on first use; `Triplets::to_csc` does
not store exact-zero sums.

[0.7.3]: https://github.com/StrategicProjects/xingo-sparse/releases/tag/v0.7.3
[0.7.2]: https://github.com/StrategicProjects/xingo-sparse/releases/tag/v0.7.2
[0.7.1]: https://github.com/StrategicProjects/xingo-sparse/releases/tag/v0.7.1
[0.7.0]: https://github.com/StrategicProjects/xingo-sparse/releases/tag/v0.7.0
[0.6.3]: https://github.com/StrategicProjects/xingo-sparse/releases/tag/v0.6.3
[0.6.2]: https://github.com/StrategicProjects/xingo-sparse/releases/tag/v0.6.2
[0.6.1]: https://github.com/StrategicProjects/xingo-sparse/releases/tag/v0.6.1
[0.6.0]: https://github.com/StrategicProjects/xingo-sparse/releases/tag/v0.6.0
[0.5.0]: https://github.com/StrategicProjects/xingo-sparse/releases/tag/v0.5.0
[0.4.1]: https://github.com/StrategicProjects/xingo-sparse/releases/tag/v0.4.1
[0.4.0]: https://github.com/StrategicProjects/xingo-sparse/releases/tag/v0.4.0
[0.3.2]: https://github.com/StrategicProjects/xingo-sparse/releases/tag/v0.3.2
[0.3.1]: https://github.com/StrategicProjects/xingo-sparse/releases/tag/v0.3.1
[0.3.0]: https://github.com/StrategicProjects/xingo-sparse/releases/tag/v0.3.0
[0.2.0]: https://github.com/StrategicProjects/xingo-sparse/releases/tag/v0.2.0
[0.1.0]: https://github.com/StrategicProjects/xingo-sparse/releases/tag/v0.1.0
