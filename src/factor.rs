//! # Chapter 5.3 — Sparse LU factorization of the basis: [`Lu`]
//!
//! ## Purpose
//! Every simplex iteration solves two or three linear systems with the basis
//! matrix `B` (Chapter 5.4). We factorize `B` once into sparse triangular
//! factors and keep them across iterations, modified by the Forrest–Tomlin
//! update (Chapter 5.5) until a fresh factorization is cheaper or safer.
//! Simplex bases are special: most of their columns are logical or nearly
//! triangular, so most pivots can be found *without any arithmetic* by
//! peeling off singletons; only a small *bump* (the kernel) needs genuine
//! Gaussian elimination, done with Markowitz pivoting under a threshold.
//!
//! ## Notation
//! `B ∈ R^{m×m}` has rows `i` and positions `k` (Chapter 5.1). The
//! factorization is a sequence of `m` *steps*; step `s` pivots on the entry
//! `(p_s, q_s)` (row `p_s`, position `q_s`). With the permutation matrices
//! `P` (row `s` of `PB` is row `p_s` of `B`) and `Q` (column `s` of `BQ` is
//! column `q_s` of `B`) we compute
//! ```text
//!   P B Q = L U,
//! ```
//! `L` unit lower triangular and `U` upper triangular. We store both in the
//! *original* indices, never permuting values:
//!
//! * `L` as one column eta per step with a nonzero subdiagonal: the pivot
//!   row `p_s` and the multipliers `l_is` for rows `i` pivoted later;
//! * `U` as its diagonal `u_{p_s q_s}` (indexed by the row `p_s`) and its
//!   off-diagonal entries `u_ij` (row `i`, position `j`, with `step(i) <
//!   step(j)`), held *twice*: by rows and by columns. FTRAN needs `U` by
//!   columns, BTRAN by rows, and the Forrest–Tomlin update must delete a
//!   column *and* a row of `U` — so both copies are dynamic
//!   (Chapter 5.2) and are kept identical.
//!
//! The *active submatrix* `S` during the elimination has row counts `r_i`
//! and column counts `c_j`. A *column singleton* is a column with `c_j = 1`,
//! a *row singleton* a row with `r_i = 1`. The Markowitz merit of a
//! candidate pivot is `(r_i − 1)(c_j − 1)`, an upper bound on the fill it
//! creates. With the threshold `u` ([`LuOptions::rel_pivot_tol`] `∈ (0,
//! 1]`), an entry is *acceptable* iff `|s_ij| ≥ u · max_k |s_kj|` and
//! `|s_ij| > τ_j`. Entries of column `j` of magnitude at most `ε_j` are
//! negligible. The two column tolerances come from the absolute pivot
//! tolerance `τ_abs` ([`LuOptions::abs_pivot_tol`]) and the drop
//! tolerance `ε_drop` ([`LuOptions::drop_tol`]) by the *scale of the
//! tolerances* ([`LuOptions::tol_scale`]): with `β_j = max_i |b_ij|`, the
//! largest magnitude of column `j` of `B` as the source gives it,
//! ```text
//!   TolScale::Absolute (the default):  τ_j = τ_abs,       ε_j = ε_drop;
//!   TolScale::Column:                  τ_j = τ_abs · β_j, ε_j = ε_drop · β_j.
//! ```
//! (Section "The scale of the tolerances" below; before issue #2 there was
//! only the absolute scale, and the default keeps it.)
//!
//! ## Algorithm L (LU factorization of a simplex basis)
//! Given the columns of `B` through a [`crate::ColumnSource`] (in the
//! simplex method: the basis heading and `A`).
//!
//! L1. [Load.] Validate the source (Chapter 5.1, B1). Copy `B` once into
//!     a static column-major array with values and its row-major pattern,
//!     and make `S = B` a set of *windows* on them (section "The
//!     triangular phase on the static matrix" below); record `nnz(B)` and
//!     `max |b_ij|`; with `TolScale::Column`, record `τ_j` and `ε_j` from
//!     `β_j`. Bucket columns and rows by count.
//! L2. [Empty columns.] Every active column with `c_j = 0` is *dead*: it
//!     can never be pivoted. Remove it (its position joins the deficiency
//!     list).
//! L3. [Column singleton.] If some column `j` has `c_j = 1`, with entry
//!     `(i, v)`: if `|v| > τ_j` pivot on `(i, j)` (step L6) — the `L`
//!     column of this step is empty and row `i` is copied to `U` — else
//!     declare `j` dead. Go to L2.
//! L4. [Row singleton.] Otherwise, if some row `i` with `r_i = 1` has its
//!     only entry `(i, j)` above `τ_j`, pivot on it (step L6) — the `U` row
//!     is empty, the multipliers `s_kj / s_ij` form the `L` column, and no
//!     entry of `S` is updated. Go to L2. Steps L3–L4 constitute the
//!     *triangular phase*: no arithmetic beyond one division per `L` entry.
//!     Singleton pivots are forced (the only entry of their row or column in
//!     any completion of the elimination), so no threshold is applied to
//!     them; they cannot create growth in `U`. Steps L2–L4 run on the
//!     windows of step L1: a singleton pivot is step L6 without the update
//!     of `S` (its `L` column or its `U` row is empty).
//! L4′. [Files.] When neither L3 nor L4 applies, copy what is left of `S`
//!     — the bump — into a column file with values and a row file with the
//!     pattern only, cross-linked (Chapter 5.2, Algorithm T), every line in
//!     the order of its window and every hint exact. Steps L5 and L5′ work
//!     on these files.
//! L5. [Markowitz.] Otherwise (the *bump*), remove the empty columns as in
//!     L2; if no active column remains, go to L7. Run Algorithm M to obtain
//!     a pivot and a list of dead columns; remove the dead columns, pivot
//!     (step L6) and repeat L5.
//! L5′. [Pre-ordered bump; only with [`Lu::set_pre_order`]`(Some(PreOrder::Colamd))`,
//!     task L1.3.] Instead of L5: compute the
//!     COLAMD order (Chapter 5.10, Algorithm C) of the columns of the bump
//!     on its pattern; for each column `c` in that order that is still
//!     active (after removing the empty columns as in L2): if `γ_c =
//!     max_i |s_ic| ≤ τ_c` declare `c` dead; otherwise pivot (step L6) on
//!     the acceptable entry `(i, c)` of least row count `r_i` (ties: the
//!     larger `|s_ic|`, then the first in the column) — threshold partial
//!     pivoting inside a fixed column order, as UMFPACK and SuperLU do.
//!     With `pre_order = None` step L5 runs exactly as before, so the
//!     factors are bit for bit those of the second edition.
//! L5″. [Dense tail; only with a finite [`LuOptions::dense_tail_density`]
//!     `δ`, tasks LU1 and LU3.] At the top of every round of step L5, after the
//!     empty columns are removed: if `S` has `n_c ≥ 1` active columns,
//!     `n_r` active rows, `nnz(S) ≥ δ n_r n_c` entries (the density test)
//!     *and* `min(n_r, n_c) ≥ n_min`
//!     ([`LuOptions::dense_tail_min_order`], the gate of task LU3), finish the bump by Algorithm K (section "The
//!     dense tail of the bump") and go to L7. With `δ = ∞` (the default
//!     of [`LuOptions`]; the simplex method of `xingo-simplex` uses `δ =
//!     0.5`) the test never passes and step L5 runs exactly as before. The gate
//!     is tested only while the density test passes; since `n_r` and
//!     `n_c` only shrink, once the gate refuses it refuses for the rest of
//!     the bump, and the round need not test again (section "The gate").
//! L6. [Pivot on `(p, c)`.] Append the step `(p, c)` and the diagonal
//!     `u_pc = s_pc`. For every other `(i, s_ic)` of column `c` record
//!     `l_ic = s_ic / s_pc`; for every other `(p, s_pj)` of row `p` record
//!     `u_pj = s_pj` (all of them first, then their removals; section
//!     "The column maxima"). Remove row `p` and column `c` from `S`. Then, for each
//!     `j` of the `U` row, find the positions in column `j` of the rows of
//!     the `L` column (one pass over column `j` against a map of those
//!     rows) and set `s_ij ← s_ij − l_ic u_pj` for every `i` of the `L`
//!     column, in its order, appending fill-in to both files; entries that
//!     cancel to `|s_ij| ≤ ε_j` are dropped, in the order of column `j`.
//!     Only the entries just updated or filled can cancel — plus, the first
//!     time column `j` is updated, entries of `B` that were negligible from
//!     the start, so such a column is scanned whole once. Update the counts
//!     of the touched rows and columns.
//! L7. [Finish.] If any column is dead, the basis is singular: report its
//!     positions and the rows that never received a pivot
//!     ([`LuError::Singular`]). Otherwise build the row and column
//!     copies of `U`, the inverse step maps, and the statistics, including
//!     the growth factor `max |u_ij| / max |b_ij|` and `max |u_ij|` itself,
//!     the reference of the update policy (Chapter 5.5). Record the pivot
//!     sequence `(p_s, q_s)` as the [`SymbolicLu`] of Chapter 5.12 (into
//!     the arrays of the previous one: `2m` copies, no allocation once
//!     warm). Step L7 reads only the output of the elimination (`Elim`),
//!     so Algorithm R of Chapter 5.12 shares it.
//!
//! ## Algorithm M (Markowitz search with threshold)
//! Let `best` be the acceptable entry of least merit found so far (ties go
//! to the larger ratio `|s_ij| / max_k |s_kj|`), and `e` the number of lines
//! examined that contained an acceptable entry.
//!
//! M1. For `k = 1, 2, …, m`:
//! M2. [Columns of count `k`.] For each active column `j` with `c_j = k`:
//!     get `γ_j = max_i |s_ij|` (Algorithm G: from its cache, computed
//!     again only after the column changed); if `γ_j ≤ τ_j`, mark `j` dead and go
//!     on. Otherwise evaluate every acceptable entry with merit
//!     `(r_i − 1)(k − 1)`. Every unexamined candidate now lies in a row with
//!     `r_i ≥ k` (rows of smaller count were examined whole) and a column
//!     with `c_j ≥ k`, so its merit is at least `(k − 1)²`: stop if `best`
//!     reaches that bound, or if `e ≥ search_limit` and `best` exists.
//! M3. [Rows of count `k`.] The same for each active row `i` with `r_i = k`,
//!     scanning its columns `j` (merit `(k − 1)(c_j − 1)`, `γ_j` again by
//!     Algorithm G); the bound for unexamined candidates is now `k (k − 1)`.
//! M4. Return `best` (possibly none) and the dead columns.
//!
//! The search limit (default 4, [`LuOptions::search_limit`]) is Zlatev's
//! restriction: the merit found after a few lines is almost always the
//! minimum, and the full search would cost `O(nnz(S))` per pivot. If M
//! returns no pivot and no dead column, every active column was examined
//! and found empty, so L5 terminates.
//!
//! ## The dense tail of the bump (task LU1)
//! The Markowitz search keeps `S` sparse only while there is sparsity to
//! keep. On some simplex bases the bump fills in after a few dozen pivots:
//! on the bases of the strong branching of cod105 (`m` = 1 025, a bump of
//! ~694 pivots) `S` has density 0.06 when the bump starts, 0.30 after 116
//! Markowitz pivots (578 × 578 left), 0.70 after 201, and is full from
//! pivot ~300 on. From then on step L6 is dense Gaussian elimination done
//! through the two linked files — a pass over column `j` to find the rows
//! of the `L` column, a push to both files per fill, a test per entry —
//! about 6 ns per entry touched: 94 % of the 0.22–0.25 s of the
//! factorization. The usual cure (MA48, Suhl & Suhl's switch, HiGHS's
//! dense kernel of HFactor) is to move `S` into a dense array once it is
//! dense enough and finish there.
//!
//! *Notation.* `δ` = [`LuOptions::dense_tail_density`]. At the switch `S` has
//! active rows `R = (i_0, …, i_{n_r−1})` and active columns `C = (j_0, …,
//! j_{n_c−1})`, both in increasing index order, and `D` is the dense
//! `n_r × n_c` array (column-major) with `D[r, c] = s_{i_r j_c}` (zero
//! where `S` has no entry). `π` is a permutation of the positions `0..n_r`
//! of the rows (position `k` holds row `i_{π(k)}`); `k` counts the pivots
//! taken in `D`.
//!
//! Algorithm K (dense elimination of the tail, partial pivoting).
//! K1. [Load.] Build `R`, `C`, `D` and `π = identity`; `k ← 0`.
//! K2. [Next column.] For `c = 0, 1, …, n_c − 1`, with `j = j_c`:
//! K3. [Pivot search.] Let `γ = max_{r ≥ k} |D[r, c]|` and `r*` the first
//!     position attaining it (none if `k = n_r`). If `γ ≤ τ_j` (or `k =
//!     n_r`) column `j` is dead: record it and go to K2 with the next `c`.
//! K4. [Interchange.] Swap positions `k` and `r*` in every column of `D`
//!     and in `π`.
//! K5. [Multipliers.] `d ← D[k, c]`. For `r > k`: if `|D[r, c]| ≤ ε_j`
//!     set `D[r, c] ← 0`, else `D[r, c] ← D[r, c] / d`.
//! K6. [Update.] For every later column `c' > c` (with `j' = j_{c'}`): `t
//!     ← D[k, c']`; if `|t| ≤ ε_{j'}` set `D[k, c'] ← 0` and skip the
//!     column; else `D[r, c'] ← D[r, c'] − D[r, c] · t` for `r > k`. Record
//!     the pivot `(k, c)`; `k ← k + 1`.
//! K7. [Record.] For the pivots `(k, c)` in the order they were taken:
//!     step L6's record of the pivot on `(i_{π(k)}, j_c)` with diagonal
//!     `D[k, c]`, the `L` column `{(i_{π(r)}, D[r, c]) : r > k, D[r, c] ≠
//!     0}` in increasing `r`, and the `U` row `{(j_{c'}, D[k, c']) : (k',
//!     c') a later pivot, D[k, c'] ≠ 0}` in the order of the pivots. The
//!     dead columns of K3 join the dead list (L7 then reports
//!     [`LuError::Singular`]); `S` is emptied.
//!
//! *Why it is Gaussian elimination of `S`.* Steps K4–K6 are step L6 on the
//! pivot `(i_{π(k)}, j_c)` written on the dense array: K5 forms the `L`
//! column, K6 subtracts `l_{ic} u_{pj}` from every entry of the trailing
//! block, and the interchanges of K4 only rename positions (a row keeps
//! its identity `i_{π(r)}` and its values travel with it, so K7 reads the
//! final `π`). The difference from step L6 is in what is *stored*: step L6
//! drops an entry as soon as it falls to `ε_j`, K5 and K6 drop it only
//! when it becomes a multiplier or an entry of the pivot row — before
//! that a negligible entry keeps being updated, a perturbation of the
//! order of `ε_j` per entry, the same order as the drop itself. The pivot
//! order differs too: partial pivoting in the order of `C` instead of
//! Markowitz's merit, so the factors are not those of step L5, and
//! `|l_{ic}| ≤ 1` for every multiplier of the tail (the growth of the tail
//! is at most `2^{n_c − 1}` in theory and small in practice, Higham 2002,
//! §9.4).
//!
//! *Cost.* `Σ_k (n_r − k)(n_c − k) ≈ n³/3` multiply-adds for `n = n_r =
//! n_c`, on contiguous columns (the inner loop of K6 is an `axpy`), plus
//! `O(n_r n_c)` for K1 and K7 and the memory of `D`. Measured on the four
//! cod105 bases of task LU1 (Apple M2 Pro, one thread): the factorization
//! goes from 223–251 ms to 32–33 ms with `δ = 0.3` (tail ≈ 580 × 580,
//! 21–23 ms of it in Algorithm K); the factors grow from `nnz(L + U) ≈
//! 2.4·10⁵` to `≈ 3.5·10⁵` (FTRAN of a unit vector 1.4× slower, BTRAN
//! 1.65×); the residuals of the solves fall from `~3·10⁻¹⁰` to
//! `~5·10⁻¹³` (growth 10 instead of 10⁴, partial pivoting instead of the
//! threshold `u = 0.01`). On k1mushroom (`m` = 16 466, bump 4 292) `S`
//! reaches density 0.3 only 417 pivots from the end, and no `δ` helps:
//! the time of that factorization is not in the tail (Algorithm M and the
//! passes over long columns of step L6).
//!
//! *The test of L5″.* `nnz(S)` is kept as a counter (step L4′ sets it;
//! L2's removals, L6's removals, fill and cancellations update it), so the
//! test costs `O(1)` per round; it is compared with `δ n_r n_c` through
//! [`crate::real::lt`]. `n_r` counts the rows still in the count lists,
//! including rows that have lost every entry (they stay unpivoted and
//! L7 reports them with the dead columns).
//!
//! *The gate (task LU3).* With the density test alone (task LU1, `δ =
//! 0.3` on every factorization) the solver lost 15 % of CPU on the guard
//! of D-0232, although no factorization got slower: the cost was in the
//! solves. The dense tail stores the whole `n_r × n_c` block in `L + U`
//! (zeros excepted), where step L5 keeps whatever sparsity is left, so
//! every FTRAN and BTRAN of the factor's lifetime pays for the difference,
//! and the path of the method changes on every basis that has a dense
//! tail at all. A tail pays when the time it saves in the factorization
//! exceeds what it adds to the solves:
//! ```text
//!   saved ≈ (c_s ρ̄ − c_d) n³ / 3,   added ≈ c_v N (n² − f),
//! ```
//! with `n` the order of the tail, `ρ̄` the mean density the sparse path
//! would see on it (it fills: `ρ̄ ≥ δ`), `c_s` and `c_d` the cost of one
//! multiply-add through the linked files and in the dense array, `c_v`
//! the cost of one entry of `L + U` in a solve, `N` the solves before the
//! next factorization and `f` the fill the sparse path would leave
//! anyway. The left side grows as `n³`, the right as `n²`: there is an
//! order `n_min` below which the tail never pays. `n_min` is the gate.
//! It does not depend on the scalar (structure, Rule P) and is a single
//! comparison of two counts already known to the test of L5″.
//!
//! *Measured (task LU3, Apple M2 Pro, with a probe that records, on the
//! path of `δ = ∞`, the first round where `nnz(S) ≥ δ n_r n_c` and the
//! time from there to the end of the bump).* On cod105 the sparse path
//! spends `≈ 0.82 ns · n³` on the tail at every order from 100 to 600 and
//! leaves `f ≈ 0.68 n²` entries; Algorithm K spends `≈ 0.08–0.11 ns ·
//! n³`. On k1mushroom (tails of order ≈ 400 at `δ = 0.3`) the sparse path
//! spends only `≈ 0.25 ns · n³` and leaves `f ≈ 0.30 n²`: the tail saves
//! ~10 ms of a 410 ms factorization and makes the factor 2.3 times denser
//! on the tail, and with `δ = 0.3`, `n_min = 300` the run of 15 000
//! iterations took 40 699 iterations instead of 32 445 and 448 s instead
//! of 335 s. qap10 (tails of order 100–199) is where the ungated switch
//! of task LU1 tripled the iterations; the instances of D-0232 whose CPU
//! grew most (neos-3402294-bobin, swath3, mas76, supportcase7, unitcal_7,
//! enlight_hard, neos-860300, air05, rocI-4-11) have tails below order
//! 100. With `δ = 0.5` the tails of k1mushroom start at order ≈ 230 and
//! those of cod105 at 300–600. Hence the default `n_min = 300` here and
//! `δ = 0.5` in the simplex method (`xingo-simplex`, `SimplexOptions::
//! factor`), while [`LuOptions::default`] keeps `δ = ∞`: the tail is
//! taken on 364 of the 515 factorizations of cod105 (each 4.7× faster;
//! the root with `--node-limit 1` 208.9 → 93.8 s) and on none of the 13
//! other instances measured, whose path is that of `δ = ∞`. On the
//! guard GD1 (150 pairs) 149 pairs are identical to `δ = ∞` and only
//! cod105 differs; solved 113 = 113. Decision D-0239; the measurements
//! are in the report of task LU3.
//!
//! (K1) With `δ = ∞` Algorithm K never runs and the factors are those of
//!      step L5, bit for bit. The same holds for a finite `δ` on every
//!      factorization where the gate refuses: Algorithm K does not run and
//!      the rounds of step L5 are those of `δ = ∞`.
//! (K3) Algorithm K runs only on a tail with `min(n_r, n_c) ≥ n_min`, at
//!      the first round where the density test passes (checked by
//!      `debug_assert!` at step K1); the factors are then those of the
//!      density test alone (`n_min = 0`), so for every `n_min` the factor
//!      is one of the two (property test `dense_gate_refuses_bit_for_bit`).
//! (K2) After Algorithm K every column of `C` is pivoted or dead, every
//!      multiplier of the tail has `|l| ≤ 1`, and (F1)–(F4) hold (checked
//!      by the tests and, in debug builds, by `check_invariants` after
//!      step L7).
//!
//! ## Invariants
//! Checked by [`LuFactor::check_invariants`] in the tests and after every
//! factorization in debug builds.
//! (F1) The non-vacant slots of `(p_s)` and `(q_s)` are permutations of
//!      `0..m`, and the inverse maps `step(p_s) = step(q_s) = s` agree with
//!      them (right after a factorization there are no vacant slots; each
//!      update adds one, Chapter 5.5).
//! (F2) Every `L` multiplier `l_is` of step `s` has `step(i) > s`, where
//!      `step` is the order of the last factorization (updates reorder `U`
//!      but leave `L` alone).
//! (F3) Every off-diagonal `u_ij` has `step(i) < step(j)`; the row and
//!      column copies of `U` hold exactly the same entries; every diagonal
//!      entry is nonzero.
//! (F4) Right after a factorization, `L U = P B Q` up to rounding; tested
//!      by property tests against the dense product.
//!
//! ### The two files of `S` (task P3.37)
//! The column file and the row file of `S` are *cross-linked* (Chapter 5.2,
//! Algorithm T): every entry holds a hint of the position of its twin in
//! the other file, exact in long lines. Every deletion of L2, L6 and of the
//! cancellations of L6, and every lookup of `s_ij` from the row side (L4,
//! M3), is then `O(1)` in a long line instead of a linear search along it
//! (short lines are still searched, which is cheaper than keeping their
//! hints exact). The deletions keep the lines in the same
//! order as the searches did, so the elimination — pivots, fill, the order
//! of `L` and `U` — is the same, bit for bit. Invariant (S3) of Chapter 5.2
//! is checked, with exact hints, when the files are built (step L4′) in
//! debug builds; the windows of the triangular phase are checked by
//! `Windows::check` after step L1 and before step L4′.
//!
//! ### The triangular phase on the static matrix (task SX13)
//! A simplex basis is mostly triangular: on triptim1 and fit2p all but a
//! few dozen of the `m` pivots are singletons, and before task SX13 each of
//! them went through the dynamic files — a removal through the twin links
//! (Algorithm T) for every entry of its row and column, with a search of
//! every short line and a relinking of every long one. Nothing of that is
//! needed until the bump: the singleton steps only *remove* entries, never
//! add one, so `S` stays a subset of `B` and can be kept as *windows* on a
//! static copy of `B`.
//!
//! *Notation.* `B` is stored once, column-major: entry `e` (its number in
//! that array) is `(row(e), col(e), b_e)`, and row `i` lists its entries
//! in column order. Line `ℓ` of `S` (a column or a row) is the window
//! `ord_ℓ[0 .. len_ℓ)` of an array of entry numbers over the segment of
//! `ℓ`, and every entry knows its position in the window of its column,
//! `cpos(e)`, and of its row, `rpos(e)`. Initially the column windows hold
//! the entries in the order of the source and the row windows in the
//! order of the columns — the order in which step L1 used to append them
//! to the two files.
//!
//! Algorithm W (removal of `e` from the window of its line `ℓ`).
//! W1. Let `q` be the position of `e` and `f = ord_ℓ[len_ℓ − 1]`.
//! W2. Set `ord_ℓ[q] ← f`, `pos(f) ← q`, `len_ℓ ← len_ℓ − 1`.
//!
//! That is exactly the move of `LineStore`'s removal (the last entry of
//! the line takes the place of the removed one), without its search: the
//! position is read from `cpos`/`rpos`, which W2 keeps exact. The steps of
//! the triangular phase are then:
//!
//! * a pivot on `(p, c)` (step L6 with an empty `U` row or `L` column):
//!   column `c` is closed (`len_c ← 0`); its other entries leave their rows
//!   by W, in the order of the window of `c`, giving the `L` column in that
//!   order; then `(p, c)` leaves row `p` by W; the remaining entries of
//!   row `p` leave their columns by W, in the order of the window of `p`,
//!   giving the `U` row in that order; row `p` is closed;
//! * a dead column `j` (steps L2, L3): its entries leave their rows by W,
//!   in the order of its window; column `j` is closed.
//!
//! The count lists receive the same calls as before, in the same order,
//! with the counts `len_ℓ`.
//!
//! *Why the same factors, bit for bit.* Before task SX13 the same steps ran
//! on the files: a pivot cleared column `c` and removed its entries from
//! the rows `i` of the `L` column (in the order of column `c`), then from
//! row `p`, then the entries of row `p` from their columns (in the order of
//! row `p`), and cleared row `p`; a dead column removed its entries from
//! their rows in its order. Every removal was a swap with the last entry
//! of the line (`LineStore`, Algorithm T, step T1; the hints decide only
//! *how* the position is found, never which one it is). So, by induction
//! over the steps: the windows hold the same entries as the lines of the
//! files, *in the same order*; the counts are the same; the count lists
//! get the same calls and so hold their elements in the same order; hence
//! L3 and L4 pick the same `(p, c)`, the `L` column and the `U` row come
//! in the same order, and their values are the same quotients `b_ic /
//! b_pc` and copies `b_pj`. At step L4′ the files built from the windows
//! hold every line of the bump in the order the old files had, with the
//! same count lists and `tiny` flags (nothing of the triangular phase
//! touches them), so steps L5–L7 run the same operations. The only
//! difference is in the hints of the files — exact after L4′, where the
//! old files had searched the short lines — and the hints never change a
//! result (Chapter 5.2, path identity). Checked: the files and count lists
//! after the triangular phase, and the factors, against the old
//! file-based phase (kept for the tests), on random bases of every shape
//! with singular, dead and negligible columns, and on every basis of the
//! Netlib and MIPLIB runs of task SX13.
//!
//! Cost: a singleton pivot costs `O(1)` per entry of its row and column —
//! no search, no relinking, no growth of a file — and building the files
//! costs `O(nnz)` of the bump only.
//!
//! ### The column maxima (task LU2)
//! On bases whose bump has long columns, step M3 used to cost more than
//! the elimination itself. Measured on k1mushroom (`m = 16 466`, a bump of
//! 4 292 Markowitz pivots without fill; D-0232): step M3 computed `γ_j` by
//! a pass over column `j` for *every entry of every row* it examined, and
//! the same dense columns sit in many rows: 1.9·10⁹ reads per
//! factorization, ~40 % of its 1.15 s. The maximum of a column changes
//! only when the column does, so it is kept.
//!
//! Algorithm G (the column maximum `γ_j`, cached). The workspace holds,
//! for every column of the files, a value `g_j` and a flag `ok_j`; step
//! L4′ clears every flag.
//! G1. [Get.] If `ok_j`, return `g_j`. Otherwise set `g_j ← max_i |s_ij|`
//!     by a pass over column `j` (a fold of `max` from zero, as before),
//!     set `ok_j`, return `g_j`.
//! G2. [Update.] When step L6 updates column `j` (a change of a value or a
//!     fill-in), clear `ok_j`.
//! G3. [Removal.] When an entry `|a|` leaves column `j` (the `U` row of a
//!     pivot, a cancellation): if `ok_j` and not `|a| < g_j`, clear `ok_j`.
//!     A pivot column and a dead column leave the files whole and clear
//!     their flag.
//!
//! *Why exact.* G1 is the pass of before, so a value it stores is the
//! value the pass would give. A cached `g_j` is returned only while column
//! `j` holds the same values it held when G1 computed it, minus entries
//! removed with `|a| < g_j` (G3), and those were not where the maximum is
//! attained: the remaining entries still attain `g_j`, and the fold of
//! `max` over them is `g_j`, bit for bit (`max` rounds nothing and does
//! not depend on the order; every value is `≥ 0`, so no signed zero
//! arises; NaN is excluded, `lt` asserts it). Algorithm M therefore takes
//! the same decisions, and the factors are those of before, bit for bit.
//!
//! *Why G2 does not track the maximum.* An update can lower the entry
//! where the maximum is attained, and then only a pass tells the new
//! maximum. On k1mushroom that happens at almost every update (270 thousand
//! of the 278 thousand updated columns of a factorization, with the scaled
//! values of that basis), so keeping `g_j` exact through the updates
//! (with a count of the entries attaining it, or folding the maximum into
//! the pass of step L6 that finds the rows of the `L` column) saved no
//! pass and cost 10 to 25 % more in step L6 on k1mushroom and cod105
//! (measured, task LU2): the comparison per updated entry, or a serial
//! chain of `max` in a loop that is otherwise a stream of loads. The
//! lazy pass of G1, a branch-free fold, costs ~0.26 ns per entry.
//!
//! *The cache had a cost: the gathering of the `U` row.* Step M3 visits
//! the row that becomes the pivot row `p`, so before task LU2 its passes
//! over the columns of that row had just brought them into the cache when
//! step L6 removed `(p, j)` from each of them. Without those passes the
//! removals found the columns cold: on k1mushroom step L6 went from
//! ~445 ms to ~545 ms and on cod105 by +10 % (measured), eating most of
//! what the cache saved. A removal reads the entry `(p, j)` and the last
//! entry of column `j`, which moves into its place; done column after
//! column, each waits for its misses. Step L6 therefore gathers the `U`
//! row first — for each `j` of row `p`, the position `q` of `p` in column
//! `j` (through the twin hint) and `s_pj` — and removes the entries
//! afterwards, in the same order. The gathering loop has no dependence
//! between columns, so its misses overlap. The positions are the ones the
//! single loop found: a removal from column `j` moves an entry of column
//! `j` and rewrites the hint of the twin of that entry, which lies in its
//! own row, not in row `p` (the entry `(p, j)` is the one removed); so no
//! later column of the `U` row, and no hint read from row `p`, changes.
//! The `U` row, its order and every removal are the same, bit for bit.
//! Measured: step L6 back to ~445 ms on k1mushroom, and 2 to 4 % below
//! its old time on cod105.
//!
//! *What it does not fix.* Step L6 still passes over the whole of column
//! `j` to find the rows of the `L` column: on k1mushroom 5.2·10⁸ reads
//! (~55 % of the factorization after task LU2), for ~67 multipliers per
//! pivot. Finding them through the row file instead (each row of the `L`
//! column against a map of the `U` row, the hint of the twin giving the
//! position in the column) reads `Σ_{i∈L} r_i` entries instead of
//! `Σ_{j∈U} c_j`; on k1mushroom the two sums are 5.4·10⁸ and 5.2·10⁸ — the
//! rows of the `L` column are as long as the columns of the `U` row (the
//! bump has a dense core) — and on cod105 3.4·10⁷ and 3.3·10⁷, so the row
//! file saves nothing on the bases that motivated it (measured, task LU2,
//! and not kept). A cheaper way to find the positions needs a structure
//! that addresses an entry `(i, j)` directly — a dense block, or a hash of
//! the entries — which changes the layout of the elimination, not only
//! how it is read.
//!
//! Cost. G1 costs a pass over column `j` once per change of the column at
//! most (the first query after it); G2 and G3 cost `O(1)`; the gathering
//! of the `U` row costs nothing beyond the loop it splits. Algorithm M
//! then costs `O(r_i)` per row it examines plus those passes, instead of
//! `O(Σ_j c_j)` over the columns of every row it examines.
//!
//! Invariant (checked by `debug_assert!` in debug builds):
//! (G) Whenever `ok_j`, `g_j` equals the pass `max_i |s_ij|` bit for bit.
//!
//! ### Work arrays kept between factorizations (task SX13)
//! A simplex method factorizes its basis every hundred iterations or so,
//! always of the same order `m`. The work arrays of Algorithm L — the two
//! files of `S`, the count lists, the maps `wmap` and `lmap`, the flags
//! `tiny`, the per-column tolerances, the column maxima of Algorithm G,
//! and the `L` column and `U` row of
//! step L6 (before, two fresh vectors at *every pivot*) — live in a
//! private workspace of the [`Lu`] object and are reset, not reallocated,
//! at the next factorization: after the first one of a given size, a
//! factorization allocates only its output (the arrays that step L7 moves
//! into [`Factors`]) and whatever growth of the files the fill demands.
//! Every array is reset to the state a fresh allocation had (`NIL`,
//! `false`, empty lines with the capacities of step L1), and the layout of
//! a file never reaches the elimination — a line is read only through its
//! entries, in their order — so the factors are the same, bit for bit.
//! Cloning an [`Lu`] does not copy the workspace (the clone starts with an
//! empty one): it holds no state of the factors.
//!
//! ## The objects (second edition)
//! [`Lu<T, U>`](Lu) is the factorization object of the contract: the
//! options [`LuOptions`], the stored factors [`Factors<T>`] (the steps,
//! `L`, `U` by rows and by columns, the spike, the work arrays and the
//! statistics [`LuStats`]), the basis-update policy `U` (Chapter 5.5,
//! [`crate::ForrestTomlin`] by default, which owns the row etas) and the
//! moving averages of the density policy (Chapter 5.4). The simplex method
//! programs against the trait [`LuFactor`]. In the first edition all of
//! this was one struct, `Factor`; splitting it moves no arithmetic: the
//! update reaches the factors through `&mut Factors<T>`, and the type
//! parameter `U` is resolved at compile time.
//!
//! `LuOptions` merges the first edition's `FactorOptions` with the two
//! tolerances the factorization borrowed from the solver's `Tolerances`:
//! `markowitz` became [`LuOptions::rel_pivot_tol`] and `zero` became
//! [`LuOptions::drop_tol`] (the solver copies them in when it creates a
//! factor).
//!
//! ## Thresholds and the scalar (Rule P; task L1.8)
//! `LuOptions::default()` is calibrated for `f64`: three of its fields
//! are multiples of the machine epsilon in disguise. With `ε₆₄ = 2⁻⁵²`,
//! `ε_T` = [`Real::EPSILON`] and `ρ_T = ε_T / ε₆₄`:
//!
//! P1. \[Scale.\] A threshold that is a magnitude below which a *computed*
//!     quantity is taken for rounding noise — `drop_tol`, `abs_pivot_tol`,
//!     `update_stability_tol` — is multiplied by `ρ_T`.
//! P2. \[Keep.\] Every other option keeps its default: `rel_pivot_tol` and
//!     `growth_limit` trade sparsity against growth,
//!     `update_multiplier_limit` bounds a growth too (Chapter 5.5, step
//!     U4′), the rest is structure and cost.
//!
//! [`LuOptions::for_scalar`] is Rule P, and `Lu::<T>::default()` uses it;
//! for `f64`, `ρ = 1` and it returns `LuOptions::default()` bit for bit
//! (invariant (O1)). `ρ_T` is computed in `f64` (`T::EPSILON.to_f64() /
//! f64::EPSILON`); for a scalar whose epsilon is a power of two the three
//! products are exact. The rule is meant for `ε_T ≤ ε₆₄`; for a coarser
//! scalar it extrapolates (for `f32`, `ρ = 2²⁹`: `abs_pivot_tol ≈ 0.05`)
//! and the caller should check the result. `LuOptions::default()` passed
//! by hand to `Lu::<T>::new` keeps the `f64` thresholds — with them a
//! double-double factorization is only as accurate as an `f64` one.
//! Measurements: Chapter 11.8 of `xingo-extprec` (D-0111).
//!
//! In `f64` the absolute pivot tolerance is also the only guard of the
//! update against a tiny pivot `α_r`; scaled by `ρ` it no longer guards a
//! double-double update, and the multiplier limit of step U4′ (Chapter
//! 5.5), which Rule P keeps, is what bounds the loss there.
//!
//! (O1) `LuOptions::for_scalar::<f64>() == LuOptions::default()`;
//!      `for_scalar::<T>()` differs from the default in the three fields
//!      of P1 only, each exactly `ρ_T` times the default. Tested.
//!
//! [`LuOptions::tol_scale`] is structure (P2): `for_scalar` keeps it, and
//! with `TolScale::Column` the products `τ_abs · β_j`, `ε_drop · β_j` are
//! formed in `T` from the scaled `τ_abs`, `ε_drop` of P1.
//!
//! ## The scale of the tolerances (issue #2)
//! `τ_abs` and `ε_drop` are magnitudes in the units of `B`. A matrix
//! whose columns differ by many orders of magnitude meets them at the
//! wrong places: the Harwell–Boeing matrix sherman3 has 2 107 of its
//! 5 005 columns with `β_j = 10⁻¹⁰` (inactive cells of a reservoir model)
//! and is declared singular with rank deficiency 2 107, although it is
//! not (SuperLU, which has no absolute test, factorizes it); and a column
//! with `β_j = 10⁸` that cancels to rounding noise, `≈ 10⁸ ε₆₄ ≈ 10⁻⁸`,
//! passes `τ_abs = 10⁻¹⁰` and becomes a pivot.
//!
//! The elimination keeps the scale of every column: step L6 changes
//! column `j` only by `l_ic u_pj`, where the multiplier `l_ic` is a
//! quotient of two entries of column `c` and `u_pj` an entry of column
//! `j`. So if `B` is replaced by `B D` with `D = diag(d_j)`, every `s_ij`
//! that Algorithm L ever forms is multiplied by `d_j`, every `l_ic` is
//! unchanged, and so are the relative tests (`u`, and the ratios that
//! break ties in Algorithm M). With `TolScale::Column` the absolute tests
//! scale too (`τ_j`, `ε_j` and every quantity they are compared with are
//! multiplied by `d_j`), so the factorization does not depend on the
//! scaling of the columns at all; for powers of two this is exact:
//!
//! (O2) With `TolScale::Column` and `D` a diagonal of powers of two
//!      (with no overflow or underflow), Algorithms L, L5′ and R on `B D`
//!      take the same pivots, find the same dead columns, and produce the
//!      same `L` and `U D`, bit for bit; FTRAN with `B D` returns `D⁻¹`
//!      times FTRAN with `B`. Tested.
//!
//! Hence, with `TolScale::Column`: a column is dead only when it is
//! negligible *relative to its own magnitude in `B`* — an exactly
//! singular basis (an empty column, an exact cancellation, a structurally
//! dependent set) is singular in both scales, a numerically singular one
//! (a column that cancels to `≤ τ_abs β_j`) is singular whatever the
//! magnitude of the column, and tiny columns like sherman3's are pivoted
//! (measured on a synthetic matrix of that shape, `tests.rs`; sherman3
//! itself is not in the repository). The
//! drop tolerance must follow: with `τ_j` relative and `ε_drop` absolute,
//! a matrix with `β_j ≈ 10⁻¹²` would be accepted and its updates dropped
//! as noise (measured: backward error `8·10⁻²` instead of `3·10⁻¹⁰`).
//!
//! What it does not do. (1) It does not touch the rows: in `R B` with
//! `R` diagonal the column maxima mix the `r_i`, and a matrix whose
//! *rows* are badly scaled stays singular or inaccurate; equilibrate it
//! first ([`crate::Scaling`]). The two compose: after a power-of-two
//! scaling `R B C`, `TolScale::Column` gives the factor of `R B` with the
//! columns of `C` (O2), so the scaling only has to fix the rows. (2) The
//! Forrest–Tomlin update (Chapter 5.5) and the solves keep their tests
//! unchanged (the update's singularity test, U4, is already relative to
//! `max(ζ, 1)`). (3) The default stays `TolScale::Absolute`: with it no
//! `β_j` is formed and Algorithms L and R run the same operations as
//! before the option existed, so every factor of `0.4` is reproduced bit
//! for bit (on the 93 Netlib problems through `xingo-simplex`, the same
//! 93 optimal answers and the same 141 209 iterations). Measured with
//! `TolScale::Column` in the simplex method instead (issue #2, a pilot
//! with the scaled computational form): 93 optimal, 141 154 iterations,
//! the path changing on pilot, pilot.ja and pilot87 only; with `τ_j`
//! relative and `ε_drop` absolute, 141 209 — the simplex bases, already
//! scaled, never meet the singularity test where the scales differ, and
//! the relative drop tolerance is what changes those three paths.
//!
//! ## Reading the factors (issue #6)
//! The stored factors are opaque ([`Factors`]): their layout — `L` as
//! etas in the original row indices, `U` in two dynamic files with room
//! and vacant slots for the updates — is the business of the solves and
//! of the update. A consumer that needs the triangular factors
//! themselves (a rigorous bound of `‖B⁻¹‖` through comparison matrices in
//! `xingo-extprec`, a determinant, an export as SciPy's `splu` gives it)
//! gets a *copy* in the numbering of the steps,
//! [`Lu::triangular_factors`] `→` [`TriangularFactors`]:
//! ```text
//!   row_perm.fwd[s] = p_s,   col_perm.fwd[s] = q_s,
//!   l[s', s] = l_{p_{s'} s}   (s' > s; the unit diagonal is implicit),
//!   u[s, s'] = u_{p_s q_{s'}} (s ≤ s'; the diagonal is stored),
//! ```
//! both `m × m` [`CscMatrix`] with sorted rows, so that `P B Q ≈ L U`
//! with `(P B Q)[s, t] = b_{p_s q_t}`; with `B` given as a
//! [`crate::ColumnSource`], column `j` of `B` is position `j`, the
//! convention of FTRAN (D-0016).
//!
//! Algorithm X (export of a fresh factorization).
//! X1. [Fresh?] If the factor is not valid, or an update was applied
//!     since the last factorization (the policy's
//!     [`UpdateStats::updates`] is nonzero, or the step sequence has
//!     vacant slots), return `None`.
//! X2. [L.] For `s' = 0, 1, …, m − 1`, with `i = p_{s'}`: for each
//!     multiplier `l_{i p}` of row `i` of `L` (the transposed copy built
//!     by step L7 for the hypersparse BTRAN), count it in column
//!     `step(p)` of `l`. Prefix sums give the column pointers; a second
//!     identical pass writes `(s', l_{i p})`. The rows of each column come
//!     out increasing because `s'` is.
//! X3. [U.] The same over the rows of `U` in step order: row `s` writes
//!     its diagonal `u_{p_s q_s}` in column `s` and every off-diagonal
//!     `u_{p_s j}` in column `step(j)`.
//! X4. [Permutations.] `row_perm` from `(p_s)`, `col_perm` from `(q_s)`.
//!
//! An entry that is exactly zero (an underflowed multiplier, an exact
//! zero handed over by a custom [`crate::ColumnSource`]) is not copied:
//! a [`CscMatrix`] stores nonzeros only (C4), and the product does not
//! change.
//!
//! *Why only a fresh factorization.* After `t` updates the factor is
//! `B = Pᵀ L R₁⁻¹ ⋯ R_t⁻¹ U Qᵀ` (Chapter 5.4, Notation): `U` is
//! permuted and the row etas `R_e` belong to the update policy, not to
//! [`Factors`]. An export of that product needs the etas as a further
//! field; until a consumer needs it, the caller refactorizes and exports
//! the fresh factor. [`TriangularFactors`] is `#[non_exhaustive]`, so the
//! etas can be added as a field without breaking anyone.
//!
//! Invariants of the export ([`TriangularFactors::check_invariants`]):
//! (T1) `row_perm` and `col_perm` are permutations of `0..m`; `l` and `u`
//!      are `m × m` and satisfy (C1)–(C4) (no explicit zeros); `l` is
//!      strictly lower triangular; `u` is upper triangular with every
//!      diagonal entry present (and nonzero, by (C4) and (F3)).
//! (T2) The values are the stored ones, copied without arithmetic, so the
//!      dense FTRAN of the fresh factor (Algorithm F of Chapter 5.4, steps
//!      F1 and F3, no row etas) is the forward substitution with `l` and
//!      the backward substitution with `u`, column by column, bit for bit
//!      — each entry of the work vector receives its updates in the same
//!      order. (The hypersparse FTRAN visits the columns in a topological
//!      order of the reach and may round differently.) What `L U` is *not*
//!      is `P B Q`: the difference holds the rounding of the elimination,
//!      bounded entrywise by `γ_m (|L| |U|)` (Higham 2002, Thm. 9.3, which
//!      holds for any pivot order), and the entries dropped as negligible
//!      by step L6 (`|s_ij| ≤ ε_j`, at most one per entry and step). A
//!      consumer that needs rigour encloses `P B Q − L U`, it does not
//!      assume it is zero.
//! (T3) Exporting reads the factor and changes nothing: the solves after
//!      it return the same bits as without it.
//!
//! Cost: `O(m + nnz(L) + nnz(U))` time, and the copy as memory (about 12
//! bytes per entry in `f64`).
//!
//! ## Complexity
//! The triangular phase costs `O(nnz(B))` plus one division per `L` entry,
//! with `O(1)` per removal (Algorithm W).
//! A Markowitz pivot costs `O(Σ_j c_j)` over the columns of its `U` row,
//! plus the bounded search, whose column maxima come from a cache
//! (Algorithm G; before task LU2 each cost a pass over the column). (Before task P3.37 every deletion also searched
//! its line, `O(Σ_i r_i²)` per factorization: on `hypothyroid-k1` half the
//! time of a factorization.)
//!
//! ## References
//! Markowitz, "The elimination form of the inverse and its application to
//! linear programming", Management Sci. 3, 1957; Suhl & Suhl, "Computing
//! sparse LU factorizations for large-scale linear programming bases", ORSA
//! J. Comput. 2(4), 1990 (triangular phase, count lists, search);
//! Zlatev, "On some pivotal strategies in Gaussian elimination by sparse
//! technique", SIAM J. Numer. Anal. 17, 1980 (restricted search);
//! Maros (2003), ch. 5 (§5.4 LU of the basis) and ch. 8 (§8.2 bump);
//! Davis, *Direct Methods for Sparse Linear Systems* (2006), ch. 6; Duff,
//! Erisman & Reid (1986), ch. 7 and §9.4; Duff & Reid, "The design of
//! MA48", ACM TOMS 22(2), 1996, §3.4 (switch to full code); Higham,
//! *Accuracy and Stability of Numerical Algorithms*, 2nd ed. (2002), §9.4
//! (growth of partial pivoting).

use crate::basis::ColumnSource;
use crate::error::LuError;
#[cfg(debug_assertions)]
use crate::real::same_bits;
use crate::real::{Real, approx_eq, eps_ratio, is_exact_zero, is_zero, le_exact, lt};
use crate::solve::{Kind, NO_ETA, SolveStats, Workspace};
use crate::store::{CountLists, LineStore, NIL, check_links, remove_linked};
use crate::symbolic::SymbolicLu;
use crate::update::{BasisUpdate, ForrestTomlin, UpdateOutcome, UpdateStats};
use crate::{
    Col, Colamd, CscMatrix, Ordering, OrderingTarget, Pattern, Perm, Row, SparseError, SparseVec,
};

/// Options of the factorization, of the solves and of the update policy.
///
/// The names follow the contract (D-0080); the defaults are those of the
/// first edition (`FactorOptions` and the two fields of the solver's
/// `Tolerances` it read), so a default [`Lu`] behaves exactly as the
/// first edition's default `Factor`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LuOptions {
    /// Absolute pivot tolerance `τ_abs`: no pivot of magnitude at or below
    /// it is accepted, in the factorization or in an update (`1e-10`).
    ///
    /// Absolute, in the units of `B`, with the default
    /// [`LuOptions::tol_scale`]: an unscaled matrix whose columns
    /// hold only tiny entries is declared singular. The Harwell–Boeing
    /// matrix sherman3 has 2 107 of its 5 005 columns with largest entry
    /// `10⁻¹⁰` (inactive cells of a reservoir model) and is reported with
    /// rank deficiency 2 107, while SuperLU, which has no absolute
    /// threshold, factorizes it. Scale first ([`crate::Scaling`]: with
    /// `Geometric { max_iters: 4, power_of_two: true }` it factorizes with
    /// the defaults, residual `5·10⁻¹²`), or lower `τ_abs` (`10⁻¹²`:
    /// residual `7·10⁻¹⁷`; task L1.5b, D9), or measure the tolerance
    /// against each column ([`TolScale::Column`]). The simplex method
    /// scales its computational form when it is badly scaled
    /// (`ScaleMode::Auto`, Chapter 6.9) before it factorizes.
    pub abs_pivot_tol: f64,
    /// Relative threshold `u ∈ (0, 1]` of Markowitz threshold pivoting
    /// (`1e-2`; the solver's `Tolerances::markowitz`).
    pub rel_pivot_tol: f64,
    /// Number of lines with an acceptable entry after which the Markowitz
    /// search stops (`4`, Zlatev's restriction; at least 1).
    pub search_limit: usize,
    /// Growth limit (`1e10`): the factor is flagged
    /// ([`LuStats::growth_exceeded`]) when `max |u_ij| / max |b_ij|`
    /// exceeds it, and an update asks for a refactorization when the
    /// growth *added by the updates*, [`UpdateStats::update_growth`],
    /// exceeds it (Chapter 5.5, refactorization policy).
    pub growth_limit: f64,
    /// Fill trigger: an update asks for a refactorization when
    /// `nnz(L) + nnz(U) + nnz(etas)` exceeds this multiple of
    /// `nnz(L) + nnz(U)` right after the factorization (`3.0`).
    pub fill_factor: f64,
    /// Number of updates after which a refactorization is requested
    /// (`100`).
    pub refactor_interval: usize,
    /// Relative tolerance of the Forrest–Tomlin stability test: the new
    /// diagonal must agree with `α_r · u_old` within this relative
    /// distance (`1e-8`).
    pub update_stability_tol: f64,
    /// Largest right-hand side density (`count/m`) for which a solve may
    /// use the hypersparse algorithms (Chapter 5.4, policy (b); `0.10`).
    /// A negative value disables them.
    pub hyper_rhs_density: f64,
    /// Largest expected result density for which a solve may use the
    /// hypersparse algorithms (Chapter 5.4, policy (c); `0.10`).
    pub hyper_result_density: f64,
    /// Drop tolerance `ε_drop`: magnitudes at or below it are treated as
    /// zero by the elimination and the update (`1e-12`; the solver's
    /// `Tolerances::zero`).
    pub drop_tol: f64,
    /// Limit `M` on the multipliers of a Forrest–Tomlin row eta (step U4′
    /// of Chapter 5.5): an update whose elimination needs `|μ_k| > M` is
    /// not applied and asks for a refactorization
    /// ([`crate::RefactorReason::Unstable`]). `f64::INFINITY` disables the
    /// test. A growth limit, not a magnitude of rounding noise: it does not
    /// depend on the scalar (Rule P). Default `1e6`.
    ///
    /// *The default (task L1.8, D-0113).* Measured with
    /// `xingo-extprec`'s example `ft_limit`: 90 exchanges on bases of
    /// order 150 (three families, five seeds), every third with a pivot
    /// `α_r` of `10⁻²` down to `10⁻²²`, in `f64` and double-double, the
    /// updated factor against a fresh one (quotient of scaled FTRAN
    /// residuals). Without the limit the worst quotient was `5.5·10⁹` in
    /// `f64` and `4·10¹⁶` in double-double; with `10⁶`, `3.6·10⁷` and
    /// `8.7·10⁷`, and no update refused on the sequences without a tiny
    /// pivot (`α_r ≈ 10⁻²`). Smaller limits cut the loss further (`10³`:
    /// `1.3·10⁴` and `1.6·10⁵`) but refuse ordinary updates: `10³` 4.5 %
    /// and `10⁴` 1.5 % of those sequences, and with `10⁴` the property
    /// test of the crate whose pivots are at least half the largest entry
    /// of `α` meets refused updates (none with `10⁵` or `10⁶` in 6 000
    /// cases). No value met both targets of the experiment (quotient
    /// `≤ 10⁴` in both scalars, under 5 % refusals among the updates with
    /// `|α_r| ≥ 10⁻⁵ ‖α‖∞`, which there include the ordinary updates right
    /// after a tiny pivot — the ones the limit is meant to refuse). A
    /// simplex method that protects itself otherwise (the ratio test, a
    /// comparison of the pivot column and row) may prefer
    /// `f64::INFINITY`. `xingo-simplex` uses the default since its task
    /// M01: on the 93 Netlib problems `10⁶` refuses 75 updates on 6 of
    /// them, at 1.7 % more refactorizations, with the same answers and
    /// fewer refreshes forced by its residual check.
    pub update_multiplier_limit: f64,
    /// The scale against which the factorization (Algorithms L and R)
    /// measures `abs_pivot_tol` and `drop_tol` (`TolScale::Absolute`, the
    /// behaviour of every earlier version). With [`TolScale::Column`] the
    /// two tolerances are multiplied, column by column, by the largest
    /// magnitude of the column of `B`, and the factorization does not
    /// depend on the scaling of the columns (invariant (O2) of the
    /// module documentation, "The scale of the tolerances"). The
    /// Forrest–Tomlin update and the solves are not affected. Structure,
    /// not noise: [`LuOptions::for_scalar`] keeps it (Rule P, P2).
    pub tol_scale: TolScale,
    /// Density `δ` of the active submatrix of the bump at or above which
    /// the factorization finishes the bump by dense Gaussian elimination
    /// with partial pivoting (step L5″, Algorithm K of the module
    /// documentation, tasks LU1 and LU3). `f64::INFINITY` (the default)
    /// never switches: the factors are those of every earlier version, bit
    /// for bit. `0.0` switches at the first round of the bump. The simplex
    /// method of `xingo-simplex` uses `0.5` (D-0239). Structure, not
    /// noise: [`LuOptions::for_scalar`] keeps it (Rule P, P2).
    pub dense_tail_density: f64,
    /// The gate of step L5″ (task LU3): the dense tail is
    /// taken only when the active submatrix still has at least this many
    /// rows and columns, `min(n_r, n_c) ≥ n_min`, at a round where the
    /// density test passes. Below that order the time saved in the
    /// factorization does not pay for the denser factor in the solves
    /// (module documentation, "The gate"). Default `300` (measured there
    /// with `dense_tail_density = 0.5`; D-0239). `0` leaves only the
    /// density test (the behaviour of task LU1). Irrelevant while
    /// `dense_tail_density` is infinite. Structure, not noise: kept by
    /// `for_scalar`.
    pub dense_tail_min_order: usize,
}

/// The scale of the absolute pivot tolerance and of the drop tolerance
/// in the factorization ([`LuOptions::tol_scale`]; issue #2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TolScale {
    /// In the units of `B`: `τ_j = τ_abs`, `ε_j = ε_drop` (the default;
    /// the behaviour of every earlier version, bit for bit).
    #[default]
    Absolute,
    /// Relative to each column of `B`: `τ_j = τ_abs · β_j`,
    /// `ε_j = ε_drop · β_j` with `β_j = max_i |b_ij|`. Invariant under
    /// the scaling of the columns (exactly, for powers of two); does not
    /// fix badly scaled rows (use [`crate::Scaling`] for those).
    Column,
}

/// Column pre-orders available to the dynamic LU ([`Lu::set_pre_order`];
/// the contract's `PreOrder`, which it placed in `LuOptions::pre_order`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreOrder {
    /// [`crate::Colamd`] with its defaults on the columns of the bump.
    Colamd,
}

/// The default of [`LuOptions::dense_tail_min_order`] (task LU3; measured in
/// the module documentation, "The gate").
const DENSE_TAIL_MIN_ORDER_DEFAULT: usize = 300;

/// The default of [`LuOptions::update_multiplier_limit`] (task L1.8; the
/// experiment is in the documentation of the field).
const MULT_DEFAULT: f64 = 1e6;

impl Default for LuOptions {
    fn default() -> Self {
        Self {
            abs_pivot_tol: 1e-10,
            rel_pivot_tol: 1e-2,
            search_limit: 4,
            growth_limit: 1e10,
            fill_factor: 3.0,
            refactor_interval: 100,
            update_stability_tol: 1e-8,
            hyper_rhs_density: 0.10,
            hyper_result_density: 0.10,
            drop_tol: 1e-12,
            update_multiplier_limit: MULT_DEFAULT,
            tol_scale: TolScale::Absolute,
            dense_tail_density: f64::INFINITY,
            dense_tail_min_order: DENSE_TAIL_MIN_ORDER_DEFAULT,
        }
    }
}

impl LuOptions {
    /// The defaults for the scalar `T` (Rule P of the module
    /// documentation): [`LuOptions::default`] with `drop_tol`,
    /// `abs_pivot_tol` and `update_stability_tol` multiplied by `ε_T /
    /// ε₆₄`. The identity for `f64` (invariant (O1)); what
    /// `Lu::<T>::default()` uses.
    ///
    /// ```
    /// use xingo_sparse::LuOptions;
    /// assert_eq!(LuOptions::for_scalar::<f64>(), LuOptions::default());
    /// ```
    #[must_use]
    pub fn for_scalar<T: Real>() -> Self {
        let rho = eps_ratio::<T>();
        let d = Self::default();
        Self {
            abs_pivot_tol: d.abs_pivot_tol * rho,
            update_stability_tol: d.update_stability_tol * rho,
            drop_tol: d.drop_tol * rho,
            ..d
        }
    }

    /// `search_limit ≥ 1`, `rel_pivot_tol ∈ (0, 1]`, the tolerances
    /// finite and non-negative, and `update_multiplier_limit > 0` (possibly
    /// infinite); asserted in debug builds when the options are installed.
    fn is_valid(&self) -> bool {
        let finite_nonneg = |x: f64| x.is_finite() && !lt(x, 0.0);
        self.search_limit >= 1
            && lt(0.0, self.rel_pivot_tol)
            && !lt(1.0, self.rel_pivot_tol)
            && finite_nonneg(self.abs_pivot_tol)
            && finite_nonneg(self.drop_tol)
            && finite_nonneg(self.update_stability_tol)
            && lt(0.0, self.update_multiplier_limit)
            && !self.dense_tail_density.is_nan()
            && !lt(self.dense_tail_density, 0.0)
    }
}

/// Statistics of the current factor, for logs and the phase-1 benchmark.
/// The update counters are in [`UpdateStats`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LuStats {
    /// Dimension `m` of the basis.
    pub m: usize,
    /// Nonzeros of `B` at the last factorization.
    pub nnz_basis: usize,
    /// Stored multipliers of `L` (its unit diagonal is implicit).
    pub nnz_l: usize,
    /// Entries of `U`, including the `m` diagonal entries.
    pub nnz_u: usize,
    /// Fill-in `nnz_l + nnz_u + nnz_eta − nnz_basis` (saturating at 0;
    /// `nnz_eta` from [`UpdateStats`]).
    pub fill_in: usize,
    /// Pivots taken as column singletons in the triangular phase (L3).
    pub col_singletons: usize,
    /// Pivots taken as row singletons in the triangular phase (L4).
    pub row_singletons: usize,
    /// Pivots chosen by the Markowitz search (L5): the size of the bump.
    pub markowitz_pivots: usize,
    /// Growth factor `max_u / max_basis`.
    pub growth: f64,
    /// Successful factorizations performed by this object.
    pub factorizations: usize,
    /// FTRAN calls (Chapter 5.4), accumulated over the life of the object.
    pub ftran: SolveStats,
    /// BTRAN calls, accumulated over the life of the object.
    pub btran: SolveStats,
    /// FTRAN-for-update calls, accumulated over the life of the object.
    pub ftran_update: SolveStats,
    /// `max |b_ij|` at the last factorization.
    pub max_basis: f64,
    /// Largest `|u_ij|` ever stored since the last factorization.
    pub max_u: f64,
    /// `max |u_ij|` right after the last factorization (before any
    /// update).
    pub max_u_fresh: f64,
    /// `growth > LuOptions::growth_limit`; a diagnostic of the
    /// factorization itself (a fresh factor may already be flagged).
    pub growth_exceeded: bool,
    /// Refactorizations that reused the pivot sequence of the previous
    /// factorization ([`LuFactor::refactorize_same_pattern`], Algorithm R
    /// of Chapter 5.12), accumulated over the life of the object.
    pub symbolic_reuses: usize,
    /// Calls of [`LuFactor::refactorize_same_pattern`] that fell back to a
    /// full factorization (no sequence, another order `m`, or a pivot
    /// refused by the threshold test), accumulated over the life of the
    /// object.
    pub symbolic_fallbacks: usize,
}

/// The record of step `s` of `U` read by step F3 (Chapter 5.4, "The step
/// records of `U`"): pivot row and position, diagonal `u_{p q}`, and the
/// slots `start..end` of column `q` in the column file. A vacant step has
/// `p == VACANT`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct UStep<T: Real> {
    pub p: u32,
    pub q: u32,
    pub diag: T,
    pub start: usize,
    pub end: usize,
}

/// The stored factors `P, L, U, Q` of a basis (row and column files,
/// MA28/Suhl style), the recorded spike, the work arrays of the solves
/// and the statistics. Opaque: the basis-update policies reach it through
/// [`BasisUpdate`].
#[derive(Clone, Debug)]
pub struct Factors<T: Real> {
    pub(crate) m: usize,
    pub(crate) valid: bool,
    /// `p_s`: pivot row of step `s`.
    pub(crate) step_row: Vec<u32>,
    /// `q_s`: pivot position of step `s`.
    pub(crate) step_col: Vec<u32>,
    /// `step(i)` for rows.
    pub(crate) row_step: Vec<usize>,
    /// `step(j)` for positions.
    pub(crate) col_step: Vec<usize>,
    /// `step(i)` for rows at the last factorization: the order of `L`,
    /// which the updates do not change.
    pub(crate) l_row_step: Vec<usize>,
    /// `L` etas: eta `e` has pivot row `l_pivot[e]` and multipliers
    /// `l_index/l_value[l_start[e]..l_start[e+1]]`.
    pub(crate) l_start: Vec<usize>,
    pub(crate) l_pivot: Vec<u32>,
    pub(crate) l_index: Vec<u32>,
    pub(crate) l_value: Vec<T>,
    /// Index of the `L` eta whose pivot row is `p`, or `NO_ETA` (the
    /// successors of `p` in the graph `G_L`, Chapter 5.4).
    pub(crate) l_eta_of_row: Vec<u32>,
    /// `L` by rows (the graph `G_Lᵀ`): row `i` holds the pivot rows `p`
    /// and multipliers `l_ip` in `lt_pivot/lt_value[lt_start[i]..lt_start[i+1]]`.
    pub(crate) lt_start: Vec<usize>,
    pub(crate) lt_pivot: Vec<u32>,
    pub(crate) lt_value: Vec<T>,
    /// Diagonal of `U`, indexed by the pivot row.
    pub(crate) diag: Vec<T>,
    /// Off-diagonal `U` by rows: line `i` holds `(j, u_ij)`.
    pub(crate) u_rows: LineStore<T>,
    /// Off-diagonal `U` by columns: line `j` holds `(i, u_ij)`.
    pub(crate) u_cols: LineStore<T>,
    /// One record per step (same length as `step_row`), a cache of
    /// `step_row`, `step_col`, `diag` and the extents of `u_cols`
    /// (invariant (R3) of Chapter 5.4).
    pub(crate) u_steps: Vec<UStep<T>>,
    /// `u_cols.compactions()` when the records were last refreshed.
    pub(crate) u_steps_compactions: u64,
    /// Spike `R L⁻¹ a_q` recorded by `ftran_for_update` (indexed by rows,
    /// dense, zero outside `spike_idx`).
    pub(crate) spike: Vec<T>,
    /// Rows where `spike` may be nonzero.
    pub(crate) spike_idx: Vec<u32>,
    pub(crate) spike_valid: bool,
    /// Work arrays of the solves and the update (Chapter 5.4).
    pub(crate) ws: Workspace<T>,
    /// `nnz(L) + nnz(U)` right after the factorization (fill trigger).
    pub(crate) nnz_factor0: usize,
    pub(crate) stats: LuStats,
}

impl<T: Real> Default for Factors<T> {
    fn default() -> Self {
        Self {
            m: 0,
            valid: false,
            step_row: Vec::new(),
            step_col: Vec::new(),
            row_step: Vec::new(),
            col_step: Vec::new(),
            l_row_step: Vec::new(),
            l_start: vec![0],
            l_pivot: Vec::new(),
            l_index: Vec::new(),
            l_value: Vec::new(),
            l_eta_of_row: Vec::new(),
            lt_start: vec![0],
            lt_pivot: Vec::new(),
            lt_value: Vec::new(),
            diag: Vec::new(),
            u_rows: LineStore::default(),
            u_cols: LineStore::default(),
            u_steps: Vec::new(),
            u_steps_compactions: 0,
            spike: Vec::new(),
            spike_idx: Vec::new(),
            spike_valid: false,
            ws: Workspace::default(),
            nnz_factor0: 0,
            stats: LuStats::default(),
        }
    }
}

/// Sparse LU factors of a basis with a basis-update policy `U`
/// (Forrest–Tomlin by default): the contract's `Lu<T, U>`.
///
/// Usage contract (the simplex method of Chapter 6), through
/// [`LuFactor`]:
/// 1. [`LuFactor::factorize`] with a [`ColumnSource`] (the basis heading
///    and `A`);
/// 2. [`LuFactor::ftran`] / [`LuFactor::btran`] any number of times;
/// 3. to exchange the column at position `r`: [`LuFactor::ftran_for_update`]
///    on the entering column `a_q` (this yields `α_q = B⁻¹ a_q` *and*
///    records the spike), then [`LuFactor::update`]`(r, α_q[r])`;
/// 4. when the update returns [`UpdateOutcome::RefactorNeeded`] (or an
///    error), call [`LuFactor::factorize`] with the new heading — the
///    factor never refactorizes by itself, since only the caller holds the
///    columns (D-0016).
#[derive(Clone, Debug)]
pub struct Lu<T: Real = f64, U: BasisUpdate<T> = ForrestTomlin<T>> {
    pub(crate) opts: LuOptions,
    pub(crate) factors: Factors<T>,
    pub(crate) update: U,
    /// Moving averages of the result density of FTRAN, BTRAN and FTRAN for
    /// update (Chapter 5.4, policy (c)).
    pub(crate) expected_density: [f64; 3],
    /// The pivot sequence of the last successful factorization (Chapter
    /// 5.12); `None` before it and after a failed one.
    pub(crate) symbolic: Option<SymbolicLu>,
    /// Column pre-order of the bump (step L5′); `None`: Algorithm M.
    pub(crate) pre_order: Option<PreOrder>,
    /// Relative threshold of the replay test (step R5 of Chapter 5.12);
    /// `None`: [`LuOptions::rel_pivot_tol`].
    pub(crate) refactor_pivot_tol: Option<f64>,
    /// The work arrays of Algorithm L, kept between factorizations
    /// (section "Work arrays kept between factorizations").
    work: LuWork<T>,
}

impl<T: Real, U: BasisUpdate<T>> Default for Lu<T, U> {
    /// An empty factor with [`LuOptions::for_scalar`]`::<T>()` (Rule P):
    /// for `f64`, `LuOptions::default()`.
    fn default() -> Self {
        Self::new(LuOptions::for_scalar::<T>())
    }
}

/// What every LU of the crate exposes; the simplex method programs
/// against this trait (the contract's `LuFactor<T>`).
pub trait LuFactor<T: Real> {
    /// Algorithm L: factorizes the `m × m` basis `B` whose columns the
    /// source gives.
    ///
    /// On success the factor represents `B` and all previous updates are
    /// discarded. On [`LuError::Singular`] the factor is invalid until the
    /// next successful call; the error names the dependent positions and
    /// the rows without pivot, so the caller can substitute logicals and
    /// retry. On [`LuError::Structure`] (invariant (B1) violated) nothing
    /// was factorized.
    fn factorize<C: ColumnSource<T>>(&mut self, cols: &C) -> Result<(), LuError>;
    /// Algorithm R (Chapter 5.12): factorizes the `m × m` basis `B` with
    /// the pivot sequence of the last successful factorization — no
    /// search, no count lists — as long as every pivot passes the
    /// threshold test; otherwise (or without a sequence of order `m`) it
    /// falls back to [`LuFactor::factorize`]. Meant for new values on the
    /// same pattern; the outcome and the errors are those of `factorize`,
    /// and [`LuStats::symbolic_reuses`] / [`LuStats::symbolic_fallbacks`]
    /// say which path ran.
    fn refactorize_same_pattern<C: ColumnSource<T>>(&mut self, cols: &C) -> Result<(), LuError>;
    /// The pivot sequence of the last successful factorization, if any.
    fn symbolic(&self) -> Option<&SymbolicLu>;
    /// `v ← B⁻¹ v`: row-indexed in, position-indexed out (D-0016).
    fn ftran(&mut self, v: &mut SparseVec<T>);
    /// `v ← B⁻ᵀ v`: position-indexed in, row-indexed out.
    fn btran(&mut self, v: &mut SparseVec<T>);
    /// [`LuFactor::ftran`] that also records the spike for the next
    /// [`LuFactor::update`].
    fn ftran_for_update(&mut self, v: &mut SparseVec<T>);
    /// Replaces the column at position `r`; `alpha_r` is entry `r` of the
    /// `α_q` returned by the last `ftran_for_update`. The factor never
    /// refactorizes on its own.
    fn update(&mut self, r: usize, alpha_r: T) -> Result<UpdateOutcome, LuError>;
    /// Dimension `m` of the last basis given to `factorize`.
    fn m(&self) -> usize;
    /// `true` iff the factor holds a valid factorization (the last
    /// `factorize` succeeded).
    fn is_valid(&self) -> bool;
    /// Statistics of the current factor.
    fn stats(&self) -> &LuStats;
    /// Statistics of the update policy since the last factorization.
    fn update_stats(&self) -> &UpdateStats;
    /// The options in force.
    fn options(&self) -> &LuOptions;
    /// Replaces the options. The factorization reads them at the next
    /// `factorize`, the solves and the update at their next call (e.g. a
    /// tighter [`LuOptions::rel_pivot_tol`] after numerical trouble,
    /// `PLAN.md` §8).
    fn set_options(&mut self, opts: LuOptions);
    /// Checks invariants (F1)–(F3) of a valid factor (and of its updates).
    fn check_invariants(&self) -> Result<(), SparseError>;
}

/// Converts a count to `f64` for ratios.
#[inline]
#[allow(clippy::cast_precision_loss)] // counts stay far below 2^52
pub(crate) fn count_f64(n: usize) -> f64 {
    n as f64
}

/// A vacant slot of the step sequence: the Forrest–Tomlin update moves a
/// step to the end by appending it and leaving its old slot vacant
/// (Chapter 5.5, step U5), so that no other step is renumbered.
pub(crate) const VACANT: u32 = u32::MAX;

/// Converts an index below `m ≤ u32::MAX` to `u32`.
#[inline]
pub(crate) fn idx32(i: usize) -> u32 {
    u32::try_from(i).expect("index exceeds u32::MAX")
}

impl<T: Real, U: BasisUpdate<T>> Lu<T, U> {
    /// An empty factor (no valid factorization yet).
    pub fn new(opts: LuOptions) -> Self {
        debug_assert!(opts.is_valid(), "{opts:?}");
        Self {
            opts,
            factors: Factors::default(),
            update: U::default(),
            expected_density: [0.0; 3],
            symbolic: None,
            pre_order: None,
            refactor_pivot_tol: None,
            work: LuWork::default(),
        }
    }

    /// The column pre-order of the bump (step L5′; Chapter 5.12): `None`
    /// (the default) runs Algorithm M exactly as before, bit for bit;
    /// `Some(PreOrder::Colamd)` eliminates the bump in the COLAMD order of
    /// its columns, choosing the row by threshold partial pivoting. Read at
    /// the next [`LuFactor::factorize`].
    ///
    /// (The contract has it as a field `LuOptions::pre_order`; a field
    /// would make `LuOptions`, and the simplex's `SimplexOptions` that
    /// holds it, 8 bytes larger, past the 256-byte limit of clippy's
    /// `large_types_passed_by_value` in the simplex and the MIP solver.)
    pub fn set_pre_order(&mut self, pre_order: Option<PreOrder>) {
        self.pre_order = pre_order;
    }

    /// The column pre-order in force ([`Lu::set_pre_order`]).
    #[inline]
    pub fn pre_order(&self) -> Option<PreOrder> {
        self.pre_order
    }

    /// The relative threshold `u_R` of the replay test of
    /// [`LuFactor::refactorize_same_pattern`] (step R5 of Chapter 5.12):
    /// `None` (the default) uses [`LuOptions::rel_pivot_tol`], the
    /// threshold of the Markowitz search — a replayed sequence is then one
    /// Algorithm L would have accepted, (R2); `Some(u_R)` with
    /// `0 < u_R ≤ u` accepts the recorded pivots down to `u_R` times the
    /// largest entry of their column, trading a little stability for
    /// fewer fallbacks when the values drift (task L1.5b, D8). Never read
    /// by [`LuFactor::factorize`] (Algorithm L is unchanged). A setter, not
    /// a field of [`LuOptions`], for the reason of [`Lu::set_pre_order`].
    ///
    /// # Panics
    /// If `u_R` is not in `(0, 1]`.
    pub fn set_refactor_pivot_tol(&mut self, tol: Option<f64>) {
        if let Some(u) = tol {
            assert!(
                u.is_finite() && lt(0.0, u) && le_exact(u, 1.0),
                "refactor pivot tolerance {u} outside (0, 1]"
            );
        }
        self.refactor_pivot_tol = tol;
    }

    /// The replay threshold in force ([`Lu::set_refactor_pivot_tol`]).
    #[inline]
    pub fn refactor_pivot_tol(&self) -> Option<f64> {
        self.refactor_pivot_tol
    }

    /// `true` iff a spike is recorded and [`LuFactor::update`] may be
    /// called.
    #[inline]
    pub fn has_spike(&self) -> bool {
        self.factors.valid && self.factors.spike_valid
    }

    /// The basis-update policy (its statistics and name).
    #[inline]
    pub fn update_policy(&self) -> &U {
        &self.update
    }

    /// The triangular factors `P B Q = L U` of the last factorization,
    /// copied out in the numbering of the steps (Chapter 5.3, "Reading the
    /// factors", Algorithm X): `None` if the factor is not valid (before
    /// the first factorization, after a singular one) or if a
    /// Forrest–Tomlin update was applied since (refactorize first). The
    /// factor is not changed (T3). `O(m + nnz(L) + nnz(U))` time and
    /// memory.
    ///
    /// ```
    /// use xingo_sparse::{Col, CscMatrix, Lu, LuFactor, Row, SparseVec};
    /// // B = [2 1; 4 5]: no singleton, a 2×2 bump.
    /// let b = CscMatrix::from_triplets(2, 2, &[
    ///     (Row(0), Col(0), 2.0), (Row(1), Col(0), 4.0),
    ///     (Row(0), Col(1), 1.0), (Row(1), Col(1), 5.0),
    /// ])
    /// .unwrap();
    /// let mut lu = Lu::<f64>::default();
    /// lu.factorize(&b).unwrap();
    /// let f = lu.triangular_factors().unwrap();
    /// f.check_invariants().unwrap();
    /// // Solve B x = r with the exported factors: y = L⁻¹ P r, z = U⁻¹ y,
    /// // x[q_s] = z[s].
    /// let r = [3.0, 9.0];
    /// let mut y: Vec<f64> = f.row_perm.fwd.iter().map(|&p| r[p as usize]).collect();
    /// for s in 0..2 {
    ///     for p in f.l.col_ptr[s]..f.l.col_ptr[s + 1] {
    ///         y[f.l.row_idx[p] as usize] -= f.l.val[p] * y[s];
    ///     }
    /// }
    /// let mut x = [0.0; 2];
    /// for s in (0..2).rev() {
    ///     let (rows, vals) = f.u.col(Col(s as u32));
    ///     let z = y[s] / vals[vals.len() - 1]; // the diagonal is last
    ///     for (&i, &v) in rows.iter().zip(vals).take(rows.len() - 1) {
    ///         y[i as usize] -= v * z;
    ///     }
    ///     x[f.col_perm.fwd[s] as usize] = z;
    /// }
    /// let mut v = SparseVec::from_dense(&r);
    /// lu.ftran(&mut v);
    /// assert_eq!(v.values(), &x); // (T2): the same bits as the dense FTRAN
    /// ```
    pub fn triangular_factors(&self) -> Option<TriangularFactors<T>> {
        let f = &self.factors;
        let m = f.m;
        // X1.
        if !f.valid || self.update.stats().updates != 0 || f.step_row.len() != m {
            return None;
        }
        debug_assert!(
            f.row_step == f.l_row_step,
            "fresh factor: L and U share the order"
        );
        // X2: L by rows (`lt_*`, original rows), visited in step order.
        let l_rows = (0..m).map(|s| {
            let i = f.step_row[s] as usize;
            let r = f.lt_start[i]..f.lt_start[i + 1];
            f.lt_pivot[r.clone()]
                .iter()
                .zip(&f.lt_value[r])
                .map(|(&p, &l)| (f.row_step[p as usize], l))
        });
        let l = csc_by_rows(m, l_rows);
        // X3: U by rows, the diagonal first in each row.
        let u_rows = (0..m).map(|s| {
            let i = f.step_row[s] as usize;
            let (idx, val) = f.u_rows.line(i);
            core::iter::once((s, f.diag[i])).chain(
                idx.iter()
                    .zip(val)
                    .map(|(&j, &v)| (f.col_step[j as usize], v)),
            )
        });
        let u = csc_by_rows(m, u_rows);
        // X4.
        let out = TriangularFactors {
            row_perm: Perm::from_fwd(f.step_row.clone()).expect("(F1): the pivot rows"),
            col_perm: Perm::from_fwd(f.step_col.clone()).expect("(F1): the pivot positions"),
            l,
            u,
        };
        debug_assert_eq!(out.check_invariants(), Ok(()));
        Some(out)
    }

    /// Step L7: moves the factors out of the elimination (Algorithm L or
    /// Algorithm R of Chapter 5.12), or reports singularity; records the
    /// pivot sequence.
    pub(crate) fn finish(&mut self, k: Elim<T>) -> Result<(), LuError> {
        let f = &mut self.factors;
        let m = f.m;
        let mut stats = LuStats {
            m,
            nnz_basis: k.nnz_basis,
            max_basis: k.max_basis.to_f64(),
            col_singletons: k.col_singletons,
            row_singletons: k.row_singletons,
            markowitz_pivots: k.markowitz_pivots,
            factorizations: f.stats.factorizations,
            ftran: f.stats.ftran,
            btran: f.stats.btran,
            ftran_update: f.stats.ftran_update,
            symbolic_reuses: f.stats.symbolic_reuses,
            symbolic_fallbacks: f.stats.symbolic_fallbacks,
            ..LuStats::default()
        };
        if !k.dead.is_empty() {
            self.symbolic = None;
            let mut cols = k.dead;
            cols.sort_unstable();
            let mut pivoted = vec![false; m];
            for &p in &k.step_row {
                pivoted[p as usize] = true;
            }
            let rows: Vec<Row> = (0..m)
                .filter(|&i| !pivoted[i])
                .map(Row::from_usize)
                .collect();
            debug_assert_eq!(rows.len(), cols.len());
            f.stats = stats;
            self.update.reset(m, 0.0);
            return Err(LuError::Singular {
                rank_deficiency: cols.len(),
                cols,
                rows,
            });
        }

        // Inverse step maps.
        f.row_step = vec![NIL; m];
        f.col_step = vec![NIL; m];
        for (s, (&p, &q)) in k.step_row.iter().zip(&k.step_col).enumerate() {
            f.row_step[p as usize] = s;
            f.col_step[q as usize] = s;
        }
        f.l_row_step.clone_from(&f.row_step);
        f.step_row = k.step_row;
        f.step_col = k.step_col;
        f.l_start = k.l_start;
        f.l_pivot = k.l_pivot;
        f.l_index = k.l_index;
        f.l_value = k.l_value;
        f.diag = k.diag;

        // U by rows and by columns, with a little room for the updates.
        let mut row_len = vec![0_usize; m];
        let mut col_len = vec![0_usize; m];
        for &(i, j, _) in &k.u_trip {
            row_len[i as usize] += 1;
            col_len[j as usize] += 1;
        }
        let slack = |n: &usize| n + 2;
        let row_caps: Vec<usize> = row_len.iter().map(slack).collect();
        let col_caps: Vec<usize> = col_len.iter().map(slack).collect();
        f.u_rows = LineStore::new(&row_caps);
        f.u_cols = LineStore::new(&col_caps);
        let mut max_u = T::ZERO;
        for &(i, j, v) in &k.u_trip {
            f.u_rows.push(i as usize, j, v);
            f.u_cols.push(j as usize, i, v);
            max_u = max_u.max(v.abs());
        }
        for &d in &f.diag {
            max_u = max_u.max(d.abs());
        }

        // R1.
        f.build_u_steps();
        f.prepare_hypersparse();

        stats.nnz_l = f.l_value.len();
        stats.nnz_u = f.u_rows.live() + m;
        stats.max_u = max_u.to_f64();
        stats.max_u_fresh = stats.max_u;
        stats.factorizations += 1;
        f.stats = stats;
        f.nnz_factor0 = stats.nnz_l + stats.nnz_u;
        let update_growth = f.refresh_stats(self.opts.growth_limit, 0);
        self.update.reset(m, update_growth);
        f.valid = true;
        debug_assert!(f.check_invariants().is_ok(), "{:?}", f.check_invariants());
        // The reusable pivot sequence (Chapter 5.12), into the buffers of
        // the previous one.
        let sym = self.symbolic.get_or_insert_with(SymbolicLu::default);
        sym.pivot_rows.clone_from(&f.step_row);
        sym.pivot_cols.clone_from(&f.step_col);
        sym.singletons = stats.col_singletons + stats.row_singletons;
        sym.nnz_l = stats.nnz_l;
        sym.nnz_u = stats.nnz_u;
        Ok(())
    }
}

impl<T: Real, U: BasisUpdate<T>> LuFactor<T> for Lu<T, U> {
    fn factorize<C: ColumnSource<T>>(&mut self, cols: &C) -> Result<(), LuError> {
        self.factors.valid = false;
        self.factors.spike_valid = false;
        cols.validate()?;
        self.factors.m = cols.m();

        // L1. Load (into the work arrays of the previous factorization).
        let mut k = Kernel::load(cols, self.opts, core::mem::take(&mut self.work));
        // L2–L4. Triangular phase.
        k.triangular_phase();
        match self.pre_order {
            // L5. Markowitz phase on the bump.
            None => k.markowitz_phase(),
            // L5′. The bump in its COLAMD column order.
            Some(PreOrder::Colamd) => k.preordered_phase(),
        }
        // L7. Finish.
        let (elim, work) = k.into_parts();
        self.work = work;
        self.finish(elim)
    }

    fn refactorize_same_pattern<C: ColumnSource<T>>(&mut self, cols: &C) -> Result<(), LuError> {
        self.refactorize_impl(cols)
    }

    #[inline]
    fn symbolic(&self) -> Option<&SymbolicLu> {
        self.symbolic.as_ref()
    }

    #[inline]
    fn ftran(&mut self, v: &mut SparseVec<T>) {
        self.ftran_kind(v, Kind::Ftran);
    }

    #[inline]
    fn btran(&mut self, v: &mut SparseVec<T>) {
        self.btran_impl(v);
    }

    #[inline]
    fn ftran_for_update(&mut self, v: &mut SparseVec<T>) {
        self.ftran_kind(v, Kind::FtranUpdate);
    }

    #[inline]
    fn update(&mut self, r: usize, alpha_r: T) -> Result<UpdateOutcome, LuError> {
        self.update
            .update(&mut self.factors, &self.opts, r, alpha_r)
    }

    #[inline]
    fn m(&self) -> usize {
        self.factors.m
    }

    #[inline]
    fn is_valid(&self) -> bool {
        self.factors.valid
    }

    #[inline]
    fn stats(&self) -> &LuStats {
        &self.factors.stats
    }

    #[inline]
    fn update_stats(&self) -> &UpdateStats {
        self.update.stats()
    }

    #[inline]
    fn options(&self) -> &LuOptions {
        &self.opts
    }

    fn set_options(&mut self, opts: LuOptions) {
        debug_assert!(opts.is_valid(), "{opts:?}");
        self.opts = opts;
    }

    fn check_invariants(&self) -> Result<(), SparseError> {
        self.factors.check_invariants()
    }
}

/// The triangular factors of a fresh factorization `P B Q = L U`
/// (Chapter 5.3, "Reading the factors"), copied out in the numbering of
/// the steps `s = 0..m` by [`Lu::triangular_factors`].
///
/// `(P B Q)[s, t] = b_{p_s q_t}` with `p_s = row_perm.fwd[s]` and `q_t =
/// col_perm.fwd[t]`; `L U` equals it up to the rounding of the elimination
/// and the entries it dropped as negligible (invariant (T2)). Invariants
/// (T1) are checked by [`TriangularFactors::check_invariants`].
/// `#[non_exhaustive]`: the row etas of the Forrest–Tomlin update may
/// become a further field.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct TriangularFactors<T: Real = f64> {
    /// `fwd[s] = p_s`: the row of `B` pivoted at step `s` (row `s` of
    /// `P B` is row `p_s` of `B`).
    pub row_perm: Perm,
    /// `fwd[s] = q_s`: the position (column of `B`) pivoted at step `s`
    /// (column `s` of `B Q` is column `q_s` of `B`).
    pub col_perm: Perm,
    /// The strictly lower part of `L` (`m × m`, rows sorted):
    /// `l[s', s] = l_{p_{s'} s}`, `s' > s`. The unit diagonal is implicit
    /// and not stored.
    pub l: CscMatrix<T>,
    /// `U` (`m × m`, rows sorted), diagonal included and nonzero:
    /// `u[s, s'] = u_{p_s q_{s'}}`, `s ≤ s'`; the diagonal is the last
    /// entry of each column.
    pub u: CscMatrix<T>,
}

impl<T: Real> TriangularFactors<T> {
    /// The order `m`.
    #[inline]
    pub fn order(&self) -> usize {
        self.row_perm.len()
    }

    /// Checks invariants (T1): two permutations of `0..m`, `l` and `u` of
    /// order `m` and valid [`CscMatrix`] values (sorted rows, no explicit
    /// zeros), `l` strictly lower triangular, `u` upper triangular with
    /// every diagonal entry present.
    pub fn check_invariants(&self) -> Result<(), SparseError> {
        let m = self.order();
        self.row_perm.check_invariants()?;
        self.col_perm.check_invariants()?;
        for (what, found) in [
            ("column permutation length", self.col_perm.len()),
            ("rows of L", self.l.n_rows),
            ("columns of L", self.l.n_cols()),
            ("rows of U", self.u.n_rows),
            ("columns of U", self.u.n_cols()),
        ] {
            if found != m {
                return Err(SparseError::Dimension {
                    what,
                    expected: m,
                    found,
                });
            }
        }
        self.l.check_invariants()?;
        self.u.check_invariants()?;
        for s in 0..m {
            let (rows, _) = self.l.col(Col::from_usize(s));
            if rows.first().is_some_and(|&i| (i as usize) <= s) {
                return Err(SparseError::Malformed(format!(
                    "(T1): L has an entry on or above the diagonal in column {s}"
                )));
            }
            let (rows, _) = self.u.col(Col::from_usize(s));
            if rows.last().map(|&i| i as usize) != Some(s) {
                return Err(SparseError::Malformed(format!(
                    "(T1): U column {s} has an entry below the diagonal or no diagonal"
                )));
            }
        }
        Ok(())
    }
}

/// Steps X2–X3: an `m × m` CSC from rows `s = 0, 1, …` given as `(column,
/// value)` pairs, by a counting sort (two passes); the rows of each column
/// come out increasing. Exact zeros are skipped (C4).
fn csc_by_rows<T: Real, R, I>(m: usize, rows: R) -> CscMatrix<T>
where
    R: Iterator<Item = I> + Clone,
    I: Iterator<Item = (usize, T)>,
{
    let mut col_ptr = vec![0_usize; m + 1];
    for row in rows.clone() {
        for (c, v) in row {
            if !is_exact_zero(v) {
                col_ptr[c + 1] += 1;
            }
        }
    }
    for c in 0..m {
        col_ptr[c + 1] += col_ptr[c];
    }
    let nnz = col_ptr[m];
    let mut row_idx = vec![0_u32; nnz];
    let mut val = vec![T::ZERO; nnz];
    let mut next = col_ptr.clone();
    for (s, row) in rows.enumerate() {
        for (c, v) in row {
            if !is_exact_zero(v) {
                row_idx[next[c]] = idx32(s);
                val[next[c]] = v;
                next[c] += 1;
            }
        }
    }
    let a = CscMatrix {
        n_rows: m,
        col_ptr,
        row_idx,
        val,
    };
    debug_assert_eq!(a.check_invariants(), Ok(()));
    a
}

impl<T: Real> Factors<T> {
    /// Step L7, continued: the structures of the hypersparse solves
    /// (Chapter 5.4) — the map from rows to `L` etas, `L` by rows, the work
    /// arrays and an empty spike. (The row etas are emptied by the update
    /// policy, [`BasisUpdate::reset`].)
    fn prepare_hypersparse(&mut self) {
        let m = self.m;
        self.l_eta_of_row.clear();
        self.l_eta_of_row.resize(m, NO_ETA);
        let mut row_len = vec![0_usize; m + 1];
        for (e, &p) in self.l_pivot.iter().enumerate() {
            self.l_eta_of_row[p as usize] = idx32(e);
            for &i in &self.l_index[self.l_start[e]..self.l_start[e + 1]] {
                row_len[i as usize + 1] += 1;
            }
        }
        for i in 0..m {
            row_len[i + 1] += row_len[i];
        }
        let nnz = self.l_index.len();
        self.lt_pivot.clear();
        self.lt_pivot.resize(nnz, 0);
        self.lt_value.clear();
        self.lt_value.resize(nnz, T::ZERO);
        let mut next = row_len.clone();
        for (e, &p) in self.l_pivot.iter().enumerate() {
            let r = self.l_start[e]..self.l_start[e + 1];
            for (&i, &l) in self.l_index[r.clone()].iter().zip(&self.l_value[r]) {
                let at = next[i as usize];
                self.lt_pivot[at] = p;
                self.lt_value[at] = l;
                next[i as usize] += 1;
            }
        }
        self.lt_start = row_len;
        self.ws.resize(m);
        self.ws.queued.clear();
        if self.spike.len() == m {
            for &i in &self.spike_idx {
                self.spike[i as usize] = T::ZERO;
            }
        } else {
            self.spike = vec![T::ZERO; m];
        }
        self.spike_idx.clear();
    }

    /// Recomputes the derived statistics (fill-in, growth) with `nnz_eta`
    /// row-eta multipliers, and returns the growth added by the updates,
    /// `max_u / max(max_basis, max_u_fresh)` (`1` without a reference).
    pub(crate) fn refresh_stats(&mut self, growth_limit: f64, nnz_eta: usize) -> f64 {
        let s = &mut self.stats;
        s.nnz_u = self.u_rows.live() + self.m;
        s.fill_in = (s.nnz_l + s.nnz_u + nnz_eta).saturating_sub(s.nnz_basis);
        s.growth = if lt(0.0, s.max_basis) {
            s.max_u / s.max_basis
        } else {
            1.0
        };
        s.growth_exceeded = lt(growth_limit, s.growth);
        let reference = s.max_basis.max(s.max_u_fresh);
        if lt(0.0, reference) {
            s.max_u / reference
        } else {
            1.0
        }
    }

    /// The record (R3) of step `s` from the reference arrays.
    fn u_step_of(&self, s: usize) -> UStep<T> {
        let (p, q) = (self.step_row[s], self.step_col[s]);
        if p == VACANT {
            return UStep {
                p,
                q,
                diag: T::ZERO,
                start: 0,
                end: 0,
            };
        }
        let (start, end) = self.u_cols.extent(q as usize);
        UStep {
            p,
            q,
            diag: self.diag[p as usize],
            start,
            end,
        }
    }

    /// Step R1 (and the refresh after a compaction in R2): every record
    /// from the reference arrays.
    pub(crate) fn build_u_steps(&mut self) {
        let steps: Vec<UStep<T>> = (0..self.step_row.len())
            .map(|s| self.u_step_of(s))
            .collect();
        self.u_steps = steps;
        self.u_steps_compactions = self.u_cols.compactions();
    }

    /// Step R2, one record: refresh the extent of column `q`'s record.
    pub(crate) fn refresh_u_step(&mut self, q: usize) {
        let s = self.col_step[q];
        let (start, end) = self.u_cols.extent(q);
        let rec = &mut self.u_steps[s];
        debug_assert_eq!(rec.q as usize, q);
        rec.start = start;
        rec.end = end;
    }

    /// Invariant (R3).
    pub(crate) fn check_u_steps(&self) -> Result<(), SparseError> {
        if self.u_steps.len() != self.step_row.len() {
            return Err(SparseError::Malformed("(R3): one record per step".into()));
        }
        for (s, rec) in self.u_steps.iter().enumerate() {
            let want = self.u_step_of(s);
            let same = rec.p == want.p
                && (want.p == VACANT
                    || (rec.q == want.q
                        && approx_eq(rec.diag, want.diag, T::ZERO)
                        && rec.start == want.start
                        && rec.end == want.end));
            if !same {
                return Err(SparseError::Malformed(format!(
                    "(R3): record of step {s} is stale"
                )));
            }
        }
        Ok(())
    }

    /// Checks invariants (F1)–(F3) of a valid factor (and of its updates).
    pub(crate) fn check_invariants(&self) -> Result<(), SparseError> {
        let bad = |msg: String| Err(SparseError::Malformed(msg));
        if !self.valid {
            return bad("factor is not valid".into());
        }
        let m = self.m;
        // (F1)
        if self.step_row.len() != self.step_col.len() {
            return bad("step arrays differ in length".into());
        }
        let mut steps = 0;
        for s in 0..self.step_row.len() {
            let (p, q) = (self.step_row[s], self.step_col[s]);
            if p == VACANT && q == VACANT {
                continue;
            }
            steps += 1;
            let (p, q) = (p as usize, q as usize);
            if p >= m || q >= m || self.row_step[p] != s || self.col_step[q] != s {
                return bad(format!("step {s} inconsistent with the inverse maps"));
            }
        }
        if steps != m {
            return bad(format!("{steps} steps for m = {m}"));
        }
        // (F2), in the step order of the last factorization.
        for e in 0..self.l_pivot.len() {
            let sp = self.l_row_step[self.l_pivot[e] as usize];
            for &i in &self.l_index[self.l_start[e]..self.l_start[e + 1]] {
                if self.l_row_step[i as usize] <= sp {
                    return bad(format!("L eta {e} touches row {i} pivoted earlier"));
                }
            }
        }
        // (F3)
        let mut n_row = 0;
        for i in 0..m {
            if is_exact_zero(self.diag[i]) {
                return bad(format!("zero diagonal at row {i}"));
            }
            let (idx, val) = self.u_rows.line(i);
            n_row += idx.len();
            for (&j, &v) in idx.iter().zip(val) {
                if self.col_step[j as usize] <= self.row_step[i] {
                    return bad(format!("U entry ({i}, {j}) below the diagonal"));
                }
                match self.u_cols.get(j as usize, idx32(i)) {
                    Some(w) if approx_eq(v, w, T::ZERO) => {}
                    _ => return bad(format!("U copies disagree at ({i}, {j})")),
                }
            }
        }
        if n_row != self.u_cols.live() {
            return bad("U row and column copies differ in size".into());
        }
        self.check_u_steps()
    }
}

/// Tests of task SX13: the triangular phase on the windows against the
/// file-based phase of before.
#[cfg(test)]
impl<T: Real, U: BasisUpdate<T>> Lu<T, U> {
    /// [`LuFactor::factorize`] with the triangular phase of before task
    /// SX13: step L4′ on the whole of `B`, then steps L2–L4 on the files.
    pub(crate) fn factorize_reference<C: ColumnSource<T>>(
        &mut self,
        cols: &C,
    ) -> Result<(), LuError> {
        self.factors.valid = false;
        self.factors.spike_valid = false;
        cols.validate()?;
        self.factors.m = cols.m();
        let mut k = Kernel::load(cols, self.opts, LuWork::default());
        k.load_files();
        k.triangular_phase_files();
        match self.pre_order {
            None => k.markowitz_phase(),
            Some(PreOrder::Colamd) => k.preordered_phase(),
        }
        let (elim, _) = k.into_parts();
        self.finish(elim)
    }
}

/// The state of the elimination right after the triangular phase — the
/// files (every line in order, values as bits), the count lists (every
/// bucket in order), the `tiny` flags, the dead columns and the steps —
/// with the new phase (`.0`) and with the phase of before (`.1`).
#[cfg(test)]
pub(crate) fn triangular_snapshots<T: Real, C: ColumnSource<T>>(
    basis: &C,
    opts: LuOptions,
) -> (Vec<u64>, Vec<u64>) {
    let snap = |k: &Kernel<T>| {
        let mut out: Vec<u64> = Vec::new();
        for j in 0..k.m {
            let (idx, val) = k.cols.line(j);
            out.push(idx.len() as u64);
            out.extend(idx.iter().map(|&i| u64::from(i)));
            out.extend(val.iter().map(|v| v.to_f64().to_bits()));
        }
        for i in 0..k.m {
            let idx = k.rows.indices(i);
            out.push(idx.len() as u64);
            out.extend(idx.iter().map(|&j| u64::from(j)));
        }
        for lists in [&k.col_lists, &k.row_lists] {
            for c in 0..=k.m {
                out.push(u64::MAX);
                let mut e = lists.first(c);
                while let Some(x) = e {
                    out.push(x as u64);
                    e = lists.next(x);
                }
            }
        }
        out.extend(k.tiny.iter().map(|&t| u64::from(t)));
        out.extend(k.dead.iter().map(|&j| j as u64));
        out.extend(k.step_row.iter().map(|&p| u64::from(p)));
        out.extend(k.step_col.iter().map(|&q| u64::from(q)));
        out.extend(k.l_index.iter().map(|&i| u64::from(i)));
        out.extend(k.l_value.iter().map(|v| v.to_f64().to_bits()));
        out.extend(
            k.u_trip
                .iter()
                .map(|&(i, j, _)| (u64::from(i) << 32) | u64::from(j)),
        );
        out.extend(k.u_trip.iter().map(|&(_, _, v)| v.to_f64().to_bits()));
        out.extend([k.col_singletons, k.row_singletons].map(|n| n as u64));
        out
    };
    let mut new = Kernel::load(basis, opts, LuWork::default());
    new.triangular_phase();
    let mut old = Kernel::load(basis, opts, LuWork::default());
    old.load_files();
    old.triangular_phase_files();
    (snap(&new), snap(&old))
}

/// How the elimination runs in the tests of task LU2: with Algorithm G
/// and the gathered `U` row (`Auto`, what production always runs) or with
/// a pass over the column for every `γ_j` and the single loop of removals
/// of before (`Reference`); the two must give the same factors.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scan {
    /// Algorithm G.
    Auto,
    /// The passes and the single removal loop of before task LU2.
    Reference,
}

#[cfg(test)]
thread_local! {
    static SCAN: core::cell::Cell<Scan> = const { core::cell::Cell::new(Scan::Auto) };
}

/// `true` iff this thread runs the reference of the tests of task LU2:
/// always `false` outside the tests.
#[inline]
fn reference_scan() -> bool {
    #[cfg(test)]
    {
        SCAN.with(core::cell::Cell::get) == Scan::Reference
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Runs `f` with the scan mode `mode` on this thread (tests of task LU2).
#[cfg(test)]
pub(crate) fn with_scan<R>(mode: Scan, f: impl FnOnce() -> R) -> R {
    let old = SCAN.with(|c| c.replace(mode));
    let r = f();
    SCAN.with(|c| c.set(old));
    r
}

/// The work arrays of Algorithm L that outlive a factorization (section
/// "Work arrays kept between factorizations"): every one is reset by
/// [`Kernel::load`] to the state of a fresh allocation.
struct LuWork<T: Real> {
    /// `B` and the windows of `S` (steps L1–L4).
    win: Windows<T>,
    /// Capacities of the lines of the files (step L4′).
    caps: Vec<usize>,
    col_tau: Vec<T>,
    col_eps: Vec<T>,
    cols: LineStore<T>,
    rows: LineStore<T>,
    col_lists: CountLists,
    row_lists: CountLists,
    wmap: Vec<usize>,
    lmap: Vec<usize>,
    tiny: Vec<bool>,
    tw: Vec<usize>,
    cancelled: Vec<(usize, u32)>,
    lcol: Vec<(u32, T)>,
    urow: Vec<(u32, T)>,
    gmax: Vec<T>,
    gmax_ok: Vec<bool>,
    /// Algorithm K: rows, columns, row positions, row map, pivots, array.
    d_rows: Vec<usize>,
    d_cols: Vec<usize>,
    d_perm: Vec<usize>,
    d_loc: Vec<usize>,
    d_piv: Vec<usize>,
    dense: Vec<T>,
}

impl<T: Real> Default for LuWork<T> {
    fn default() -> Self {
        Self {
            win: Windows::default(),
            caps: Vec::new(),
            col_tau: Vec::new(),
            col_eps: Vec::new(),
            cols: LineStore::default(),
            rows: LineStore::default(),
            col_lists: CountLists::default(),
            row_lists: CountLists::default(),
            wmap: Vec::new(),
            lmap: Vec::new(),
            tiny: Vec::new(),
            tw: Vec::new(),
            cancelled: Vec::new(),
            lcol: Vec::new(),
            urow: Vec::new(),
            gmax: Vec::new(),
            gmax_ok: Vec::new(),
            d_rows: Vec::new(),
            d_cols: Vec::new(),
            d_perm: Vec::new(),
            d_loc: Vec::new(),
            d_piv: Vec::new(),
            dense: Vec::new(),
        }
    }
}

/// A clone starts with an empty workspace: it holds no state of the
/// factors, only room.
impl<T: Real> Clone for LuWork<T> {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl<T: Real> core::fmt::Debug for LuWork<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("LuWork").finish_non_exhaustive()
    }
}

/// `B` as a static column-major matrix and the active submatrix `S` of
/// the triangular phase as windows on it (section "The triangular phase on
/// the static matrix").
struct Windows<T: Real> {
    /// Entry `e` of `B` is `(a_row[e], a_col[e], a_val[e])`; column `k`
    /// holds the entries `a_ptr[k] .. a_ptr[k + 1]`, in the order of the
    /// source.
    a_ptr: Vec<usize>,
    a_row: Vec<u32>,
    a_col: Vec<u32>,
    a_val: Vec<T>,
    /// Row `i` owns the segment `r_ptr[i] .. r_ptr[i + 1]` of `r_ord`.
    r_ptr: Vec<usize>,
    /// The window of column `k`: `c_ord[a_ptr[k] .. a_ptr[k] + c_len[k]]`
    /// (entry numbers); `c_pos[e]` is the position of `e` in it.
    c_ord: Vec<usize>,
    c_len: Vec<usize>,
    c_pos: Vec<usize>,
    /// The window of row `i`: `r_ord[r_ptr[i] .. r_ptr[i] + r_len[i]]`;
    /// `r_pos[e]` is the position of `e` in it.
    r_ord: Vec<usize>,
    r_len: Vec<usize>,
    r_pos: Vec<usize>,
}

impl<T: Real> Default for Windows<T> {
    fn default() -> Self {
        Self {
            a_ptr: Vec::new(),
            a_row: Vec::new(),
            a_col: Vec::new(),
            a_val: Vec::new(),
            r_ptr: Vec::new(),
            c_ord: Vec::new(),
            c_len: Vec::new(),
            c_pos: Vec::new(),
            r_ord: Vec::new(),
            r_len: Vec::new(),
            r_pos: Vec::new(),
        }
    }
}

impl<T: Real> Windows<T> {
    /// Step L1: copies `B` and opens every window on its whole line — the
    /// columns in the order of the source, the rows in the order of the
    /// columns — reusing the arrays.
    fn load<C: ColumnSource<T>>(&mut self, basis: &C) {
        let m = basis.m();
        self.a_ptr.clear();
        self.a_row.clear();
        self.a_col.clear();
        self.a_val.clear();
        self.r_len.clear();
        self.r_len.resize(m, 0);
        self.a_ptr.push(0);
        for k in 0..m {
            let k32 = idx32(k);
            basis.for_each_entry(k, |i, v| {
                self.a_row.push(i);
                self.a_col.push(k32);
                self.a_val.push(v);
                self.r_len[i as usize] += 1;
            });
            self.a_ptr.push(self.a_row.len());
        }
        let nnz = self.a_row.len();
        self.c_len.clear();
        self.c_len
            .extend(self.a_ptr.windows(2).map(|w| w[1] - w[0]));
        self.c_ord.clear();
        self.c_ord.extend(0..nnz);
        self.c_pos.clear();
        self.c_pos.extend(
            self.a_col
                .iter()
                .enumerate()
                .map(|(e, &k)| e - self.a_ptr[k as usize]),
        );
        // Rows: counting sort of the entries, in the order of the columns.
        self.r_ptr.clear();
        self.r_ptr.push(0);
        let mut s = 0;
        for n in &mut self.r_len {
            s += *n;
            self.r_ptr.push(s);
            *n = 0;
        }
        self.r_ord.clear();
        self.r_ord.resize(nnz, NIL);
        self.r_pos.clear();
        self.r_pos.resize(nnz, NIL);
        for (e, &i) in self.a_row.iter().enumerate() {
            let i = i as usize;
            let r = self.r_len[i];
            self.r_ord[self.r_ptr[i] + r] = e;
            self.r_pos[e] = r;
            self.r_len[i] = r + 1;
        }
        debug_assert!(self.check(), "windows of B");
    }

    /// The entry at position `q` of the window of column `j`.
    #[inline]
    fn col_entry(&self, j: usize, q: usize) -> usize {
        debug_assert!(q < self.c_len[j]);
        self.c_ord[self.a_ptr[j] + q]
    }

    /// The entry at position `r` of the window of row `i`.
    #[inline]
    fn row_entry(&self, i: usize, r: usize) -> usize {
        debug_assert!(r < self.r_len[i]);
        self.r_ord[self.r_ptr[i] + r]
    }

    /// Algorithm W on the window of the column of `e`.
    #[inline]
    fn remove_from_col(&mut self, e: usize) {
        let j = self.a_col[e] as usize;
        let (base, q) = (self.a_ptr[j], self.c_pos[e]);
        debug_assert_eq!(self.c_ord[base + q], e, "c_pos is exact");
        let last = self.c_len[j] - 1;
        let f = self.c_ord[base + last];
        self.c_ord[base + q] = f;
        self.c_pos[f] = q;
        self.c_len[j] = last;
    }

    /// Algorithm W on the window of the row of `e`.
    #[inline]
    fn remove_from_row(&mut self, e: usize) {
        let i = self.a_row[e] as usize;
        let (base, r) = (self.r_ptr[i], self.r_pos[e]);
        debug_assert_eq!(self.r_ord[base + r], e, "r_pos is exact");
        let last = self.r_len[i] - 1;
        let f = self.r_ord[base + last];
        self.r_ord[base + r] = f;
        self.r_pos[f] = r;
        self.r_len[i] = last;
    }

    /// The windows are inside their segments, the positions exact, and a
    /// column and a row window hold the same entries.
    fn check(&self) -> bool {
        let m = self.c_len.len();
        let cols_ok = (0..m).all(|j| {
            self.a_ptr[j] + self.c_len[j] <= self.a_ptr[j + 1]
                && (0..self.c_len[j]).all(|q| {
                    let e = self.col_entry(j, q);
                    self.a_col[e] as usize == j
                        && self.c_pos[e] == q
                        && self.r_pos[e] < self.r_len[self.a_row[e] as usize]
                        && self.row_entry(self.a_row[e] as usize, self.r_pos[e]) == e
                })
        });
        let rows_ok = (0..m).all(|i| {
            self.r_ptr[i] + self.r_len[i] <= self.r_ptr[i + 1]
                && (0..self.r_len[i]).all(|r| {
                    let e = self.row_entry(i, r);
                    self.a_row[e] as usize == i && self.r_pos[e] == r
                })
        });
        let n_c: usize = self.c_len.iter().sum();
        let n_r: usize = self.r_len.iter().sum();
        cols_ok && rows_ok && n_c == n_r
    }
}

/// The active submatrix and the factors under construction (Algorithm L).
struct Kernel<T: Real> {
    m: usize,
    /// `τ_abs`, `u` and `ε_drop` in the scalar type.
    abs_tol: T,
    rel_tol: T,
    drop_tol: T,
    search_limit: usize,
    /// `τ_j` and `ε_j` of every column with `TolScale::Column` (empty with
    /// `TolScale::Absolute`, where they are `abs_tol` and `drop_tol`).
    col_tau: Vec<T>,
    col_eps: Vec<T>,
    /// Column file: line `j` holds `(i, s_ij)`, linked to `rows`
    /// (Chapter 5.2, Algorithm T).
    cols: LineStore<T>,
    /// Row file (pattern only): line `i` holds `(j, ·)`, linked to `cols`.
    rows: LineStore<T>,
    col_lists: CountLists,
    row_lists: CountLists,
    /// Row → relative position in the column being updated, for the
    /// cancelled entries still to remove (`NIL` elsewhere).
    wmap: Vec<usize>,
    /// Row → index in the `L` column of the current pivot (`NIL` elsewhere).
    lmap: Vec<usize>,
    /// Column `j` may still hold a negligible entry of `B` itself
    /// (`|b_ij| ≤ ε_drop`), so its next update scans it whole.
    tiny: Vec<bool>,
    /// Work arrays of step L6 (kept to avoid an allocation per pivot):
    /// twin hints / positions in a column, cancelled entries, the `L`
    /// column and the `U` row of the pivot.
    tw: Vec<usize>,
    cancelled: Vec<(usize, u32)>,
    lcol: Vec<(u32, T)>,
    urow: Vec<(u32, T)>,
    /// Algorithm G: the cached column maxima `g_j` and their flags `ok_j`
    /// (sized and cleared by step L4′).
    gmax: Vec<T>,
    gmax_ok: Vec<bool>,
    /// `B` and the windows of `S` in the triangular phase (steps L1–L4).
    win: Windows<T>,
    /// Capacities of the lines of the files (step L4′).
    caps: Vec<usize>,
    /// `δ` of step L5″ and `nnz(S)` in the files (from step L4′ on).
    dense_tail_density: f64,
    /// `n_min` of the gate of step L5″, and whether the gate has refused
    /// (it then refuses for the rest of the bump).
    dense_tail_min_order: usize,
    dense_closed: bool,
    active_nnz: usize,
    /// Work arrays of Algorithm K (see [`LuWork`]).
    d_rows: Vec<usize>,
    d_cols: Vec<usize>,
    d_perm: Vec<usize>,
    d_loc: Vec<usize>,
    d_piv: Vec<usize>,
    dense: Vec<T>,
    nnz_basis: usize,
    max_basis: T,
    step_row: Vec<u32>,
    step_col: Vec<u32>,
    diag: Vec<T>,
    l_start: Vec<usize>,
    l_pivot: Vec<u32>,
    l_index: Vec<u32>,
    l_value: Vec<T>,
    /// Off-diagonal `U` entries `(i, j, u_ij)` in pivot order.
    u_trip: Vec<(u32, u32, T)>,
    dead: Vec<usize>,
    col_singletons: usize,
    row_singletons: usize,
    markowitz_pivots: usize,
}

/// The output of an elimination — Algorithm L's kernel or Algorithm R of
/// Chapter 5.12 — that step L7 turns into [`Factors`].
pub(crate) struct Elim<T: Real> {
    pub(crate) nnz_basis: usize,
    pub(crate) max_basis: T,
    pub(crate) col_singletons: usize,
    pub(crate) row_singletons: usize,
    pub(crate) markowitz_pivots: usize,
    pub(crate) step_row: Vec<u32>,
    pub(crate) step_col: Vec<u32>,
    pub(crate) diag: Vec<T>,
    pub(crate) l_start: Vec<usize>,
    pub(crate) l_pivot: Vec<u32>,
    pub(crate) l_index: Vec<u32>,
    pub(crate) l_value: Vec<T>,
    /// Off-diagonal `U` entries `(i, j, u_ij)`.
    pub(crate) u_trip: Vec<(u32, u32, T)>,
    pub(crate) dead: Vec<usize>,
}

/// A candidate pivot of Algorithm M.
#[derive(Clone, Copy)]
struct Candidate<T: Real> {
    i: usize,
    j: usize,
    merit: usize,
    ratio: T,
}

impl<T: Real> Candidate<T> {
    /// Smaller merit wins; ties go to the larger ratio `|s_ij| / γ_j`.
    fn beats(&self, other: Option<&Candidate<T>>) -> bool {
        other.is_none_or(|o| {
            self.merit < o.merit || (self.merit == o.merit && lt(o.ratio, self.ratio))
        })
    }
}

impl<T: Real> Kernel<T> {
    /// Step L1. The files of `S` stay empty until step L4′
    /// ([`Kernel::load_files`]).
    #[allow(clippy::too_many_lines)] // one move per work array
    fn load<C: ColumnSource<T>>(basis: &C, opts: LuOptions, work: LuWork<T>) -> Self {
        let m = basis.m();
        let abs_tol = T::from_f64(opts.abs_pivot_tol);
        let drop_tol = T::from_f64(opts.drop_tol);
        let LuWork {
            mut win,
            caps,
            mut col_tau,
            mut col_eps,
            cols,
            rows,
            mut col_lists,
            mut row_lists,
            mut wmap,
            mut lmap,
            mut tiny,
            mut tw,
            mut cancelled,
            mut lcol,
            mut urow,
            gmax,
            gmax_ok,
            d_rows,
            d_cols,
            d_perm,
            d_loc,
            d_piv,
            dense,
        } = work;
        win.load(basis);
        // τ_j and ε_j from β_j (TolScale::Column only).
        col_tau.clear();
        col_eps.clear();
        if opts.tol_scale == TolScale::Column {
            for w in win.a_ptr.windows(2) {
                let beta = win.a_val[w[0]..w[1]]
                    .iter()
                    .fold(T::ZERO, |g, &v| g.max(v.abs()));
                col_tau.push(abs_tol * beta);
                col_eps.push(drop_tol * beta);
            }
        }
        let mut max_basis = T::ZERO;
        tiny.clear();
        tiny.resize(m, false);
        for (k, tiny_k) in tiny.iter_mut().enumerate() {
            let eps_k = col_eps.get(k).copied().unwrap_or(drop_tol);
            for &v in &win.a_val[win.a_ptr[k]..win.a_ptr[k + 1]] {
                *tiny_k |= is_zero(v, eps_k);
                max_basis = max_basis.max(v.abs());
            }
        }
        col_lists.reset(m, m);
        row_lists.reset(m, m);
        for (j, &n) in win.c_len.iter().enumerate() {
            col_lists.insert(j, n);
        }
        for (i, &n) in win.r_len.iter().enumerate() {
            row_lists.insert(i, n);
        }
        for v in [&mut wmap, &mut lmap] {
            v.clear();
            v.resize(m, NIL);
        }
        tw.clear();
        cancelled.clear();
        lcol.clear();
        urow.clear();
        Self {
            m,
            abs_tol,
            rel_tol: T::from_f64(opts.rel_pivot_tol),
            drop_tol,
            search_limit: opts.search_limit,
            col_tau,
            col_eps,
            nnz_basis: win.a_row.len(),
            cols,
            rows,
            col_lists,
            row_lists,
            wmap,
            lmap,
            tiny,
            tw,
            cancelled,
            lcol,
            urow,
            gmax,
            gmax_ok,
            win,
            caps,
            dense_tail_density: opts.dense_tail_density,
            dense_tail_min_order: opts.dense_tail_min_order,
            dense_closed: false,
            active_nnz: 0,
            d_rows,
            d_cols,
            d_perm,
            d_loc,
            d_piv,
            dense,
            max_basis,
            step_row: Vec::with_capacity(m),
            step_col: Vec::with_capacity(m),
            diag: vec![T::ZERO; m],
            l_start: vec![0],
            l_pivot: Vec::new(),
            l_index: Vec::new(),
            l_value: Vec::new(),
            u_trip: Vec::new(),
            dead: Vec::new(),
            col_singletons: 0,
            row_singletons: 0,
            markowitz_pivots: 0,
        }
    }

    /// Step L4′: the files of `S` from the windows, every line in the
    /// order of its window and every hint exact (Algorithm T), into the
    /// arrays of the previous factorization.
    fn load_files(&mut self) {
        let w = &self.win;
        self.caps.clear();
        self.caps.extend(w.c_len.iter().map(|&n| n + 4));
        self.cols.reset_linked(&self.caps, true);
        self.caps.clear();
        self.caps.extend(w.r_len.iter().map(|&n| n + 4));
        self.rows.reset_linked(&self.caps, false);
        for j in 0..self.m {
            for q in 0..w.c_len[j] {
                let e = w.col_entry(j, q);
                self.cols.push_linked(j, w.a_row[e], w.a_val[e], w.r_pos[e]);
            }
        }
        for i in 0..self.m {
            for r in 0..w.r_len[i] {
                let e = w.row_entry(i, r);
                self.rows.push_linked(i, w.a_col[e], T::ZERO, w.c_pos[e]);
            }
        }
        self.active_nnz = w.c_len.iter().sum();
        debug_assert_eq!(check_links(&self.cols, &self.rows, true), Ok(()));
        // Algorithm G: no maximum is known yet.
        self.gmax.clear();
        self.gmax.resize(self.m, T::ZERO);
        self.gmax_ok.clear();
        self.gmax_ok.resize(self.m, false);
    }

    /// The output fields, moved (step L7 reads nothing else), and the
    /// work arrays, for the next factorization.
    fn into_parts(self) -> (Elim<T>, LuWork<T>) {
        let work = LuWork {
            win: self.win,
            caps: self.caps,
            col_tau: self.col_tau,
            col_eps: self.col_eps,
            cols: self.cols,
            rows: self.rows,
            col_lists: self.col_lists,
            row_lists: self.row_lists,
            wmap: self.wmap,
            lmap: self.lmap,
            tiny: self.tiny,
            tw: self.tw,
            cancelled: self.cancelled,
            lcol: self.lcol,
            urow: self.urow,
            gmax: self.gmax,
            gmax_ok: self.gmax_ok,
            d_rows: self.d_rows,
            d_cols: self.d_cols,
            d_perm: self.d_perm,
            d_loc: self.d_loc,
            d_piv: self.d_piv,
            dense: self.dense,
        };
        let elim = Elim {
            nnz_basis: self.nnz_basis,
            max_basis: self.max_basis,
            col_singletons: self.col_singletons,
            row_singletons: self.row_singletons,
            markowitz_pivots: self.markowitz_pivots,
            step_row: self.step_row,
            step_col: self.step_col,
            diag: self.diag,
            l_start: self.l_start,
            l_pivot: self.l_pivot,
            l_index: self.l_index,
            l_value: self.l_value,
            u_trip: self.u_trip,
            dead: self.dead,
        };
        (elim, work)
    }

    /// Step L5′: the bump in the COLAMD order of its columns, each column
    /// pivoted on its acceptable entry of least row count (ties: larger
    /// magnitude, then the first in the column).
    fn preordered_phase(&mut self) {
        self.kill_empty_columns();
        for c in self.bump_order() {
            self.kill_empty_columns();
            if !self.col_lists.contains(c) {
                continue;
            }
            let gamma = self.col_max(c);
            if !self.above_tau(c, gamma) {
                self.kill(c);
                continue;
            }
            let u = self.rel_tol;
            let mut best: Option<(usize, usize, T)> = None;
            let (idx, val) = self.cols.line(c);
            for (&i, &v) in idx.iter().zip(val) {
                let (i, a) = (i as usize, v.abs());
                if !self.above_tau(c, v) || lt(a, u * gamma) {
                    continue;
                }
                let r = self.rows.len(i);
                if best.is_none_or(|(_, rb, ab)| r < rb || (r == rb && lt(ab, a))) {
                    best = Some((i, r, a));
                }
            }
            let (i, _, _) = best.expect("the largest entry is acceptable");
            self.pivot(i, c);
            self.markowitz_pivots += 1;
        }
        self.kill_empty_columns();
        debug_assert_eq!(
            self.col_lists.size(),
            0,
            "every bump column is pivoted or dead"
        );
    }

    /// Step L5′, first part: the COLAMD order (Chapter 5.10, Algorithm C)
    /// of the active columns, on the pattern of the active submatrix.
    fn bump_order(&self) -> Vec<usize> {
        let mut row_of = vec![NIL; self.m];
        let mut n_rows = 0;
        for (i, r) in row_of.iter_mut().enumerate() {
            if self.row_lists.contains(i) {
                *r = n_rows;
                n_rows += 1;
            }
        }
        let active: Vec<usize> = (0..self.m)
            .filter(|&j| self.col_lists.contains(j))
            .collect();
        let mut col_ptr = Vec::with_capacity(active.len() + 1);
        let mut row_idx = Vec::new();
        col_ptr.push(0);
        for &j in &active {
            let start = row_idx.len();
            row_idx.extend(
                self.cols
                    .indices(j)
                    .iter()
                    .map(|&i| idx32(row_of[i as usize])),
            );
            row_idx[start..].sort_unstable();
            col_ptr.push(row_idx.len());
        }
        let pattern = Pattern {
            n_rows,
            col_ptr,
            row_idx,
        };
        debug_assert_eq!(pattern.check_invariants(), Ok(()));
        let perm = Colamd::default()
            .order(&pattern, OrderingTarget::Columns)
            .expect("a valid pattern");
        perm.fwd.iter().map(|&k| active[k as usize]).collect()
    }

    /// `|v| > τ_j` for an entry (or the maximum) of column `j`.
    #[inline]
    fn above_tau(&self, j: usize, v: T) -> bool {
        let tau = if self.col_tau.is_empty() {
            self.abs_tol
        } else {
            self.col_tau[j]
        };
        lt(tau, v.abs())
    }

    /// `ε_j`, the drop tolerance of column `j`.
    #[inline]
    fn eps(&self, j: usize) -> T {
        if self.col_eps.is_empty() {
            self.drop_tol
        } else {
            self.col_eps[j]
        }
    }

    /// `s_ij` for the entry at position `r` of row `i` (through its link).
    #[inline]
    fn value_in_row(&self, i: usize, r: usize) -> T {
        let j = self.rows.index_at(i, r) as usize;
        let q = self
            .cols
            .find(j, idx32(i), self.rows.link(i, r))
            .expect("row and column files agree");
        self.cols.value_at(j, q)
    }

    /// The position in the row file of the twin of the entry at position
    /// `q` of column `j` (Algorithm T: its hint, else a search).
    #[inline]
    fn row_twin(&self, j: usize, q: usize) -> (usize, usize) {
        let i = self.cols.index_at(j, q) as usize;
        let r = self
            .rows
            .find(i, idx32(j), self.cols.link(j, q))
            .expect("row and column files agree");
        (i, r)
    }

    /// Removes the dead column `j` from the active submatrix.
    fn kill(&mut self, j: usize) {
        // Its entries leave the row file one by one (Algorithm T; removals
        // from the rows leave column j unchanged), then the column is
        // cleared as a whole.
        self.active_nnz -= self.cols.len(j);
        for q in 0..self.cols.len(j) {
            let (i, r) = self.row_twin(j, q);
            remove_linked(&mut self.rows, &mut self.cols, i, r);
            self.row_lists.set(i, self.rows.len(i));
        }
        self.cols.clear(j);
        self.gmax_ok[j] = false;
        self.col_lists.remove(j);
        self.dead.push(j);
    }

    /// Step L2.
    fn kill_empty_columns(&mut self) {
        while let Some(j) = self.col_lists.first(0) {
            self.kill(j);
        }
    }

    /// Steps L2–L4 on the windows (Algorithm W), then step L4′.
    fn triangular_phase(&mut self) {
        loop {
            // L2. Empty columns.
            while let Some(j) = self.col_lists.first(0) {
                self.window_kill(j);
            }
            // L3. Column singleton.
            if let Some(j) = self.col_lists.first(1) {
                let e = self.win.col_entry(j, 0);
                let (i, v) = (self.win.a_row[e] as usize, self.win.a_val[e]);
                if self.above_tau(j, v) {
                    self.window_pivot(i, j, e);
                    self.col_singletons += 1;
                } else {
                    self.window_kill(j);
                }
                continue;
            }
            // L4. Row singleton with a pivot above τ_j.
            let mut found = None;
            let mut next = self.row_lists.first(1);
            while let Some(i) = next {
                let e = self.win.row_entry(i, 0);
                let j = self.win.a_col[e] as usize;
                if self.above_tau(j, self.win.a_val[e]) {
                    found = Some((i, j, e));
                    break;
                }
                next = self.row_lists.next(i);
            }
            let Some((i, j, e)) = found else {
                debug_assert!(self.win.check(), "windows after the triangular phase");
                // L4′. The bump goes to the files.
                self.load_files();
                return;
            };
            self.window_pivot(i, j, e);
            self.row_singletons += 1;
        }
    }

    /// Removes the dead column `j` from the windows (as [`Kernel::kill`]
    /// does from the files).
    fn window_kill(&mut self, j: usize) {
        for q in 0..self.win.c_len[j] {
            let e = self.win.col_entry(j, q);
            self.win.remove_from_row(e);
            let i = self.win.a_row[e] as usize;
            self.row_lists.set(i, self.win.r_len[i]);
        }
        self.win.c_len[j] = 0;
        self.col_lists.remove(j);
        self.dead.push(j);
    }

    /// Step L6 for a singleton pivot on the entry `e = (p, c)` of the
    /// windows: the removals of [`Kernel::pivot`] in the same order, by
    /// Algorithm W; the `L` column or the `U` row is empty, so `S` is not
    /// updated.
    fn window_pivot(&mut self, p: usize, c: usize, e: usize) {
        let piv = self.win.a_val[e];
        let mut lcol = core::mem::take(&mut self.lcol);
        let mut urow = core::mem::take(&mut self.urow);
        lcol.clear();
        urow.clear();
        // L column, in the order of the window of c; its entries leave
        // their rows (the window of c does not change meanwhile), then the
        // pivot leaves row p, and column c is closed.
        for q in 0..self.win.c_len[c] {
            let f = self.win.col_entry(c, q);
            if f != e {
                lcol.push((self.win.a_row[f], self.win.a_val[f] / piv));
                self.win.remove_from_row(f);
            }
        }
        self.win.c_len[c] = 0;
        self.col_lists.remove(c);
        self.win.remove_from_row(e);
        // U row, in the order of the window of p; its entries leave their
        // columns, and row p is closed.
        for r in 0..self.win.r_len[p] {
            let f = self.win.row_entry(p, r);
            self.win.remove_from_col(f);
            urow.push((self.win.a_col[f], self.win.a_val[f]));
        }
        self.win.r_len[p] = 0;
        self.row_lists.remove(p);
        debug_assert!(
            lcol.is_empty() || urow.is_empty(),
            "a singleton pivot updates nothing"
        );
        for &(i, _) in &lcol {
            let i = i as usize;
            self.row_lists.set(i, self.win.r_len[i]);
        }
        for &(j, _) in &urow {
            let j = j as usize;
            self.col_lists.set(j, self.win.c_len[j]);
        }
        self.record_step(p, c, piv, &lcol, &urow);
        self.lcol = lcol;
        self.urow = urow;
    }

    /// Steps L2–L4 on the files: the triangular phase before task SX13,
    /// kept as the reference of the tests (it runs after step L4′ on the
    /// whole of `B`).
    #[cfg(test)]
    fn triangular_phase_files(&mut self) {
        loop {
            self.kill_empty_columns();
            // L3. Column singleton.
            if let Some(j) = self.col_lists.first(1) {
                let (idx, val) = self.cols.line(j);
                let (i, v) = (idx[0] as usize, val[0]);
                if self.above_tau(j, v) {
                    self.pivot(i, j);
                    self.col_singletons += 1;
                } else {
                    self.kill(j);
                }
                continue;
            }
            // L4. Row singleton with a pivot above τ_j.
            let mut found = None;
            let mut e = self.row_lists.first(1);
            while let Some(i) = e {
                let j = self.rows.index_at(i, 0) as usize;
                let v = self.value_in_row(i, 0);
                if self.above_tau(j, v) {
                    found = Some((i, j));
                    break;
                }
                e = self.row_lists.next(i);
            }
            let Some((i, j)) = found else {
                debug_assert_eq!(check_links(&self.cols, &self.rows, false), Ok(()));
                return;
            };
            self.pivot(i, j);
            self.row_singletons += 1;
        }
    }

    /// Step L5.
    fn markowitz_phase(&mut self) {
        loop {
            self.kill_empty_columns();
            if self.col_lists.size() == 0 {
                return;
            }
            // L5″. The dense tail.
            if self.dense_due() {
                self.dense_phase();
                return;
            }
            let (best, dead) = self.search();
            let killed = !dead.is_empty();
            for j in dead {
                self.kill(j);
            }
            match best {
                Some(c) => {
                    self.pivot(c.i, c.j);
                    self.markowitz_pivots += 1;
                }
                None if killed => {}
                None => {
                    debug_assert!(
                        false,
                        "Markowitz search found neither pivot nor dead column"
                    );
                    return;
                }
            }
        }
    }

    /// The test of step L5″: `nnz(S) ≥ δ n_r n_c` with a finite `δ`.
    /// and the gate `min(n_r, n_c) ≥ n_min` (task LU3).
    fn dense_due(&mut self) -> bool {
        if !self.dense_tail_density.is_finite() || self.dense_closed {
            return false;
        }
        debug_assert_eq!(
            self.active_nnz,
            (0..self.m).map(|j| self.cols.len(j)).sum::<usize>(),
            "nnz(S) counter"
        );
        let (nr, nc) = (self.row_lists.size(), self.col_lists.size());
        #[allow(clippy::cast_precision_loss)] // counts far below 2^53
        let (nnz, cells) = (self.active_nnz as f64, (nr * nc) as f64);
        if nc == 0 || lt(nnz, self.dense_tail_density * cells) {
            return false;
        }
        // The gate: n_r and n_c only shrink, so a refusal is final.
        if nr.min(nc) < self.dense_tail_min_order {
            self.dense_closed = true;
            return false;
        }
        true
    }

    /// Algorithm K: the rest of the bump by dense Gaussian elimination with
    /// partial pivoting (steps K1–K7 of the module documentation).
    #[allow(clippy::too_many_lines)] // steps K1–K7 in one place
    fn dense_phase(&mut self) {
        // K1. Rows, columns and the dense array (work arrays reused).
        let mut rows = core::mem::take(&mut self.d_rows);
        let mut cols = core::mem::take(&mut self.d_cols);
        let mut perm = core::mem::take(&mut self.d_perm);
        let mut loc = core::mem::take(&mut self.d_loc);
        let mut pivots = core::mem::take(&mut self.d_piv);
        let mut a = core::mem::take(&mut self.dense);
        rows.clear();
        rows.extend((0..self.m).filter(|&i| self.row_lists.contains(i)));
        cols.clear();
        cols.extend((0..self.m).filter(|&j| self.col_lists.contains(j)));
        let (nr, nc) = (rows.len(), cols.len());
        debug_assert!(
            nr.min(nc) >= self.dense_tail_min_order,
            "(K3) the gate passed"
        );
        loc.clear();
        loc.resize(self.m, NIL);
        for (r, &i) in rows.iter().enumerate() {
            loc[i] = r;
        }
        a.clear();
        a.resize(nr * nc, T::ZERO);
        for (c, &j) in cols.iter().enumerate() {
            let (idx, val) = self.cols.line(j);
            for (&i, &v) in idx.iter().zip(val) {
                a[c * nr + loc[i as usize]] = v;
            }
        }
        perm.clear();
        perm.extend(0..nr);
        pivots.clear();
        let mut k = 0;
        // K2.
        for c in 0..nc {
            let j = cols[c];
            // K3. Partial pivoting: the first entry of largest magnitude.
            let mut best = k;
            let mut gamma = T::ZERO;
            for (r, &v) in a[c * nr..(c + 1) * nr].iter().enumerate().skip(k) {
                if lt(gamma, v.abs()) {
                    gamma = v.abs();
                    best = r;
                }
            }
            if k == nr || !self.above_tau(j, gamma) {
                self.dead.push(j);
                continue;
            }
            // K4. Interchange.
            if best != k {
                for col in a.chunks_exact_mut(nr) {
                    col.swap(k, best);
                }
                perm.swap(k, best);
            }
            // K5. Multipliers.
            let d = a[c * nr + k];
            let eps_j = self.eps(j);
            for x in &mut a[c * nr + k + 1..(c + 1) * nr] {
                *x = if is_zero(*x, eps_j) { T::ZERO } else { *x / d };
            }
            // K6. Rank-one update of the later columns.
            let (left, right) = a.split_at_mut((c + 1) * nr);
            let l = &left[c * nr + k + 1..];
            for (cc, col) in right.chunks_exact_mut(nr).enumerate() {
                let t = col[k];
                if is_zero(t, self.eps(cols[c + 1 + cc])) {
                    col[k] = T::ZERO;
                    continue;
                }
                for (x, &l_r) in col[k + 1..].iter_mut().zip(l) {
                    *x -= l_r * t;
                }
            }
            pivots.push(c);
            k += 1;
        }
        // K7. Record the steps in the order of the pivots.
        let mut lcol = core::mem::take(&mut self.lcol);
        let mut urow = core::mem::take(&mut self.urow);
        for (k, &c) in pivots.iter().enumerate() {
            lcol.clear();
            urow.clear();
            for r in k + 1..nr {
                let l = a[c * nr + r];
                debug_assert!(!lt(T::ONE, l.abs()), "(K2) |l| <= 1");
                if !is_exact_zero(l) {
                    lcol.push((idx32(rows[perm[r]]), l));
                }
            }
            for &c2 in &pivots[k + 1..] {
                let u = a[c2 * nr + k];
                if !is_exact_zero(u) {
                    urow.push((idx32(cols[c2]), u));
                }
            }
            self.record_step(rows[perm[k]], cols[c], a[c * nr + k], &lcol, &urow);
        }
        self.markowitz_pivots += pivots.len();
        // S is empty: every active line leaves the count lists.
        for &j in &cols {
            self.cols.clear(j);
            self.col_lists.remove(j);
        }
        for &i in &rows {
            self.rows.clear(i);
            self.row_lists.remove(i);
        }
        self.active_nnz = 0;
        self.lcol = lcol;
        self.urow = urow;
        self.d_rows = rows;
        self.d_cols = cols;
        self.d_perm = perm;
        self.d_loc = loc;
        self.d_piv = pivots;
        self.dense = a;
    }

    /// Algorithm M.
    fn search(&mut self) -> (Option<Candidate<T>>, Vec<usize>) {
        let limit = self.search_limit.max(1);
        let mut best: Option<Candidate<T>> = None;
        let mut dead = Vec::new();
        let mut examined = 0_usize;
        for k in 1..=self.m {
            // M2. Columns of count k.
            let mut e = self.col_lists.first(k);
            while let Some(j) = e {
                e = self.col_lists.next(j);
                let gamma = self.col_max(j);
                if !self.above_tau(j, gamma) {
                    dead.push(j);
                    continue;
                }
                let mut any = false;
                let (idx, val) = self.cols.line(j);
                for (&i, &v) in idx.iter().zip(val) {
                    if self.acceptable(j, v, gamma) {
                        any = true;
                        let i = i as usize;
                        let c = Candidate {
                            i,
                            j,
                            merit: (self.rows.len(i) - 1) * (k - 1),
                            ratio: v.abs() / gamma,
                        };
                        if c.beats(best.as_ref()) {
                            best = Some(c);
                        }
                    }
                }
                examined += usize::from(any);
                if let Some(b) = &best
                    && (b.merit <= (k - 1) * (k - 1) || examined >= limit)
                {
                    return (best, dead);
                }
            }
            // M3. Rows of count k.
            let mut e = self.row_lists.first(k);
            while let Some(i) = e {
                e = self.row_lists.next(i);
                let mut any = false;
                for r in 0..self.rows.len(i) {
                    let j = self.rows.index_at(i, r) as usize;
                    let gamma = self.col_max(j);
                    let v = self.value_in_row(i, r);
                    if self.acceptable(j, v, gamma) {
                        any = true;
                        let c = Candidate {
                            i,
                            j,
                            merit: (k - 1) * (self.cols.len(j) - 1),
                            ratio: v.abs() / gamma,
                        };
                        if c.beats(best.as_ref()) {
                            best = Some(c);
                        }
                    }
                }
                examined += usize::from(any);
                if let Some(b) = &best
                    && (b.merit <= k * (k - 1) || examined >= limit)
                {
                    return (best, dead);
                }
            }
        }
        (best, dead)
    }

    /// `s_ij = v` is acceptable in column `j` of maximum `γ_j`: `|v| > τ_j`
    /// and `|v| ≥ u γ_j`.
    #[inline]
    fn acceptable(&self, j: usize, v: T, gamma: T) -> bool {
        self.above_tau(j, v) && !lt(v.abs(), self.rel_tol * gamma)
    }

    /// `max_i |s_ij|` by a pass over column `j` (the fold of before task
    /// LU2).
    #[inline]
    fn col_max_pass(&self, j: usize) -> T {
        self.cols
            .line(j)
            .1
            .iter()
            .fold(T::ZERO, |g, &v| g.max(v.abs()))
    }

    /// Algorithm G, step G1: `γ_j`, from the cache when it is known.
    #[inline]
    fn col_max(&mut self, j: usize) -> T {
        if reference_scan() {
            return self.col_max_pass(j);
        }
        if self.gmax_ok[j] {
            #[cfg(debug_assertions)]
            debug_assert!(
                same_bits(self.gmax[j], self.col_max_pass(j)),
                "(G): cached max of column {j} is stale"
            );
            return self.gmax[j];
        }
        let g = self.col_max_pass(j);
        self.gmax[j] = g;
        self.gmax_ok[j] = true;
        g
    }

    /// Algorithm G, step G3: an entry of magnitude `a` left column `j`.
    #[inline]
    fn max_removed(&mut self, j: usize, a: T) {
        // a ≤ g_j; it may have been the maximum unless a < g_j.
        if self.gmax_ok[j] && !lt(a, self.gmax[j]) {
            self.gmax_ok[j] = false;
        }
    }

    /// Step L6 for column `j` of the `U` row (`u_pj`): `s_ij ← s_ij −
    /// l_ic u_pj` for the `L` column `lcol` (rows marked in `lmap`), fill-in
    /// appended to both files, then the cancellations removed in the order
    /// of the column; the cached `γ_j` is dropped (Algorithm G, step G2).
    /// `lq` and `cancelled` are work arrays.
    fn update_column(
        &mut self,
        j: usize,
        u_pj: T,
        lcol: &[(u32, T)],
        lq: &mut Vec<usize>,
        cancelled: &mut Vec<(usize, u32)>,
    ) {
        // The positions in column j of the rows of the L column
        // (one pass over the column).
        lq.clear();
        lq.resize(lcol.len(), NIL);
        for (q, &i) in self.cols.line(j).0.iter().enumerate() {
            let k = self.lmap[i as usize];
            if k != NIL {
                lq[k] = q;
            }
        }
        for (k, &(i, l_ic)) in lcol.iter().enumerate() {
            let delta = -l_ic * u_pj;
            let q = lq[k];
            if q == NIL {
                self.active_nnz += 1;
                let (q, r) = (self.cols.len(j), self.rows.len(i as usize));
                self.cols.push_linked(j, i, delta, r);
                lq[k] = q;
                self.rows.push_linked(i as usize, idx32(j), T::ZERO, q);
            } else {
                self.cols.values_mut(j)[q] += delta;
            }
        }
        // G2. Column j changed (the cancellations below need no G3).
        self.gmax_ok[j] = false;
        // Cancellations, in the order of the column: only the entries
        // just updated or filled can have become negligible, besides
        // negligible entries of B itself in a column never scanned.
        cancelled.clear();
        let eps = self.eps(j);
        if self.tiny[j] {
            self.tiny[j] = false;
            let (idx, val) = self.cols.line(j);
            cancelled.extend(
                idx.iter()
                    .zip(val)
                    .enumerate()
                    .filter(|&(_, (_, &v))| is_zero(v, eps))
                    .map(|(q, (&i, _))| (q, i)),
            );
        } else {
            for (k, &(i, _)) in lcol.iter().enumerate() {
                if is_zero(self.cols.value_at(j, lq[k]), eps) {
                    cancelled.push((lq[k], i));
                }
            }
            cancelled.sort_unstable();
        }
        // They leave both files in that order; `wmap` holds the
        // current position of each one still to remove and follows
        // the entry that moves into a hole (Algorithm T).
        self.active_nnz -= cancelled.len();
        for &(q, i) in cancelled.iter() {
            self.wmap[i as usize] = q;
        }
        for &(_, i) in cancelled.iter() {
            let q = self.wmap[i as usize];
            let (_, t) = remove_linked(&mut self.cols, &mut self.rows, j, q);
            if q < self.cols.len(j) {
                let moved = self.cols.index_at(j, q) as usize;
                if self.wmap[moved] != NIL {
                    self.wmap[moved] = q;
                }
            }
            let r = self
                .rows
                .find(i as usize, idx32(j), t)
                .expect("row and column files agree");
            remove_linked(&mut self.rows, &mut self.cols, i as usize, r);
            self.wmap[i as usize] = NIL;
        }
    }

    /// Step L6: pivots on `(p, c)` (row `p`, position `c`).
    fn pivot(&mut self, p: usize, c: usize) {
        let (p32, c32) = (idx32(p), idx32(c));
        let piv = self.cols.get(c, p32).expect("pivot entry is stored");

        // L column: multipliers of the other rows of column c, and the
        // hints of their twins in the row file (`tw`, parallel).
        let mut tw = std::mem::take(&mut self.tw);
        tw.clear();
        let mut r_p = NIL;
        let mut lcol = core::mem::take(&mut self.lcol);
        lcol.clear();
        {
            let (idx, val) = self.cols.line(c);
            for (q, (&i, &v)) in idx.iter().zip(val).enumerate() {
                if i == p32 {
                    r_p = self.cols.link(c, q);
                } else {
                    lcol.push((i, v / piv));
                    tw.push(self.cols.link(c, q));
                }
            }
        }
        debug_assert_ne!(r_p, NIL, "the pivot entry is in its column");
        self.active_nnz -= lcol.len() + 1;
        // Column c leaves the row file through the links (Algorithm T), in
        // the order of before: the other rows first, then row p.
        self.cols.clear(c);
        self.gmax_ok[c] = false;
        self.col_lists.remove(c);
        for (&(i, _), &t) in lcol.iter().zip(&tw) {
            let i = i as usize;
            let r = self
                .rows
                .find(i, c32, t)
                .expect("row and column files agree");
            remove_linked(&mut self.rows, &mut self.cols, i, r);
        }
        let r_p = self
            .rows
            .find(p, c32, r_p)
            .expect("row and column files agree");
        remove_linked(&mut self.rows, &mut self.cols, p, r_p);

        // U row: the other entries of row p, removed from their columns
        // through the links (which leaves row p itself unchanged); row p is
        // cleared afterwards. The entries are first gathered — their
        // positions `q` in `tw`, free again — and then removed: a removal
        // from column j moves an entry of column j and rewrites the hint of
        // its twin in another row, never an entry of row p, so the
        // positions are those the removals of one pass would find, and the
        // gathering loop has no dependence from one column to the next.
        let mut urow = core::mem::take(&mut self.urow);
        urow.clear();
        tw.clear();
        if reference_scan() {
            // The single loop of before task LU2 (tests only).
            for r in 0..self.rows.len(p) {
                let j = self.rows.index_at(p, r) as usize;
                let q = self
                    .cols
                    .find(j, p32, self.rows.link(p, r))
                    .expect("row and column files agree");
                let v = self.cols.value_at(j, q);
                remove_linked(&mut self.cols, &mut self.rows, j, q);
                urow.push((idx32(j), v));
            }
        } else {
            for r in 0..self.rows.len(p) {
                let j = self.rows.index_at(p, r) as usize;
                let q = self
                    .cols
                    .find(j, p32, self.rows.link(p, r))
                    .expect("row and column files agree");
                urow.push((idx32(j), self.cols.value_at(j, q)));
                tw.push(q);
            }
            for (&(j, v), &q) in urow.iter().zip(&tw) {
                let j = j as usize;
                debug_assert_eq!(self.cols.index_at(j, q), p32, "gathered position of row p");
                self.max_removed(j, v.abs());
                remove_linked(&mut self.cols, &mut self.rows, j, q);
            }
        }
        self.active_nnz -= urow.len();
        self.rows.clear(p);
        self.row_lists.remove(p);

        // Schur complement update s_ij ← s_ij − l_ic u_pj.
        if !lcol.is_empty() && !urow.is_empty() {
            for (k, &(i, _)) in lcol.iter().enumerate() {
                self.lmap[i as usize] = k;
            }
            // `tw` is free again: it holds the positions in column j.
            let lq = &mut tw;
            let mut cancelled = std::mem::take(&mut self.cancelled);
            for &(j, u_pj) in &urow {
                self.update_column(j as usize, u_pj, &lcol, lq, &mut cancelled);
            }
            for &(i, _) in &lcol {
                self.lmap[i as usize] = NIL;
            }
            self.cancelled = cancelled;
        }
        self.tw = tw;
        for &(i, _) in &lcol {
            let i = i as usize;
            self.row_lists.set(i, self.rows.len(i));
        }
        for &(j, _) in &urow {
            let j = j as usize;
            self.col_lists.set(j, self.cols.len(j));
        }

        self.record_step(p, c, piv, &lcol, &urow);
        self.lcol = lcol;
        self.urow = urow;
    }

    /// Step L6, last part: records the step `(p, c)`, its diagonal, its
    /// `L` column and its `U` row.
    fn record_step(&mut self, p: usize, c: usize, piv: T, lcol: &[(u32, T)], urow: &[(u32, T)]) {
        let p32 = idx32(p);
        self.step_row.push(p32);
        self.step_col.push(idx32(c));
        self.diag[p] = piv;
        if !lcol.is_empty() {
            self.l_pivot.push(p32);
            for &(i, l) in lcol {
                self.l_index.push(i);
                self.l_value.push(l);
            }
            self.l_start.push(self.l_index.len());
        }
        for &(j, u) in urow {
            self.u_trip.push((p32, j, u));
        }
    }
}
