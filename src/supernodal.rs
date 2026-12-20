//! # Chapter 5.17 — `SupernodalLdl`: the own supernodal `LDLᵀ`
//!
//! *New with task L1.6a (PLAN.md trilha L; the contract's §5.7, decision
//! D10 and D-0098). Part 1 (L1.6a): `1×1` pivots for the two regularized
//! systems. Part 2 (L1.6b): Algorithm M, the `LBLᵀ` with Bunch–Kaufman
//! `1×1`/`2×2` pivots inside each supernode and delayed pivots, for the
//! unregularized augmented system.*
//!
//! ## Purpose
//! [`SupernodalLdl`] implements [`KktSolver`] with no dependency: a
//! supernodal `LDLᵀ` of `P K̃_reg Pᵀ` written here, generic in the scalar
//! `T: Real`, with the dense arithmetic of its blocks delegated to a
//! [`DenseKernel`] (`NaiveDense` always, `FaerDense` with the `faer`
//! feature, Chapter 5.16). What it shares with every backend is the
//! trait's: the ordering (any [`Ordering`], our [`crate::Amd`] by default),
//! the regularization policy and the inertia check (Algorithm K of Chapter
//! 5.14), the refinement (Algorithm F). What is new here is the symbolic
//! phase (elimination tree, relaxed supernodes, the row pattern of every
//! supernode and the scatter map of `K`), the numeric phase (left-looking
//! supernodal elimination with the pivot bumping of step K3 and an exact
//! count of the bumped pivots of both signs) and the solves, which allocate
//! nothing.
//!
//! *Why left-looking.* CHOLMOD (Chen, Davis, Hager & Rajamanickam 2008,
//! §2.3) and faer 0.24 (read, not copied) both factorize supernode by
//! supernode in postorder, each one receiving the updates of its
//! descendants before it is factorized ("left-looking"); the alternative,
//! multifrontal, carries a stack of dense frontal matrices whose peak
//! memory can exceed the factor's by a large factor on wide trees (Liu
//! 1992), while left-looking needs only the factor and three scratch
//! blocks. With the same supernodes the two do the same flops; the choice
//! is memory and simplicity, and the CHOLMOD paper reports no systematic
//! speed advantage of either on its test set.
//!
//! ## Notation
//! As in Chapters 5.14–5.15: `K` of order `N` by its lower triangle, `L₀`
//! the analyzed lower pattern with a full diagonal, `π` the ordering
//! ([`Perm`], `fwd[k]` = the row eliminated `k`-th), `σ_k` the pivot signs,
//! `(ρ, δ, τ, β)` the regularization, `K̃_reg = S K S + Σ` the equilibrated
//! regularized matrix of step K2″ whose factor `P K̃_reg Pᵀ = L Δ Lᵀ` is
//! computed, `L` unit lower triangular, `Δ = diag(d_k)`. Columns are in
//! the *permuted* numbering `0..N` unless said otherwise. The elimination
//! tree has `parent[j]` (Chapter 5.9, Algorithm E) and column counts `c_j`
//! (entries of column `j` of `L`, diagonal included).
//!
//! A *supernode* `s` is a run of consecutive columns `[s₀, s₁)` whose
//! columns of `L` have nested patterns: the pattern of column `j ∈ s`
//! below the diagonal block is the same set `R_s` of `deg(s) = c_{s₁−1} − 1`
//! rows, all `≥ s₁`. Its block of `L` is stored dense, column-major, as a
//! [`DenseBlock`] of `nrows(s) = ncols(s) + deg(s)` rows and
//! `ncols(s) = s₁ − s₀` columns: row `i < ncols(s)` is column `s₀ + i`,
//! row `ncols(s) + q` is the row `R_s[q]`; the diagonal of the block holds
//! `Δ` (the unit diagonal of `L` is implicit) and the strict upper triangle
//! of the diagonal block is never read. A *fundamental* supernode has
//! exactly nested patterns; a *relaxed* one merges a child into its parent
//! at the price of explicit zeros (entries stored where the fundamental
//! structure has none).
//!
//! ## Algorithm A (Analyze)
//! A1. `L₀ ←` the lower triangle of the pattern plus a full diagonal
//!     (invariant (K1) of Chapter 5.14; [`KktError::NotSymmetric`] or
//!     [`KktError::Structure`] otherwise); `G ← L₀ + L₀ᵀ`.
//! A2. `π ← ordering.order(G, Symmetric)` (its length checked).
//! A2′. `π ←` the postorder of the elimination tree of `π` with the
//!     heaviest child last (Algorithm P of Chapter 5.9): every subtree is
//!     a run of consecutive columns, so every chain of only children is a
//!     candidate supernode, and the largest child sits right before its
//!     parent, where step A4 can merge it.
//! A3. `(parent, c) ←` Algorithm E on `G` under `π` (the tree and the
//!     column counts); `nchild[j]` the number of children of `j`.
//! A3′. [Switch.] `φ = Σ_j c_j + Σ_j c_j(c_j+1)/2` (the divisions and
//!     multiply-subtracts of the `LDLᵀ`) and `ℓ = Σ_j c_j`; if
//!     `φ ≤ supernodal_switch · ℓ` ([`SupernodalOptions`], default 40 as
//!     CHOLMOD's `supernodal_switch` and faer's `AUTO`) the matrix is
//!     *simplicial*: A5 keeps the fundamental supernodes and Algorithm N
//!     takes the simplicial path everywhere — on such matrices dense
//!     blocks only add explicit zeros and copies (measured in L1.6a:
//!     fit2p's augmented system, 16 525 columns in 13 500 supernodes,
//!     factorized 2× slower with relaxed blocks than column by column).
//! A4. [Fundamental supernodes.] Column `j` continues the supernode of
//!     `j − 1` iff `parent[j − 1] = j`, `nchild[j] = 1` and
//!     `c_{j−1} = c_j + 1` (Liu, Ng & Peyton 1993); otherwise it starts a
//!     new one. Each fundamental supernode `f` has `size(f)` columns and
//!     `deg(f) = c_{last} − 1`; its parent in the *supernodal* tree is the
//!     supernode of `parent[last]`.
//! A5. [Relaxed amalgamation.] Walk the fundamental supernodes in order,
//!     keeping a *group* that starts as `{f}` and whose top is `f`. The
//!     group (of `size` columns, top degree `deg(f)`, `zeros` explicit
//!     zeros so far) is merged into `f + 1` when `f + 1` is the parent of
//!     `f` — the only child adjacent to it, by A2′ — and the rule below
//!     accepts; the group then continues with top `f + 1`. Otherwise the
//!     group is closed as one supernode and a new group starts at `f + 1`.
//!     Merging adds `z_new = size · (size(f+1) + deg(f+1) − deg(f))`
//!     zeros (every column of the child gains the rows of the parent's
//!     block it does not have; the child's pattern is contained in the
//!     parent's columns and pattern, so the difference is never negative),
//!     for a merged supernode of `w = size + size(f+1)` columns and
//!     `e = w(w+1)/2 + deg(f+1) · w` stored entries in its lower part. With
//!     `relax_zeros = r` ([`SupernodalOptions`]), the merge is accepted
//!     iff `r > 0` and one of: `z_new = 0` (nothing is lost); `w ≤ r`
//!     (small supernodes always merge: CHOLMOD's `nrelax[0]`, faer's
//!     first cutoff); or `(zeros + z_new) / e ≤ ζ(w)` with
//!     `ζ = 0.8` for `w ≤ 16`, `0.1` for `w ≤ 48`, `0.05` beyond
//!     (CHOLMOD's `nrelax[1..]`/`zrelax` defaults, which faer uses too;
//!     [`RELAX_CUTOFFS`], compared in integers). `r = 0` keeps the
//!     fundamental supernodes. The rule is faer's (read, not copied), so
//!     the stored factor of this chapter is the same size as faer's under
//!     the same permutation — a stated acceptance criterion of L1.6a.
//! A6. [Patterns.] For every supernode `s` in order, `R_s` is the union,
//!     restricted to rows `≥ s₁`, of the rows of `G` in the columns of `s`
//!     and of the patterns `R_c` of its children `c` in the supernodal
//!     tree (the children come first in postorder); sorted increasing.
//!     Invariant (L2): `|R_s| = c_{s₁−1} − 1`.
//! A7. [Descendants.] For every supernode `d` and every maximal run of
//!     consecutive rows `R_d[a..b)` that fall in the columns of one
//!     supernode `s`, record `(d, a, b)` in the list of `s`: the updates
//!     `s` receives in Algorithm N come from exactly these `d`, with
//!     `R_d[a..b)` the columns of `s` they touch and `R_d[a..]` the rows.
//! A8. [Scatter map.] For every entry `p` of `L₀` (original indices
//!     `(i, j)`), the supernode of `min(inv[i], inv[j])` and the offset of
//!     the permuted entry in its block: the numeric phase scatters the
//!     values of `K̃_reg` with one indexed store each.
//! A9. [Sizes.] `nnz_l = Σ_s nrows(s) · ncols(s)`, the stored length of
//!     the factor (dense blocks, their explicit zeros and the unused strict
//!     upper triangles of the diagonal blocks included — the convention of
//!     [`crate::FaerSymbolic::nnz_factor`], (F2), so the two backends are
//!     comparable). Invariant (L3): the lower parts of the blocks,
//!     `Σ_s (ncols(s)(ncols(s)+1)/2 + deg(s) · ncols(s))`, equal `Σ_j c_j`
//!     ([`Pattern::cholesky_nnz`]) plus the zeros counted in A5.
//!
//! ## Algorithm N (Numeric factorization, left-looking supernodal)
//! N1. `v ←` the values of `K` on `L₀` (steps K1′–K2 of Chapter 5.14),
//!     equilibrated (K2′), plus the static shifts (K2″): `v` holds `K̃_reg`.
//! N2. Allocate the blocks of `L` (zeros) and scatter `v` into them by the
//!     map of A8. The pivot signs in permuted order are `σ_{fwd[k]}`.
//! N2′. [Reuse; [`KktSolver::refactorize`].] Given an `LDLᵀ` factor of the
//!     same symbolic phase, its blocks, `Δ` and work vector are the ones
//!     N2 would allocate: they are zeroed and filled instead. A sequence
//!     of factorizations then holds one factor and frees nothing —
//!     measured in the interior-point method: with a new factor per
//!     iteration the resident memory grew by half a factor per iteration
//!     (the allocator does not return or reuse freed blocks at once) and
//!     peaked at 5 to 6 times the factor.
//! N3. For `s = 0, 1, …` (postorder: every descendant before `s`):
//!     N3a. [Map.] `loc[s₀ + i] ← i` for the columns of `s`,
//!          `loc[R_s[q]] ← ncols(s) + q` for its pattern rows.
//!     N3b. [Updates.] For every `(d, a, b)` in the list of `s` (A7),
//!          Algorithm U: `L_s ← L_s − L_d[a.., :] Δ_d L_d[a..b, :]ᵀ` on the
//!          rows and columns `loc` says, lower part only.
//!          *Threads* (feature `parallel`, [`SupernodalOptions::threads`]
//!          `T > 1`). An entry of column `c` of `s` receives, from each
//!          update, terms computed from `L_d` and `Δ_d` alone, and no
//!          update reads `L_s`: the columns of `s` are independent. When
//!          `ncols(s) ≥ 2 PANEL` and the updates of `s` add up to `Σ n_m
//!          n_r ncols(d) ≥ PAR_UPDATE` multiply-adds, the columns of `s`
//!          are shared out in `4T` ranges and each task runs the loop
//!          above on its range `[c₀, c₁)`: of the update `(d, a, b)` it
//!          takes `(d, a′, b′)`, the rows of `R_d[a..b)` in `[c₀, c₁)`
//!          (two binary searches, `R_d` being increasing; nothing when
//!          empty). Each entry receives the same terms in the same order
//!          (increasing `d` in the list, and inside Algorithm U
//!          increasing `k`, whatever the panels: step U0), so no bit
//!          changes. A task has its own scratch, `UPDATE_SCRATCH / T`
//!          scalars a block. Measured on the augmented systems of the
//!          barrier, where the root supernode receives thousands of small
//!          updates: pds-20 20.7 → 16.4 s on 8 threads against sharing
//!          out only the panels of each large update, which this
//!          replaces (a single large update is shared out by columns
//!          all the same).
//!     N3c. [Factor.] Algorithm D on the block of `s`: the diagonal block
//!          `A₁₁ = L₁₁ Δ_s L₁₁ᵀ` with the bumping of step K3 under the
//!          signs `σ` of its columns, then `L₂₁ ← A₂₁ L₁₁⁻ᵀ Δ_s⁻¹` for the
//!          rows of `R_s`. A zero pivot without dynamic regularization is
//!          [`KktError::ZeroPivot`] at the original row `fwd[k]`; a pivot
//!          that is not finite is [`KktError::NotFinite`] there (an
//!          overflow of the elimination is never bumped).
//!     N3d. [Unmap.] Reset `loc` for the rows touched in N3a.
//! N4. [Unscale.] The factor computed is that of `P K̃_reg Pᵀ`, `K̃ =
//!     S K S`. Since `K_reg = S⁻¹ K̃_reg S⁻¹ = (S⁻¹ L S)(S⁻¹ Δ S⁻¹)(S⁻¹ L
//!     S)ᵀ`, the stored blocks become `L̂ = S⁻¹ L S` (`l̂_ij = l_ij s_j /
//!     s_i`, unit diagonal kept) and `Δ̂ = S⁻¹ Δ S⁻¹` (`d̂_k = d_k /
//!     s_k²`) — exact, the scales being powers of two — so that the
//!     solves work in the caller's units with no scaling pass (the
//!     equilibration is kept, [`NumericLdl::scale`], to read the pivots
//!     of the equilibrated matrix back: `d_k = d̂_k s_k²`).
//! N5. (S10) Every stored value of `L̂` and `Δ̂` is finite, or the call
//!     fails with [`KktError::NotFinite`] at the original row of the first
//!     column holding a NaN or an infinity (step K3′).
//! N6. (S6) The inertia is the count of signs of `Δ̂` (= of `Δ`, step K4;
//!     [`KktError::WrongInertia`] unless it is the form's; Algorithm N never
//!     sees [`KktForm::Indefinite`], which always takes Algorithm M). With
//!     `τ = Some`, every pivot has its sign `σ_k` by construction and the
//!     check cannot fail. The factor also allocates its work vector for
//!     Algorithm S (`N` scalars).
//!
//! A supernode with fewer than `min_supernode_cols` columns
//! ([`SupernodalOptions`]) takes the *simplicial path*: steps N3b and N3c
//! run column by column with plain loops (the same arithmetic, in the same
//! order as the kernel path up to the rounding of the sums), and so does
//! an update whose descendant `d` has fewer than `min_supernode_cols`
//! columns — a dense kernel on a block one to seven columns wide costs
//! more in copies than it saves. Above the threshold the kernel path
//! gathers the operands into scratch blocks and calls `gemm_sub` and
//! `trsm_lower` ([`DenseKernel`]). The storage is the same on both paths.
//!
//! ## Algorithm U (Update of `s` by a descendant `d`)
//! With `R_d[a..b)` the rows of `d` inside the columns of `s`, `n_m = b − a`,
//! `n_r = |R_d| − a` (the rows of `d` from `a` on: they lie in `s`'s
//! columns or in `R_s`, by A6):
//! U0. [Panels.] The three steps below run on a panel of the columns
//!     `[j₀, j₁)` of the update (rows `j₀..n_r`: the rows above belong to
//!     the strict upper triangle, never scattered) and, inside it, on a
//!     panel `[k₀, k₁)` of the columns of `d`, `C` accumulating over the
//!     `k` panels. Both widths are `max(PANEL, UPDATE_SCRATCH / (n_r −
//!     j₀))`: the gathered `A` and `C` hold at most `UPDATE_SCRATCH = 2²⁰`
//!     scalars each (or [`PANEL`] columns), where the whole operands are
//!     of the size of the blocks of `d` and `s` — measured on ns1116954,
//!     424 MB of scratch beside a factor of 495 MB. Small operands are one
//!     panel, as before. Each entry of `C` still subtracts its products
//!     in increasing `k`, so the panels change no bit with a kernel that
//!     sums in that order (`NaiveDense`).
//!     The `j` panels of two calls on disjoint ranges of `[a, b)` are
//!     computed alike, entry by entry: step N3b on the threads relies on
//!     it.
//! U1. `A ← L_d[a.., :]` (`n_r × ncols(d)`), `B ← L_d[a..b, :] Δ_d`
//!     (`n_m × ncols(d)`, the columns scaled by `d_k`), gathered into
//!     scratch blocks (the rows of a column-major block are strided, and a
//!     [`DenseBlock`] has no stride: the gather is the price of the
//!     kernel interface).
//! U2. `C ← 0` (`n_r × n_m`); `C ← C − A Bᵀ` by `gemm_sub`.
//! U3. [Scatter.] For `j < n_m` and `i ≥ j`: `L_s[loc(R_d[a+i]),
//!     R_d[a+j] − s₀] += c_ij` — the lower part of the update, since
//!     `R_d` is sorted so that `i ≥ j` is row at or below column.
//! Simplicial path: for `k < ncols(d)`, `j ∈ [a, b)`, `i ∈ [j, |R_d|)`:
//! `L_s[loc(R_d[i]), R_d[j] − s₀] −= l_{d,ik} · (d_k l_{d,jk})`, column `k`
//! of `L_d` read once, contiguous.
//!
//! ## Algorithm D (Dense `LDLᵀ` of a supernode block, with bumping)
//! On the block `A` of `s` (`n_r` rows, `n_c` columns), panels of
//! [`PANEL`] columns `[p, q)`:
//! D1. [Tile.] Columns `p..q`, rows `p..q`, by the scalar right-looking
//!     elimination: for `k = p, …, q − 1`: `d_k ← a_kk`; if `d_k` is not
//!     finite, fail (N3c); if `τ = Some` and `σ_k d_k ≤ τ`, `d_k ← σ_k β`
//!     and count the bump (step K3); if `τ = None` and `d_k = 0`, fail
//!     (zero pivot); `l_ik ← a_ik / d_k` for `k < i < q`; `a_ij ← a_ij −
//!     l_ik d_k l_jk` for `k < j ≤ i < q`.
//! D2. [Panel below the tile.] If `q < n_r`: `L₂₁ ← A₂₁ L̃⁻ᵀ` with `L̃ =
//!     L₁₁ Δ₁` (the unit lower tile with its columns scaled by the pivots:
//!     lower triangular with diagonal `d_k`), by `trsm_lower(L̃, A₂₁,
//!     transpose)`: row `i` of `A₂₁` solves `L̃ x = a_i`, i.e.
//!     `l_ik = (a_ik − Σ_{j<k} l_ij d_j l_kj) / d_k` — the formula of D1
//!     for the rows below the tile, with the sums in the kernel's order.
//! D3. [Trailing update.] If `q < n_c`: for the remaining columns, in
//!     panels `[c, c + w)`: `A[c.., c..c+w] ← A[c.., c..c+w] − W[c−q..,
//!     :] L₂₁[c−q..c−q+w, :]ᵀ` with `W = L₂₁ Δ₁`, by `gemm_sub` on
//!     gathered blocks — the lower trapezoid of the trailing matrix, one
//!     panel at a time (the strict upper triangle of each `w × w` diagonal
//!     tile is computed and discarded: `w² ncols` wasted flops per panel
//!     against `n_r w ncols` useful ones).
//!     *Threads.* The panels of one trailing update read the columns of
//!     the tile and write their own: when `(n_c − q)(n_r − q) w ≥
//!     PAR_TRAILING` they run on the `T` threads, the same computation
//!     panel by panel. This is where the threads pay: on the augmented
//!     systems of the barrier one dense supernode at the root holds over
//!     90 % of the work (measured: pds-10, dfl001, pilot87), so the
//!     subtrees of the elimination tree, the other source of parallelism,
//!     have nothing to share (measured too: no gain).
//! For `n_c ≤ PANEL` there is one tile and no trailing update: the whole
//! supernode is D1 on its diagonal block and D2 for its pattern rows. The
//! simplicial path runs D1 with `q = n_r` on all the rows and `n_c`
//! columns (no panels, no kernel).
//!
//! ## Algorithm M (`LBLᵀ` of the unregularized augmented system)
//! *Which systems take it.* [`KktForm::Indefinite`] always (with no
//! regularization, step K0′ of Chapter 5.14; issue #8), and
//! [`KktForm::Augmented`] when `ρ = 0` or `δ = 0`, and `τ = None` (the
//! rule of Chapter 5.15, step N2). The normal equations never do.
//!
//! *Task L1.6b.* An augmented system without regularization (`ρ = 0` or
//! `δ = 0`, and `τ = None`: the rule of Chapter 5.15, step N2) is
//! indefinite but not quasi-definite: its dual diagonal is zero, so a dual
//! column that is a leaf of the elimination tree has a pivot that is
//! exactly zero, and a column whose rows depend on the pivots already
//! taken inside its supernode has one that is zero up to rounding. The two
//! regularized systems take Algorithm N as before (they are quasi-definite
//! — Vanderbei 1995 — and need no pivoting; that path is untouched, bit
//! for bit); the unregularized augmented one takes this algorithm, which
//! replaces steps N3b–N3c and the solve.
//!
//! The pivoting is *intranodal* — the candidates for a pivot are the
//! columns of the supernode being factorized, the "fully summed" variables
//! of the multifrontal method, whose columns the block holds complete —
//! and the search is Bunch–Kaufman's (Algorithm B of Chapter 5.16,
//! [`DenseKernel::sytrf`]) on the diagonal block. A column that cannot be
//! pivoted there is *delayed* to the parent supernode (Duff & Reid 1983;
//! MA57, Duff 2004), where its remaining entries lie in any case ((L1):
//! the pattern of a child is contained in the columns and the pattern of
//! its parent), and tries again with more candidates; a column delayed
//! out of a root is a zero pivot of a singular matrix,
//! [`KktError::ZeroPivot`]. The structure of Algorithm A does not change:
//! a delayed column adds one column and one row to the block of the
//! parent (explicit zeros where it has no entry) and leaves its row of
//! `L` behind in the block it came from.
//!
//! For `s = 0, 1, …` in postorder, with `nc` columns and `deg = |R_s|`:
//! M1. [Receive.] The `nd` columns delayed into `s` by its children (step
//!     M5) are appended to its columns: the block becomes
//!     `(nc + nd + deg) × (nc + nd)`, the own entries keep their places
//!     (the pattern rows move down by `nd`), and each delayed column `k`
//!     brings its diagonal, its entries at the columns delayed after it by
//!     the same block (cross terms) and its entries at the pattern rows of
//!     that block, scattered by `loc`. A delayed column needs no update
//!     from the descendants of `s`: it arrives with the updates of its own
//!     subtree and of the pivots of the block that delayed it.
//! M2. [Updates.] Step N3b with Algorithm U, where `B ← L_d[a..b, :] B_d`
//!     has `B_d` block diagonal: for a `2×2` block `E = [e₁₁ e₂₁; e₂₁ e₂₂]`
//!     at the columns `k, k+1` of `d`, `B[:, k] = e₁₁ l_k + e₂₁ l_{k+1}` and
//!     `B[:, k+1] = e₂₁ l_k + e₂₂ l_{k+1}`; the rows of `d` are read past
//!     its own delayed rows (M6). The largest *term* any descendant adds to
//!     the diagonal of a column `j` of `s` is kept as that column's
//!     reference scale for M3: `l_jk (d_k l_jk)` for a `1×1` pivot `k` of
//!     `d`, `l_jk B[j, k] + l_{j,k+1} B[j, k+1]` for a `2×2` block — the
//!     same terms on both paths: the kernel path forms them while it
//!     gathers `B`, beside the `gemm_sub` whose sum is the update. The sum
//!     itself joins the scale too. The sum alone is not a scale: a pair `{x,
//!     q}` of a primal column and a dual leaf delayed into its block (two
//!     `1×1` pivots `−d_x` and `a²/d_x`) removes `x` exactly, its two terms
//!     `∓c²/d_x` on a dual row coupled to `x` cancel, and their sum is
//!     rounding noise (measured, 0.4.0: a dual column of the root whose
//!     diagonal summed four such updates, terms up to `3.2·10⁻²`, arrived as
//!     `6.8·10⁻¹⁸` with the sum `6.9·10⁻¹⁸` of one update as its scale, and
//!     was taken as a pivot with the expected inertia — `K` singular, `A`
//!     of rank 9 of 10; the simplicial path, which kept the terms, reported
//!     the zero pivot at the same row; L1.9).
//!     *Panels and threads.* The kernel path runs by the panels of step
//!     U0 — until 0.7.1 it gathered the whole operands: 136 MB of scratch
//!     beside 199 MB of blocks on an augmented system of 60 000 rows. A
//!     column of `B` is computed alone, so a panel may split a `2×2`
//!     block; a term of the scale is a maximum, whatever the order. And
//!     as in step N3b the own columns of `s` are independent (an update
//!     reads `L_d`, `B_d` and writes one column of `s` and its scale; the
//!     delayed columns receive none, M1): with `T > 1` threads and the
//!     thresholds of N3b they are shared out in `4T` ranges, each task
//!     applying to its range every update in the order of the list. No
//!     bit changes. Of steps M3–M6 the threads take the `sytrf` of a tile
//!     of `PAR_SYTRF_COLS` columns or more, which is called inside the
//!     pool: the kernel shares the flushes of its panels among the
//!     threads it runs in (Chapter 5.16, Algorithm B, *Threads*), with
//!     the same bits; the rest stays on one thread.
//! M3. [Pivot.] With `A₁₁` the diagonal block of the `w = nc + nd` active
//!     columns: `P A₁₁ Pᵀ = L₁₁ B₁ L₁₁ᵀ` by `sytrf` on a copy. A `1×1`
//!     pivot `d` with `|d| ≤ ζ m_j`, or a `2×2` block whose three entries
//!     are all `≤ ζ max(m_j, m_{j'})` (`ζ` = [`SupernodalOptions::zero_pivot_tol`],
//!     default `10⁻¹⁴`: a relative test, so that a pivot that is zero up to
//!     the rounding of the sum that produced it is caught, and a pivot
//!     that is merely small — the `10⁻¹⁰` of a primal column at the end
//!     of an interior-point method — is kept, as in Algorithm N), is a
//!     *zero pivot*: its columns are removed from the active set and M3 is
//!     repeated on the rest (a zero column of the Schur complement
//!     contributes nothing to the other pivots: the repetition only drops
//!     it). `w = 1` is the direct case, `d = a₀₀` against the scale it
//!     carries. Without a parent, a zero pivot is [`KktError::ZeroPivot`]
//!     at the original row of its column: nothing is left to pair it with,
//!     and the matrix is singular to working precision (measured on the
//!     Netlib systems: taking such a pivot instead gave factors with the
//!     expected inertia and residuals of `10¹⁵`, a silent failure); a pivot
//!     that is not finite is [`KktError::NotFinite`] there. The reference scale `m_j`
//!     is the largest term of the sums that produced the pivot — its
//!     diagonal as the block holds it and the largest term of the updates
//!     the descendants made to it (M2: a dual column coupled only to pairs below it
//!     receives updates that cancel to rounding noise, and the noise
//!     must not pass for a pivot); for a column delayed into
//!     this block, the scale it was flagged with where it came from and
//!     the terms of the Schur complement step M5 formed for it (a
//!     carried diagonal that is already rounding noise must not be judged
//!     against itself); and the terms `l_jk b_k l_jk` of the pivots `k`
//!     before it in the block. Measured on the random systems of the
//!     tests: without the carried scale a dual leaf whose diagonal arrived
//!     as `3·10⁻¹⁶` was taken as a pivot and the factor was wrong by
//!     `10⁻²`. The scale is a bound on the rounding noise of the sum, not
//!     an uncertainty propagated through the pivots: a version that let a
//!     pivot hand its own scale to what it updates compounded the scales
//!     to `10⁶⁵` on stair (Netlib) and flagged a pivot of `1.27` as zero;
//!     the one case that needed the propagation — a pivot of `5·10⁻¹⁹`
//!     beside terms of `10⁻¹⁸`, the residue of a `2×2` block with one
//!     noise diagonal — is caught by the growth test of M4 instead.
//!     *What the scale cannot do (task L1.10).* A backward-stable `LBLᵀ`
//!     is the exact factor of `K + E` with `|E| ≤ p(n) u |L||B||Lᵀ|`, and
//!     `E` lives on the pattern of the factor, not of `K`: a singular `K`
//!     (even a structurally singular one) has nonsingular neighbours within
//!     the backward error, and a factor of one of them is a legitimate
//!     output. Measured: a singular system of the random tests whose
//!     computed factor is, to four digits, the exact factor of `K̃ + δ e
//!     eᵀ` with `δ = 0.95 u` times the terms of a dual diagonal entry `e`.
//!     The first-order error of a pivot is `w E wᵀ` with `w` its row of
//!     `L⁻¹`; the terms above are the case `w = e_i`. Four ways to bring
//!     `w` (or the uncertainty of a noise diagonal of a `2×2` block) into
//!     the scale were measured on 20 000 random cases and on the 558 Netlib
//!     systems and rejected, because each made nonsingular Netlib systems
//!     (`A` of full rank, `D > 0`) fail with `ZeroPivot`: the bound
//!     `|W| |L₁₁||B₁||L₁₁ᵀ| |W|ᵀ` within the block, `W = L₁₁⁻¹`, with the
//!     next rule (11 → 2 silent singular systems of 557; 27 of 1953
//!     factorizations refused, all of nonsingular systems); the scale `m_k`
//!     of a noise diagonal handed as `l² m_k` to the terms it generates
//!     (11 → 6; 11 of 1116 refused — there, Bunch–Kaufman's `L₁₁` had an
//!     entry of `7.8·10¹⁵` beside the noise diagonal, and the pivot it fed
//!     was indeed noise, of a nonsingular matrix); both with rook pivoting
//!     in `sytrf` (17 of 1112 refused); the threshold `u = 10⁻⁴` of M4 with
//!     the second (11 → 5; 4 of 1116 refused). The structure decides exactly what the scale cannot: a
//!     structurally singular `K` is singular for every value of its entries
//!     (all 557 singular systems of the random tests are).
//! M4. [Rows.] The rows below the diagonal block — the `nz` columns
//!     removed in M3, as rows, then `R_s` — are gathered in the order of
//!     `P` and solved: `U ← A₂₁ L₁₁⁻ᵀ` by `trsm_lower` against the unit
//!     `L₁₁` (its diagonal written as ones, the slots of `e₂₁` as zeros),
//!     then `L₂₁ ← U B₁⁻¹` column by column: `/ d` for a `1×1` pivot,
//!     `[x y] E⁻¹` for a `2×2` one. [Growth.] A pivot whose column of
//!     `L₂₁` has an entry above `1/u` (`u` =
//!     [`SupernodalOptions::pivot_threshold`], default `10⁻⁸`) is removed
//!     like a zero pivot and M3 repeats without it: the row of the large
//!     entry is a candidate partner in the parent, where it is fully
//!     summed — the threshold partial pivoting of MA57 among the fully
//!     summed variables, with Ipopt's lax `u`. Without it a pivot small
//!     inside its block but not zero (a `2×2` block with a small `e₂₁`,
//!     stable by Bunch–Kaufman's test on the block alone) made `L₂₁` grow
//!     to `10⁷` and every pivot below it rounding noise (ganges, Netlib:
//!     a pivot of `0.70` with an error of `0.07`); `u = 10⁻²` (MA57's
//!     default) delays so much in the middle of an interior-point method
//!     that one Netlib system (woodw, augmented) did not finish in six
//!     minutes, and `u = 10⁻⁴` sits in between (tables in the decision
//!     log).
//!     *In place.* A root has no row below its block and delays nothing
//!     (a zero pivot there is the error), so its pass is the only one:
//!     the block itself is the tile — its buffer goes to `sytrf` and comes
//!     back as the block of M6 — instead of a copy for the kernel and
//!     another for the record (twice 98 MB on a root of 3 587 columns).
//!     Its diagonal is kept aside for the scales `m_i`. The same bits.
//! M5. [Delay.] Each removed column `k` goes to the parent with its
//!     reference scale — raised to `|a_kk|` and to the largest term of
//!     `l_k · u_k`: the pivots the block took *after* `k` was flagged may
//!     cancel in that sum (two singleton rows of `A` on one column: the
//!     second, flagged with an exact zero and scale `0`, got `b² − (ab)²/a²
//!     = 4·10⁻¹⁶` from the pivots of the first and was taken at the root
//!     with the expected inertia; 0.3.1) —
//!     and its Schur complement after the active pivots: `a_kk − l_k · u_k`, the cross
//!     terms `a_{k'k} − l_{k'} · u_k` with the removed columns `k'` after
//!     it, and `a_{rk} − l_r · u_k` for `r ∈ R_s` (`l` the rows of `L₂₁`,
//!     `u` the rows of `U`: `l_r B₁ l_kᵀ = l_r · u_k`). Its row `l_k` stays
//!     in the block of `s` for the solve.
//! M6. [Record.] The block of `s` is `(w' + nz + deg) × w'` (`w' = w − nz`
//!     pivots in the order of `P`, then the `nz` delayed rows, then
//!     `R_s`): `L₁₁` with `B₁` on its diagonal and `e₂₁` at `(k+1, k)` —
//!     the slot where `L` has an implicit zero, the convention of
//!     [`DenseKernel::sytrf`] — and `L₂₁` below. The pivots take the next
//!     `w'` positions of the *pivot order*: `fwd′`, `diag` and `pivot_2x2`
//!     (`true` on both columns of a `2×2` block) are indexed by it, and
//!     `pos[j]` records where the analyzed column `j` was eliminated.
//! M7. [Structure; task L1.10.] When M1–M6 and N6 below found no error: a
//!     maximum matching of the bipartite graph of the nonzero entries of
//!     `K` (both triangles; depth-first augmenting paths with lookahead
//!     after a cheap assignment, MC21 — Duff 1981). If it is not perfect, `K` is
//!     *structurally* singular — its determinant is the zero polynomial in
//!     the entries, so `K` is singular whatever their values — and the
//!     factorization returns [`KktError::ZeroPivot`] at the original row of
//!     the first unmatched column instead of the factor. For `K = [−D Aᵀ;
//!     A 0]` with `D > 0` this is exactly "`A` has structural rank below its
//!     row count". Why: the numerical test of M3 cannot decide singularity
//!     (*What the scale cannot do*, M3), the structure decides it exactly
//!     for this class — every singular system of the random tests is
//!     structurally singular (557 of 557 in 20 000 cases), and so is a raw
//!     Netlib `A` with more rows than columns. Why last: an error M3 or N6
//!     already reports keeps its kind and its row, and a factor that passes
//!     is the factor of 0.4.0, bit for bit. `O(N · nnz)` in the worst case.
//!     *The assignment the paths start from.* With MC21's cheap assignment
//!     alone (each column takes the first free row of its list) the columns
//!     of `D` take their diagonals and every dual column needs an
//!     augmenting path: 2.4 s of a factorization of 6.8 s on an augmented
//!     system of 60 000 rows with a band. So the matching is first looked
//!     for from a *paired* assignment — a column without a diagonal entry
//!     and a neighbour, both still free as row and as column, take each
//!     other's row; then the free diagonals — which leaves the paths only
//!     the columns the pairing missed. Whether the matching is perfect
//!     does not depend on where it starts; when it is not, the matching is
//!     redone from the cheap assignment alone, so that the column reported
//!     is the one MC21 reports.
//! Then steps N4–N6 as before (`e₂₁` is an entry of `Δ`: `ê₂₁ = e₂₁ /
//! (s_k s_{k+1})`; the inertia counts `+1 −1` for a `2×2` block with
//! `det E < 0`, step K4; for [`KktForm::Indefinite`] N6 returns the count
//! unchecked, and a count with `zero > 0` is [`KktError::ZeroPivot`] at the
//! first zero pivot in pivot order — not expected after M3, which removes
//! every pivot it judges zero, but not proved impossible either, so it is
//! checked, never assumed), and the rows of every block are remapped by
//! `pos` for the solve. [`NumericLdl::perm`] is `fwd′`,
//! [`NumericLdl::supernodes`] the block boundaries in pivot order,
//! [`NumericLdl::rows`] the rows of a block below its diagonal block,
//! [`NumericLdl::delayed`] the number of delays.
//!
//! The simplicial structure takes the same steps: a supernode of one
//! column is the direct case of M3, and its pivot is zero iff exactly
//! zero — then it is delayed, never ignored (the simplicial `LBLᵀ` of faer
//! accepts a zero pivot in silence and its solve returns infinities,
//! D-0094; here the unregularized factorization of a nonsingular matrix
//! either succeeds or fails with the row named). Why the leaf is not merged
//! with its parent in the symbolic phase instead: the symbolic phase does
//! not know the regularization, the regularized systems would pay the
//! explicit zeros, and a leaf is adjacent to its parent only when it is
//! the heaviest child; the numeric delay costs one row and one column of
//! a block per delayed pivot, only when it happens.
//!
//! *Growth and the end of an interior-point method.* The threshold test
//! of M4 delays every primal pivot below `u` relative to its column — near
//! the end of the method, where `D` reaches `10⁻¹⁰`, that is half of them,
//! and the delays pile up at the root (up to 15 352 in one Netlib system).
//! There the unregularized augmented system is singular to working
//! precision anyway (κ > 10¹² in 93 of 93 Netlib systems of the end
//! regime, by the scipy oracle of L1.5), and the regularized path, which
//! lives with the growth and whose refinement handles it (Chapter 5.14,
//! L1.5b), is the one to use. The refinement of Algorithm F is the
//! safeguard here too, and (S10) still refuses a factor with an infinity.
//!
//! *The two thresholds and the scalar (task L1.8, D-0113 S3).* Unlike the
//! defaults of Chapter 5.14, [`SupernodalOptions::zero_pivot_tol`] and
//! [`SupernodalOptions::pivot_threshold`] do **not** scale with `ε_T`:
//! the first is relative (a pivot against the terms that produced it), the
//! second a growth threshold. Both were measured scaled (`× ρ_T` and `×
//! √ρ_T`) in double-double without any difference on the matrices tried
//! (Chapter 11.8 of `xingo-extprec`), and delaying a relative `10⁻¹⁴`
//! pivot costs little (it finds a `2×2` partner in the parent), while
//! relaxing a guard against small pivots without a measurement is what
//! made the Forrest–Tomlin update lose accuracy (Chapter 5.5, step U4′).
//!
//! *What the form changes in Algorithm M (issue #8).* Nothing but the last
//! check. M1–M7 read neither the form nor the pivot signs: the form enters
//! the `LBLᵀ` path in three places only — the order check of step A1
//! (`n_primal + n_dual = N` for `Augmented`; the analysis is otherwise
//! independent of the form, so the two forms give the same symbolic
//! factor), the static shifts of step N1 (zero with
//! [`Regularization::none`]: an exact `±0` that the assembly skips), and
//! the check of step N6. Hence invariant (L11) below, which is what the
//! tests of the indefinite form compare against. *Order of the errors.*
//! For `Augmented`, N6 runs before M7, so a structurally singular `K` with
//! the wrong inertia reports [`KktError::WrongInertia`]; for `Indefinite`
//! N6 has nothing to refuse (but a zero pivot) and M7 reports
//! [`KktError::ZeroPivot`]. Every other error is the same for both forms.
//!
//! ## Algorithm S (Solve)
//! `y ← P x` gathered into the factor's work vector (`y_k = x_{fwd[k]}`;
//! a second thread solving with the same factor at the same moment uses
//! a temporary vector instead of waiting — the mutex of task L1.5b, D6;
//! an in-place permutation by cycles was measured first and rejected:
//! following a cycle is a chain of dependent loads, twice slower than the
//! gather on the 16 525 unknowns of fit2p's augmented system). Then,
//! supernode by supernode:
//! S1. [Forward, `L̂ y = y`.] For `s` in order, for each column `j` of
//!     `s`: `y_i ← y_i − l̂_ij y_j` for the rows `i` of the diagonal block
//!     below `j` (a contiguous `axpy`) and for the rows `R_s` (a scatter;
//!     column `j` of the block read once).
//! S2. [Diagonal.] `y_k ← y_k / d̂_k`.
//! S3. [Backward, `L̂ᵀ y = y`.] For `s` in reverse order and `j` from the
//!     last column of `s` down: `y_j ← y_j − Σ_{i>j in s} l̂_ij y_i −
//!     Σ_q l̂_{R_s[q], j} y_{R_s[q]}`: two dot products with the same
//!     column, each summed in four independent partial sums (a single
//!     accumulator makes the sweep latency-bound: 2× slower on maros-r7's
//!     normal equations, measured in L1.6a) and combined in a fixed order.
//! A supernode of one column takes the plain loops of a column-oriented
//! simplicial solve. Finally `x_{fwd[k]} ← y_k`. Nothing is allocated
//! while the work vector is free (invariant (L5)); the factor is read only.
//!
//! S3′. \[Threads; feature `parallel`, [`SupernodalOptions::threads`] `T >
//!     1`.\] In S3 a supernode reads the entries of its ancestors and
//!     writes its own: two supernodes neither of which is an ancestor of
//!     the other are independent. With the cut of Algorithm C below: the
//!     supernodes of the top in decreasing order, as in S3; a copy of the
//!     entries of the top (the tasks read them while other tasks write
//!     between them); then one task per run of subtrees, each walking its
//!     supernodes in decreasing order with the statements of S3 — the
//!     pattern rows of a supernode gathered once, those of its own run
//!     from `y` and those of the top from the copy, the outer dot of a
//!     column being step D of Chapter 5.16 on the gathered values (the
//!     partial sums of the gathered dot of S3, in the same order). Every
//!     entry is computed by the same operations on the same operands: the
//!     bits of S3. S1 stays on one thread: a row of the top receives the
//!     updates of every column below it in increasing order of column,
//!     and the rounding makes that order part of the result. Measured on
//!     the barrier with 8 threads, see D-0288.
//!
//! ## Algorithm C (Cut of the supernodal tree for S3′)
//! With `w(s)` the stored entries of the subtree of `s` (`n_r n_c` summed
//! over it), `W` their total and `T` the threads:
//! C1. [Top.] `s` is in the top when `w(s) > W / 4T`: a set closed under
//!     taking the parent.
//! C2. [Subtrees.] The other supernodes whose parent is in the top (or
//!     that have none) are roots; the subtree of a root `r` is the run of
//!     supernodes `[r + 1 − size(r), r]` (the supernodes are in
//!     postorder; checked: every supernode of the run has its parent in
//!     the run, or the cut is given up).
//! C3. [Tasks.] Consecutive subtrees with no supernode of the top between
//!     them are joined into one task until it holds `1/4T` of the entries
//!     below the top. A task is a run of supernodes, hence a run of
//!     columns.
//! The cut is kept only if there are two tasks and `PAR_SOLVE` entries
//! below the top; without it S3 runs as written.
//!
//! S0′. \[Kernel path; task L1.8.\] For a supernode `s` with `n_c(s) ≥ 2`
//!     and `n_r(s) ≥ kernel.solve_min_rows()` ([`DenseKernel::solve_min_rows`]):
//!     gather `g ← (y_{s₀..s₁}, y[R_s])` into the tail of the factor's work
//!     vector (allocated by the factorization: `N + max_s n_r(s)` scalars),
//!     run [`DenseKernel::solve_unit_lower`] (S1) or
//!     [`DenseKernel::solve_unit_lower_t`] (S3) on `g`, and scatter back —
//!     forward: all of `g`; backward: its first `n_c` entries. Otherwise
//!     the loops of S1/S3. The gather and the scatter are copies (exact),
//!     and the provided methods do, entry by entry, the operations of the
//!     loops in the same order (Algorithms V and W of Chapter 5.16), so the
//!     solution does not depend on the path (invariant (D4)). A supernode
//!     of one column keeps the plain loops whatever the kernel: its
//!     backward step sums the column in one accumulator, not by step D of
//!     Algorithm W, and sending it through the hook would change the bits
//!     of the second edition. The work vector holds no state between two
//!     solves: every entry of `g` is written by the gather before it is
//!     read, so nothing accumulates there. (Since task NV4 `NaiveDense`
//!     takes this path in `f64` for `n_r ≥ 24`, the threshold of its
//!     `solve_min_rows`, on the vectorized Algorithms V′ and W′ of Chapter
//!     5.16.1; `FaerDense` and the other scalar types keep the loops.)
//!
//! ## Algorithm S′ (Solve with the `LBLᵀ` factor)
//! Algorithm S with: `y ← P′ x` by `fwd′`; the blocks walked by their
//! pivot ranges and their remapped rows (delayed rows, then `R_s`); in S1
//! and S3 the slot `(k+1, k)` of a `2×2` block is skipped (it holds
//! `e₂₁`, not an entry of `L`); S2 runs block by block right after S1 (the
//! pivots of a block are final once its forward step is done), and a
//! `2×2` block solves `E [y_k; y_{k+1}] = [b_k; b_{k+1}]` by Cramer's rule.
//! Every block takes the general loops (no one-column special case), so
//! S0′ applies to any block with `n_c ≥ 1`, with the marks `skip` of the
//! first columns of its pairs; S2 of the block runs after its forward hook
//! (the division of `y_j` reads nothing the later columns write and writes
//! nothing they read: the same bits as the interleaved loop).
//! Nothing is allocated (L5); the pivot pairs never cross a block (L8).
//!
//! ## Invariants
//! (L1) The supernodes partition `0..N` into runs in increasing order;
//!      `R_s` is sorted, its rows are `≥ s₁`, and every row of `R_s` lies
//!      in the columns of an ancestor of `s`.
//! (L2) `|R_s| = c_{s₁−1} − 1` (the pattern of the last column, Liu 1990).
//! (L3) `Σ_s (ncols(ncols+1)/2 + deg · ncols) = Σ_j c_j + zeros(A5)`:
//!      the stored lower parts are the structural factor plus the counted
//!      zeros of the relaxation; with `relax_zeros = 0`, exactly
//!      [`Pattern::cholesky_nnz`].
//! (L4) Every `(d, a, b)` of A7 has `d < s`, `R_d[a..b) ⊆ [s₀, s₁)` and
//!      `R_d[b..] ⊆ R_s`.
//! (L5) [`KktSolver::solve`] allocates nothing (its work vector belongs to
//!      the factor; on several threads, step S3′, this is said of the solve
//!      itself and not of the thread pool it hands the tasks to) and reads
//!      the factor only — on the kernel path of S0′
//!      too (the gather area is part of the work vector), and from the
//!      first call: the mutex around the work vector is primed (locked and
//!      released once) by the factorization and by a clone, because where
//!      the standard library's mutex is a lazily boxed `pthread_mutex_t`
//!      (macOS) the box is allocated at the first lock (issue #7).
//! (L6) The factorization is a deterministic function of its inputs:
//!      no threads, no hashing, the same operations in the same order —
//!      two factorizations of the same matrix are equal bit for bit.
//! (L7) In the `LBLᵀ` path the pivot ranges of the blocks partition `0..N`,
//!      `fwd′` is a permutation, and every analyzed column is eliminated
//!      exactly once (`pos` is a permutation of `0..N`).
//! (L8) A `2×2` block lies inside one block of pivots (intranodal):
//!      `pivot_2x2[k] = true` comes in pairs `(k, k+1)`, `k+1` in the same
//!      block.
//! (L9) A delayed column is received by the parent supernode of the block
//!      that delayed it and nowhere else; its row of `L` stays in that
//!      block.
//! (L10) In the `LBLᵀ` path the reference scale an own column `j` of `s`
//!      brings to M3 is at least `|t|` for every term `t` of every update
//!      its diagonal received in M2 (one term per `1×1` pivot or `2×2`
//!      block of the descendant), and at least the update's sum: the
//!      kernel path and the simplicial path record the same terms, so the
//!      verdict of M3 on a column does not depend on the path (the test
//!      `cancelled_updates_on_the_kernel_path_are_a_zero_pivot`).
//! (L11) With [`Regularization::none`], the factor of
//!      [`KktForm::Indefinite`] equals bit for bit the factor of
//!      `Augmented { n_primal: i.negative, n_dual: i.positive }` on the same
//!      pattern, ordering and options, `i` the inertia the first returned:
//!      the second succeeds with the same inertia, the same pivot order,
//!      the same blocks and pivots (the test
//!      `indefinite_is_augmented_with_the_found_inertia_bit_for_bit`). And
//!      when `Augmented` fails with `WrongInertia { found }`, `found.zero =
//!      0`, `Indefinite` returns `found` or [`KktError::ZeroPivot`] (M7).
//! (S6), (S6′), (S10) as in Chapter 5.14, checked in steps N4–N5 and asserted in
//!      debug builds. [`SymbolicLdl::check_invariants`] checks (L1)–(L4);
//!      the test `kkt_no_alloc` checks (L5) with a counting allocator (0
//!      allocations in the first and the second solve, with a clone of
//!      the factor, and in a refined solve with a reused workspace), the
//!      tests check (L6) by comparing two factors.
//!
//! ## What was read
//! CHOLMOD (Chen, Davis, Hager & Rajamanickam 2008: §2.2 analyze, §2.3
//! the supernodal left-looking numeric phase and its relaxed amalgamation
//! parameters `nrelax`, `zrelax`); faer 0.24.4
//! `sparse::linalg::cholesky::supernodal` (the fundamental-supernode test,
//! the merge rule on adjacent children, the storage of a supernode as one
//! column-major block with `Δ` on its diagonal, the per-supernode row
//! structure that drives the left-looking updates) and `amd::postorder`;
//! Liu, Ng & Peyton 1993 (supernodes), Ng & Peyton 1993 (left-looking
//! supernodal), Liu 1992 (multifrontal memory) — read, not copied.
//!
//! For Algorithm M (L1.6b): Duff & Reid 1983 (delayed pivots in the
//! multifrontal method), Duff 2004 (MA57: the threshold test among the
//! fully summed variables, the treatment of delays), Vanderbei 1995
//! (quasi-definite matrices factorize with `1×1` pivots in any order:
//! why the regularized path needs none), faer 0.24.4
//! `linalg::cholesky::bunch_kaufman::factor` (read to confirm that a
//! column with no off-diagonal entry is taken as a `1×1` pivot without
//! elimination, which is what M3 relies on from `sytrf`) — read, not
//! copied.
//!
//! ## References
//! See Chapter 5.14; Chen, Davis, Hager & Rajamanickam, "Algorithm 887:
//! CHOLMOD", ACM TOMS 35(3), 2008; Liu, Ng & Peyton, "On finding
//! supernodes for sparse matrix computations", SIAM J. Matrix Anal. Appl.
//! 14(1), 1993; Ng & Peyton, "Block sparse Cholesky algorithms on advanced
//! uniprocessor computers", SIAM J. Sci. Comput. 14(5), 1993; Liu, "The
//! multifrontal method for sparse matrix solution: theory and practice",
//! SIAM Review 34(1), 1992; Liu, "The role of elimination trees in sparse
//! factorization", SIAM J. Matrix Anal. Appl. 11(1), 1990; Davis, *Direct
//! Methods for Sparse Linear Systems* (2006), ch. 4; Ashcraft & Grimes,
//! "The influence of relaxed supernode partitions on the multifrontal
//! method", ACM TOMS 15(4), 1989 (relaxed amalgamation); Duff & Reid, "The
//! multifrontal solution of indefinite sparse symmetric linear systems",
//! ACM TOMS 9(3), 1983; Duff, "MA57 — a code for the solution of sparse
//! symmetric definite and indefinite systems", ACM TOMS 30(2), 2004;
//! Vanderbei, "Symmetric quasi-definite matrices", SIAM J. Optim. 5(1),
//! 1995; Bunch & Kaufman, "Some stable methods for calculating inertia
//! and solving symmetric linear systems", Math. Comp. 31, 1977.

use core::marker::PhantomData;
use std::sync::{Arc, Mutex};

use crate::dense::dot4 as dot;
use crate::factor::count_f64;
use crate::kkt::{
    assemble_regularized, check_form_regularization, check_inertia, check_regularization,
    count_inertia, first_zero_pivot, lower_with_diagonal, pivot_signs,
};
use crate::perm::{etree_counts, idx32};
use crate::real::{Real, is_exact_zero, le, le_exact, lt};
use crate::{
    CscMatrix, DenseBlock, DenseKernel, Inertia, KktError, KktForm, KktSolver, NaiveDense,
    Ordering, OrderingTarget, Pattern, Perm, Regularization, SparseError,
};

/// "No node".
const NONE: u32 = u32::MAX;

/// Panel width of Algorithm D (a blocking size for the dense kernels, not
/// a numerical threshold).
pub const PANEL: usize = 32;

/// Step U0: the scalars one gathered operand of Algorithm U may hold
/// before the update is done by panels (8 MB of `f64`; a blocking size,
/// not a numerical threshold).
const UPDATE_SCRATCH: usize = 1 << 20;

/// Step A5: the largest fraction of explicit zeros a relaxed supernode of
/// at most the given number of columns may hold, in per mille — CHOLMOD's
/// `nrelax[1..3]`/`zrelax` defaults (`16: 0.8`, `48: 0.1`, else `0.05`),
/// which faer 0.24 uses too. The first cutoff (always merge up to
/// `relax_zeros` columns) is [`SupernodalOptions::relax_zeros`].
pub const RELAX_CUTOFFS: [(usize, usize); 3] = [(16, 800), (48, 100), (usize::MAX, 50)];

/// Options of the supernodal factorization (steps A5 and N3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SupernodalOptions {
    /// Relaxed amalgamation (step A5): a child supernode is merged into
    /// its parent whenever the merged supernode has at most this many
    /// columns, and beyond that when the fraction of explicit zeros it
    /// adds stays under CHOLMOD's cutoffs ([`RELAX_CUTOFFS`]); `0` keeps
    /// the fundamental supernodes (no explicit zero). Default `4`
    /// (CHOLMOD's `nrelax[0]`).
    pub relax_zeros: usize,
    /// Below this many columns a supernode is handled by the simplicial
    /// path (column by column, plain loops) instead of the dense kernel;
    /// an update by a descendant narrower than this takes the plain loops
    /// too. Default `8`.
    pub min_supernode_cols: usize,
    /// The simplicial/supernodal switch (step A3′): when the flop count of
    /// the factorization per stored entry of `L`, `(Σ_j c_j + Σ_j
    /// c_j(c_j+1)/2) / Σ_j c_j`, is at most this, the matrix is too sparse
    /// for dense blocks to pay: the fundamental supernodes are kept (no
    /// relaxation, no explicit zero) and every supernode takes the
    /// simplicial path. `0` forces the supernodal structure, `∞` the
    /// simplicial one. Default `40` (CHOLMOD's `supernodal_switch`, faer's
    /// `AUTO`).
    pub supernodal_switch: f64,
    /// `LBLᵀ` path only (Algorithm M, step M3): a pivot whose magnitude is
    /// at most this fraction of the largest entry of its column in the
    /// diagonal block of its supernode is a zero pivot and is delayed to
    /// the parent supernode (a `2×2` block: its determinant against the
    /// product of the two columns' largest entries). Relative, so that a
    /// pivot that is zero up to rounding is caught and a merely small one
    /// is kept. Default `10⁻¹⁴`.
    pub zero_pivot_tol: f64,
    /// `LBLᵀ` path only (Algorithm M, step M4): the threshold `u` of the
    /// growth test. A pivot whose column of `L` below the diagonal block
    /// has an entry above `1/u` is delayed to the parent supernode, where
    /// the large entry's row is a candidate partner (the threshold partial
    /// pivoting of MA57 among the fully summed variables). Default `10⁻⁸`
    /// (Ipopt's setting for MA57 on interior-point systems: it stops the
    /// growth that turns the pivots below into rounding noise and leaves
    /// the merely small pivots of a barrier method alone).
    pub pivot_threshold: f64,
    /// Threads of the numeric phase (steps N3b and D3 of Algorithm N, step
    /// M2 of the `LBLᵀ` path) and of the backward half of the solve (step
    /// S3′ of Algorithm S): `1` (the default) is sequential, `0` one per
    /// CPU. The factor and the solutions are the same for every value,
    /// bit for bit. Ignored — sequential — without the feature `parallel`.
    /// On the `LBLᵀ` path the threads also take the dense pivoted
    /// factorization of the wide blocks (`sytrf`, step M3); its solves
    /// are sequential.
    pub threads: usize,
}

impl Default for SupernodalOptions {
    fn default() -> Self {
        Self {
            relax_zeros: 4,
            min_supernode_cols: 8,
            supernodal_switch: 40.0,
            zero_pivot_tol: 1e-14,
            pivot_threshold: 1e-8,
            threads: 1,
        }
    }
}

/// What the solves need of the symbolic phase, shared by the symbolic and
/// the numeric objects (an `Arc`: a [`NumericLdl`] solves after its
/// [`SymbolicLdl`] is dropped, and never with another one's structure).
#[derive(Debug)]
struct Structure {
    n: usize,
    /// `π` (step A2′): `fwd[k]` the original row eliminated `k`-th.
    perm: Perm,
    /// Supernode boundaries (`n_supernodes + 1` entries).
    supernodes: Vec<u32>,
    /// `R_s` for every supernode, CSR.
    row_ptr: Vec<usize>,
    row_idx: Vec<u32>,
    /// The cut of Algorithm C, when step S3′ applies.
    cut: Option<Cut>,
}

/// The cut of the supernodal tree (Algorithm C).
#[derive(Debug)]
struct Cut {
    /// The supernodes of the top, increasing.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))] // never built without the feature
    top: Vec<u32>,
    /// The tasks: runs `[a, b)` of supernodes, increasing.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    tasks: Vec<(u32, u32)>,
    /// The largest `n_r` of a supernode below the top.
    rows: usize,
}

impl Cut {
    /// What the work vector of a solve holds for step S3′ beyond that of
    /// S1–S3: the copy of `y` and one gather area per task.
    fn work_len(&self, n: usize) -> usize {
        n + self.tasks.len() * self.rows
    }
}

/// Algorithm C for `threads` threads; `None` when S3 stays as written.
#[cfg(feature = "parallel")]
fn tree_cut(bounds: &[u32], row_ptr: &[usize], row_idx: &[u32], threads: usize) -> Option<Cut> {
    if threads <= 1 {
        return None;
    }
    let ns = bounds.len() - 1;
    let none = usize::MAX;
    let deg = |s: usize| row_ptr[s + 1] - row_ptr[s];
    let ncols = |s: usize| (bounds[s + 1] - bounds[s]) as usize;
    let own = |s: usize| ncols(s) * (ncols(s) + deg(s));
    let mut parent = vec![none; ns];
    let mut w: Vec<usize> = (0..ns).map(own).collect();
    let mut size = vec![1_usize; ns];
    for s in 0..ns {
        if deg(s) > 0 {
            let r = row_idx[row_ptr[s]];
            let p = bounds.partition_point(|&b| b <= r) - 1;
            if p <= s {
                return None;
            }
            parent[s] = p;
            w[p] += w[s];
            size[p] += size[s];
        }
    }
    // C1.
    let total: usize = (0..ns).map(own).sum();
    let lim = total / (4 * threads);
    let below: usize = (0..ns).filter(|&s| w[s] <= lim).map(own).sum();
    if below < PAR_SOLVE {
        return None;
    }
    let target = below / (4 * threads);
    // C2, C3.
    let mut cut = Cut {
        top: Vec::new(),
        tasks: Vec::new(),
        rows: 0,
    };
    let mut open: Option<(usize, usize, usize)> = None; // first, end, entries
    for s in 0..ns {
        if w[s] > lim {
            cut.top.push(idx32(s));
            if let Some((a, b, _)) = open.take() {
                cut.tasks.push((idx32(a), idx32(b)));
            }
            continue;
        }
        cut.rows = cut.rows.max(ncols(s) + deg(s));
        if parent[s] != none && w[parent[s]] <= lim {
            continue;
        }
        let first = s + 1 - size[s];
        if (first..s).any(|d| parent[d] == none || parent[d] > s) {
            return None;
        }
        let (a, _, got) = match open.take() {
            Some((a, b, got)) if b == first => (a, b, got),
            Some((a, b, _)) => {
                cut.tasks.push((idx32(a), idx32(b)));
                (first, first, 0)
            }
            None => (first, first, 0),
        };
        if got + w[s] >= target {
            cut.tasks.push((idx32(a), idx32(s + 1)));
        } else {
            open = Some((a, s + 1, got + w[s]));
        }
    }
    if let Some((a, b, _)) = open {
        cut.tasks.push((idx32(a), idx32(b)));
    }
    (cut.tasks.len() >= 2).then_some(cut)
}

#[cfg(not(feature = "parallel"))]
fn tree_cut(_: &[u32], _: &[usize], _: &[u32], _: usize) -> Option<Cut> {
    None
}

impl Structure {
    #[inline]
    fn n_supernodes(&self) -> usize {
        self.supernodes.len() - 1
    }

    #[inline]
    fn cols(&self, s: usize) -> (usize, usize) {
        (self.supernodes[s] as usize, self.supernodes[s + 1] as usize)
    }

    #[inline]
    fn pattern(&self, s: usize) -> &[u32] {
        &self.row_idx[self.row_ptr[s]..self.row_ptr[s + 1]]
    }
}

/// The symbolic factor of [`SupernodalLdl`] (Algorithm A): permutation,
/// elimination tree, supernode partition and the row pattern of every
/// supernode, plus (private) the scatter map of `K` and the descendant
/// lists of the left-looking numeric phase.
#[derive(Clone, Debug)]
pub struct SymbolicLdl {
    /// The fill-reducing permutation used (`fwd[k]` = the original row
    /// eliminated `k`-th): the ordering's, postordered (step A2′).
    pub perm: Perm,
    /// Parent of each column (permuted numbering) in the elimination tree;
    /// `u32::MAX` for a root.
    pub etree: Vec<u32>,
    /// Supernode boundaries over the permuted columns: supernode `s` is
    /// the columns `supernodes[s]..supernodes[s + 1]` (`n_supernodes + 1`
    /// entries).
    pub supernodes: Vec<u32>,
    /// Row pattern `R_s` of each supernode (the rows below its diagonal
    /// block, permuted numbering, increasing): `row_idx[row_ptr[s]..row_ptr[s + 1]]`.
    pub row_ptr: Vec<usize>,
    /// See [`SymbolicLdl::row_ptr`].
    pub row_idx: Vec<u32>,
    /// Stored length of the factor: `Σ_s nrows(s) · ncols(s)` (step A9).
    pub nnz_l: usize,
    /// The form the pattern was analyzed for.
    pub form: KktForm,
    /// `L₀` (step A1), the pattern the numeric phase assembles on.
    lower: Pattern,
    /// Step A8: for entry `p` of `lower`, its supernode and the offset in
    /// the block.
    sc_super: Vec<u32>,
    sc_off: Vec<usize>,
    /// Step A7: the `(d, a, b)` of every supernode, CSR by `s`.
    upd_ptr: Vec<usize>,
    upd_d: Vec<u32>,
    upd_from: Vec<u32>,
    upd_to: Vec<u32>,
    /// The explicit zeros counted in step A5 (invariant (L3)).
    relax_zeros: usize,
    /// The column counts `c_j` of Algorithm E (invariant (L3)).
    counts: Vec<usize>,
    /// Step A3′: the simplicial structure was chosen.
    simplicial: bool,
    shared: Arc<Structure>,
}

impl SymbolicLdl {
    /// Number of supernodes.
    pub fn n_supernodes(&self) -> usize {
        self.shared.n_supernodes()
    }

    /// `true` if the switch of step A3′ chose the simplicial structure
    /// (fundamental supernodes, plain loops), `false` for the supernodal
    /// one (relaxed supernodes, dense kernels).
    pub fn is_simplicial(&self) -> bool {
        self.simplicial
    }

    /// The explicit zeros the relaxed amalgamation added to the lower
    /// parts of the blocks (step A5): `0` with `relax_zeros = 0`.
    pub fn relaxation_zeros(&self) -> usize {
        self.relax_zeros
    }

    /// Checks invariants (L1)–(L4).
    #[allow(clippy::too_many_lines)] // the four invariants in one place
    pub fn check_invariants(&self) -> Result<(), SparseError> {
        let st = &self.shared;
        let n = st.n;
        let ns = st.n_supernodes();
        let bad = |what: String| SparseError::Malformed(what);
        if self.perm.len() != n || st.perm != self.perm {
            return Err(bad("(L1): permutation and structure disagree".into()));
        }
        self.perm.check_invariants()?;
        if st.supernodes.len() != self.supernodes.len()
            || st.supernodes != self.supernodes
            || st.row_ptr != self.row_ptr
            || st.row_idx != self.row_idx
        {
            return Err(bad("(L1): public fields and structure disagree".into()));
        }
        if st.supernodes.first() != Some(&0) || st.supernodes.last().map(|&x| x as usize) != Some(n)
        {
            return Err(bad("(L1): supernodes do not cover 0..N".into()));
        }
        let mut super_of = vec![NONE; n];
        let mut lower_stored = 0_usize;
        let mut stored = 0_usize;
        for s in 0..ns {
            let (s0, s1) = st.cols(s);
            if s1 <= s0 {
                return Err(bad(format!("(L1): supernode {s} is empty or decreasing")));
            }
            super_of[s0..s1].fill(idx32(s));
            let pat = st.pattern(s);
            for (q, &r) in pat.iter().enumerate() {
                if (r as usize) < s1 || (q > 0 && pat[q - 1] >= r) {
                    return Err(bad(format!(
                        "(L1): pattern of supernode {s} not sorted above it"
                    )));
                }
            }
            // (L2)
            if pat.len() + 1 != self.counts[s1 - 1] {
                return Err(bad(format!(
                    "(L2): supernode {s} has {} rows, column count says {}",
                    pat.len(),
                    self.counts[s1 - 1] - 1
                )));
            }
            let nc = s1 - s0;
            lower_stored += nc * (nc + 1) / 2 + pat.len() * nc;
            stored += (nc + pat.len()) * nc;
        }
        // (L1): rows of R_s in ancestors of s.
        for s in 0..ns {
            let (_, s1) = st.cols(s);
            let mut anc = self.etree[s1 - 1];
            let mut pat = st.pattern(s).iter().peekable();
            while let Some(&&r) = pat.peek() {
                if anc == NONE {
                    return Err(bad(format!(
                        "(L1): row {r} of supernode {s} is in no ancestor"
                    )));
                }
                let a = super_of[anc as usize] as usize;
                let (a0, a1) = st.cols(a);
                while let Some(&&r) = pat.peek() {
                    if (r as usize) < a1 {
                        if (r as usize) < a0 {
                            return Err(bad(format!(
                                "(L1): row {r} of supernode {s} is in no ancestor"
                            )));
                        }
                        pat.next();
                    } else {
                        break;
                    }
                }
                anc = self.etree[a1 - 1];
            }
        }
        // (L3)
        let structural: usize = self.counts.iter().sum();
        if lower_stored != structural + self.relax_zeros || stored != self.nnz_l {
            return Err(bad(format!(
                "(L3): stored lower {lower_stored} ≠ structural {structural} + zeros {}",
                self.relax_zeros
            )));
        }
        // (L4)
        for s in 0..ns {
            let (s0, s1) = st.cols(s);
            for u in self.upd_ptr[s]..self.upd_ptr[s + 1] {
                let d = self.upd_d[u] as usize;
                let (a, b) = (self.upd_from[u] as usize, self.upd_to[u] as usize);
                let pd = st.pattern(d);
                let pat_s = st.pattern(s);
                if d >= s
                    || a >= b
                    || b > pd.len()
                    || pd[a..b]
                        .iter()
                        .any(|&r| (r as usize) < s0 || (r as usize) >= s1)
                    || pd[b..].iter().any(|&r| pat_s.binary_search(&r).is_err())
                {
                    return Err(bad(format!(
                        "(L4): update ({d}, {a}, {b}) of supernode {s}"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// The numeric factor of [`SupernodalLdl`]: `P K_reg Pᵀ = L̂ Δ̂ L̂ᵀ` with
/// `L̂` by blocks (column-major, `Δ̂` on the diagonal, the unit diagonal of
/// `L̂` implicit), in the caller's units (step N4). For the `LDLᵀ` of
/// Algorithm N (both regularized systems) `Δ̂` is diagonal, the blocks are
/// the symbolic supernodes and `P` is [`SymbolicLdl::perm`]. For the
/// `LBLᵀ` of Algorithm M (the unregularized augmented system) `Δ̂` has
/// `2×2` blocks — `pivot_2x2` true on both their columns, `e₂₁` stored in
/// the block at the slot `(k + 1, k)` where `L̂` has an implicit zero —,
/// `P` is the pivot order [`NumericLdl::perm`], and the blocks' pivot
/// ranges and rows are [`NumericLdl::supernodes`] and [`NumericLdl::rows`]
/// (delayed pivots move columns between blocks).
#[derive(Clone, Debug)]
pub struct NumericLdl<T: Real = f64> {
    /// One block per supernode: `nrows(s) × ncols(s)`, column-major.
    pub blocks: Vec<DenseBlock<T>>,
    /// `Δ̂` in pivot order (`diag[k]` = the pivot of permuted column `k`,
    /// in the caller's units: step N4).
    pub diag: Vec<T>,
    /// `2×2` pivot marks, in pivot order: `true` on both columns of a
    /// `2×2` block (`LBLᵀ`); all `false` for `LDLᵀ`.
    pub pivot_2x2: Vec<bool>,
    /// The inertia of the factor (S6).
    pub inertia: Inertia,
    /// Pivots that dynamic regularization bumped (step K3), of both signs,
    /// counted as they are bumped.
    pub bumped: usize,
    /// `s` of step K2′ (powers of two), original numbering.
    scale: Vec<T>,
    shared: Arc<Structure>,
    /// The work vector of Algorithm S (`N + max_s n_r(s)` scalars: `y`,
    /// then the gather area of step S0′), allocated by the factorization.
    scratch: SolveScratch<T>,
    /// `Some` for an `LBLᵀ` factor (Algorithm M).
    lblt: Option<Lblt>,
    /// The scratch blocks of Algorithms U and D, kept for step N2′ (a
    /// factorization grows them to the largest operands it gathers; freed
    /// and grown again at every factorization they are memory the
    /// allocator holds twice).
    work: Scratch<T>,
}

/// The work vector of [`KktSolver::solve`], allocated once by the
/// factorization; a mutex so that a shared factor stays `Sync` (a second
/// thread solving with the same factor at the same moment gets a
/// temporary vector instead of waiting).
struct SolveScratch<T>(Mutex<Vec<T>>);

impl<T: Real> SolveScratch<T> {
    /// `N + max_s n_r(s)` zeros, and what step S3′ adds.
    fn new(st: &Structure, blocks: &[DenseBlock<T>]) -> Self {
        let rows = blocks.iter().map(|b| b.rows).max().unwrap_or(0);
        let more = st.cut.as_ref().map_or(0, |c| c.work_len(st.n));
        Self::primed(vec![T::ZERO; st.n + rows + more])
    }
}

impl<T> SolveScratch<T> {
    /// `v` behind a mutex already locked and released once (L5): the
    /// first solve does not allocate the lazily boxed mutex of the
    /// targets without futexes.
    fn primed(v: Vec<T>) -> Self {
        let m = Mutex::new(v);
        drop(m.try_lock());
        Self(m)
    }
}

impl<T: Real> NumericLdl<T> {
    /// The length of the work vector of Algorithm S.
    fn work_len(&self) -> usize {
        let st = &self.shared;
        let more = st.cut.as_ref().map_or(0, |c| c.work_len(st.n));
        st.n + self.blocks.iter().map(|b| b.rows).max().unwrap_or(0) + more
    }
}

impl<T: Clone> Clone for SolveScratch<T> {
    fn clone(&self) -> Self {
        let v = match self.0.lock() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        Self::primed(v)
    }
}

impl<T> core::fmt::Debug for SolveScratch<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("SolveScratch")
    }
}

impl<T: Real> NumericLdl<T> {
    /// The order `N` of the factor.
    pub fn order(&self) -> usize {
        self.shared.n
    }

    /// Number of supernodes.
    pub fn n_supernodes(&self) -> usize {
        self.shared.n_supernodes()
    }

    /// The permutation of the factor (`fwd[k]` = the original row of pivot
    /// `k`): the symbolic one (step A2′) for `LDLᵀ`, the pivot order `fwd′`
    /// of Algorithm M for `LBLᵀ`.
    pub fn perm(&self) -> &Perm {
        match &self.lblt {
            Some(l) => &l.perm,
            None => &self.shared.perm,
        }
    }

    /// `true` for an `LBLᵀ` factor (Algorithm M: `2×2` pivots and delayed
    /// pivots possible — the unregularized augmented system), `false` for
    /// the `LDLᵀ` of Algorithm N.
    pub fn is_pivoted(&self) -> bool {
        self.lblt.is_some()
    }

    /// Pivots delayed to a parent supernode in Algorithm M (step M5),
    /// counted once per delay; `0` for `LDLᵀ`.
    pub fn delayed(&self) -> usize {
        self.lblt.as_ref().map_or(0, |l| l.delayed)
    }

    /// The blocks' boundaries in pivot order (`n_supernodes + 1` entries):
    /// `blocks[s]` holds the pivots `supernodes()[s]..supernodes()[s + 1]`.
    /// The symbolic supernodes for `LDLᵀ`; with delayed pivots a block may
    /// hold more or fewer columns than its supernode.
    pub fn supernodes(&self) -> &[u32] {
        match &self.lblt {
            Some(l) => &l.starts,
            None => &self.shared.supernodes,
        }
    }

    /// The rows of `blocks[s]` below its diagonal block, in pivot order:
    /// row `ncols + q` of the block is the pivot `rows(s)[q]` (for `LBLᵀ`,
    /// the delayed rows of the block come first, then its pattern).
    pub fn rows(&self, s: usize) -> &[u32] {
        match &self.lblt {
            Some(l) => &l.row_idx[l.row_ptr[s]..l.row_ptr[s + 1]],
            None => self.shared.pattern(s),
        }
    }

    /// The equilibration `s` of step K2′ (powers of two, original
    /// numbering): the stored factor is of `P K_reg Pᵀ`, the pivots of the
    /// equilibrated matrix being `d_k · s_{fwd[k]}²`.
    pub fn scale(&self) -> &[T] {
        &self.scale
    }
}

/// Our own supernodal `LDLᵀ` (D10; Chapter 5.17): analyze (ordering,
/// elimination tree, relaxed supernodes, pattern of `L`), factorize
/// (left-looking supernodal with the dense kernel `K` on the diagonal and
/// update blocks, pivot bumping with the expected signs, regularization
/// policy of Chapter 5.14), solve (block forward/diagonal/backward sweeps
/// without allocation). Generic in the scalar `T`; `K` is [`NaiveDense`]
/// by default and `FaerDense` with the `faer` feature.
///
/// ```
/// use xingo_sparse::{Amd, Col, CscMatrix, KktForm, KktSolver, Refinement, Regularization, Row, SupernodalLdl};
/// // K = [−D, Aᵀ; A, 0] with D = diag(1, 2), A = [1 1]: lower triangle.
/// let k = CscMatrix::from_triplets(3, 3, &[
///     (Row(0), Col(0), -1.0), (Row(2), Col(0), 1.0),
///     (Row(1), Col(1), -2.0), (Row(2), Col(1), 1.0),
/// ])
/// .unwrap();
/// let form = KktForm::Augmented { n_primal: 2, n_dual: 1 };
/// let solver = SupernodalLdl::<f64>::default(); // NaiveDense kernels, no dependency
/// let sym = solver.analyze(&k.pattern(), form, &Amd::default()).unwrap();
/// let (num, inertia) = solver.factorize(&sym, &k, Regularization::default()).unwrap();
/// assert_eq!(Some(inertia), form.expected_inertia(3)); // (S6): 1 positive, 2 negative
/// let b = [1.0, 0.0, 3.0];
/// let mut x = [0.0; 3];
/// let report = solver.solve_refined(&num, &k, &b, &mut x, Refinement::default());
/// assert!(report.converged && report.residual <= 1e-12);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct SupernodalLdl<T: Real = f64, K: DenseKernel<T> = NaiveDense> {
    /// Amalgamation and path-selection options.
    pub opts: SupernodalOptions,
    kernel: K,
    _t: PhantomData<T>,
}

impl<T: Real, K: DenseKernel<T> + Default> Default for SupernodalLdl<T, K> {
    fn default() -> Self {
        Self::new(K::default(), SupernodalOptions::default())
    }
}

impl<T: Real, K: DenseKernel<T>> SupernodalLdl<T, K> {
    /// A solver with the given dense kernel and options.
    pub fn new(kernel: K, opts: SupernodalOptions) -> Self {
        Self {
            opts,
            kernel,
            _t: PhantomData,
        }
    }

    /// The dense kernel.
    pub fn kernel(&self) -> &K {
        &self.kernel
    }
}

/// Step A5: accept the merge of a child group into its parent supernode?
fn accept_merge(
    relax_zeros: usize,
    child_size: usize,
    child_degree: usize,
    child_zeros: usize,
    parent_size: usize,
    parent_degree: usize,
) -> Option<usize> {
    if relax_zeros == 0 {
        return None;
    }
    let extra = (parent_size + parent_degree)
        .checked_sub(child_degree)
        .expect("(L1): a child's pattern lies in its parent's columns and pattern");
    let new_zeros = child_size * extra;
    let total = child_zeros + new_zeros;
    let w = child_size + parent_size;
    if new_zeros == 0 || w <= relax_zeros {
        return Some(total);
    }
    let entries = w * (w + 1) / 2 + parent_degree * w;
    let permille = RELAX_CUTOFFS
        .iter()
        .find(|&&(cols, _)| w <= cols)
        .map_or(0, |&(_, z)| z);
    (total * 1000 <= permille * entries).then_some(total)
}

/// Scratch blocks of Algorithms U and D, reused across supernodes (grown,
/// never shrunk, inside one factorization).
#[derive(Clone, Debug)]
struct Scratch<T: Real> {
    a: DenseBlock<T>,
    b: DenseBlock<T>,
    c: DenseBlock<T>,
    d: DenseBlock<T>,
}

impl<T: Real> Scratch<T> {
    fn new() -> Self {
        Self {
            a: DenseBlock::zeros(0, 0),
            b: DenseBlock::zeros(0, 0),
            c: DenseBlock::zeros(0, 0),
            d: DenseBlock::zeros(0, 0),
        }
    }
}

/// Sizes `blk` as `rows × cols` (new entries zero, old ones kept: the
/// caller overwrites what it reads).
fn fit<T: Real>(blk: &mut DenseBlock<T>, rows: usize, cols: usize) {
    blk.rows = rows;
    blk.cols = cols;
    blk.data.resize(rows * cols, T::ZERO);
}

/// A pivot failure inside a supernode, at a local column.
enum PivotError {
    Zero(usize),
    NotFinite(usize),
}

/// Step D1's pivot: the value to store as `d_k`, bumped if asked (step K3).
/// `Err(true)`: exactly zero without bumping; `Err(false)`: not finite.
#[inline]
fn pivot<T: Real>(d: T, sigma: i8, tau: Option<T>, beta: T, bumped: &mut usize) -> Result<T, bool> {
    if !d.is_finite() {
        return Err(false);
    }
    let sd = if sigma < 0 { -d } else { d };
    match tau {
        Some(t) => {
            if le(sd, t, T::ZERO) {
                *bumped += 1;
                return Ok(if sigma < 0 { -beta } else { beta });
            }
        }
        None => {
            if is_exact_zero(d) {
                return Err(true);
            }
        }
    }
    Ok(d)
}

/// Step D1 on the block `a`: columns `p..q`, rows up to `rows_end` (`q`
/// for a tile, `a.rows` for the simplicial path), the trailing columns
/// `k + 1..q` updated. `signs[k]`, `diag[k]` are indexed by the block's
/// column.
#[allow(clippy::too_many_arguments)] // the pieces of step D1, as in the chapter
fn ldl_scalar<T: Real>(
    a: &mut DenseBlock<T>,
    p: usize,
    q: usize,
    rows_end: usize,
    signs: &[i8],
    tau: Option<T>,
    beta: T,
    diag: &mut [T],
    bumped: &mut usize,
) -> Result<(), PivotError> {
    let nr = a.rows;
    let data = &mut a.data;
    for k in p..q {
        let ck = k * nr;
        let d = match pivot(data[ck + k], signs[k], tau, beta, bumped) {
            Ok(d) => d,
            Err(true) => return Err(PivotError::Zero(k)),
            Err(false) => return Err(PivotError::NotFinite(k)),
        };
        data[ck + k] = d;
        diag[k] = d;
        for x in &mut data[ck + k + 1..ck + rows_end] {
            *x = *x / d;
        }
        for j in k + 1..q {
            let t = data[ck + j] * d;
            let cj = j * nr;
            // a_ij -= l_ik (d l_jk) for i in j..rows_end.
            let (lo, hi) = data.split_at_mut(cj);
            let lk = &lo[ck + j..ck + rows_end];
            let aj = &mut hi[j..rows_end];
            for (x, &l) in aj.iter_mut().zip(lk) {
                *x -= l * t;
            }
        }
    }
    Ok(())
}

/// Copies rows `r0..r1` of column `col` of the block `a` (leading dimension
/// `a.rows`) into `dst`.
#[inline]
fn gather_col<T: Real>(a: &DenseBlock<T>, col: usize, r0: usize, r1: usize, dst: &mut [T]) {
    dst.copy_from_slice(&a.data[r0 + col * a.rows..r1 + col * a.rows]);
}

/// Writes `src` into rows `r0..r1` of column `col` of the block `a`.
#[inline]
fn scatter_col<T: Real>(a: &mut DenseBlock<T>, col: usize, r0: usize, r1: usize, src: &[T]) {
    a.data[r0 + col * a.rows..r1 + col * a.rows].copy_from_slice(src);
}

/// Step D3 on several threads from this many multiply-adds of a trailing
/// update on. A size of work, not a numerical threshold (as the next one).
#[cfg(feature = "parallel")]
const PAR_TRAILING: usize = 1 << 20;
/// Step M3 hands `sytrf` to the threads from this many columns of the
/// tile on (the kernel decides flush by flush).
#[cfg(feature = "parallel")]
const PAR_SYTRF_COLS: usize = 256;
/// Step N3b on several threads from this many multiply-adds of the updates
/// of a supernode on.
#[cfg(feature = "parallel")]
const PAR_UPDATE: usize = 1 << 21;

/// The threads of a factorization.
#[cfg(feature = "parallel")]
type Workers = rayon::ThreadPool;
/// Without the feature `parallel` there are none.
#[cfg(not(feature = "parallel"))]
enum Workers {}

/// Step S3′ from this many stored entries below the top of the cut on.
#[cfg(feature = "parallel")]
const PAR_SOLVE: usize = 1 << 18;

/// The threads [`SupernodalOptions::threads`] asks for (`0`: one per CPU).
fn pool_size(threads: usize) -> usize {
    if threads == 0 {
        std::thread::available_parallelism().map_or(1, core::num::NonZeroUsize::get)
    } else {
        threads
    }
}

/// The pool of `threads` threads (`0`: one per CPU), shared by every
/// factorization of the process that asks for as many; `None` for one
/// thread, and when the pool cannot be built (the sequential code runs:
/// the same factor).
#[cfg(feature = "parallel")]
fn workers(threads: usize) -> Option<Arc<Workers>> {
    static POOLS: Mutex<Vec<(usize, Arc<Workers>)>> = Mutex::new(Vec::new());
    let p = pool_size(threads);
    if p <= 1 {
        return None;
    }
    let mut pools = POOLS.lock().ok()?;
    if let Some((_, pool)) = pools.iter().find(|(q, _)| *q == p) {
        return Some(Arc::clone(pool));
    }
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(p)
            .thread_name(|i| format!("xingo-sparse-{i}"))
            .build()
            .ok()?,
    );
    pools.push((p, Arc::clone(&pool)));
    Some(pool)
}

#[cfg(not(feature = "parallel"))]
fn workers(_threads: usize) -> Option<Arc<Workers>> {
    None
}

/// The threads of one factorization: the pool and one scratch per thread,
/// grown as [`Scratch`] is and freed with the factorization.
struct Threads<T: Real> {
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))] // never built without the feature
    pool: Arc<Workers>,
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    ws: Vec<Mutex<Scratch<T>>>,
}

impl<T: Real> Threads<T> {
    /// `None` for one thread (and always without the feature `parallel`).
    fn new(threads: usize) -> Option<Self> {
        let pool = workers(threads)?;
        #[cfg(feature = "parallel")]
        let n = pool.current_num_threads();
        #[cfg(not(feature = "parallel"))]
        let n = 0;
        Some(Self {
            pool,
            ws: (0..n).map(|_| Mutex::new(Scratch::new())).collect(),
        })
    }

    /// The scratch of the calling thread of the pool.
    #[cfg(feature = "parallel")]
    fn scratch(&self) -> std::sync::MutexGuard<'_, Scratch<T>> {
        let t = rayon::current_thread_index().unwrap_or(0) % self.ws.len();
        self.ws[t]
            .lock()
            .expect("a scratch serves one task at a time")
    }
}

/// Step D3 on the threads of `pool`: the trailing update of the tile
/// `[p, q)` of the block `a`, with `wblk = L₂₁ Δ₁` (rows `q..`), one panel
/// of [`PANEL`] columns a task. A panel reads the columns of the tile and
/// writes its own.
#[cfg(feature = "parallel")]
fn trailing_on_threads<T: Real, K: DenseKernel<T>>(
    th: &Threads<T>,
    a: &mut DenseBlock<T>,
    p: usize,
    q: usize,
    wblk: &DenseBlock<T>,
    kernel: &K,
) {
    use rayon::prelude::*;
    let nr = a.rows;
    let (w, m) = (q - p, nr - q);
    let (tile, trailing) = a.data.split_at_mut(q * nr);
    let tile = &*tile;
    th.pool.install(|| {
        trailing
            .par_chunks_mut(PANEL * nr)
            .enumerate()
            .for_each(|(k, chunk)| {
                let c0 = q + k * PANEL;
                let wc = chunk.len() / nr;
                let c1 = c0 + wc;
                let rows = nr - c0;
                // A ← W[c0 − q.., :], B ← L₂₁[c0 − q..c1 − q, :], C ← A[c0.., c0..c1].
                let ws = &mut *th.scratch();
                let (ablk, bblk, cblk) = (&mut ws.a, &mut ws.c, &mut ws.d);
                fit(ablk, rows, w);
                fit(bblk, wc, w);
                fit(cblk, rows, wc);
                for j in 0..w {
                    ablk.data[j * rows..(j + 1) * rows]
                        .copy_from_slice(&wblk.data[(c0 - q) + j * m..(j + 1) * m]);
                    bblk.data[j * wc..(j + 1) * wc]
                        .copy_from_slice(&tile[c0 + (p + j) * nr..c1 + (p + j) * nr]);
                }
                for j in 0..wc {
                    cblk.data[j * rows..(j + 1) * rows]
                        .copy_from_slice(&chunk[c0 + j * nr..(j + 1) * nr]);
                }
                kernel.gemm_sub(ablk, bblk, cblk);
                for j in 0..wc {
                    chunk[c0 + j * nr..(j + 1) * nr]
                        .copy_from_slice(&cblk.data[j * rows..(j + 1) * rows]);
                }
            });
    });
}

/// Algorithm D on the block of one supernode (`signs`, `diag` indexed by
/// the block's columns).
#[allow(clippy::too_many_arguments)] // steps D1–D3 in one place
fn factor_block<T: Real, K: DenseKernel<T>>(
    a: &mut DenseBlock<T>,
    signs: &[i8],
    tau: Option<T>,
    beta: T,
    diag: &mut [T],
    bumped: &mut usize,
    kernel_path: bool,
    ws: &mut Scratch<T>,
    kernel: &K,
    par: Option<&Threads<T>>,
) -> Result<(), PivotError> {
    let (nr, nc) = (a.rows, a.cols);
    #[cfg(not(feature = "parallel"))]
    let _ = par;
    if !kernel_path {
        return ldl_scalar(a, 0, nc, nr, signs, tau, beta, diag, bumped);
    }
    let mut p = 0;
    while p < nc {
        let q = (p + PANEL).min(nc);
        let w = q - p;
        // D1.
        ldl_scalar(a, p, q, q, signs, tau, beta, diag, bumped)?;
        if q < nr {
            // D2: L̃ = L₁₁ Δ₁ (lower, diagonal d_k), A₂₁ gathered, solved, written back.
            let tile = &mut ws.b;
            fit(tile, w, w);
            tile.data.fill(T::ZERO);
            for j in 0..w {
                let d = diag[p + j];
                tile.data[j + j * w] = d;
                for i in j + 1..w {
                    tile.data[i + j * w] = a.data[(p + i) + (p + j) * nr] * d;
                }
            }
            let m = nr - q;
            let below = &mut ws.a;
            fit(below, m, w);
            for j in 0..w {
                gather_col(a, p + j, q, nr, &mut below.data[j * m..(j + 1) * m]);
            }
            kernel.trsm_lower(tile, below, true);
            for j in 0..w {
                scatter_col(a, p + j, q, nr, &below.data[j * m..(j + 1) * m]);
            }
            if q < nc {
                // D3: W = L₂₁ Δ₁ (the rows q..nr), then the trailing block by panels.
                let wblk = &mut ws.b;
                fit(wblk, m, w);
                for j in 0..w {
                    let d = diag[p + j];
                    for (x, &l) in wblk.data[j * m..(j + 1) * m]
                        .iter_mut()
                        .zip(&a.data[q + (p + j) * nr..(p + j + 1) * nr])
                    {
                        *x = l * d;
                    }
                }
                let mut c0 = q;
                // D3 on the threads: the panels write their own columns.
                #[cfg(feature = "parallel")]
                if let Some(pool) = par.filter(|_| (nc - q) * (nr - q) * w >= PAR_TRAILING) {
                    trailing_on_threads(pool, a, p, q, &*wblk, kernel);
                    c0 = nc;
                }
                while c0 < nc {
                    let c1 = (c0 + PANEL).min(nc);
                    let wc = c1 - c0;
                    let rows = nr - c0;
                    // A ← W[c0 − q.., :] (rows × w).
                    let ablk = &mut ws.a;
                    fit(ablk, rows, w);
                    for j in 0..w {
                        ablk.data[j * rows..(j + 1) * rows]
                            .copy_from_slice(&wblk.data[(c0 - q) + j * m..(j + 1) * m]);
                    }
                    // B ← L₂₁[c0 − q..c1 − q, :] (wc × w), from the block itself.
                    let bblk = &mut ws.c;
                    fit(bblk, wc, w);
                    for j in 0..w {
                        gather_col(a, p + j, c0, c1, &mut bblk.data[j * wc..(j + 1) * wc]);
                    }
                    // C ← A[c0.., c0..c1] (rows × wc), updated, written back.
                    let cblk = &mut ws.d;
                    fit(cblk, rows, wc);
                    for j in 0..wc {
                        gather_col(a, c0 + j, c0, nr, &mut cblk.data[j * rows..(j + 1) * rows]);
                    }
                    kernel.gemm_sub(ablk, bblk, cblk);
                    for j in 0..wc {
                        scatter_col(a, c0 + j, c0, nr, &cblk.data[j * rows..(j + 1) * rows]);
                    }
                    c0 = c1;
                }
            }
        }
        p = q;
    }
    Ok(())
}

/// Step N3b on the threads of `th`: the columns of the supernode `s` are
/// shared out in ranges, and each task applies to its range, in the order
/// of the sequential loop, the part of every update that falls in it.
/// Returns `false`, with nothing done, when the updates of `s` are too
/// small to share.
#[cfg(feature = "parallel")]
#[allow(clippy::too_many_arguments)] // the operands of step N3b
fn updates_on_threads<T: Real, K: DenseKernel<T>>(
    th: &Threads<T>,
    symbolic: &SymbolicLdl,
    s: usize,
    head: &[DenseBlock<T>],
    dhead: &[T],
    ls: &mut DenseBlock<T>,
    loc: &[u32],
    kernel_path: bool,
    min_cols: usize,
    kernel: &K,
) -> bool {
    use rayon::prelude::*;
    let st = &symbolic.shared;
    let (s0, s1) = st.cols(s);
    let nc = s1 - s0;
    let upd = symbolic.upd_ptr[s]..symbolic.upd_ptr[s + 1];
    if nc < 2 * PANEL {
        return false;
    }
    let mut work = 0_usize;
    for u in upd.clone() {
        let d = symbolic.upd_d[u] as usize;
        let (a, b) = (symbolic.upd_from[u] as usize, symbolic.upd_to[u] as usize);
        let (d0, d1) = st.cols(d);
        work = work.saturating_add((b - a) * (st.pattern(d).len() - a) * (d1 - d0));
    }
    if work < PAR_UPDATE {
        return false;
    }
    let threads = th.pool.current_num_threads();
    let wide = nc.div_ceil(4 * threads).max(PANEL / 2);
    let nrs = ls.rows;
    let cap = UPDATE_SCRATCH / threads;
    th.pool.install(|| {
        ls.data
            .par_chunks_mut(wide * nrs)
            .enumerate()
            .for_each(|(p, out)| {
                let c0 = s0 + p * wide;
                let c1 = c0 + out.len() / nrs;
                let ws = &mut *th.scratch();
                for u in upd.clone() {
                    let d = symbolic.upd_d[u] as usize;
                    let (a, b) = (symbolic.upd_from[u] as usize, symbolic.upd_to[u] as usize);
                    let (d0, d1) = st.cols(d);
                    let pat_d = st.pattern(d);
                    // The rows of `d` in the columns `[c0, c1)` of `s`.
                    let a1 = a + pat_d[a..b].partition_point(|&r| (r as usize) < c0);
                    let b1 = a + pat_d[a..b].partition_point(|&r| (r as usize) < c1);
                    if a1 == b1 {
                        continue;
                    }
                    let (ld, dd) = (&head[d], &dhead[d0..d1]);
                    if kernel_path && d1 - d0 >= min_cols {
                        update_kernel(ld, dd, pat_d, a1, b1, out, nrs, c0, loc, ws, kernel, cap);
                    } else {
                        update_scalar(ld, dd, pat_d, a1, b1, out, nrs, c0, loc);
                    }
                }
            });
    });
    true
}

/// Algorithm U, kernel path: `L_s ← L_s − L_d[a.., :] Δ_d L_d[a..b, :]ᵀ`
/// (lower part), `loc` mapping permuted rows to the rows of `s`'s block.
#[allow(clippy::too_many_arguments)] // steps U1–U3
fn update_kernel<T: Real, K: DenseKernel<T>>(
    ld: &DenseBlock<T>,
    dd: &[T],
    pat_d: &[u32],
    a: usize,
    b: usize,
    out: &mut [T],
    nrs: usize,
    s0: usize,
    loc: &[u32],
    ws: &mut Scratch<T>,
    kernel: &K,
    cap: usize,
) {
    let (nrd, ncd) = (ld.rows, ld.cols);
    let e = nrd - ncd;
    let (nm, nr) = (b - a, e - a);
    // U0: the panels. One of each when the operands are small.
    let mut j0 = 0;
    while j0 < nm {
        let rows = nr - j0;
        let width = (cap / rows).max(PANEL);
        let j1 = (j0 + width).min(nm);
        let wj = j1 - j0;
        // U2 (first half): `C ← 0`.
        let cb = &mut ws.c;
        fit(cb, rows, wj);
        cb.data.fill(T::ZERO);
        let mut k0 = 0;
        while k0 < ncd {
            let k1 = (k0 + width).min(ncd);
            let wk = k1 - k0;
            // U1.
            let ab = &mut ws.a;
            fit(ab, rows, wk);
            for k in k0..k1 {
                let dst = &mut ab.data[(k - k0) * rows..(k - k0 + 1) * rows];
                gather_col(ld, k, ncd + a + j0, nrd, dst);
            }
            let bb = &mut ws.b;
            fit(bb, wj, wk);
            for (k, &dk) in dd.iter().enumerate().take(k1).skip(k0) {
                for (x, &l) in bb.data[(k - k0) * wj..(k - k0 + 1) * wj]
                    .iter_mut()
                    .zip(&ld.data[k * nrd + ncd + a + j0..k * nrd + ncd + a + j1])
                {
                    *x = l * dk;
                }
            }
            // U2.
            kernel.gemm_sub(ab, bb, &mut ws.c);
            k0 = k1;
        }
        // U3.
        let cb = &ws.c;
        for j in j0..j1 {
            let cj = pat_d[a + j] as usize - s0;
            let col = &cb.data[(j - j0) * rows..(j - j0 + 1) * rows];
            let dst = &mut out[cj * nrs..(cj + 1) * nrs];
            for i in j..nr {
                dst[loc[pat_d[a + i] as usize] as usize] += col[i - j0];
            }
        }
        j0 = j1;
    }
}

/// Algorithm U, simplicial path (plain loops, column `k` of `L_d` read
/// once).
#[allow(clippy::too_many_arguments)] // the same operands as the kernel path
fn update_scalar<T: Real>(
    ld: &DenseBlock<T>,
    dd: &[T],
    pat_d: &[u32],
    a: usize,
    b: usize,
    out: &mut [T],
    nrs: usize,
    s0: usize,
    loc: &[u32],
) {
    let (nrd, ncd) = (ld.rows, ld.cols);
    let e = nrd - ncd;
    for (k, &dk) in dd.iter().enumerate() {
        let col = &ld.data[k * nrd + ncd..(k + 1) * nrd];
        for j in a..b {
            let t = col[j] * dk;
            let cj = pat_d[j] as usize - s0;
            let dst = &mut out[cj * nrs..(cj + 1) * nrs];
            for i in j..e {
                dst[loc[pat_d[i] as usize] as usize] -= col[i] * t;
            }
        }
    }
}

/// `Σ_q l_q x_{idx[q] − base}`, as [`dot`] with a gathered second operand.
#[inline]
fn gather_dot<T: Real>(l: &[T], idx: &[u32], x: &[T], base: usize) -> T {
    let mut acc = [T::ZERO; 4];
    let (cl, rl) = l.as_chunks::<4>();
    let (ci, ri) = idx.as_chunks::<4>();
    for (pl, pi) in cl.iter().zip(ci) {
        for k in 0..4 {
            acc[k] += pl[k] * x[pi[k] as usize - base];
        }
    }
    let mut tail = T::ZERO;
    for (&p, &i) in rl.iter().zip(ri) {
        tail += p * x[i as usize - base];
    }
    (acc[0] + acc[1]) + (acc[2] + acc[3]) + tail
}

/// Step S3 for a supernode `s` of the top in step S3′ (the statements of
/// the loop of [`KktSolver::solve`], kernel path of S0′ included): `y` is
/// the whole vector, `gather` at least `n_r(s)` scalars.
#[cfg(feature = "parallel")]
fn backward_supernode<T: Real, K: DenseKernel<T>>(
    kernel: &K,
    numeric: &NumericLdl<T>,
    s: usize,
    y: &mut [T],
    gather: &mut [T],
    min_rows: usize,
) {
    let st = &numeric.shared;
    let (s0, s1) = st.cols(s);
    let nc = s1 - s0;
    let blk = &numeric.blocks[s];
    let nr = blk.rows;
    let pat = st.pattern(s);
    if nc == 1 {
        let mut acc = T::ZERO;
        for (&r, &l) in pat.iter().zip(&blk.data[1..]) {
            acc += l * y[r as usize];
        }
        y[s0] -= acc;
        return;
    }
    if nr >= min_rows {
        // S0′, backward.
        let g = &mut gather[..nr];
        g[..nc].copy_from_slice(&y[s0..s1]);
        for (gq, &r) in g[nc..].iter_mut().zip(pat) {
            *gq = y[r as usize];
        }
        kernel.solve_unit_lower_t(blk, &[], g);
        y[s0..s1].copy_from_slice(&g[..nc]);
        return;
    }
    for j in (0..nc).rev() {
        let col = &blk.data[j * nr..(j + 1) * nr];
        let (ys, rest) = y.split_at(s1);
        let inner = dot(&col[j + 1..nc], &ys[s0 + j + 1..]);
        let outer = gather_dot(&col[nc..], pat, rest, s1);
        y[s0 + j] -= inner + outer;
    }
}

/// Step S3′: `false` when S3 is to run as written (one thread, no cut, no
/// pool). `gather` is the work vector past `y`.
#[cfg(feature = "parallel")]
#[inline(never)]
fn backward_on_threads<T: Real, K: DenseKernel<T>>(
    kernel: &K,
    threads: usize,
    numeric: &NumericLdl<T>,
    y: &mut [T],
    gather: &mut [T],
    min_rows: usize,
) -> bool {
    let st = &numeric.shared;
    let Some(cut) = st.cut.as_ref() else {
        return false;
    };
    let Some(pool) = workers(threads) else {
        return false;
    };
    let n = st.n;
    let more = cut.work_len(n);
    let Some(own) = gather.len().checked_sub(more) else {
        return false;
    };
    let (gather, rest) = gather.split_at_mut(own);
    let (copy, areas) = rest.split_at_mut(n);
    for &s in cut.top.iter().rev() {
        backward_supernode(kernel, numeric, s as usize, y, gather, min_rows);
    }
    for &s in &cut.top {
        let (s0, s1) = st.cols(s as usize);
        copy[s0..s1].copy_from_slice(&y[s0..s1]);
    }
    let copy = &*copy;
    pool.install(|| {
        backward_tasks(
            kernel, numeric, cut, &cut.tasks, y, 0, copy, areas, min_rows,
        );
    });
    true
}

#[cfg(not(feature = "parallel"))]
fn backward_on_threads<T: Real, K: DenseKernel<T>>(
    _: &K,
    _: usize,
    _: &NumericLdl<T>,
    _: &mut [T],
    _: &mut [T],
    _: usize,
) -> bool {
    false
}

/// The tasks `tasks` of step S3′, halved until one is left: `y` holds the
/// entries from `base` on, up to the columns of the last task at least;
/// `areas` one gather area of `cut.rows` scalars per task.
#[cfg(feature = "parallel")]
#[allow(clippy::too_many_arguments)] // the state of S3, and the two halves of the work
fn backward_tasks<T: Real, K: DenseKernel<T>>(
    kernel: &K,
    numeric: &NumericLdl<T>,
    cut: &Cut,
    tasks: &[(u32, u32)],
    y: &mut [T],
    base: usize,
    copy: &[T],
    areas: &mut [T],
    min_rows: usize,
) {
    let st = &numeric.shared;
    if let [(a, b)] = *tasks {
        let c0 = st.supernodes[a as usize] as usize;
        let c1 = st.supernodes[b as usize] as usize;
        let own = &mut y[c0 - base..c1 - base];
        let g = &mut areas[..cut.rows];
        for s in (a as usize..b as usize).rev() {
            backward_in_task(kernel, numeric, s, own, c0, copy, g, min_rows);
        }
        return;
    }
    let mid = tasks.len() / 2;
    let cm = st.supernodes[tasks[mid].0 as usize] as usize;
    let (y_lo, y_hi) = y.split_at_mut(cm - base);
    let (g_lo, g_hi) = areas.split_at_mut(mid * cut.rows);
    rayon::join(
        || {
            backward_tasks(
                kernel,
                numeric,
                cut,
                &tasks[..mid],
                y_lo,
                base,
                copy,
                g_lo,
                min_rows,
            );
        },
        || {
            backward_tasks(
                kernel,
                numeric,
                cut,
                &tasks[mid..],
                y_hi,
                cm,
                copy,
                g_hi,
                min_rows,
            );
        },
    );
}

/// Step S3 for the supernode `s` inside a task of S3′: `own` holds the
/// columns `[c0, c0 + own.len())` of the task, `copy` the entries of the
/// top (indexed as `y`), `g` at least `n_r(s)` scalars.
#[cfg(feature = "parallel")]
#[allow(clippy::too_many_arguments)]
#[inline]
fn backward_in_task<T: Real, K: DenseKernel<T>>(
    kernel: &K,
    numeric: &NumericLdl<T>,
    s: usize,
    own: &mut [T],
    c0: usize,
    copy: &[T],
    g: &mut [T],
    min_rows: usize,
) {
    let st = &numeric.shared;
    let (s0, s1) = st.cols(s);
    let nc = s1 - s0;
    let blk = &numeric.blocks[s];
    let nr = blk.rows;
    let pat = st.pattern(s);
    // The rows of the task come first in `R_s` (increasing).
    let c1 = c0 + own.len();
    let p = pat.partition_point(|&r| (r as usize) < c1);
    if nc == 1 {
        let l = &blk.data[1..];
        let mut acc = T::ZERO;
        for (&r, &l) in pat[..p].iter().zip(&l[..p]) {
            acc += l * own[r as usize - c0];
        }
        for (&r, &l) in pat[p..].iter().zip(&l[p..]) {
            acc += l * copy[r as usize];
        }
        own[s0 - c0] -= acc;
        return;
    }
    let g = &mut g[..nr];
    for (gq, &r) in g[nc..nc + p].iter_mut().zip(&pat[..p]) {
        *gq = own[r as usize - c0];
    }
    for (gq, &r) in g[nc + p..].iter_mut().zip(&pat[p..]) {
        *gq = copy[r as usize];
    }
    let ys = &mut own[s0 - c0..s1 - c0];
    if nr >= min_rows {
        // S0′, backward.
        g[..nc].copy_from_slice(ys);
        kernel.solve_unit_lower_t(blk, &[], g);
        ys.copy_from_slice(&g[..nc]);
        return;
    }
    for j in (0..nc).rev() {
        let col = &blk.data[j * nr..(j + 1) * nr];
        let inner = dot(&col[j + 1..nc], &ys[j + 1..]);
        let outer = dot(&col[nc..], &g[nc..]);
        ys[j] -= inner + outer;
    }
}

/// What the solves of Algorithm S′ need of an `LBLᵀ` factor beyond the
/// shared structure (step M6).
#[derive(Clone, Debug)]
struct Lblt {
    /// `fwd′`: the pivot order (`fwd′[k]` = the original row of pivot `k`).
    perm: Perm,
    /// Pivot ranges of the blocks (`n_supernodes + 1` entries).
    starts: Vec<u32>,
    /// The rows of every block below its diagonal block (its delayed rows,
    /// then `R_s`), in pivot order; CSR by block.
    row_ptr: Vec<usize>,
    row_idx: Vec<u32>,
    /// `true` at the first column of every `2×2` block.
    first: Vec<bool>,
    /// Delays of step M5.
    delayed: usize,
}

/// A column delayed from a block to its parent (step M5).
struct DelayedCol<T> {
    /// The analyzed column.
    sym: u32,
    /// Its Schur complement diagonal.
    diag: T,
    /// The reference scale of that diagonal (step M3): the largest term of
    /// the sums that produced it, carried along so that the parent judges
    /// the pivot against the magnitudes that made it, not against its own.
    scale: T,
    /// Cross terms with the columns delayed after it from the same block.
    cross: Vec<T>,
    /// Its entries at the pattern rows of the block that delayed it.
    pattern: Vec<T>,
    /// That block.
    src: u32,
}

/// Work arrays of steps M3–M6, reused across supernodes.
struct PivotWork<T: Real> {
    tile: DenseBlock<T>,
    unit: DenseBlock<T>,
    panel: DenseBlock<T>,
    next: DenseBlock<T>,
    u: Vec<T>,
    m: Vec<T>,
    perm: Perm,
    two: Vec<bool>,
    active: Vec<usize>,
    removed: Vec<(usize, T)>,
    bad: Vec<usize>,
    cols: Vec<u32>,
    refs: Vec<T>,
}

impl<T: Real> PivotWork<T> {
    fn new() -> Self {
        Self {
            tile: DenseBlock::zeros(0, 0),
            unit: DenseBlock::zeros(0, 0),
            panel: DenseBlock::zeros(0, 0),
            next: DenseBlock::zeros(0, 0),
            u: Vec::new(),
            m: Vec::new(),
            perm: Perm::identity(0),
            two: Vec::new(),
            active: Vec::new(),
            removed: Vec::new(),
            bad: Vec::new(),
            cols: Vec::new(),
            refs: Vec::new(),
        }
    }
}

/// `Σ_i x_i y_i` over two strided rows of column-major blocks (step M5).
#[inline]
fn strided_dot<T: Real>(
    x: &[T],
    x0: usize,
    xs: usize,
    y: &[T],
    y0: usize,
    ys: usize,
    len: usize,
) -> T {
    let mut acc = T::ZERO;
    for i in 0..len {
        acc += x[x0 + i * xs] * y[y0 + i * ys];
    }
    acc
}

/// `max_i |x_i y_i|` over two strided rows of column-major blocks: the
/// largest term of the sum [`strided_dot`] forms (step M5).
#[inline]
fn strided_term_max<T: Real>(
    x: &[T],
    x0: usize,
    xs: usize,
    y: &[T],
    y0: usize,
    ys: usize,
    len: usize,
) -> T {
    let mut big = T::ZERO;
    for i in 0..len {
        big = big.max((x[x0 + i * xs] * y[y0 + i * ys]).abs());
    }
    big
}

/// Steps M3–M6 on the block `a` of one supernode: `w` active columns
/// (rows `0..w` their diagonal block, rows `w..` the pattern rows `R_s`),
/// `cols` their analyzed columns (`w` entries). On success `a` is the
/// block of step M6 (`w'` pivots in pivot order, then the delayed rows,
/// then `R_s`), `cols` holds the `w'` pivots in pivot order, `diag` and
/// `two` (`w'` entries written) the pivots and the `2×2` marks, and the
/// removed columns are returned for the parent (`src` left for the
/// caller); with `root`, a zero pivot is an error instead. `refs` (`w`
/// entries) are the reference
/// scales the columns bring (`0` for the supernode's own columns, the
/// carried scale of a delayed one). Errors name a local column of the
/// block as it was on entry.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)] // steps M3–M6 in one place
fn pivot_block<T: Real, K: DenseKernel<T>>(
    a: &mut DenseBlock<T>,
    w: usize,
    cols: &mut Vec<u32>,
    refs: &[T],
    zero_tol: T,
    growth_cap: T,
    root: bool,
    diag: &mut [T],
    two: &mut [bool],
    pw: &mut PivotWork<T>,
    kernel: &K,
    th: Option<&Threads<T>>,
) -> Result<Vec<DelayedCol<T>>, PivotError> {
    let nr0 = a.rows;
    let deg = nr0 - w;
    // The lower-triangle entry (i, j) of the diagonal block.
    let at = |a: &DenseBlock<T>, i: usize, j: usize| -> T {
        if i >= j {
            a.data[i + j * nr0]
        } else {
            a.data[j + i * nr0]
        }
    };
    // The one-column block: the direct case of M3 and M4 in place, with
    // no scratch — the common case of the simplicial structure (16 512
    // such blocks in fit2p's augmented system). The general path below
    // takes over when the pivot is zero or would make `L` grow.
    if w == 1 {
        let d = a.data[0];
        if !d.is_finite() {
            return Err(PivotError::NotFinite(0));
        }
        let scale = refs[0].max(d.abs());
        if !le_exact(d.abs(), zero_tol * scale)
            && !a.data[1..].iter().any(|&x| {
                let q = x / d;
                !q.is_finite() || lt(growth_cap, q.abs())
            })
        {
            for x in &mut a.data[1..] {
                *x = *x / d;
            }
            diag[0] = d;
            two[0] = false;
            return Ok(Vec::new());
        }
    }
    pw.active.clear();
    pw.active.extend(0..w);
    pw.removed.clear();
    // The root block is pivoted where it is (step M4, *In place*); its
    // diagonal as the block held it is kept for the reference scales.
    let mut in_place = false;
    let mut held: Vec<T> = Vec::new();
    // M3 and M4, repeated while a pivot is delayed.
    loop {
        let wa = pw.active.len();
        pw.m.clear();
        pw.m.resize(wa, T::ZERO);
        if wa == 0 {
            fit(&mut pw.tile, 0, 0);
            pw.perm = Perm::identity(0);
            pw.two.clear();
        } else if wa == 1 {
            let j = pw.active[0];
            let d = a.data[j + j * nr0];
            if !d.is_finite() {
                return Err(PivotError::NotFinite(j));
            }
            let scale = refs[j].max(d.abs());
            pw.m[0] = scale;
            if le_exact(d.abs(), zero_tol * scale) {
                if root {
                    return Err(PivotError::Zero(j));
                }
                pw.removed.push((j, scale));
                pw.active.clear();
                continue;
            }
            fit(&mut pw.tile, 1, 1);
            pw.tile.data[0] = d;
            pw.perm = Perm::identity(1);
            pw.two.clear();
            pw.two.push(false);
        } else {
            let tile = &mut pw.tile;
            in_place = root && deg == 0 && wa == w;
            if in_place {
                // Nothing is delayed out of a root, so this pass is the
                // only one and the block itself is the tile.
                held.extend((0..w).map(|j| a.data[j + j * nr0]));
                for j in 1..w {
                    a.data[j * nr0..j * nr0 + j].fill(T::ZERO);
                }
                core::mem::swap(&mut tile.data, &mut a.data);
                tile.rows = wa;
                tile.cols = wa;
            } else {
                fit(tile, wa, wa);
                tile.data.fill(T::ZERO);
                for (jj, &j) in pw.active.iter().enumerate() {
                    for (ii, &i) in pw.active.iter().enumerate().skip(jj) {
                        // `active` is increasing: i ≥ j, the lower triangle.
                        tile.data[ii + jj * wa] = a.data[i + j * nr0];
                    }
                }
            }
            // A wide tile is factored inside the pool: the kernel shares
            // the flushes of its panels among the threads it runs in.
            #[cfg(feature = "parallel")]
            let got = match th {
                Some(th) if wa >= PAR_SYTRF_COLS => th
                    .pool
                    .install(|| kernel.sytrf(tile, &mut pw.perm, &mut pw.two)),
                _ => kernel.sytrf(tile, &mut pw.perm, &mut pw.two),
            };
            #[cfg(not(feature = "parallel"))]
            let got = {
                let _ = th;
                kernel.sytrf(tile, &mut pw.perm, &mut pw.two)
            };
            got.expect("sytrf on a square tile");
            // The reference scale `m_i` of pivot i (step M3): its diagonal as
            // the block holds it, the scale it carries, and the terms
            // `l_ij b_j l_ij` of the pivots before it.
            for (i, r) in pw.m.iter_mut().enumerate() {
                let p = pw.active[pw.perm.fwd[i] as usize];
                let d = if in_place {
                    held[p]
                } else {
                    a.data[p + p * nr0]
                };
                *r = d.abs().max(refs[p]);
            }
            {
                let mut j = 0;
                while j < wa {
                    let pair = pw.two[j];
                    let e11 = tile.data[j + j * wa].abs();
                    let (e21, e22) = if pair {
                        (
                            tile.data[j + 1 + j * wa].abs(),
                            tile.data[j + 1 + (j + 1) * wa].abs(),
                        )
                    } else {
                        (T::ZERO, T::ZERO)
                    };
                    for i in j + 1 + usize::from(pair)..wa {
                        let x = tile.data[i + j * wa].abs();
                        let mut t = x * x * e11;
                        if pair {
                            let y = tile.data[i + (j + 1) * wa].abs();
                            t = t.max(x * y * e21).max(y * y * e22);
                        }
                        pw.m[i] = pw.m[i].max(t);
                    }
                    j += 1 + usize::from(pair);
                }
            }
            pw.bad.clear();
            pw.refs.clear();
            pw.refs.resize(wa, T::ZERO);
            let mut i = 0;
            while i < wa {
                let p = pw.perm.fwd[i] as usize;
                if pw.two[i] {
                    let q = pw.perm.fwd[i + 1] as usize;
                    let (e11, e21, e22) = (
                        tile.data[i + i * wa],
                        tile.data[i + 1 + i * wa],
                        tile.data[i + 1 + (i + 1) * wa],
                    );
                    if !(e11.is_finite() && e21.is_finite() && e22.is_finite()) {
                        return Err(PivotError::NotFinite(pw.active[p]));
                    }
                    let big = e11.abs().max(e21.abs()).max(e22.abs());
                    if le_exact(big, zero_tol * pw.m[i].max(pw.m[i + 1])) {
                        pw.bad.push(p);
                        pw.bad.push(q);
                        pw.refs[p] = pw.m[i].max(pw.m[i + 1]);
                        pw.refs[q] = pw.refs[p];
                    }
                    i += 2;
                } else {
                    let d = tile.data[i + i * wa];
                    if !d.is_finite() {
                        return Err(PivotError::NotFinite(pw.active[p]));
                    }
                    if le_exact(d.abs(), zero_tol * pw.m[i]) {
                        pw.bad.push(p);
                        pw.refs[p] = pw.m[i];
                    }
                    i += 1;
                }
            }
            if !pw.bad.is_empty() {
                if root {
                    // Nothing is left to pair a zero pivot with: the matrix is
                    // singular to working precision.
                    return Err(PivotError::Zero(pw.active[pw.bad[0]]));
                }
                pw.bad.sort_unstable();
                for &b in pw.bad.iter().rev() {
                    let j = pw.active.remove(b);
                    pw.removed.push((j, pw.refs[b]));
                }
                continue;
            }
        }
        // M4: the rows below the diagonal block, in pivot order (the
        // delayed rows in increasing order of their column: step M5 stores
        // the cross terms of each with those after it).
        pw.removed.sort_unstable_by_key(|&(j, _)| j);
        let wa = pw.active.len();
        let nz = pw.removed.len();
        let nb = nz + deg;
        let panel = &mut pw.panel;
        fit(panel, nb, wa);
        // (No row below a block pivoted in place: `nb = 0`.)
        for i in 0..if nb > 0 { wa } else { 0 } {
            let j = pw.active[pw.perm.fwd[i] as usize];
            let col = &mut panel.data[i * nb..(i + 1) * nb];
            for (r, &(k, _)) in pw.removed.iter().enumerate() {
                col[r] = at(a, k, j);
            }
            col[nz..].copy_from_slice(&a.data[w + j * nr0..nr0 + j * nr0]);
        }
        pw.u.clear();
        if wa > 0 && nb > 0 {
            if wa > 1 {
                let unit = &mut pw.unit;
                fit(unit, wa, wa);
                unit.data.fill(T::ZERO);
                let mut i = 0;
                while i < wa {
                    let pair = pw.two[i];
                    unit.data[i + i * wa] = T::ONE;
                    for ii in i + 1 + usize::from(pair)..wa {
                        unit.data[ii + i * wa] = pw.tile.data[ii + i * wa];
                    }
                    if pair {
                        unit.data[i + 1 + (i + 1) * wa] = T::ONE;
                        for ii in i + 2..wa {
                            unit.data[ii + (i + 1) * wa] = pw.tile.data[ii + (i + 1) * wa];
                        }
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
                kernel.trsm_lower(unit, panel, true);
            }
            // U, the rows of the removed columns before B₁⁻¹ (step M5).
            for i in 0..wa {
                pw.u.extend_from_slice(&panel.data[i * nb..i * nb + nz]);
            }
            // L₂₁ ← U B₁⁻¹.
            let mut i = 0;
            while i < wa {
                if pw.two[i] {
                    let (e11, e21, e22) = (
                        pw.tile.data[i + i * wa],
                        pw.tile.data[i + 1 + i * wa],
                        pw.tile.data[i + 1 + (i + 1) * wa],
                    );
                    let det = e11 * e22 - e21 * e21;
                    let (lo, hi) = panel.data.split_at_mut((i + 1) * nb);
                    let cx = &mut lo[i * nb..];
                    let cy = &mut hi[..nb];
                    for (x, y) in cx.iter_mut().zip(cy.iter_mut()) {
                        let (vx, vy) = (*x, *y);
                        *x = (vx * e22 - vy * e21) / det;
                        *y = (vy * e11 - vx * e21) / det;
                    }
                    i += 2;
                } else {
                    let d = pw.tile.data[i + i * wa];
                    for x in &mut panel.data[i * nb..(i + 1) * nb] {
                        *x = *x / d;
                    }
                    i += 1;
                }
            }
            // The growth test (step M4): a pivot whose column of L below the
            // block exceeds 1/u is delayed; its large entry's row is a
            // candidate partner higher up.
            pw.bad.clear();
            pw.refs.clear();
            pw.refs.resize(wa, T::ZERO);
            let grown = |i: usize| -> bool {
                panel.data[i * nb..(i + 1) * nb]
                    .iter()
                    .any(|x| !x.is_finite() || lt(growth_cap, x.abs()))
            };
            let mut i = 0;
            while i < wa {
                let p = pw.perm.fwd[i] as usize;
                if pw.two[i] {
                    let q = pw.perm.fwd[i + 1] as usize;
                    if grown(i) || grown(i + 1) {
                        pw.bad.push(p);
                        pw.bad.push(q);
                        pw.refs[p] = pw.m[i].max(pw.m[i + 1]);
                        pw.refs[q] = pw.refs[p];
                    }
                    i += 2;
                } else {
                    if grown(i) {
                        pw.bad.push(p);
                        pw.refs[p] = pw.m[i];
                    }
                    i += 1;
                }
            }
            if !pw.bad.is_empty() {
                if root {
                    // A root has no pattern rows; only delayed rows can grow,
                    // and nothing is left to pair them with.
                    return Err(PivotError::Zero(pw.active[pw.bad[0]]));
                }
                pw.bad.sort_unstable();
                for &b in pw.bad.iter().rev() {
                    let j = pw.active.remove(b);
                    pw.removed.push((j, pw.refs[b]));
                }
                continue;
            }
        }
        break;
    }
    let wa = pw.active.len();
    let nz = pw.removed.len();
    let nb = nz + deg;
    let panel = &mut pw.panel;
    // M5: the delayed columns, with their Schur complement after the
    // active pivots: `a − l_row · u_k`.
    let mut out = Vec::with_capacity(nz);
    for (r, &(k, scale)) in pw.removed.iter().enumerate() {
        let schur = |row: usize| strided_dot(&panel.data, row, nb, &pw.u, r, nz, wa);
        let diag_k = at(a, k, k) - schur(r);
        // The terms of this sum join the scale (step M5): pivots chosen
        // after the column was flagged may cancel in it.
        let scale = scale.max(at(a, k, k).abs()).max(strided_term_max(
            &panel.data,
            r,
            nb,
            &pw.u,
            r,
            nz,
            wa,
        ));
        let cross: Vec<T> = (r + 1..nz)
            .map(|r2| at(a, pw.removed[r2].0, k) - schur(r2))
            .collect();
        let pattern: Vec<T> = (0..deg)
            .map(|q| a.data[w + q + k * nr0] - schur(nz + q))
            .collect();
        out.push(DelayedCol {
            sym: cols[k],
            diag: diag_k,
            scale,
            cross,
            pattern,
            src: NONE,
        });
    }
    // M6: the new block.
    let nrn = wa + nb;
    if in_place {
        // The tile is the block: it takes its buffer back.
        for i in 0..wa {
            diag[i] = pw.tile.data[i + i * wa];
            two[i] = pw.two[i];
        }
        core::mem::swap(&mut a.data, &mut pw.tile.data);
    } else {
        let next = &mut pw.next;
        fit(next, nrn, wa);
        next.data.fill(T::ZERO);
        for i in 0..wa {
            let col = &mut next.data[i * nrn..(i + 1) * nrn];
            col[i..wa].copy_from_slice(&pw.tile.data[i + i * wa..(i + 1) * wa]);
            col[wa..].copy_from_slice(&panel.data[i * nb..(i + 1) * nb]);
            diag[i] = pw.tile.data[i + i * wa];
            two[i] = pw.two[i];
        }
        // Copied back, not swapped: a swap hands the block the buffer of
        // the scratch, with the capacity of the largest block before it,
        // for as long as the factor lives (348 MB held for 199 MB of
        // blocks on an augmented system of 60 000 rows). The block
        // shrinks when columns were delayed.
        a.data.clear();
        a.data.extend_from_slice(&next.data);
        a.data.shrink_to_fit();
    }
    a.rows = nrn;
    a.cols = wa;
    pw.cols.clear();
    pw.cols
        .extend((0..wa).map(|i| cols[pw.active[pw.perm.fwd[i] as usize]]));
    cols.clear();
    cols.extend_from_slice(&pw.cols);
    Ok(out)
}

/// Step M2 on the threads of `th`, as [`updates_on_threads`] does step
/// N3b: the own columns of `s` are shared out in ranges (the reference
/// scales with them) and each task applies to its range, in the order of
/// the sequential loop, the part of every update that falls in it.
/// Returns `false`, with nothing done, when the updates are too small.
#[cfg(feature = "parallel")]
#[allow(clippy::too_many_arguments)] // the operands of step M2
fn updates_lblt_on_threads<T: Real, K: DenseKernel<T>>(
    th: &Threads<T>,
    symbolic: &SymbolicLdl,
    s: usize,
    head: &[DenseBlock<T>],
    diag: &[T],
    two: &[bool],
    starts: &[u32],
    drow_ptr: &[usize],
    ls: &mut DenseBlock<T>,
    loc: &[u32],
    dscale: &mut [T],
    kernel_path: bool,
    min_cols: usize,
    kernel: &K,
) -> bool {
    use rayon::prelude::*;
    let st = &symbolic.shared;
    let (s0, s1) = st.cols(s);
    let nc = s1 - s0;
    let upd = symbolic.upd_ptr[s]..symbolic.upd_ptr[s + 1];
    if nc < 2 * PANEL {
        return false;
    }
    let mut work = 0_usize;
    for u in upd.clone() {
        let d = symbolic.upd_d[u] as usize;
        let (a, b) = (symbolic.upd_from[u] as usize, symbolic.upd_to[u] as usize);
        work = work.saturating_add((b - a) * (st.pattern(d).len() - a) * head[d].cols);
    }
    if work < PAR_UPDATE {
        return false;
    }
    let threads = th.pool.current_num_threads();
    let wide = nc.div_ceil(4 * threads).max(PANEL / 2);
    let nrs = ls.rows;
    let cap = UPDATE_SCRATCH / threads;
    th.pool.install(|| {
        // The delayed columns of the block, after the own ones, receive
        // no update (step M1).
        ls.data[..nc * nrs]
            .par_chunks_mut(wide * nrs)
            .zip(dscale.par_chunks_mut(wide))
            .enumerate()
            .for_each(|(p, (out, ds))| {
                let c0 = s0 + p * wide;
                let c1 = c0 + ds.len();
                let ws = &mut *th.scratch();
                for u in upd.clone() {
                    let d = symbolic.upd_d[u] as usize;
                    let (a, b) = (symbolic.upd_from[u] as usize, symbolic.upd_to[u] as usize);
                    let pat_d = st.pattern(d);
                    // The rows of `d` in the columns `[c0, c1)` of `s`.
                    let a1 = a + pat_d[a..b].partition_point(|&r| (r as usize) < c0);
                    let b1 = a + pat_d[a..b].partition_point(|&r| (r as usize) < c1);
                    if a1 == b1 {
                        continue;
                    }
                    let ld = &head[d];
                    let (d0, d1) = (starts[d] as usize, starts[d + 1] as usize);
                    let off = drow_ptr[d + 1] - drow_ptr[d];
                    let (dd, td) = (&diag[d0..d1], &two[d0..d1]);
                    if kernel_path && ld.cols >= min_cols {
                        update_lblt_kernel(
                            ld, dd, td, off, pat_d, a1, b1, out, nrs, c0, loc, ds, ws, kernel, cap,
                        );
                    } else {
                        update_lblt_scalar(ld, dd, td, off, pat_d, a1, b1, out, nrs, c0, loc, ds);
                    }
                }
            });
    });
    true
}

/// Algorithm U for the `LBLᵀ` path (step M2), kernel path: as
/// [`update_kernel`], with `B ← L_d[a..b, :] B_d` for the block-diagonal
/// `B_d` (`dd`, `td`: the pivots and the `2×2` marks of `d` in pivot
/// order; `e₂₁` read from the block) and the rows of `d` read past its
/// `off` delayed rows. `dscale` receives, for each column of `s` the
/// update reaches, the largest term of the sum on its diagonal and the
/// sum itself (step M2, invariant (L10)): the terms are formed while `B`
/// is gathered, as [`update_lblt_scalar`] forms them.
#[allow(clippy::too_many_arguments)] // the operands of step M2
fn update_lblt_kernel<T: Real, K: DenseKernel<T>>(
    ld: &DenseBlock<T>,
    dd: &[T],
    td: &[bool],
    off: usize,
    pat_d: &[u32],
    a: usize,
    b: usize,
    out: &mut [T],
    nrs: usize,
    s0: usize,
    loc: &[u32],
    dscale: &mut [T],
    ws: &mut Scratch<T>,
    kernel: &K,
    cap: usize,
) {
    let (nrd, ncd) = (ld.rows, ld.cols);
    let base = ncd + off;
    let e = nrd - base;
    let (nm, nr) = (b - a, e - a);
    // U0: the panels, as in `update_kernel`.
    let mut j0 = 0;
    while j0 < nm {
        let rows = nr - j0;
        let width = (cap / rows).max(PANEL);
        let j1 = (j0 + width).min(nm);
        let wj = j1 - j0;
        let cb = &mut ws.c;
        fit(cb, rows, wj);
        cb.data.fill(T::ZERO);
        // Column `k` is the second of a 2×2 block (a panel may split one).
        let mut second = false;
        let mut k0 = 0;
        while k0 < ncd {
            let k1 = (k0 + width).min(ncd);
            let wk = k1 - k0;
            let ab = &mut ws.a;
            fit(ab, rows, wk);
            for k in k0..k1 {
                let dst = &mut ab.data[(k - k0) * rows..(k - k0 + 1) * rows];
                gather_col(ld, k, base + a + j0, nrd, dst);
            }
            let bb = &mut ws.b;
            fit(bb, wj, wk);
            for k in k0..k1 {
                let rows_m = |c: usize| &ld.data[c * nrd + base + a + j0..c * nrd + base + a + j1];
                let x = &mut bb.data[(k - k0) * wj..(k - k0 + 1) * wj];
                if td[k] {
                    let first = if second { k - 1 } else { k };
                    let (lk, lk1) = (rows_m(first), rows_m(first + 1));
                    let (e11, e21, e22) =
                        (dd[first], ld.data[first + 1 + first * nrd], dd[first + 1]);
                    for j in 0..wj {
                        let (t0, t1) = (e11 * lk[j] + e21 * lk1[j], e21 * lk[j] + e22 * lk1[j]);
                        if second {
                            x[j] = t1;
                        } else {
                            x[j] = t0;
                            // The term of the pair in the sum of the diagonal
                            // (step M2), as the simplicial path forms it.
                            let cj = pat_d[a + j0 + j] as usize - s0;
                            dscale[cj] = dscale[cj].max((lk[j] * t0 + lk1[j] * t1).abs());
                        }
                    }
                    second = !second;
                } else {
                    let dk = dd[k];
                    for (j, (x, &l)) in x.iter_mut().zip(rows_m(k)).enumerate() {
                        *x = l * dk;
                        // The term of pivot k in the sum of the diagonal (step M2).
                        let cj = pat_d[a + j0 + j] as usize - s0;
                        dscale[cj] = dscale[cj].max((l * *x).abs());
                    }
                }
            }
            kernel.gemm_sub(ab, bb, &mut ws.c);
            k0 = k1;
        }
        let cb = &ws.c;
        for j in j0..j1 {
            let cj = pat_d[a + j] as usize - s0;
            let col = &cb.data[(j - j0) * rows..(j - j0 + 1) * rows];
            // The sum of the terms above joins the scale as well (it can exceed
            // the largest term when the terms share a sign).
            dscale[cj] = dscale[cj].max(col[j - j0].abs());
            let dst = &mut out[cj * nrs..(cj + 1) * nrs];
            for i in j..nr {
                dst[loc[pat_d[a + i] as usize] as usize] += col[i - j0];
            }
        }
        j0 = j1;
    }
}

/// Algorithm U for the `LBLᵀ` path, simplicial path (plain loops).
#[allow(clippy::too_many_arguments)] // the same operands as the kernel path
fn update_lblt_scalar<T: Real>(
    ld: &DenseBlock<T>,
    dd: &[T],
    td: &[bool],
    off: usize,
    pat_d: &[u32],
    a: usize,
    b: usize,
    out: &mut [T],
    nrs: usize,
    s0: usize,
    loc: &[u32],
    dscale: &mut [T],
) {
    let (nrd, ncd) = (ld.rows, ld.cols);
    let base = ncd + off;
    let e = nrd - base;
    let mut k = 0;
    while k < ncd {
        let col = &ld.data[k * nrd + base..(k + 1) * nrd];
        if td[k] {
            let col1 = &ld.data[(k + 1) * nrd + base..(k + 2) * nrd];
            let (e11, e21, e22) = (dd[k], ld.data[k + 1 + k * nrd], dd[k + 1]);
            for j in a..b {
                let (t0, t1) = (e11 * col[j] + e21 * col1[j], e21 * col[j] + e22 * col1[j]);
                let cj = pat_d[j] as usize - s0;
                dscale[cj] = dscale[cj].max((col[j] * t0 + col1[j] * t1).abs());
                let dst = &mut out[cj * nrs..(cj + 1) * nrs];
                for i in j..e {
                    dst[loc[pat_d[i] as usize] as usize] -= col[i] * t0 + col1[i] * t1;
                }
            }
            k += 2;
        } else {
            let dk = dd[k];
            for j in a..b {
                let t = col[j] * dk;
                let cj = pat_d[j] as usize - s0;
                dscale[cj] = dscale[cj].max((col[j] * t).abs());
                let dst = &mut out[cj * nrs..(cj + 1) * nrs];
                for i in j..e {
                    dst[loc[pat_d[i] as usize] as usize] -= col[i] * t;
                }
            }
            k += 1;
        }
    }
}

/// Step M7 (task L1.10): a column of `K` left unmatched by a
/// maximum matching of the bipartite graph of its nonzero entries (both
/// triangles), or `None` when the matching is perfect. An unmatched column
/// means `K` is structurally singular: its determinant is the zero
/// polynomial in the entries, so `K` is singular whatever their values.
/// Depth-first augmenting paths with lookahead after a cheap assignment
/// (Duff 1981, MC21), iterative; `O(N · nnz)` in the worst case. The
/// answer is the one of the cheap assignment alone; the paired one of step
/// M7 only finds sooner that there is nothing to report.
fn structural_deficiency<T: Real>(k: &CscMatrix<T>) -> Option<usize> {
    let n = k.n_rows;
    let (ptr, adj) = symmetric_adjacency(k);
    // A perfect matching exists or not whatever the assignment it is
    // looked for from: first from the paired one, which leaves few columns
    // to the augmenting paths on an augmented system; only a deficient
    // pattern is matched again from the cheap one alone, for the column
    // MC21 reports.
    unmatched_column(n, &ptr, &adj, true)?;
    unmatched_column(n, &ptr, &adj, false)
}

/// The adjacency of the symmetric pattern of `K`, both triangles, nonzero
/// entries only: the rows of column `j` are `adj[ptr[j]..ptr[j + 1]]`.
fn symmetric_adjacency<T: Real>(k: &CscMatrix<T>) -> (Vec<usize>, Vec<usize>) {
    let n = k.n_rows;
    let mut ptr = vec![0_usize; n + 1];
    for j in 0..n {
        for p in k.col_ptr[j]..k.col_ptr[j + 1] {
            if is_exact_zero(k.val[p]) {
                continue;
            }
            let i = k.row_idx[p] as usize;
            ptr[j + 1] += 1;
            if i != j {
                ptr[i + 1] += 1;
            }
        }
    }
    for j in 0..n {
        ptr[j + 1] += ptr[j];
    }
    let mut adj = vec![0_usize; ptr[n]];
    let mut fill = ptr.clone();
    for j in 0..n {
        for p in k.col_ptr[j]..k.col_ptr[j + 1] {
            if is_exact_zero(k.val[p]) {
                continue;
            }
            let i = k.row_idx[p] as usize;
            adj[fill[j]] = i;
            fill[j] += 1;
            if i != j {
                adj[fill[i]] = j;
                fill[i] += 1;
            }
        }
    }
    (ptr, adj)
}

/// A column left unmatched by a maximum matching of the bipartite graph
/// `adj` (CSR by column, `ptr`), `None` when the matching is perfect: the
/// cheap assignment — after the paired one when `paired` — and the
/// depth-first augmenting paths with lookahead of MC21.
fn unmatched_column(n: usize, ptr: &[usize], adj: &[usize], paired: bool) -> Option<usize> {
    let none = usize::MAX;
    // row_of[j]: the row matched to column j; col_of[i]: the column of row i.
    let mut row_of = vec![none; n];
    let mut col_of = vec![none; n];
    if paired {
        // A column without a diagonal entry and a neighbour `i`, both free
        // as rows and as columns, take each other's row (the entry and
        // its mirror); then the diagonals that are left.
        for j in 0..n {
            let nb = &adj[ptr[j]..ptr[j + 1]];
            if row_of[j] != none || col_of[j] != none || nb.contains(&j) {
                continue;
            }
            if let Some(&i) = nb.iter().find(|&&i| row_of[i] == none && col_of[i] == none) {
                row_of[j] = i;
                col_of[i] = j;
                row_of[i] = j;
                col_of[j] = i;
            }
        }
        for j in 0..n {
            if row_of[j] == none && col_of[j] == none && adj[ptr[j]..ptr[j + 1]].contains(&j) {
                row_of[j] = j;
                col_of[j] = j;
            }
        }
    }
    for j in 0..n {
        if row_of[j] != none {
            continue;
        }
        if let Some(&i) = adj[ptr[j]..ptr[j + 1]].iter().find(|&&i| col_of[i] == none) {
            row_of[j] = i;
            col_of[i] = j;
        }
    }
    let mut seen = vec![none; n];
    // The lookahead of MC21: the next position at which column j looks for
    // a free row (it only moves forward: O(nnz) in all).
    let mut cheap = ptr[..n].to_vec();
    // (column, next position in its adjacency, row tried)
    let mut stack: Vec<(usize, usize, usize)> = Vec::new();
    for j0 in 0..n {
        if row_of[j0] != none {
            continue;
        }
        stack.clear();
        stack.push((j0, ptr[j0], none));
        let mut found = none;
        while let Some(top) = stack.last_mut() {
            let j = top.0;
            // Lookahead: a free row adjacent to j ends the path at once.
            while cheap[j] < ptr[j + 1] && col_of[adj[cheap[j]]] != none {
                cheap[j] += 1;
            }
            if cheap[j] < ptr[j + 1] {
                let i = adj[cheap[j]];
                cheap[j] += 1;
                top.2 = i;
                found = i;
                break;
            }
            if top.1 == ptr[j + 1] {
                stack.pop();
                continue;
            }
            let i = adj[top.1];
            top.1 += 1;
            if seen[i] == j0 {
                continue;
            }
            seen[i] = j0;
            top.2 = i;
            if col_of[i] == none {
                found = i;
                break;
            }
            let jj = col_of[i];
            stack.push((jj, ptr[jj], none));
        }
        if found == none {
            return Some(j0);
        }
        // Augment: every column on the stack takes the row it tried last.
        for &(j, _, i) in &stack {
            row_of[j] = i;
            col_of[i] = j;
        }
    }
    None
}

/// The storage of a factor handed to step N2′.
struct Reuse<T: Real> {
    blocks: Vec<DenseBlock<T>>,
    diag: Vec<T>,
    pivot_2x2: Vec<bool>,
    scratch: SolveScratch<T>,
    work: Scratch<T>,
}

impl<T: Real, K: DenseKernel<T>> SupernodalLdl<T, K> {
    /// Algorithms N and M; with `reuse`, Algorithm N in the storage of a
    /// factor of the same symbolic phase (step N2′).
    #[allow(clippy::too_many_lines)] // steps N1–N6 in order, as in the chapter
    fn factorize_reusing(
        &self,
        symbolic: &SymbolicLdl,
        k: &CscMatrix<T>,
        reg: Regularization<T>,
        reuse: Option<Reuse<T>>,
    ) -> Result<(NumericLdl<T>, Inertia), KktError> {
        check_regularization(&reg)?;
        // K0′.

        check_form_regularization(symbolic.form, &reg)?;
        // Algorithm M for the indefinite form and for the unregularized
        // augmented system (the rule of Chapter 5.15, step N2); Algorithm N
        // otherwise.
        if symbolic.form == KktForm::Indefinite
            || (matches!(symbolic.form, KktForm::Augmented { .. })
                && !reg.is_quasi_definite()
                && reg.pivot_tol.is_none())
        {
            // The old factor, if any, is freed before the new one is built.
            drop(reuse);
            return self.factorize_lblt(symbolic, k, &reg);
        }
        let st = &symbolic.shared;
        let n = st.n;
        let ns = st.n_supernodes();
        // N1.
        let (v, scale) = assemble_regularized(&symbolic.lower, symbolic.form, k, &reg)?;
        // N2.
        let (mut blocks, mut diag, pivot_2x2, scratch, mut ws) = match reuse {
            Some(mut r) => {
                // N2′.
                for b in &mut r.blocks {
                    b.data.fill(T::ZERO);
                }
                r.diag.fill(T::ZERO);
                (r.blocks, r.diag, r.pivot_2x2, Some(r.scratch), r.work)
            }
            None => (
                (0..ns)
                    .map(|s| {
                        let (s0, s1) = st.cols(s);
                        DenseBlock::zeros(s1 - s0 + st.pattern(s).len(), s1 - s0)
                    })
                    .collect::<Vec<DenseBlock<T>>>(),
                vec![T::ZERO; n],
                vec![false; n],
                None,
                Scratch::new(),
            ),
        };
        for (p, &x) in v.iter().enumerate() {
            blocks[symbolic.sc_super[p] as usize].data[symbolic.sc_off[p]] = x;
        }
        let signs_orig = pivot_signs(symbolic.form, n);
        let fwd = &st.perm.fwd;
        let signs: Vec<i8> = (0..n).map(|k| signs_orig[fwd[k] as usize]).collect();
        let mut loc = vec![NONE; n];
        let mut bumped = 0_usize;
        let min_cols = if symbolic.simplicial {
            usize::MAX
        } else {
            self.opts.min_supernode_cols
        };
        // N3.
        let pool = Threads::<T>::new(self.opts.threads);
        for s in 0..ns {
            let (s0, s1) = st.cols(s);
            let nc = s1 - s0;
            let pat = st.pattern(s);
            for c in 0..nc {
                loc[s0 + c] = idx32(c);
            }
            for (q, &r) in pat.iter().enumerate() {
                loc[r as usize] = idx32(nc + q);
            }
            let kernel_path = nc >= min_cols;
            let (head, tail) = blocks.split_at_mut(s);
            let ls = &mut tail[0];
            let (dhead, dtail) = diag.split_at_mut(s0);
            // N3b on the threads: the columns of `s` shared out.
            #[cfg(feature = "parallel")]
            let shared = pool.as_ref().is_some_and(|th| {
                updates_on_threads(
                    th,
                    symbolic,
                    s,
                    head,
                    dhead,
                    ls,
                    &loc,
                    kernel_path,
                    min_cols,
                    &self.kernel,
                )
            });
            #[cfg(not(feature = "parallel"))]
            let shared = false;
            // N3b.
            let upd = if shared {
                0..0
            } else {
                symbolic.upd_ptr[s]..symbolic.upd_ptr[s + 1]
            };
            for u in upd {
                let d = symbolic.upd_d[u] as usize;
                let (a, b) = (symbolic.upd_from[u] as usize, symbolic.upd_to[u] as usize);
                let (d0, d1) = st.cols(d);
                let (ld, dd, pat_d) = (&head[d], &dhead[d0..d1], st.pattern(d));
                if kernel_path && d1 - d0 >= min_cols {
                    update_kernel(
                        ld,
                        dd,
                        pat_d,
                        a,
                        b,
                        &mut ls.data,
                        ls.rows,
                        s0,
                        &loc,
                        &mut ws,
                        &self.kernel,
                        UPDATE_SCRATCH,
                    );
                } else {
                    update_scalar(ld, dd, pat_d, a, b, &mut ls.data, ls.rows, s0, &loc);
                }
            }
            // N3c.
            if let Err(e) = factor_block(
                ls,
                &signs[s0..s1],
                reg.pivot_tol,
                reg.bump,
                &mut dtail[..nc],
                &mut bumped,
                kernel_path,
                &mut ws,
                &self.kernel,
                pool.as_ref(),
            ) {
                return Err(match e {
                    PivotError::Zero(c) => KktError::ZeroPivot {
                        position: fwd[s0 + c] as usize,
                    },
                    PivotError::NotFinite(c) => KktError::NotFinite {
                        position: fwd[s0 + c] as usize,
                    },
                });
            }
            // N3d.
            for c in 0..nc {
                loc[s0 + c] = NONE;
            }
            for &r in pat {
                loc[r as usize] = NONE;
            }
        }
        // N4: L̂ = S⁻¹ L S, Δ̂ = S⁻¹ Δ S⁻¹ (exact, powers of two): the factor
        // of P K_reg Pᵀ in the caller's units, so that the solves need no
        // scaling pass.
        for (s, blk) in blocks.iter_mut().enumerate() {
            let (s0, s1) = st.cols(s);
            let nc = s1 - s0;
            let nr = blk.rows;
            let pat = st.pattern(s);
            for c in 0..nc {
                let sc = scale[fwd[s0 + c] as usize];
                let col = &mut blk.data[c * nr..(c + 1) * nr];
                col[c] = col[c] / (sc * sc);
                diag[s0 + c] = col[c];
                for i in c + 1..nc {
                    col[i] = col[i] * sc / scale[fwd[s0 + i] as usize];
                }
                for (x, &r) in col[nc..].iter_mut().zip(pat) {
                    *x = *x * sc / scale[fwd[r as usize] as usize];
                }
            }
        }
        // N5 (step K3′, (S10)): the lower parts of the blocks.
        for (s, blk) in blocks.iter().enumerate() {
            let (s0, _) = st.cols(s);
            for c in 0..blk.cols {
                if blk.data[c + c * blk.rows..(c + 1) * blk.rows]
                    .iter()
                    .any(|x| !x.is_finite())
                {
                    return Err(KktError::NotFinite {
                        position: fwd[s0 + c] as usize,
                    });
                }
            }
        }
        // N6 (S6).
        let found = count_inertia(diag.iter().copied(), core::iter::empty::<(T, T, T)>());
        // Algorithm N never sees the indefinite form (the dispatch above).
        let inertia = check_inertia(found, symbolic.form, n, || unreachable!("(S6)"))?;
        debug_assert_eq!(Some(inertia), symbolic.form.expected_inertia(n), "(S6)");
        let scratch = scratch.unwrap_or_else(|| SolveScratch::new(st, &blocks));
        Ok((
            NumericLdl {
                blocks,
                diag,
                pivot_2x2,
                inertia,
                bumped,
                scale,
                shared: Arc::clone(st),
                scratch,
                lblt: None,
                work: ws,
            },
            inertia,
        ))
    }
}

impl<T: Real, K: DenseKernel<T>> SupernodalLdl<T, K> {
    /// Algorithm M: the `LBLᵀ` of the unregularized augmented system and
    /// of the indefinite form.
    #[allow(clippy::too_many_lines)] // steps M1–M6 and N4–N6 in order, as in the chapter
    fn factorize_lblt(
        &self,
        symbolic: &SymbolicLdl,
        k: &CscMatrix<T>,
        reg: &Regularization<T>,
    ) -> Result<(NumericLdl<T>, Inertia), KktError> {
        let st = &symbolic.shared;
        let n = st.n;
        let ns = st.n_supernodes();
        // N1.
        let (v, scale) = assemble_regularized(&symbolic.lower, symbolic.form, k, reg)?;
        // N2.
        let mut blocks: Vec<DenseBlock<T>> = (0..ns)
            .map(|s| {
                let (s0, s1) = st.cols(s);
                DenseBlock::zeros(s1 - s0 + st.pattern(s).len(), s1 - s0)
            })
            .collect();
        for (p, &x) in v.iter().enumerate() {
            blocks[symbolic.sc_super[p] as usize].data[symbolic.sc_off[p]] = x;
        }
        let fwd = &st.perm.fwd;
        let mut super_of = vec![NONE; n];
        for s in 0..ns {
            let (s0, s1) = st.cols(s);
            super_of[s0..s1].fill(idx32(s));
        }
        let sparent = |s: usize| -> u32 {
            let p = symbolic.etree[st.cols(s).1 - 1];
            if p == NONE {
                NONE
            } else {
                super_of[p as usize]
            }
        };
        let zero_tol = T::from_f64(self.opts.zero_pivot_tol);
        let growth_cap = T::from_f64(self.opts.pivot_threshold).recip();
        let min_cols = if symbolic.simplicial {
            usize::MAX
        } else {
            self.opts.min_supernode_cols
        };
        let mut diag = vec![T::ZERO; n];
        let mut two = vec![false; n];
        let mut fwd_new = vec![0_u32; n];
        let mut pos = vec![NONE; n];
        let mut starts = vec![0_u32; ns + 1];
        let mut drow_ptr = vec![0_usize; ns + 1];
        let mut drows: Vec<u32> = Vec::new();
        let mut inbox: Vec<Vec<DelayedCol<T>>> = (0..ns).map(|_| Vec::new()).collect();
        let mut loc = vec![NONE; n];
        let mut ws = Scratch::new();
        let pool = Threads::<T>::new(self.opts.threads);
        let mut pw = PivotWork::new();
        let mut cols: Vec<u32> = Vec::new();
        let mut refs: Vec<T> = Vec::new();
        let mut dscale = vec![T::ZERO; n];
        let mut delayed = 0_usize;
        let mut next = 0_usize;
        for s in 0..ns {
            let (s0, s1) = st.cols(s);
            let nc = s1 - s0;
            let pat = st.pattern(s);
            let deg = pat.len();
            let inb = core::mem::take(&mut inbox[s]);
            let nd = inb.len();
            let w = nc + nd;
            cols.clear();
            cols.extend((s0..s1).map(idx32));
            cols.extend(inb.iter().map(|d| d.sym));
            // N3a.
            for c in 0..nc {
                loc[s0 + c] = idx32(c);
            }
            for (q, &r) in pat.iter().enumerate() {
                loc[r as usize] = idx32(w + q);
            }
            let (head, tail) = blocks.split_at_mut(s);
            let ls = &mut tail[0];
            // M1.
            if nd > 0 {
                let nr = w + deg;
                let old = core::mem::replace(ls, DenseBlock::zeros(nr, w));
                let nr_old = old.rows;
                for c in 0..nc {
                    let src = &old.data[c * nr_old..(c + 1) * nr_old];
                    let dst = &mut ls.data[c * nr..(c + 1) * nr];
                    dst[..nc].copy_from_slice(&src[..nc]);
                    dst[w..].copy_from_slice(&src[nc..]);
                }
                for (i, d) in inb.iter().enumerate() {
                    let c = nc + i;
                    ls.data[c + c * nr] = d.diag;
                    for (i2, &x) in d.cross.iter().enumerate() {
                        ls.data[c + 1 + i2 + c * nr] = x;
                    }
                    for (&r, &x) in st.pattern(d.src as usize).iter().zip(&d.pattern) {
                        let lr = loc[r as usize] as usize;
                        debug_assert_ne!(lr, NONE as usize, "(L9)");
                        if lr < c {
                            ls.data[c + lr * nr] = x;
                        } else {
                            ls.data[lr + c * nr] = x;
                        }
                    }
                }
            }
            let kernel_path = w >= min_cols;
            // M2 on the threads: the columns of `s` shared out.
            #[cfg(feature = "parallel")]
            let shared = pool.as_ref().is_some_and(|th| {
                updates_lblt_on_threads(
                    th,
                    symbolic,
                    s,
                    head,
                    &diag[..next],
                    &two[..next],
                    &starts,
                    &drow_ptr,
                    ls,
                    &loc,
                    &mut dscale[s0..s1],
                    kernel_path,
                    min_cols,
                    &self.kernel,
                )
            });
            #[cfg(not(feature = "parallel"))]
            let shared = false;
            // M2.
            let upd = if shared {
                0..0
            } else {
                symbolic.upd_ptr[s]..symbolic.upd_ptr[s + 1]
            };
            for u in upd {
                let d = symbolic.upd_d[u] as usize;
                let (a, b) = (symbolic.upd_from[u] as usize, symbolic.upd_to[u] as usize);
                let ld = &head[d];
                let (d0, d1) = (starts[d] as usize, starts[d + 1] as usize);
                let off = drow_ptr[d + 1] - drow_ptr[d];
                let (dd, td, pat_d) = (&diag[d0..d1], &two[d0..d1], st.pattern(d));
                let nrs = ls.rows;
                let ds = &mut dscale[s0..s1];
                if kernel_path && ld.cols >= min_cols {
                    update_lblt_kernel(
                        ld,
                        dd,
                        td,
                        off,
                        pat_d,
                        a,
                        b,
                        &mut ls.data,
                        nrs,
                        s0,
                        &loc,
                        ds,
                        &mut ws,
                        &self.kernel,
                        UPDATE_SCRATCH,
                    );
                } else {
                    update_lblt_scalar(
                        ld,
                        dd,
                        td,
                        off,
                        pat_d,
                        a,
                        b,
                        &mut ls.data,
                        nrs,
                        s0,
                        &loc,
                        ds,
                    );
                }
            }
            // M3–M6; the reference scales the columns bring (step M3): the
            // largest term of the updates the descendants made to the
            // diagonal of an own column (M2, (L10)), the carried scale of a
            // delayed one.
            refs.clear();
            refs.extend_from_slice(&dscale[s0..s1]);
            refs.extend(inb.iter().map(|d| d.scale));
            let parent = sparent(s);
            let out = pivot_block(
                ls,
                w,
                &mut cols,
                &refs,
                zero_tol,
                growth_cap,
                parent == NONE,
                &mut diag[next..],
                &mut two[next..],
                &mut pw,
                &self.kernel,
                pool.as_ref(),
            )
            .map_err(|e| match e {
                PivotError::Zero(c) => KktError::ZeroPivot {
                    position: fwd[cols[c] as usize] as usize,
                },
                PivotError::NotFinite(c) => KktError::NotFinite {
                    position: fwd[cols[c] as usize] as usize,
                },
            })?;
            let wp = ls.cols;
            for (i, &c) in cols.iter().enumerate() {
                fwd_new[next + i] = fwd[c as usize];
                pos[c as usize] = idx32(next + i);
            }
            next += wp;
            starts[s + 1] = idx32(next);
            drow_ptr[s + 1] = drow_ptr[s] + out.len();
            drows.extend(out.iter().map(|d| d.sym));
            delayed += out.len();
            if !out.is_empty() {
                debug_assert_ne!(parent, NONE, "(L9)");
                let p = parent as usize;
                for mut d in out {
                    d.src = idx32(s);
                    inbox[p].push(d);
                }
            }
            // N3d.
            for c in 0..nc {
                loc[s0 + c] = NONE;
            }
            for &r in pat {
                loc[r as usize] = NONE;
            }
        }
        debug_assert_eq!(next, n, "(L7)");
        debug_assert!(pos.iter().all(|&p| p != NONE), "(L7)");
        // (L8) and the first columns of the 2×2 blocks (Algorithm S′).
        let mut first = vec![false; n];
        for s in 0..ns {
            let (b0, b1) = (starts[s] as usize, starts[s + 1] as usize);
            let mut c = b0;
            while c < b1 {
                if two[c] {
                    debug_assert!(c + 1 < b1 && two[c + 1], "(L8)");
                    first[c] = true;
                    c += 2;
                } else {
                    c += 1;
                }
            }
        }
        // N4: L̂ = S⁻¹ L S, Δ̂ = S⁻¹ Δ S⁻¹ (ê₂₁ = e₂₁ / (s_k s_{k+1})), in the
        // caller's units.
        for (s, blk) in blocks.iter_mut().enumerate() {
            let (b0, b1) = (starts[s] as usize, starts[s + 1] as usize);
            let wp = b1 - b0;
            let nr = blk.rows;
            let dr = &drows[drow_ptr[s]..drow_ptr[s + 1]];
            let pat = st.pattern(s);
            for c in 0..wp {
                let sc = scale[fwd_new[b0 + c] as usize];
                // The slot (c + 1, c) of the first column of a pair holds e₂₁.
                let pair_first = first[b0 + c];
                let col = &mut blk.data[c * nr..(c + 1) * nr];
                col[c] = col[c] / (sc * sc);
                diag[b0 + c] = col[c];
                for i in c + 1..wp {
                    let si = scale[fwd_new[b0 + i] as usize];
                    col[i] = if pair_first && i == c + 1 {
                        col[i] / (sc * si)
                    } else {
                        col[i] * sc / si
                    };
                }
                for (x, &r) in col[wp..wp + dr.len()].iter_mut().zip(dr) {
                    *x = *x * sc / scale[fwd[r as usize] as usize];
                }
                for (x, &r) in col[wp + dr.len()..].iter_mut().zip(pat) {
                    *x = *x * sc / scale[fwd[r as usize] as usize];
                }
            }
        }
        // N5 (step K3′, (S10)).
        for (s, blk) in blocks.iter().enumerate() {
            let b0 = starts[s] as usize;
            for c in 0..blk.cols {
                if blk.data[c + c * blk.rows..(c + 1) * blk.rows]
                    .iter()
                    .any(|x| !x.is_finite())
                {
                    return Err(KktError::NotFinite {
                        position: fwd_new[b0 + c] as usize,
                    });
                }
            }
        }
        // N6 (S6), with the 2×2 blocks (step K4).
        let mut ones = Vec::with_capacity(n);
        let mut twos = Vec::new();
        for s in 0..ns {
            let (b0, b1) = (starts[s] as usize, starts[s + 1] as usize);
            let blk = &blocks[s];
            let mut c = b0;
            while c < b1 {
                if first[c] {
                    let local = c - b0;
                    twos.push((diag[c], blk.data[local + 1 + local * blk.rows], diag[c + 1]));
                    c += 2;
                } else {
                    ones.push(diag[c]);
                    c += 1;
                }
            }
        }
        let found = count_inertia(ones.into_iter(), twos.into_iter());
        let inertia = check_inertia(found, symbolic.form, n, || {
            let z = first_zero_pivot(&diag, |c| {
                first[c].then(|| {
                    // The block holding pivot c (the last start at or
                    // before c: an empty block shares its start).
                    let s = starts.partition_point(|&b| b as usize <= c) - 1;
                    let local = c - starts[s] as usize;
                    blocks[s].data[local + 1 + local * blocks[s].rows]
                })
            })
            .expect("a zero in the count is a zero pivot");
            fwd_new[z] as usize
        })?;
        debug_assert!(
            symbolic.form.expected_inertia(n) == Some(inertia)
                || (symbolic.form == KktForm::Indefinite
                    && inertia.zero == 0
                    && inertia.positive + inertia.negative == n),
            "(S6), (S6′)"
        );
        // M7: a structurally singular K is singular, whatever M3 decided.
        if let Some(c) = structural_deficiency(k) {
            return Err(KktError::ZeroPivot { position: c });
        }
        // The rows of every block in pivot order (Algorithm S′).
        let mut row_ptr = vec![0_usize; ns + 1];
        let mut row_idx: Vec<u32> = Vec::with_capacity(drows.len() + st.row_idx.len());
        for s in 0..ns {
            row_idx.extend(
                drows[drow_ptr[s]..drow_ptr[s + 1]]
                    .iter()
                    .map(|&c| pos[c as usize]),
            );
            row_idx.extend(st.pattern(s).iter().map(|&r| pos[r as usize]));
            row_ptr[s + 1] = row_idx.len();
        }
        let perm = Perm::from_fwd(fwd_new).map_err(KktError::Structure)?;
        let scratch = SolveScratch::new(st, &blocks);
        Ok((
            NumericLdl {
                blocks,
                diag,
                pivot_2x2: two,
                inertia,
                bumped: 0,
                scale,
                shared: Arc::clone(st),
                scratch,
                lblt: Some(Lblt {
                    perm,
                    starts,
                    row_ptr,
                    row_idx,
                    first,
                    delayed,
                }),
                work: Scratch::new(),
            },
            inertia,
        ))
    }

    /// Algorithm S′: the solve with an `LBLᵀ` factor (step S0′ on the
    /// blocks with at least `kernel.solve_min_rows()` rows).
    #[allow(clippy::too_many_lines)] // S1–S3 with the kernel path, as in the chapter
    fn solve_lblt(&self, numeric: &NumericLdl<T>, lb: &Lblt, x: &mut [T]) {
        let n = numeric.shared.n;
        let need = numeric.work_len();
        let mut held = numeric.scratch.0.try_lock().ok();
        let mut temp = Vec::new();
        let work: &mut [T] = match held.as_deref_mut() {
            Some(v) if v.len() == need => v.as_mut_slice(),
            _ => {
                temp.resize(need, T::ZERO);
                temp.as_mut_slice()
            }
        };
        let (y, gather) = work.split_at_mut(n);
        let min_rows = self.kernel.solve_min_rows();
        let fwd = &lb.perm.fwd;
        for (yk, &i) in y.iter_mut().zip(fwd) {
            *yk = x[i as usize];
        }
        let ns = lb.starts.len() - 1;
        // S1 with S2 block by block.
        for s in 0..ns {
            let (s0, s1) = (lb.starts[s] as usize, lb.starts[s + 1] as usize);
            let nc = s1 - s0;
            let blk = &numeric.blocks[s];
            let nr = blk.rows;
            let rows = &lb.row_idx[lb.row_ptr[s]..lb.row_ptr[s + 1]];
            if nc >= 1 && nr >= min_rows {
                // S0′, forward, then S2 of the block.
                let g = &mut gather[..nr];
                g[..nc].copy_from_slice(&y[s0..s1]);
                for (gq, &r) in g[nc..].iter_mut().zip(rows) {
                    *gq = y[r as usize];
                }
                self.kernel.solve_unit_lower(blk, &lb.first[s0..s1], g);
                y[s0..s1].copy_from_slice(&g[..nc]);
                for (&gq, &r) in g[nc..].iter().zip(rows) {
                    y[r as usize] = gq;
                }
                let mut j = 0;
                while j < nc {
                    if lb.first[s0 + j] {
                        Self::solve_pair(numeric, blk, s0, j, y);
                        j += 2;
                    } else {
                        y[s0 + j] = y[s0 + j] / numeric.diag[s0 + j];
                        j += 1;
                    }
                }
                continue;
            }
            let (ys, rest) = y.split_at_mut(s1);
            let mut j = 0;
            while j < nc {
                let pair = lb.first[s0 + j];
                let skip = usize::from(pair);
                {
                    let xj = ys[s0 + j];
                    let col = &blk.data[j * nr..(j + 1) * nr];
                    for (yi, &l) in ys[s0 + j + 1 + skip..]
                        .iter_mut()
                        .zip(&col[j + 1 + skip..nc])
                    {
                        *yi -= l * xj;
                    }
                    for (&r, &l) in rows.iter().zip(&col[nc..]) {
                        rest[r as usize - s1] -= l * xj;
                    }
                }
                if pair {
                    let xj = ys[s0 + j + 1];
                    let col = &blk.data[(j + 1) * nr..(j + 2) * nr];
                    for (yi, &l) in ys[s0 + j + 2..].iter_mut().zip(&col[j + 2..nc]) {
                        *yi -= l * xj;
                    }
                    for (&r, &l) in rows.iter().zip(&col[nc..]) {
                        rest[r as usize - s1] -= l * xj;
                    }
                    Self::solve_pair(numeric, blk, s0, j, ys);
                    j += 2;
                } else {
                    ys[s0 + j] = ys[s0 + j] / numeric.diag[s0 + j];
                    j += 1;
                }
            }
        }
        // S3.
        for s in (0..ns).rev() {
            let (s0, s1) = (lb.starts[s] as usize, lb.starts[s + 1] as usize);
            let nc = s1 - s0;
            let blk = &numeric.blocks[s];
            let nr = blk.rows;
            let rows = &lb.row_idx[lb.row_ptr[s]..lb.row_ptr[s + 1]];
            if nc >= 1 && nr >= min_rows {
                // S0′, backward.
                let g = &mut gather[..nr];
                g[..nc].copy_from_slice(&y[s0..s1]);
                for (gq, &r) in g[nc..].iter_mut().zip(rows) {
                    *gq = y[r as usize];
                }
                self.kernel.solve_unit_lower_t(blk, &lb.first[s0..s1], g);
                y[s0..s1].copy_from_slice(&g[..nc]);
                continue;
            }
            let (ys, rest) = y.split_at_mut(s1);
            let mut j = nc;
            while j > 0 {
                j -= 1;
                let col = &blk.data[j * nr..(j + 1) * nr];
                let outer = gather_dot(&col[nc..], rows, rest, s1);
                let inner = dot(&col[j + 1..nc], &ys[s0 + j + 1..]);
                ys[s0 + j] -= inner + outer;
                if j > 0 && lb.first[s0 + j - 1] {
                    // The first column of the pair: the slot at row j is e₂₁.
                    j -= 1;
                    let col = &blk.data[j * nr..(j + 1) * nr];
                    let outer = gather_dot(&col[nc..], rows, rest, s1);
                    let inner = dot(&col[j + 2..nc], &ys[s0 + j + 2..]);
                    ys[s0 + j] -= inner + outer;
                }
            }
        }
        for (&yk, &i) in y.iter().zip(fwd) {
            x[i as usize] = yk;
        }
    }

    /// Step S2 for the `2×2` block at pivots `s0 + j`, `s0 + j + 1` of
    /// `blk`, by Cramer's rule, on `y` (indexed by pivots).
    #[inline]
    fn solve_pair(numeric: &NumericLdl<T>, blk: &DenseBlock<T>, s0: usize, j: usize, y: &mut [T]) {
        let nr = blk.rows;
        let (e11, e21, e22) = (
            numeric.diag[s0 + j],
            blk.data[j + 1 + j * nr],
            numeric.diag[s0 + j + 1],
        );
        let det = e11 * e22 - e21 * e21;
        let (b0, b1) = (y[s0 + j], y[s0 + j + 1]);
        y[s0 + j] = (e22 * b0 - e21 * b1) / det;
        y[s0 + j + 1] = (e11 * b1 - e21 * b0) / det;
    }
}

impl<T: Real, K: DenseKernel<T>> KktSolver<T> for SupernodalLdl<T, K> {
    type Symbolic = SymbolicLdl;
    type Numeric = NumericLdl<T>;

    #[allow(clippy::too_many_lines)] // steps A1–A10 in order, as in the chapter
    fn analyze(
        &self,
        pattern: &Pattern,
        form: KktForm,
        ordering: &dyn Ordering,
    ) -> Result<SymbolicLdl, KktError> {
        // A1.
        let lower = lower_with_diagonal(pattern, form)?;
        let n = lower.n_cols();
        let full = lower.symmetric()?;
        // A2.
        let perm = ordering.order(&full, OrderingTarget::Symmetric)?;
        if perm.len() != n {
            return Err(KktError::Structure(SparseError::Dimension {
                what: "ordering length",
                expected: n,
                found: perm.len(),
            }));
        }
        // A2′.
        let perm = full.etree_postorder(&perm);
        // A3.
        let (parent, counts) = etree_counts(&full, &perm);
        let none = usize::MAX;
        let mut nchild = vec![0_u32; n];
        for &p in &parent {
            if p != none {
                nchild[p] += 1;
            }
        }
        // A3′.
        let lnz: usize = counts.iter().sum();
        let flops: usize = counts.iter().map(|&c| c + c * (c + 1) / 2).sum();
        let simplicial = le(
            count_f64(flops),
            self.opts.supernodal_switch * count_f64(lnz),
            0.0,
        );
        let relax = if simplicial { 0 } else { self.opts.relax_zeros };
        // A4.
        let mut fs: Vec<usize> = Vec::with_capacity(n + 1);
        for j in 0..n {
            if j == 0 || !(parent[j - 1] == j && nchild[j] == 1 && counts[j - 1] == counts[j] + 1) {
                fs.push(j);
            }
        }
        fs.push(n);
        let nf = fs.len() - 1;
        let mut fs_of = vec![0_usize; n];
        for f in 0..nf {
            fs_of[fs[f]..fs[f + 1]].fill(f);
        }
        let fdeg = |f: usize| counts[fs[f + 1] - 1] - 1;
        let fparent = |f: usize| {
            let p = parent[fs[f + 1] - 1];
            if p == none { none } else { fs_of[p] }
        };
        // A5.
        let mut bounds: Vec<u32> = vec![0];
        let mut zeros_total = 0_usize;
        let mut g_size = if nf > 0 { fs[1] - fs[0] } else { 0 };
        let mut g_zeros = 0_usize;
        for f in 0..nf {
            let merged = if f + 1 < nf && fparent(f) == f + 1 {
                accept_merge(
                    relax,
                    g_size,
                    fdeg(f),
                    g_zeros,
                    fs[f + 2] - fs[f + 1],
                    fdeg(f + 1),
                )
            } else {
                None
            };
            if let Some(z) = merged {
                g_size += fs[f + 2] - fs[f + 1];
                g_zeros = z;
            } else {
                bounds.push(idx32(fs[f + 1]));
                zeros_total += g_zeros;
                if f + 1 < nf {
                    g_size = fs[f + 2] - fs[f + 1];
                    g_zeros = 0;
                }
            }
        }
        let ns = bounds.len() - 1;
        let cols = |s: usize| (bounds[s] as usize, bounds[s + 1] as usize);
        let mut super_of = vec![NONE; n];
        for s in 0..ns {
            let (s0, s1) = cols(s);
            super_of[s0..s1].fill(idx32(s));
        }
        let sparent: Vec<u32> = (0..ns)
            .map(|s| {
                let p = parent[cols(s).1 - 1];
                if p == none { NONE } else { super_of[p] }
            })
            .collect();
        let mut child_ptr = vec![0_usize; ns + 1];
        for &p in &sparent {
            if p != NONE {
                child_ptr[p as usize + 1] += 1;
            }
        }
        for s in 0..ns {
            child_ptr[s + 1] += child_ptr[s];
        }
        let mut child_idx = vec![0_u32; child_ptr[ns]];
        let mut next = child_ptr.clone();
        for (c, &p) in sparent.iter().enumerate() {
            if p != NONE {
                child_idx[next[p as usize]] = idx32(c);
                next[p as usize] += 1;
            }
        }
        // A6.
        let mut row_ptr = vec![0_usize; ns + 1];
        let mut row_idx: Vec<u32> = Vec::new();
        let mut mark = vec![NONE; n];
        for s in 0..ns {
            let (s0, s1) = cols(s);
            let start = row_idx.len();
            let tag = idx32(s);
            for j in s0..s1 {
                for &i in full.col(perm.fwd[j] as usize) {
                    let r = perm.inv[i as usize] as usize;
                    if r >= s1 && mark[r] != tag {
                        mark[r] = tag;
                        row_idx.push(idx32(r));
                    }
                }
            }
            for &c in &child_idx[child_ptr[s]..child_ptr[s + 1]] {
                let c = c as usize;
                for q in row_ptr[c]..row_ptr[c + 1] {
                    let r = row_idx[q];
                    if r as usize >= s1 && mark[r as usize] != tag {
                        mark[r as usize] = tag;
                        row_idx.push(r);
                    }
                }
            }
            row_idx[start..].sort_unstable();
            row_ptr[s + 1] = row_idx.len();
            debug_assert_eq!(row_idx.len() - start + 1, counts[s1 - 1], "(L2)");
        }
        // A7.
        let mut upd_ptr = vec![0_usize; ns + 1];
        for d in 0..ns {
            let mut q = row_ptr[d];
            while q < row_ptr[d + 1] {
                let s = super_of[row_idx[q] as usize] as usize;
                let s1 = bounds[s + 1];
                while q < row_ptr[d + 1] && row_idx[q] < s1 {
                    q += 1;
                }
                upd_ptr[s + 1] += 1;
            }
        }
        for s in 0..ns {
            upd_ptr[s + 1] += upd_ptr[s];
        }
        let nu = upd_ptr[ns];
        let (mut upd_d, mut upd_from, mut upd_to) =
            (vec![0_u32; nu], vec![0_u32; nu], vec![0_u32; nu]);
        let mut next = upd_ptr.clone();
        for d in 0..ns {
            let mut q = row_ptr[d];
            while q < row_ptr[d + 1] {
                let s = super_of[row_idx[q] as usize] as usize;
                let s1 = bounds[s + 1];
                let a = q - row_ptr[d];
                while q < row_ptr[d + 1] && row_idx[q] < s1 {
                    q += 1;
                }
                let u = next[s];
                upd_d[u] = idx32(d);
                upd_from[u] = idx32(a);
                upd_to[u] = idx32(q - row_ptr[d]);
                next[s] += 1;
            }
        }
        // A8.
        let nrows = |s: usize| {
            let (s0, s1) = cols(s);
            s1 - s0 + row_ptr[s + 1] - row_ptr[s]
        };
        let nnz0 = lower.nnz();
        let (mut sc_super, mut sc_off) = (vec![0_u32; nnz0], vec![0_usize; nnz0]);
        for j in 0..n {
            let b = perm.inv[j] as usize;
            for p in lower.col_ptr[j]..lower.col_ptr[j + 1] {
                let a = perm.inv[lower.row_idx[p] as usize] as usize;
                let (col, row) = (a.min(b), a.max(b));
                let s = super_of[col] as usize;
                let (s0, s1) = cols(s);
                let local_row = if row < s1 {
                    row - s0
                } else {
                    let pat = &row_idx[row_ptr[s]..row_ptr[s + 1]];
                    s1 - s0
                        + pat
                            .binary_search(&idx32(row))
                            .expect("(L1): the row is in R_s")
                };
                sc_super[p] = idx32(s);
                sc_off[p] = local_row + (col - s0) * nrows(s);
            }
        }
        // A9.
        let nnz_l: usize = (0..ns).map(|s| nrows(s) * (cols(s).1 - cols(s).0)).sum();
        let etree: Vec<u32> = parent
            .iter()
            .map(|&p| if p == none { NONE } else { idx32(p) })
            .collect();
        let shared = Arc::new(Structure {
            n,
            perm: perm.clone(),
            cut: tree_cut(&bounds, &row_ptr, &row_idx, pool_size(self.opts.threads)),
            supernodes: bounds.clone(),
            row_ptr: row_ptr.clone(),
            row_idx: row_idx.clone(),
        });
        let sym = SymbolicLdl {
            perm,
            etree,
            supernodes: bounds,
            row_ptr,
            row_idx,
            nnz_l,
            form,
            lower,
            sc_super,
            sc_off,
            upd_ptr,
            upd_d,
            upd_from,
            upd_to,
            relax_zeros: zeros_total,
            counts,
            simplicial,
            shared,
        };
        debug_assert_eq!(sym.check_invariants(), Ok(()));
        Ok(sym)
    }

    #[allow(clippy::too_many_lines)] // steps N1–N5 in order, as in the chapter
    fn factorize(
        &self,
        symbolic: &SymbolicLdl,
        k: &CscMatrix<T>,
        reg: Regularization<T>,
    ) -> Result<(NumericLdl<T>, Inertia), KktError> {
        self.factorize_reusing(symbolic, k, reg, None)
    }

    fn refactorize(
        &self,
        symbolic: &SymbolicLdl,
        k: &CscMatrix<T>,
        reg: Regularization<T>,
        numeric: &mut NumericLdl<T>,
    ) -> Result<Inertia, KktError> {
        // Step N2′: the blocks of an `LDLᵀ` factor of the same symbolic
        // phase have the shapes the new one needs. (Algorithm M moves
        // columns between blocks: its factor is not reused.)
        let st = &symbolic.shared;
        let fits = numeric.lblt.is_none()
            && Arc::ptr_eq(&numeric.shared, st)
            && numeric.blocks.len() == st.n_supernodes()
            && numeric.diag.len() == st.n;
        let blocks = core::mem::take(&mut numeric.blocks);
        let reuse = fits.then(|| Reuse {
            blocks,
            diag: core::mem::take(&mut numeric.diag),
            pivot_2x2: core::mem::take(&mut numeric.pivot_2x2),
            scratch: core::mem::replace(&mut numeric.scratch, SolveScratch::primed(Vec::new())),
            work: core::mem::replace(&mut numeric.work, Scratch::new()),
        });
        let (new, inertia) = self.factorize_reusing(symbolic, k, reg, reuse)?;
        *numeric = new;
        Ok(inertia)
    }

    #[allow(clippy::too_many_lines)] // S1–S3 with the kernel path, as in the chapter
    fn solve(&self, numeric: &NumericLdl<T>, x: &mut [T]) {
        let st = &numeric.shared;
        let n = st.n;
        assert_eq!(x.len(), n, "solve: x has the wrong length");
        if let Some(lb) = &numeric.lblt {
            return self.solve_lblt(numeric, lb, x);
        }
        // The factor's own work vector; a temporary one only if another
        // thread holds it (or a panic poisoned it).
        let need = numeric.work_len();
        let mut held = numeric.scratch.0.try_lock().ok();
        let mut temp = Vec::new();
        let work: &mut [T] = match held.as_deref_mut() {
            Some(v) if v.len() == need => v.as_mut_slice(),
            _ => {
                temp.resize(need, T::ZERO);
                temp.as_mut_slice()
            }
        };
        let (y, gather) = work.split_at_mut(n);
        let min_rows = self.kernel.solve_min_rows();
        let fwd = &st.perm.fwd;
        for (yk, &i) in y.iter_mut().zip(fwd) {
            *yk = x[i as usize];
        }
        let ns = st.n_supernodes();
        // S1.
        for (s, blk) in numeric.blocks.iter().enumerate().take(ns) {
            let (s0, s1) = st.cols(s);
            let nc = s1 - s0;
            let nr = blk.rows;
            let pat = st.pattern(s);
            if nc == 1 {
                let xj = y[s0];
                for (&r, &l) in pat.iter().zip(&blk.data[1..]) {
                    y[r as usize] -= l * xj;
                }
                continue;
            }
            if nr >= min_rows {
                // S0′, forward.
                let g = &mut gather[..nr];
                g[..nc].copy_from_slice(&y[s0..s1]);
                for (gq, &r) in g[nc..].iter_mut().zip(pat) {
                    *gq = y[r as usize];
                }
                self.kernel.solve_unit_lower(blk, &[], g);
                y[s0..s1].copy_from_slice(&g[..nc]);
                for (&gq, &r) in g[nc..].iter().zip(pat) {
                    y[r as usize] = gq;
                }
                continue;
            }
            for j in 0..nc {
                let xj = y[s0 + j];
                let col = &blk.data[j * nr..(j + 1) * nr];
                let (ys, rest) = y.split_at_mut(s1);
                for (yi, &l) in ys[s0 + j + 1..].iter_mut().zip(&col[j + 1..nc]) {
                    *yi -= l * xj;
                }
                for (&r, &l) in pat.iter().zip(&col[nc..]) {
                    rest[r as usize - s1] -= l * xj;
                }
            }
        }
        // S2.
        for (yk, &dk) in y.iter_mut().zip(&numeric.diag) {
            *yk = *yk / dk;
        }
        // S3.
        if !backward_on_threads(
            &self.kernel,
            self.opts.threads,
            numeric,
            y,
            gather,
            min_rows,
        ) {
            for s in (0..ns).rev() {
                let (s0, s1) = st.cols(s);
                let nc = s1 - s0;
                let blk = &numeric.blocks[s];
                let nr = blk.rows;
                let pat = st.pattern(s);
                if nc == 1 {
                    let mut acc = T::ZERO;
                    for (&r, &l) in pat.iter().zip(&blk.data[1..]) {
                        acc += l * y[r as usize];
                    }
                    y[s0] -= acc;
                    continue;
                }
                if nr >= min_rows {
                    // S0′, backward.
                    let g = &mut gather[..nr];
                    g[..nc].copy_from_slice(&y[s0..s1]);
                    for (gq, &r) in g[nc..].iter_mut().zip(pat) {
                        *gq = y[r as usize];
                    }
                    self.kernel.solve_unit_lower_t(blk, &[], g);
                    y[s0..s1].copy_from_slice(&g[..nc]);
                    continue;
                }
                for j in (0..nc).rev() {
                    let col = &blk.data[j * nr..(j + 1) * nr];
                    let (ys, rest) = y.split_at(s1);
                    let inner = dot(&col[j + 1..nc], &ys[s0 + j + 1..]);
                    let outer = gather_dot(&col[nc..], pat, rest, s1);
                    y[s0 + j] -= inner + outer;
                }
            }
        }
        for (&yk, &i) in y.iter().zip(fwd) {
            x[i as usize] = yk;
        }
    }

    fn nnz_factor(&self, numeric: &NumericLdl<T>) -> usize {
        numeric.blocks.iter().map(|b| b.data.len()).sum()
    }

    fn name(&self) -> &'static str {
        "supernodal-ldl"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kkt::sym_lower_matvec;
    use crate::real::{approx_eq, le};
    use crate::tests::kkt_gen::{kkt, rhs};
    use crate::{Amd, Col, Natural, Refinement, Row, ShiftScale};
    use proptest::prelude::*;

    type Naive = SupernodalLdl<f64, NaiveDense>;

    /// The three option sets the tests exercise: the defaults, every
    /// supernode fundamental and on the kernel path, every supernode on the
    /// simplicial path.
    fn variants() -> [SupernodalOptions; 3] {
        [
            SupernodalOptions::default(),
            SupernodalOptions {
                relax_zeros: 0,
                min_supernode_cols: 1,
                supernodal_switch: 0.0,
                ..SupernodalOptions::default()
            },
            SupernodalOptions {
                relax_zeros: 4,
                min_supernode_cols: 1,
                supernodal_switch: 0.0,
                ..SupernodalOptions::default()
            },
        ]
    }

    /// Factorizes `k` with `reg` and refines against the unregularized `K`
    /// with the right-hand side `K x*` for `x* = b`; returns the inertia,
    /// the refined residual, the bump count and the solution.
    fn solve_ok<K: DenseKernel<f64>>(
        s: &SupernodalLdl<f64, K>,
        k: &CscMatrix,
        form: KktForm,
        reg: Regularization,
        b: &[f64],
    ) -> (Inertia, f64, usize, Vec<f64>) {
        let sym = s.analyze(&k.pattern(), form, &Amd::default()).unwrap();
        assert_eq!(sym.check_invariants(), Ok(()));
        let (num, inertia) = s.factorize(&sym, k, reg).unwrap();
        let mut rhs = vec![0.0; b.len()];
        sym_lower_matvec(k, b, &mut rhs);
        let mut x = vec![0.0; b.len()];
        let rep = s.solve_refined(&num, k, &rhs, &mut x, Refinement::default());
        (inertia, rep.residual, num.bumped, x)
    }

    #[test]
    fn augmented_and_normal_systems_solve_with_the_expected_inertia() {
        for (seed, spread) in [(1, 0.0), (2, 4.0), (3, 8.0)] {
            let (aug, normal, form) = kkt(12, 30, spread, seed);
            for opts in variants() {
                let s = Naive::new(NaiveDense, opts);
                let (i, res, _, _) =
                    solve_ok(&s, &aug, form, Regularization::default(), &rhs(42, seed));
                assert_eq!(Some(i), form.expected_inertia(42));
                assert!(le(res, 1e-10, 0.0), "aug seed {seed} {opts:?}: {res}");
                let (i, res, _, _) = solve_ok(
                    &s,
                    &normal,
                    KktForm::NormalEquations,
                    Regularization::default(),
                    &rhs(12, seed),
                );
                assert_eq!(Some(i), KktForm::NormalEquations.expected_inertia(12));
                assert!(le(res, 1e-10, 0.0), "normal seed {seed} {opts:?}: {res}");
            }
        }
    }

    /// Step U0: the update by panels returns the bits of the update in
    /// one piece, on a descendant of 70 columns that touches 50 columns of
    /// its ancestor (three panels of the columns of the update, three of
    /// the columns of the descendant), and the scratch stays within the
    /// panels.
    #[test]
    fn the_update_by_panels_returns_the_bits_of_the_whole_one() {
        let (ncd, e, a, b) = (70_usize, 90_usize, 10_usize, 60_usize);
        let nrd = ncd + e;
        let mut r = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            f64::from(u32::try_from(r >> 40).expect("24 bits")) / f64::from(1_u32 << 24) - 0.5
        };
        let mut ld = DenseBlock::zeros(nrd, ncd);
        for x in &mut ld.data {
            *x = next();
        }
        let dd: Vec<f64> = (0..ncd).map(|_| 1.0 + next()).collect();
        // The rows of `d`: 10 before the ancestor, 50 in its columns
        // (every other one of its 100), 30 in its pattern.
        let s0 = 1000_usize;
        let pat_d: Vec<u32> = (0..10)
            .map(|i| 900 + i)
            .chain((0..50).map(|i| 1000 + 2 * i))
            .chain((0..30).map(|i| 2000 + 3 * i))
            .map(|v| u32::try_from(v).unwrap())
            .collect();
        let (ncs, nps) = (100_usize, 40_usize);
        let mut loc = vec![NONE; 3000];
        for c in 0..ncs {
            loc[s0 + c] = idx32(c);
        }
        // The ancestor's pattern holds the 30 rows of `d` and 10 more.
        for (q, row) in (0..30).map(|i| 2000 + 3 * i).chain(2500..2510).enumerate() {
            loc[row] = idx32(ncs + q);
        }
        let run = |cap: usize| {
            let mut ls = DenseBlock::zeros(ncs + nps, ncs);
            let mut ws = Scratch::new();
            update_kernel(
                &ld,
                &dd,
                &pat_d,
                a,
                b,
                &mut ls.data,
                ncs + nps,
                s0,
                &loc,
                &mut ws,
                &NaiveDense,
                cap,
            );
            (ls, ws.a.data.capacity().max(ws.c.data.capacity()))
        };
        let (whole, big) = run(usize::MAX);
        let (panels, small) = run(1);
        assert!(whole.data.iter().any(|x| *x != 0.0));
        assert!(
            whole
                .data
                .iter()
                .zip(&panels.data)
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "the panels changed a bit"
        );
        // One piece: 80 rows by 70 columns; panels: 80 rows by PANEL.
        assert!(big >= 80 * 70 && small <= 80 * PANEL, "{big} {small}");
        // And against the plain loops, to rounding.
        let mut ls = DenseBlock::zeros(ncs + nps, ncs);
        update_scalar(&ld, &dd, &pat_d, a, b, &mut ls.data, ncs + nps, s0, &loc);
        for (x, y) in whole.data.iter().zip(&ls.data) {
            assert!(approx_eq(*x, *y, 1e-12), "{x} {y}");
        }
    }

    /// Step M2 by panels (U0 on the `LBLᵀ` path): the bits of the update
    /// in one piece and the same reference scales, on a descendant of 70
    /// columns with three delayed rows and three `2×2` blocks — one of
    /// them at the columns 31 and 32, which the panels of 32 columns
    /// split — and the scratch within the panels.
    #[test]
    fn the_lblt_update_by_panels_returns_the_bits_of_the_whole_one() {
        let (ncd, off, e, a, b) = (70_usize, 3_usize, 90_usize, 10_usize, 60_usize);
        let nrd = ncd + off + e;
        let mut r = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            f64::from(u32::try_from(r >> 40).expect("24 bits")) / f64::from(1_u32 << 24) - 0.5
        };
        let mut ld = DenseBlock::zeros(nrd, ncd);
        for x in &mut ld.data {
            *x = next();
        }
        let dd: Vec<f64> = (0..ncd).map(|_| 1.0 + next()).collect();
        let mut td = vec![false; ncd];
        for k in [5, 31, 68] {
            td[k] = true;
            td[k + 1] = true;
        }
        let s0 = 1000_usize;
        let pat_d: Vec<u32> = (0..10)
            .map(|i| 900 + i)
            .chain((0..50).map(|i| 1000 + 2 * i))
            .chain((0..30).map(|i| 2000 + 3 * i))
            .map(|v| u32::try_from(v).unwrap())
            .collect();
        let (ncs, nps) = (100_usize, 40_usize);
        let mut loc = vec![NONE; 3000];
        for c in 0..ncs {
            loc[s0 + c] = idx32(c);
        }
        for (q, row) in (0..30).map(|i| 2000 + 3 * i).chain(2500..2510).enumerate() {
            loc[row] = idx32(ncs + q);
        }
        let nrs = ncs + nps;
        let run = |cap: usize| {
            let mut ls = DenseBlock::zeros(nrs, ncs);
            let mut scale = vec![0.0; ncs];
            let mut ws = Scratch::new();
            update_lblt_kernel(
                &ld,
                &dd,
                &td,
                off,
                &pat_d,
                a,
                b,
                &mut ls.data,
                nrs,
                s0,
                &loc,
                &mut scale,
                &mut ws,
                &NaiveDense,
                cap,
            );
            (ls, scale, ws.a.data.capacity().max(ws.c.data.capacity()))
        };
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let (whole, scale, big) = run(usize::MAX);
        let (panels, scale_p, small) = run(1);
        assert!(whole.data.iter().any(|x| *x != 0.0));
        assert_eq!(bits(&whole.data), bits(&panels.data));
        assert_eq!(bits(&scale), bits(&scale_p));
        assert!(big >= 80 * 70 && small <= 80 * PANEL, "{big} {small}");
        // The plain loops: the same scales' terms, the update to rounding.
        let mut ls = DenseBlock::zeros(nrs, ncs);
        let mut scale_s = vec![0.0; ncs];
        update_lblt_scalar(
            &ld,
            &dd,
            &td,
            off,
            &pat_d,
            a,
            b,
            &mut ls.data,
            nrs,
            s0,
            &loc,
            &mut scale_s,
        );
        for (x, y) in whole.data.iter().zip(&ls.data) {
            assert!(approx_eq(*x, *y, 1e-12), "{x} {y}");
        }
    }

    /// Step M4 *in place*: a root block pivoted where it is leaves the
    /// bits of the same block pivoted through the tile (as a block that
    /// is not a root, with no row below and nothing delayed), `2×2`
    /// pivots and swaps included.
    #[test]
    fn the_root_pivoted_in_place_has_the_bits_of_the_tile() {
        let w = 90_usize;
        let mut r = 0x1234_5678_9abc_def1_u64;
        let mut next = || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            f64::from(u32::try_from(r >> 40).expect("24 bits")) / f64::from(1_u32 << 24) - 0.5
        };
        let mut a0 = DenseBlock::zeros(w, w);
        for j in 0..w {
            for i in j..w {
                // A weak diagonal on every third column: pairs and swaps.
                let v = next();
                a0.data[i + j * w] = if i == j && j % 3 == 0 { v * 1e-3 } else { v };
            }
        }
        let run = |root: bool| {
            let mut a = a0.clone();
            let mut cols: Vec<u32> = (0..w).map(idx32).collect();
            let refs = vec![0.0; w];
            let (mut diag, mut two) = (vec![0.0; w], vec![false; w]);
            let mut pw = PivotWork::new();
            let out = pivot_block(
                &mut a,
                w,
                &mut cols,
                &refs,
                1e-12,
                1e8,
                root,
                &mut diag,
                &mut two,
                &mut pw,
                &NaiveDense,
                None,
            );
            assert!(out.is_ok_and(|d| d.is_empty()));
            (a, cols, diag, two)
        };
        let (tile, in_place) = (run(false), run(true));
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!((in_place.0.rows, in_place.0.cols), (w, w));
        assert_eq!(bits(&in_place.0.data), bits(&tile.0.data));
        assert_eq!(in_place.1, tile.1);
        assert_eq!(bits(&in_place.2), bits(&tile.2));
        assert_eq!(in_place.3, tile.3);
        assert!(
            tile.3.iter().any(|&t| t) && tile.1.iter().enumerate().any(|(i, &c)| c as usize != i)
        );
    }

    /// Step M2 on several threads: the three supernodes of
    /// `the_threads_return_the_bits_of_one`, indefinite (signs of the
    /// diagonal alternating, and `2×2` pivots in the first block, whose
    /// first columns have a null diagonal and a strong neighbour). The
    /// `LBLᵀ` factor and the solution are those of one thread, bit for
    /// bit, on the kernel path and on the plain loops.
    #[cfg(feature = "parallel")]
    #[test]
    fn the_threads_return_the_bits_of_one_on_the_lblt_path() {
        let (h, r) = (100, 300);
        let n = 2 * h + r;
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            f64::from(u32::try_from(seed % 2001).unwrap()) / 1000.0 - 1.0
        };
        let mut t = Vec::new();
        for j in 0..n {
            let paired = j < 20;
            if !paired {
                let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
                t.push((Row(idx32(j)), Col(idx32(j)), sign * (400.0 + next())));
            }
            let block_end = if j < h {
                h
            } else if j < 2 * h {
                2 * h
            } else {
                n
            };
            for i in (j + 1..block_end).chain(if j < 2 * h { 2 * h..n } else { n..n }) {
                let v = if paired && j % 2 == 0 && i == j + 1 {
                    500.0
                } else {
                    next()
                };
                t.push((Row(idx32(i)), Col(idx32(j)), v));
            }
        }
        let k = CscMatrix::from_triplets(n, n, &t).unwrap();
        let factor = |threads, min_supernode_cols| {
            let opts = SupernodalOptions {
                relax_zeros: 0,
                supernodal_switch: 0.0,
                threads,
                min_supernode_cols,
                ..SupernodalOptions::default()
            };
            let s = Naive::new(NaiveDense, opts);
            let sym = s
                .analyze(&k.pattern(), KktForm::Indefinite, &Natural)
                .unwrap();
            assert_eq!(sym.n_supernodes(), 3);
            let (num, _) = s.factorize(&sym, &k, Regularization::none()).unwrap();
            assert!(num.lblt.is_some() && num.pivot_2x2.iter().any(|&p| p));
            let mut x = rhs(n, 7);
            s.solve(&num, &mut x);
            (num.blocks, num.diag, x)
        };
        for min_cols in [SupernodalOptions::default().min_supernode_cols, 200] {
            let one = factor(1, min_cols);
            for threads in [2, 3, 8, 0] {
                let many = factor(threads, min_cols);
                assert_eq!(many.0, one.0, "{threads} threads");
                let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&many.1), bits(&one.1), "{threads} threads");
                assert_eq!(bits(&many.2), bits(&one.2), "{threads} threads");
            }
        }
    }

    /// Step N2′: `refactorize` returns the bits of `factorize`, whatever
    /// the factor it is given — one of the same symbolic phase (reused),
    /// one of another analysis, an `LBLᵀ` one, or what an error left.
    #[test]
    fn refactorize_returns_the_bits_of_factorize() {
        fn same(a: &NumericLdl<f64>, b: &NumericLdl<f64>) -> bool {
            a.blocks == b.blocks
                && a.diag
                    .iter()
                    .zip(&b.diag)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
                && a.pivot_2x2 == b.pivot_2x2
                && a.inertia == b.inertia
                && a.bumped == b.bumped
        }
        for seed in [1, 2, 3] {
            let (k1, _, form) = kkt(12, 30, 0.0, seed);
            let (k2, _, _) = kkt(12, 30, 6.0, seed);
            assert_eq!(k1.pattern(), k2.pattern(), "the spread changes values only");
            let b = rhs(42, seed);
            for opts in variants() {
                let s = Naive::new(NaiveDense, opts);
                let reg = Regularization::default();
                let sym = s.analyze(&k1.pattern(), form, &Amd::default()).unwrap();
                let (fresh, inertia) = s.factorize(&sym, &k2, reg).unwrap();
                // Reused storage.
                let (mut num, _) = s.factorize(&sym, &k1, reg).unwrap();
                assert_eq!(s.refactorize(&sym, &k2, reg, &mut num), Ok(inertia));
                assert!(same(&num, &fresh), "seed {seed} {opts:?}");
                let (mut x, mut y) = (b.clone(), b.clone());
                s.solve(&num, &mut x);
                s.solve(&fresh, &mut y);
                assert!(x.iter().zip(&y).all(|(u, v)| u.to_bits() == v.to_bits()));
                // After an error the factor is only storage; the next
                // call is a factorization all the same.
                let mut bad = k2.clone();
                bad.val[0] = f64::NAN;
                assert!(s.refactorize(&sym, &bad, reg, &mut num).is_err());
                assert_eq!(s.refactorize(&sym, &k2, reg, &mut num), Ok(inertia));
                assert!(same(&num, &fresh), "after an error: seed {seed} {opts:?}");
                // A factor of another analysis of the same pattern.
                let other = s.analyze(&k1.pattern(), form, &Amd::default()).unwrap();
                let (mut num, _) = s.factorize(&other, &k1, reg).unwrap();
                assert_eq!(s.refactorize(&sym, &k2, reg, &mut num), Ok(inertia));
                assert!(same(&num, &fresh), "other analysis: seed {seed} {opts:?}");
                // To and from an `LBLᵀ` factor (Algorithm M), when the
                // unregularized system has one.
                if let Ok((lblt, li)) = s.factorize(&sym, &k2, Regularization::none()) {
                    let mut num = lblt.clone();
                    assert_eq!(s.refactorize(&sym, &k2, reg, &mut num), Ok(inertia));
                    assert!(same(&num, &fresh), "from LBLᵀ: seed {seed} {opts:?}");
                    assert_eq!(
                        s.refactorize(&sym, &k2, Regularization::none(), &mut num),
                        Ok(li)
                    );
                    assert!(same(&num, &lblt), "to LBLᵀ: seed {seed} {opts:?}");
                    let (mut x, mut y) = (b.clone(), b.clone());
                    s.solve(&num, &mut x);
                    s.solve(&lblt, &mut y);
                    assert!(x.iter().zip(&y).all(|(u, v)| u.to_bits() == v.to_bits()));
                }
            }
        }
    }

    /// (L3) and (L6): the stored sizes against `Pattern::cholesky_nnz`, and
    /// two factorizations equal bit for bit; the kernel and the simplicial
    /// paths agree to rounding.
    #[test]
    fn sizes_determinism_and_paths() {
        let (aug, _, form) = kkt(20, 60, 3.0, 11);
        let full = aug.pattern().symmetric().unwrap();
        let mut sols = Vec::new();
        for opts in variants() {
            let s = Naive::new(NaiveDense, opts);
            let sym = s.analyze(&aug.pattern(), form, &Amd::default()).unwrap();
            let structural = full.cholesky_nnz(&sym.perm).unwrap();
            let lower: usize = (0..sym.n_supernodes())
                .map(|t| {
                    let nc = (sym.supernodes[t + 1] - sym.supernodes[t]) as usize;
                    let deg = sym.row_ptr[t + 1] - sym.row_ptr[t];
                    nc * (nc + 1) / 2 + deg * nc
                })
                .sum();
            assert_eq!(lower, structural + sym.relaxation_zeros());
            if opts.relax_zeros == 0 {
                assert_eq!(sym.relaxation_zeros(), 0);
                assert_eq!(lower, structural);
            }
            let (n1, _) = s.factorize(&sym, &aug, Regularization::default()).unwrap();
            let (n2, _) = s.factorize(&sym, &aug, Regularization::default()).unwrap();
            assert_eq!(n1.blocks, n2.blocks);
            assert_eq!(s.nnz_factor(&n1), sym.nnz_l);
            let b = rhs(80, 11);
            let mut x = b.clone();
            s.solve(&n1, &mut x);
            let mut y = b.clone();
            s.solve(&n2, &mut y);
            assert_eq!(x, y);
            sols.push(x);
        }
        for x in &sols[1..] {
            assert!(
                x.iter().zip(&sols[0]).all(|(&a, &b)| approx_eq(a, b, 1e-8)),
                "the paths disagree"
            );
        }
    }

    /// Steps N3b and D3 on several threads: two dense blocks of 100
    /// columns, each coupled to every column of a dense block of 300, are
    /// three supernodes whose updates (`n_m = n_r = 300`, 100 columns) and
    /// trailing updates (300 columns) are above `PAR_UPDATE` and
    /// `PAR_TRAILING`. The factor is that of one thread, bit for bit, for
    /// every number of threads — with the updates on the kernel path, and
    /// on the plain loops (a `min_supernode_cols` above the 100 columns of
    /// the descendants and below the 300 of the root).
    #[cfg(feature = "parallel")]
    #[test]
    fn the_threads_return_the_bits_of_one() {
        let (h, r) = (100, 300);
        let n = 2 * h + r;
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            f64::from(u32::try_from(seed % 2001).unwrap()) / 1000.0 - 1.0
        };
        let mut t = Vec::new();
        for j in 0..n {
            t.push((Row(idx32(j)), Col(idx32(j)), 400.0 + next()));
            // Inside its own block, and (for the first two) down to the third.
            let block_end = if j < h {
                h
            } else if j < 2 * h {
                2 * h
            } else {
                n
            };
            for i in (j + 1..block_end).chain(if j < 2 * h { 2 * h..n } else { n..n }) {
                t.push((Row(idx32(i)), Col(idx32(j)), next()));
            }
        }
        let k = CscMatrix::from_triplets(n, n, &t).unwrap();
        let opts = |threads, min_supernode_cols| SupernodalOptions {
            relax_zeros: 0,
            supernodal_switch: 0.0,
            threads,
            min_supernode_cols,
            ..SupernodalOptions::default()
        };
        let factor = |threads, min_cols| {
            let s = Naive::new(NaiveDense, opts(threads, min_cols));
            let sym = s
                .analyze(&k.pattern(), KktForm::NormalEquations, &Natural)
                .unwrap();
            assert_eq!(sym.n_supernodes(), 3);
            let (num, _) = s.factorize(&sym, &k, Regularization::default()).unwrap();
            let mut x = rhs(n, 7);
            s.solve(&num, &mut x);
            (num.blocks, num.diag, x)
        };
        for min_cols in [SupernodalOptions::default().min_supernode_cols, 200] {
            let one = factor(1, min_cols);
            for threads in [2, 3, 8, 0] {
                let many = factor(threads, min_cols);
                assert_eq!(many.0, one.0, "{threads} threads");
                let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&many.1), bits(&one.1), "{threads} threads");
                assert_eq!(bits(&many.2), bits(&one.2), "{threads} threads");
            }
        }
    }

    #[test]
    fn bumps_are_counted_exactly_with_both_signs() {
        // K = [0 1; 1 0], one primal and one dual unknown, no static
        // shift: the primal pivot 0 is bumped to −β (a negative-sign bump),
        // the dual one is then 1/β > 0.
        let k = CscMatrix::from_triplets(2, 2, &[(Row(1), Col(0), 1.0)]).unwrap();
        let form = KktForm::Augmented {
            n_primal: 1,
            n_dual: 1,
        };
        let reg = Regularization {
            primal: 0.0,
            dual: 0.0,
            pivot_tol: Some(1e-13),
            bump: 1e-8,
            scale: ShiftScale::Equilibrated,
        };
        // A normal-equations matrix with a zero pivot: a positive-sign bump.
        let z = CscMatrix::from_triplets(
            3,
            3,
            &[
                (Row(0), Col(0), 1.0),
                (Row(2), Col(0), 1.0),
                (Row(2), Col(2), 1.0),
            ],
        )
        .unwrap();
        for opts in variants() {
            let s = Naive::new(NaiveDense, opts);
            let sym = s.analyze(&k.pattern(), form, &Natural).unwrap();
            let (num, inertia) = s.factorize(&sym, &k, reg).unwrap();
            assert_eq!(Some(inertia), form.expected_inertia(2));
            assert_eq!(num.bumped, 1, "{opts:?}");
            let sym = s
                .analyze(&z.pattern(), KktForm::NormalEquations, &Natural)
                .unwrap();
            let (num, _) = s.factorize(&sym, &z, reg).unwrap();
            assert_eq!(num.bumped, 2, "{opts:?}"); // pivots 1 (zero row) and 2 (1 − 1 = 0)
        }
        // Many bumps of both signs: an augmented system with the primal
        // block zeroed out (every primal pivot is bumped to −β) and a dual
        // block whose Schur complement has pivots of both signs; the count
        // equals the number of pivots equal to ±β exactly (β chosen so that
        // no genuine pivot can hit it) on both paths.
        let (aug, _, form) = kkt(15, 40, 0.0, 21);
        let mut t = Vec::new();
        for j in 0..55 {
            for p in aug.col_ptr[j]..aug.col_ptr[j + 1] {
                if aug.row_idx[p] as usize != j {
                    t.push((Row(aug.row_idx[p]), Col::from_usize(j), aug.val[p]));
                }
            }
        }
        let zeroed = CscMatrix::from_triplets(55, 55, &t).unwrap();
        let reg = Regularization {
            primal: 0.0,
            dual: 0.0,
            pivot_tol: Some(1e-3),
            bump: 3.0e-7,
            scale: ShiftScale::Equilibrated,
        };
        for opts in variants() {
            let s = Naive::new(NaiveDense, opts);
            let sym = s.analyze(&zeroed.pattern(), form, &Amd::default()).unwrap();
            let (num, inertia) = s.factorize(&sym, &zeroed, reg).unwrap();
            assert_eq!(Some(inertia), form.expected_inertia(55));
            let by_value = num
                .diag
                .iter()
                .enumerate()
                .filter(|&(k, &d)| {
                    let sk = num.scale()[num.perm().fwd[k] as usize];
                    approx_eq((d * sk * sk).abs(), 3.0e-7, 0.0)
                })
                .count();
            assert_eq!(num.bumped, by_value, "{opts:?}");
            assert!(num.bumped >= 40, "{opts:?}: {}", num.bumped);
        }
    }

    #[test]
    fn s6_errors_zero_pivot_and_wrong_inertia() {
        let s = Naive::default();
        // K = [−1, 0; 0, 0]: the dual pivot is exactly zero.
        let k = CscMatrix::from_triplets(2, 2, &[(Row(0), Col(0), -1.0)]).unwrap();
        let form = KktForm::Augmented {
            n_primal: 1,
            n_dual: 1,
        };
        let sym = s.analyze(&k.pattern(), form, &Natural).unwrap();
        assert_eq!(
            s.factorize(&sym, &k, Regularization::none()).err(),
            Some(KktError::ZeroPivot { position: 1 })
        );
        let (_, inertia) = s.factorize(&sym, &k, Regularization::default()).unwrap();
        assert_eq!(Some(inertia), form.expected_inertia(2));
        // Indefinite "normal equations": wrong inertia without bumping,
        // the expected one (with a bump) with it.
        let ind = CscMatrix::from_triplets(
            2,
            2,
            &[
                (Row(0), Col(0), 1.0),
                (Row(1), Col(0), 2.0),
                (Row(1), Col(1), 1.0),
            ],
        )
        .unwrap();
        let sym = s
            .analyze(&ind.pattern(), KktForm::NormalEquations, &Natural)
            .unwrap();
        assert_eq!(
            s.factorize(&sym, &ind, Regularization::none()).err(),
            Some(KktError::WrongInertia {
                found: Inertia {
                    positive: 1,
                    negative: 1,
                    zero: 0
                },
                expected: Inertia {
                    positive: 2,
                    negative: 0,
                    zero: 0
                }
            })
        );
        let reg = Regularization {
            primal: 0.0,
            dual: 0.0,
            pivot_tol: Some(1e-13),
            bump: 1e-8,
            scale: ShiftScale::Equilibrated,
        };
        let (num, inertia) = s.factorize(&sym, &ind, reg).unwrap();
        assert_eq!(inertia.positive, 2);
        assert_eq!(num.bumped, 1);
        // A pivot equal to δ is not a bump.
        let (aug, _, form) = kkt(3, 5, 0.0, 4);
        let sym = s.analyze(&aug.pattern(), form, &Natural).unwrap();
        let (num, _) = s.factorize(&sym, &aug, Regularization::default()).unwrap();
        assert_eq!(num.bumped, 0);
    }

    #[test]
    fn s10_overflow_is_an_error_and_non_finite_input_is_refused() {
        // Pivots bumped to a tiny β make L overflow (step K3′).
        let t = |v: f64| {
            CscMatrix::from_triplets(
                3,
                3,
                &[
                    (Row(0), Col(0), v),
                    (Row(1), Col(0), 1.0),
                    (Row(2), Col(0), 1.0),
                    (Row(1), Col(1), 1.0),
                    (Row(2), Col(1), 1.0),
                    (Row(2), Col(2), 1.0),
                ],
            )
            .unwrap()
        };
        let k = t(1e-310);
        let reg = Regularization {
            primal: 0.0,
            dual: 0.0,
            pivot_tol: Some(1e-300),
            bump: 1e-300,
            scale: ShiftScale::Equilibrated,
        };
        for opts in variants() {
            let s = Naive::new(NaiveDense, opts);
            let sym = s
                .analyze(&k.pattern(), KktForm::NormalEquations, &Natural)
                .unwrap();
            assert!(
                matches!(
                    s.factorize(&sym, &k, reg),
                    Err(KktError::NotFinite { position: 1 | 2 })
                ),
                "{opts:?}"
            );
            // A NaN in K never reaches the factorization (step K1′).
            let mut nan = t(1.0);
            nan.val[0] = f64::NAN;
            assert!(matches!(
                s.factorize(&sym, &nan, Regularization::default()),
                Err(KktError::Structure(_))
            ));
        }
    }

    #[test]
    fn structural_errors() {
        let s = Naive::default();
        let skew = CscMatrix::from_triplets(
            2,
            2,
            &[
                (Row(1), Col(0), 1.0),
                (Row(1), Col(1), 1.0),
                (Row(0), Col(0), 1.0),
                (Row(0), Col(1), 3.0),
            ],
        )
        .unwrap();
        assert!(
            s.analyze(&skew.pattern(), KktForm::NormalEquations, &Amd::default())
                .is_ok()
        );
        let up = CscMatrix::from_triplets(2, 2, &[(Row(0), Col(1), 1.0)]).unwrap();
        assert_eq!(
            s.analyze(&up.pattern(), KktForm::NormalEquations, &Amd::default())
                .err(),
            Some(KktError::NotSymmetric)
        );
        let sym = s
            .analyze(
                &CscMatrix::<f64>::zeros(2, 2).pattern(),
                KktForm::NormalEquations,
                &Amd::default(),
            )
            .unwrap();
        let k = CscMatrix::from_triplets(2, 2, &[(Row(1), Col(0), 1.0), (Row(0), Col(0), 1.0)])
            .unwrap();
        assert!(matches!(
            s.factorize(&sym, &k, Regularization::default()),
            Err(KktError::Structure(_))
        ));
        let k3 = CscMatrix::<f64>::zeros(3, 3);
        assert!(matches!(
            s.factorize(&sym, &k3, Regularization::default()),
            Err(KktError::Structure(_))
        ));
        let bad = Regularization {
            pivot_tol: Some(1e-13),
            bump: 0.0,
            ..Regularization::default()
        };
        assert!(matches!(
            s.factorize(&sym, &CscMatrix::zeros(2, 2), bad),
            Err(KktError::Structure(_))
        ));
        // A value that vanished (left the CSC pattern) is a zero inside the
        // analyzed one; the empty system is fine.
        let (aug, _, form) = kkt(4, 8, 1.0, 5);
        let sym = s.analyze(&aug.pattern(), form, &Amd::default()).unwrap();
        let mut thin = aug.clone();
        thin.row_idx.remove(1);
        thin.val.remove(1);
        for p in &mut thin.col_ptr[1..] {
            *p -= 1;
        }
        assert!(s.factorize(&sym, &thin, Regularization::default()).is_ok());
        let empty = CscMatrix::<f64>::zeros(0, 0);
        let sym = s
            .analyze(&empty.pattern(), KktForm::NormalEquations, &Amd::default())
            .unwrap();
        let (num, _) = s
            .factorize(&sym, &empty, Regularization::default())
            .unwrap();
        let mut x: [f64; 0] = [];
        s.solve(&num, &mut x);
        assert_eq!(s.nnz_factor(&num), 0);
    }

    /// The generic code with a second scalar: `f32` (the test-only
    /// instance of Chapter 5.6).
    #[test]
    fn a_second_scalar_type_factorizes_and_solves() {
        let (aug, normal, form) = kkt(8, 20, 1.0, 7);
        let to32 = |k: &CscMatrix| {
            CscMatrix::<f32>::from_raw_parts(
                k.n_rows,
                k.col_ptr.clone(),
                k.row_idx.clone(),
                #[allow(clippy::cast_possible_truncation)]
                k.val.iter().map(|&v| v as f32).collect(),
            )
            .unwrap()
        };
        for opts in variants() {
            let s = SupernodalLdl::<f32, NaiveDense>::new(NaiveDense, opts);
            for (k, form) in [
                (to32(&aug), form),
                (to32(&normal), KktForm::NormalEquations),
            ] {
                let n = k.n_rows;
                let sym = s.analyze(&k.pattern(), form, &Amd::default()).unwrap();
                let (num, inertia) = s
                    .factorize(&sym, &k, Regularization::<f32>::default())
                    .unwrap();
                assert_eq!(Some(inertia), form.expected_inertia(n));
                let xs: Vec<f32> = (0..n)
                    .map(|i| if i % 2 == 0 { 1.0 } else { -0.5 })
                    .collect();
                let mut b = vec![0.0_f32; n];
                sym_lower_matvec(&k, &xs, &mut b);
                let mut x = vec![0.0_f32; n];
                let rep = s.solve_refined(
                    &num,
                    &k,
                    &b,
                    &mut x,
                    Refinement {
                        max_iters: 10,
                        target_residual: 1e-5,
                    },
                );
                assert!(le(rep.residual, 1e-4, 0.0), "{opts:?} {form:?}: {rep:?}");
            }
        }
    }

    /// The same systems through `FaerLdl` (forced supernodal) and through
    /// `SupernodalLdl<f64, FaerDense>`: the same stored size (the same
    /// amalgamation rule under the same permutation, step A5), the same
    /// inertia, solutions equal to rounding.
    #[cfg(feature = "faer")]
    #[test]
    fn agrees_with_faer() {
        use crate::{FaerDense, FaerLdl};
        for (seed, spread, m, n) in [(1, 0.0, 12, 30), (2, 4.0, 25, 60), (3, 8.0, 40, 90)] {
            let (aug, normal, form) = kkt(m, n, spread, seed);
            for (k, form) in [(aug, form), (normal, KktForm::NormalEquations)] {
                let nn = k.n_rows;
                let faer = FaerLdl {
                    supernodal: Some(true),
                };
                let ours = SupernodalLdl::<f64, FaerDense>::new(
                    FaerDense,
                    SupernodalOptions {
                        supernodal_switch: 0.0,
                        ..SupernodalOptions::default()
                    },
                );
                let fs = faer.analyze(&k.pattern(), form, &Amd::default()).unwrap();
                let os = ours.analyze(&k.pattern(), form, &Amd::default()).unwrap();
                assert_eq!(fs.perm(), &os.perm);
                assert_eq!(fs.nnz_factor(), os.nnz_l, "seed {seed} {form:?}");
                let (fn_, fi) = faer.factorize(&fs, &k, Regularization::default()).unwrap();
                let (on, oi) = ours.factorize(&os, &k, Regularization::default()).unwrap();
                assert_eq!(fi, oi);
                assert_eq!(fn_.bumped(), on.bumped);
                let b = rhs(nn, seed);
                let mut x = b.clone();
                let mut y = b.clone();
                faer.solve(&fn_, &mut x);
                ours.solve(&on, &mut y);
                let scale = x.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
                assert!(
                    x.iter()
                        .zip(&y)
                        .all(|(&a, &b)| approx_eq(a, b, 1e-9 * scale)),
                    "seed {seed} {form:?}"
                );
                // And the naive kernel agrees with faer's on the kernel path.
                let naive = Naive::new(
                    NaiveDense,
                    SupernodalOptions {
                        min_supernode_cols: 1,
                        supernodal_switch: 0.0,
                        ..SupernodalOptions::default()
                    },
                );
                let ns = naive.analyze(&k.pattern(), form, &Amd::default()).unwrap();
                let (nn_, _) = naive.factorize(&ns, &k, Regularization::default()).unwrap();
                let mut z = b.clone();
                naive.solve(&nn_, &mut z);
                assert!(
                    y.iter()
                        .zip(&z)
                        .all(|(&a, &b)| approx_eq(a, b, 1e-9 * scale))
                );
            }
        }
    }

    /// A fixed permutation as an `Ordering` (the tests of the delayed
    /// pivots need the dual rows eliminated first).
    struct Fixed(Vec<u32>);
    impl Ordering for Fixed {
        fn order(&self, _: &Pattern, _: OrderingTarget) -> Result<Perm, SparseError> {
            Perm::from_fwd(self.0.clone())
        }
        fn name(&self) -> &'static str {
            "fixed"
        }
    }

    /// The dual rows first, then the primal columns.
    fn duals_first(n_primal: usize, n: usize) -> Fixed {
        Fixed((n_primal..n).chain(0..n_primal).map(idx32).collect())
    }

    /// `true` if the constraint block `A` of the augmented `k` (its rows
    /// `n_primal..`) has full row rank: Gaussian elimination with partial
    /// pivoting on the dense `A`, relative tolerance `10⁻¹⁰`. The random
    /// generator guarantees a nonzero per row, not independent rows (two
    /// singleton rows on one column happen): a rank-deficient `A` makes the
    /// unregularized `K` singular, and an explicit error (`ZeroPivot`, or
    /// `WrongInertia` when the zero pivot reaches the root as rounding
    /// noise of either sign) is then the right answer.
    fn full_row_rank(k: &CscMatrix, n_primal: usize) -> bool {
        let n = k.n_rows;
        let m = n - n_primal;
        let mut a = vec![0.0_f64; m * n_primal];
        for j in 0..n_primal {
            for p in k.col_ptr[j]..k.col_ptr[j + 1] {
                let i = k.row_idx[p] as usize;
                if i >= n_primal {
                    a[(i - n_primal) + j * m] = k.val[p];
                }
            }
        }
        let big = a.iter().fold(0.0_f64, |x, v| x.max(v.abs()));
        let mut rank = 0;
        let mut row_used = vec![false; m];
        for j in 0..n_primal {
            let mut best = (0.0_f64, usize::MAX);
            for i in 0..m {
                if !row_used[i] && a[i + j * m].abs() > best.0 {
                    best = (a[i + j * m].abs(), i);
                }
            }
            if best.1 == usize::MAX || le(best.0, 1e-10 * big, 0.0) {
                continue;
            }
            let r = best.1;
            row_used[r] = true;
            rank += 1;
            for i in 0..m {
                if i != r && !row_used[i] {
                    let f = a[i + j * m] / a[r + j * m];
                    for c in j..n_primal {
                        a[i + c * m] -= f * a[r + c * m];
                    }
                }
            }
        }
        rank == m
    }

    /// `‖P K Pᵀ − L B Lᵀ‖_max` from the public fields of a factor (dense;
    /// small systems).
    fn reconstruction_error(num: &NumericLdl<f64>, k: &CscMatrix) -> f64 {
        let n = num.order();
        let fwd = &num.perm().fwd;
        let (mut l, mut b) = (vec![0.0; n * n], vec![0.0; n * n]);
        let starts = num.supernodes();
        for s in 0..num.n_supernodes() {
            let (s0, s1) = (starts[s] as usize, starts[s + 1] as usize);
            let blk = &num.blocks[s];
            let (nc, nr) = (s1 - s0, blk.rows);
            let rows = num.rows(s);
            assert_eq!(nr, nc + rows.len());
            let mut j = 0;
            while j < nc {
                let pair = num.pivot_2x2[s0 + j];
                for (jj, skip) in [(j, usize::from(pair)), (j + 1, 0)] {
                    if jj == j + 1 && !pair {
                        break;
                    }
                    let col = &blk.data[jj * nr..(jj + 1) * nr];
                    let g = s0 + jj;
                    l[g + g * n] = 1.0;
                    b[g + g * n] = col[jj];
                    for i in jj + 1 + skip..nc {
                        l[s0 + i + g * n] = col[i];
                    }
                    for (q, &r) in rows.iter().enumerate() {
                        l[r as usize + g * n] = col[nc + q];
                    }
                }
                if pair {
                    assert!(num.pivot_2x2[s0 + j + 1], "(L8)");
                    b[s0 + j + 1 + (s0 + j) * n] = blk.data[j + 1 + j * nr];
                    b[s0 + j + (s0 + j + 1) * n] = blk.data[j + 1 + j * nr];
                    j += 2;
                } else {
                    j += 1;
                }
            }
        }
        let mut kd = vec![0.0; n * n];
        for c in 0..n {
            for p in k.col_ptr[c]..k.col_ptr[c + 1] {
                let r = k.row_idx[p] as usize;
                kd[r + c * n] = k.val[p];
                kd[c + r * n] = k.val[p];
            }
        }
        let mut err = 0.0_f64;
        for i in 0..n {
            for j in 0..=i {
                let mut s = 0.0;
                for p in 0..n {
                    for q in 0..n {
                        s += l[i + p * n] * b[p + q * n] * l[j + q * n];
                    }
                }
                let (pi, pj) = (fwd[i] as usize, fwd[j] as usize);
                err = err.max((s - kd[pi + pj * n]).abs());
            }
        }
        err
    }

    /// Algorithm M: the unregularized augmented system factorizes with the
    /// expected inertia, `P K Pᵀ = L B Lᵀ` holds, the refined residual is
    /// small, and two factorizations agree bit for bit (L6).
    #[test]
    fn unregularized_augmented_systems_take_the_lblt_path() {
        // Spreads up to 10^±4: beyond that the random systems of the
        // generator are often numerically singular (κ > 10¹⁶, measured with
        // numpy on a failing seed), and the only correct answers are a zero
        // pivot or the wrong inertia, which the proptest below accepts.
        for (seed, spread, m, n) in [
            (1, 0.0, 6, 14),
            (2, 4.0, 12, 30),
            (3, 3.0, 20, 45),
            (4, 2.0, 9, 9),
        ] {
            let (aug, _, form) = kkt(m, n, spread, seed);
            let nn = n + m;
            let big = aug.val.iter().fold(0.0_f64, |x, v| x.max(v.abs()));
            let singular = !full_row_rank(&aug, n);
            for opts in variants() {
                let s = Naive::new(NaiveDense, opts);
                for ord in [&Amd::default() as &dyn Ordering, &duals_first(n, nn)] {
                    let sym = s.analyze(&aug.pattern(), form, ord).unwrap();
                    let factor = s.factorize(&sym, &aug, Regularization::none());
                    if singular {
                        // A zero pivot, or a rounding-level pivot at the root
                        // whose sign is noise (S6): explicit either way.
                        assert!(
                            matches!(
                                factor,
                                Err(KktError::ZeroPivot { .. } | KktError::WrongInertia { .. })
                            ),
                            "seed {seed} {opts:?}: singular K, got {:?}",
                            factor.map(|(_, i)| i)
                        );
                        continue;
                    }
                    let (num, inertia) = factor
                        .unwrap_or_else(|e| panic!("seed {seed} {opts:?} {}: {e:?}", ord.name()));
                    assert_eq!(
                        Some(inertia),
                        form.expected_inertia(nn),
                        "seed {seed} {opts:?}"
                    );
                    assert!(num.is_pivoted() && num.bumped == 0);
                    assert_eq!(num.perm().check_invariants(), Ok(()));
                    assert_eq!(num.supernodes().len(), num.n_supernodes() + 1);
                    assert_eq!(*num.supernodes().last().unwrap() as usize, nn);
                    let err = reconstruction_error(&num, &aug);
                    assert!(le(err, 1e-9 * big, 0.0), "seed {seed} {opts:?}: {err}");
                    let b = rhs(nn, seed);
                    let mut rhs_ = vec![0.0; nn];
                    sym_lower_matvec(&aug, &b, &mut rhs_);
                    let mut x = vec![0.0; nn];
                    let rep = s.solve_refined(&num, &aug, &rhs_, &mut x, Refinement::default());
                    assert!(
                        le(rep.residual, 1e-10, 0.0),
                        "seed {seed} {opts:?}: {rep:?}"
                    );
                    let (num2, _) = s.factorize(&sym, &aug, Regularization::none()).unwrap();
                    assert_eq!(num.blocks, num2.blocks);
                    assert_eq!(num.pivot_2x2, num2.pivot_2x2);
                    assert_eq!(num.delayed(), num2.delayed());
                }
            }
            // The regularized path is the LDLᵀ of Algorithm N.
            let s = Naive::default();
            let sym = s.analyze(&aug.pattern(), form, &Amd::default()).unwrap();
            let (num, _) = s.factorize(&sym, &aug, Regularization::default()).unwrap();
            assert!(!num.is_pivoted() && num.delayed() == 0);
            assert!(num.pivot_2x2.iter().all(|&t| !t));
            assert_eq!(num.supernodes(), &sym.supernodes[..]);
        }
    }

    /// Step M5: dual leaves of the elimination tree are delayed to their
    /// parent and pivoted there (`A = [1 1 0; 1 0 1]`, dual rows first:
    /// both are leaves under the first primal column, which can pair with
    /// only one of them, so the other is delayed twice); two identical
    /// dual rows make the matrix singular and the zero pivot is reported at
    /// one of them.
    #[test]
    fn dual_leaves_are_delayed_never_ignored() {
        let aug = |rows: &[(usize, usize)]| {
            let mut t = vec![
                (Row(0), Col(0), -1.0),
                (Row(1), Col(1), -2.0),
                (Row(2), Col(2), -0.5),
            ];
            for &(i, j) in rows {
                t.push((Row::from_usize(3 + i), Col::from_usize(j), 1.0));
            }
            CscMatrix::from_triplets(5, 5, &t).unwrap()
        };
        let form = KktForm::Augmented {
            n_primal: 3,
            n_dual: 2,
        };
        let k = aug(&[(0, 0), (0, 1), (1, 0), (1, 2)]);
        for opts in variants() {
            let s = Naive::new(NaiveDense, opts);
            let sym = s.analyze(&k.pattern(), form, &duals_first(3, 5)).unwrap();
            let (num, inertia) = s.factorize(&sym, &k, Regularization::none()).unwrap();
            assert_eq!(Some(inertia), form.expected_inertia(5));
            assert!(num.delayed() >= 1, "{opts:?}: {}", num.delayed());
            assert!(le(reconstruction_error(&num, &k), 1e-12, 0.0));
            let b = [1.0, 2.0, 3.0, 4.0, 5.0];
            let mut x = [0.0; 5];
            let rep = s.solve_refined(&num, &k, &b, &mut x, Refinement::default());
            assert!(le(rep.residual, 1e-12, 0.0), "{rep:?}");
            // Singular: identical dual rows.
            let z = aug(&[(0, 0), (1, 0)]);
            let sym = s.analyze(&z.pattern(), form, &duals_first(3, 5)).unwrap();
            assert!(
                matches!(
                    s.factorize(&sym, &z, Regularization::none()),
                    Err(KktError::ZeroPivot { position: 3 | 4 })
                ),
                "{opts:?}"
            );
            // And with the other orderings too (the leaf may sit anywhere).
            let sym = s.analyze(&z.pattern(), form, &Amd::default()).unwrap();
            assert!(matches!(
                s.factorize(&sym, &z, Regularization::none()),
                Err(KktError::ZeroPivot { .. })
            ));
        }
    }

    /// Step M2 on the kernel path: a dual row `r` coupled to two primal
    /// columns, each of which also carries a singleton dual row (`q` on
    /// `x`, `s` on `y`). `A = [a 0; c e; 0 f]` has rank 2 < 3, so `K` is
    /// singular. Eliminating a pair `{x, q}` (the leaf `q` delayed into the
    /// block of `x`, two `1×1` pivots `−d_x` and `a²/d_x`) removes `x`
    /// exactly: its two terms on the diagonal of `r`, `∓c²/d_x`, cancel, and
    /// so do those of `{y, s}`, so the diagonal reaches `r` as rounding
    /// noise. The kernel path recorded only the sum of each update — the
    /// noise — as the reference scale of `r`, and with 0.4.0 the root took
    /// the noise as a pivot with the expected inertia (seed
    /// 15906914706389704250 of `random_kkt_systems`; L1.9). With the terms
    /// recorded as the simplicial path records them, every option set
    /// reports the zero pivot at `r`.
    #[test]
    fn cancelled_updates_on_the_kernel_path_are_a_zero_pivot() {
        let (dx, dy, a, c, e, f) = (0.3, 1.7, 1.9, 0.7, 1.3, 0.9);
        let k = CscMatrix::from_triplets(
            5,
            5,
            &[
                (Row(0), Col(0), -dx),
                (Row(1), Col(1), -dy),
                (Row(2), Col(0), a),
                (Row(3), Col(0), c),
                (Row(3), Col(1), e),
                (Row(4), Col(1), f),
            ],
        )
        .unwrap();
        let form = KktForm::Augmented {
            n_primal: 2,
            n_dual: 3,
        };
        assert!(!full_row_rank(&k, 2));
        for opts in variants() {
            let s = Naive::new(NaiveDense, opts);
            // q, x, s, y, r: the pairs {x, q} and {y, s} update the root r.
            let sym = s
                .analyze(&k.pattern(), form, &Fixed(vec![2, 0, 4, 1, 3]))
                .unwrap();
            let got = s.factorize(&sym, &k, Regularization::none());
            assert!(
                matches!(got, Err(KktError::ZeroPivot { position: 3 })),
                "{opts:?}: {:?}",
                got.map(|(_, i)| i)
            );
            let sym = s.analyze(&k.pattern(), form, &Amd::default()).unwrap();
            let got = s.factorize(&sym, &k, Regularization::none());
            assert!(
                matches!(
                    got,
                    Err(KktError::ZeroPivot { .. } | KktError::WrongInertia { .. })
                ),
                "{opts:?}: {:?}",
                got.map(|(_, i)| i)
            );
        }
    }

    /// The case of `random_kkt_systems` that found the defect of step M2
    /// (`m = 10, extra = 0, regime = 1, v = 1, seed = 15906914706389704250`;
    /// L1.9): `A` has rank 9 of 10, and with every supernode on the kernel
    /// path (`variants()[1]`) the root took a pivot of `6.8·10⁻¹⁸` whose
    /// scale was the cancelled sum of an update; the simplicial path
    /// (`variants()[0]`) and the kernel path now report the zero pivot at
    /// the same row.
    #[test]
    fn the_l19_seed_is_a_zero_pivot_on_both_paths() {
        let (m, n) = (10, 10);
        let (aug, _, form) = kkt(m, n, 4.0, 15_906_914_706_389_704_250);
        assert!(!full_row_rank(&aug, n));
        for opts in [variants()[0], variants()[1]] {
            let s = Naive::new(NaiveDense, opts);
            let sym = s.analyze(&aug.pattern(), form, &Amd::default()).unwrap();
            let got = s.factorize(&sym, &aug, Regularization::none());
            assert!(
                matches!(got, Err(KktError::ZeroPivot { position: 19 })),
                "{opts:?}: {:?}",
                got.map(|(_, i)| i)
            );
        }
    }

    /// Step M7: the matching that starts from the paired assignment is
    /// perfect exactly when the one from the cheap assignment alone is —
    /// on augmented systems (full rank, deficient, with zero entries of
    /// `D`) and on arbitrary symmetric patterns; both kinds are met.
    #[test]
    fn the_paired_assignment_decides_as_the_cheap_one() {
        let (mut perfect, mut deficient) = (0, 0);
        let mut check = |k: &CscMatrix<f64>| {
            let (ptr, adj) = symmetric_adjacency(k);
            let n = k.n_rows;
            let cheap = unmatched_column(n, &ptr, &adj, false);
            let paired = unmatched_column(n, &ptr, &adj, true);
            assert_eq!(cheap.is_some(), paired.is_some());
            assert_eq!(structural_deficiency(k), cheap);
            if cheap.is_some() {
                deficient += 1;
            } else {
                perfect += 1;
            }
        };
        let mut seed = 0x51ab_u64;
        let mut below = |k: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            usize::try_from(seed % (k as u64)).unwrap()
        };
        for case in 0..600_u64 {
            let m = 2 + below(14);
            let n = m + below(3);
            let spread = [0.0, 4.0, 9.0][below(3)];
            let (aug, _, _) = kkt(m, n, spread, case.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            check(&aug);
            // A symmetric pattern with holes on the diagonal (lower
            // triangle).
            let size = 2 + below(30);
            let mut t = Vec::new();
            for j in 0..size {
                if below(3) == 0 {
                    t.push((Row::from_usize(j), Col::from_usize(j), 1.0));
                }
                for i in j + 1..size {
                    if below(size) < 2 {
                        t.push((Row::from_usize(i), Col::from_usize(j), 1.0));
                    }
                }
            }
            check(&CscMatrix::from_triplets(size, size, &t).unwrap());
        }
        assert!(perfect > 100 && deficient > 100, "{perfect} {deficient}");
    }

    /// Step M7: the singular systems of `random_kkt_systems` the numerical
    /// test of M3 let through (`(m, extra, regime, v, seed)`; L1.9, L1.10,
    /// among them the case the saved regression line `cc b6aceb…`
    /// regenerates with relaxed supernodes) are structurally singular and
    /// refused; and the matching on a `3 × 3` example by hand: two dual
    /// rows on the same single primal column.
    #[test]
    fn structurally_singular_systems_are_refused() {
        let cases: [(usize, usize, usize, usize, u64); 16] = [
            (7, 0, 1, 1, 15_164_154_220_799_883_100),
            (10, 0, 1, 1, 9_071_067_920_173_531_332),
            (14, 0, 1, 1, 13_697_994_136_775_218_341),
            (9, 0, 1, 1, 9_610_395_253_073_055_242),
            (10, 0, 1, 2, 945_583_868_089_928_468),
            (7, 0, 1, 1, 4_793_742_008_612_395_198),
            (9, 1, 1, 2, 17_236_762_110_598_072_016),
            (13, 0, 1, 0, 10_990_733_351_039_956_809),
            (11, 0, 0, 0, 13_247_852_495_849_640_637),
            (6, 0, 0, 2, 7_712_982_443_794_988_766),
            (6, 0, 1, 2, 1_150_565_092_786_811_444),
            (11, 0, 1, 0, 3_195_461_242_474_573_136),
            (12, 0, 1, 0, 9_618_722_323_940_432_172),
            (10, 0, 1, 2, 15_906_914_706_389_704_250),
            (12, 0, 1, 2, 1_778_116_435_953_470_614),
            (13, 1, 1, 2, 6_632_157_877_509_117_008),
        ];
        for (m, extra, regime, v, seed) in cases {
            let n = m + extra;
            let (aug, _, form) = kkt(m, n, [0.0, 4.0, 9.0][regime], seed);
            assert!(!full_row_rank(&aug, n), "{seed}");
            assert!(structural_deficiency(&aug).is_some(), "{seed}");
            let s = Naive::new(NaiveDense, variants()[v]);
            let sym = s.analyze(&aug.pattern(), form, &Amd::default()).unwrap();
            let got = s.factorize(&sym, &aug, Regularization::none());
            assert!(
                matches!(got, Err(KktError::ZeroPivot { .. })),
                "m = {m}, extra = {extra}, regime = {regime}, v = {v}, seed = {seed}: {:?}",
                got.map(|(_, i)| i)
            );
            // The regularized system is quasi-definite: M7 does not apply.
            assert!(s.factorize(&sym, &aug, Regularization::default()).is_ok());
        }
        // x, q₁, q₂: K = [−1 1 2; 1 0 0; 2 0 0] has rank 2.
        let k = CscMatrix::from_triplets(
            3,
            3,
            &[
                (Row(0), Col(0), -1.0),
                (Row(1), Col(0), 1.0),
                (Row(2), Col(0), 2.0),
            ],
        )
        .unwrap();
        let form = KktForm::Augmented {
            n_primal: 1,
            n_dual: 2,
        };
        assert_eq!(structural_deficiency(&k), Some(2));
        for opts in variants() {
            let s = Naive::new(NaiveDense, opts);
            let sym = s.analyze(&k.pattern(), form, &Amd::default()).unwrap();
            let got = s.factorize(&sym, &k, Regularization::none());
            assert!(
                matches!(
                    got,
                    Err(KktError::ZeroPivot { .. } | KktError::WrongInertia { .. })
                ),
                "{opts:?}: {:?}",
                got.map(|(_, i)| i)
            );
        }
    }

    /// The `f32` instance through Algorithm M as well.
    #[test]
    fn a_second_scalar_type_takes_the_lblt_path() {
        let (aug, _, form) = kkt(8, 20, 1.0, 7);
        let k = CscMatrix::<f32>::from_raw_parts(
            aug.n_rows,
            aug.col_ptr.clone(),
            aug.row_idx.clone(),
            #[allow(clippy::cast_possible_truncation)]
            aug.val.iter().map(|&v| v as f32).collect(),
        )
        .unwrap();
        for opts in variants() {
            let s = SupernodalLdl::<f32, NaiveDense>::new(NaiveDense, opts);
            let sym = s.analyze(&k.pattern(), form, &duals_first(20, 28)).unwrap();
            let (num, inertia) = s
                .factorize(&sym, &k, Regularization::<f32>::none())
                .unwrap();
            assert_eq!(Some(inertia), form.expected_inertia(28));
            assert!(num.is_pivoted());
            let xs: Vec<f32> = (0..28)
                .map(|i| if i % 2 == 0 { 1.0 } else { -0.5 })
                .collect();
            let mut b = vec![0.0_f32; 28];
            sym_lower_matvec(&k, &xs, &mut b);
            let mut x = vec![0.0_f32; 28];
            let rep = s.solve_refined(
                &num,
                &k,
                &b,
                &mut x,
                Refinement {
                    max_iters: 10,
                    target_residual: 1e-5,
                },
            );
            assert!(le(rep.residual, 1e-4, 0.0), "{opts:?}: {rep:?}");
        }
    }

    /// `FaerLdl` without regularization (its intranodal `LBLᵀ`, supernodal
    /// structure) and `SupernodalLdl<f64, FaerDense>` on the same systems:
    /// the same inertia and solutions equal to rounding.
    /// `NaiveDense` with every block of at least one row sent through the
    /// provided solve methods of the trait (step S0′), which it does not
    /// override.
    #[derive(Clone, Copy, Debug, Default)]
    struct HookKernel;

    impl DenseKernel<f64> for HookKernel {
        fn potrf(&self, a: &mut DenseBlock<f64>) -> Result<(), crate::DenseError> {
            NaiveDense.potrf(a)
        }
        fn sytrf(
            &self,
            a: &mut DenseBlock<f64>,
            perm: &mut Perm,
            pivot_2x2: &mut Vec<bool>,
        ) -> Result<Inertia, crate::DenseError> {
            NaiveDense.sytrf(a, perm, pivot_2x2)
        }
        fn trsm_lower(&self, l: &DenseBlock<f64>, b: &mut DenseBlock<f64>, transpose: bool) {
            NaiveDense.trsm_lower(l, b, transpose);
        }
        fn gemm_sub(&self, a: &DenseBlock<f64>, b: &DenseBlock<f64>, c: &mut DenseBlock<f64>) {
            NaiveDense.gemm_sub(a, b, c);
        }
        fn syrk_sub(&self, a: &DenseBlock<f64>, c: &mut DenseBlock<f64>) {
            NaiveDense.syrk_sub(a, c);
        }
        fn name(&self) -> &'static str {
            "hook"
        }
        fn solve_min_rows(&self) -> usize {
            1
        }
    }

    /// `NaiveDense` with no block sent through the solve methods of the
    /// trait: the loops of S1 and S3 everywhere.
    #[cfg(feature = "parallel")]
    #[derive(Clone, Copy, Debug, Default)]
    struct LoopKernel;

    #[cfg(feature = "parallel")]
    impl DenseKernel<f64> for LoopKernel {
        fn potrf(&self, a: &mut DenseBlock<f64>) -> Result<(), crate::DenseError> {
            NaiveDense.potrf(a)
        }
        fn sytrf(
            &self,
            a: &mut DenseBlock<f64>,
            perm: &mut Perm,
            pivot_2x2: &mut Vec<bool>,
        ) -> Result<Inertia, crate::DenseError> {
            NaiveDense.sytrf(a, perm, pivot_2x2)
        }
        fn trsm_lower(&self, l: &DenseBlock<f64>, b: &mut DenseBlock<f64>, transpose: bool) {
            NaiveDense.trsm_lower(l, b, transpose);
        }
        fn gemm_sub(&self, a: &DenseBlock<f64>, b: &DenseBlock<f64>, c: &mut DenseBlock<f64>) {
            NaiveDense.gemm_sub(a, b, c);
        }
        fn syrk_sub(&self, a: &DenseBlock<f64>, c: &mut DenseBlock<f64>) {
            NaiveDense.syrk_sub(a, c);
        }
        fn name(&self) -> &'static str {
            "loops"
        }
        fn solve_min_rows(&self) -> usize {
            usize::MAX
        }
    }

    /// Step S3′ and Algorithm C: two halves of 50 groups (20 leaves under
    /// a block of 6 columns), each half under a border of its own and both
    /// under a last one, so that the top holds the three borders and the
    /// tasks come in two runs with a supernode of the top between them.
    /// The solution on 2, 3, 8 and one-per-CPU threads is that of one
    /// thread, bit for bit, on the three paths of S3 (the kernel of
    /// `NaiveDense`, the provided methods, the loops), and the cut is a
    /// partition of the supernodes.
    #[cfg(feature = "parallel")]
    #[test]
    fn the_threads_solve_backwards_with_the_bits_of_one() {
        let (halves, groups, leaves, block, border) = (2, 50, 20, 6, 80);
        let group = leaves + block;
        let half = groups * group + border;
        let n = halves * half + border;
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            f64::from(u32::try_from(seed % 2001).unwrap()) / 1000.0 - 1.0
        };
        let mut t = Vec::new();
        for j in 0..n {
            t.push((Row(idx32(j)), Col(idx32(j)), 900.0 + next()));
            if j >= halves * half {
                // The last border: dense.
                for i in j + 1..n {
                    t.push((Row(idx32(i)), Col(idx32(j)), next()));
                }
                continue;
            }
            let h0 = j / half * half;
            let own = h0 + groups * group..h0 + half;
            let below: Vec<usize> = if own.contains(&j) {
                // The border of a half: dense.
                (j + 1..own.end).collect()
            } else {
                // A leaf sees the block of its group; a column of the
                // block, the rest of it.
                let g0 = h0 + (j - h0) / group * group;
                let b0 = g0 + leaves;
                (j.max(b0 - 1) + 1..g0 + group).chain(own).collect()
            };
            for i in below.into_iter().chain(halves * half..n) {
                t.push((Row(idx32(i)), Col(idx32(j)), next()));
            }
        }
        let k = CscMatrix::from_triplets(n, n, &t).unwrap();
        let opts = |threads| SupernodalOptions {
            relax_zeros: 0,
            supernodal_switch: 0.0,
            threads,
            ..SupernodalOptions::default()
        };
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let b = rhs(n, 11);
        let reference = {
            let s = Naive::new(NaiveDense, opts(1));
            let sym = s
                .analyze(&k.pattern(), KktForm::NormalEquations, &Natural)
                .unwrap();
            assert!(sym.shared.cut.is_none());
            let (num, _) = s.factorize(&sym, &k, Regularization::default()).unwrap();
            let mut x = b.clone();
            s.solve(&num, &mut x);
            bits(&x)
        };
        for threads in [2, 3, 8, 0] {
            let s = Naive::new(NaiveDense, opts(threads));
            let sym = s
                .analyze(&k.pattern(), KktForm::NormalEquations, &Natural)
                .unwrap();
            let (num, _) = s.factorize(&sym, &k, Regularization::default()).unwrap();
            if pool_size(threads) > 1 {
                // Algorithm C: the top and the tasks partition the supernodes.
                let cut = num.shared.cut.as_ref().expect("the cut of Algorithm C");
                assert!(cut.top.len() >= 3 && cut.tasks.len() >= 2, "{cut:?}");
                let mut seen = vec![false; num.n_supernodes()];
                for &s in &cut.top {
                    assert!(!core::mem::replace(&mut seen[s as usize], true));
                }
                let mut end = 0;
                let mut runs = 1;
                for &(a, b) in &cut.tasks {
                    assert!(end <= a && a < b);
                    runs += usize::from(a > end && end > 0);
                    end = b;
                    for s in a..b {
                        assert!(!core::mem::replace(&mut seen[s as usize], true));
                    }
                }
                assert!(seen.iter().all(|&x| x));
                assert!(runs >= 2, "{cut:?}");
            }
            let solve =
                |x: &mut [f64], threads, path: usize| match path {
                    0 => Naive::new(NaiveDense, opts(threads)).solve(&num, x),
                    1 => SupernodalLdl::<f64, HookKernel>::new(HookKernel, opts(threads))
                        .solve(&num, x),
                    _ => SupernodalLdl::<f64, LoopKernel>::new(LoopKernel, opts(threads))
                        .solve(&num, x),
                };
            for path in 0..3 {
                let (mut one, mut many) = (b.clone(), b.clone());
                solve(&mut one, 1, path);
                solve(&mut many, threads, path);
                assert_eq!(bits(&many), bits(&one), "{threads} threads, path {path}");
                assert_eq!(bits(&one), reference, "{threads} threads, path {path}");
                // Again with the same work vector.
                let mut again = b.clone();
                solve(&mut again, threads, path);
                assert_eq!(bits(&again), reference);
            }
        }
    }

    /// Invariant (D4) through step S0′: the provided `solve_unit_lower`,
    /// `solve_unit_lower_t` return the solve of the second edition's loops
    /// bit for bit, in `LDLᵀ` (regularized augmented and normal systems)
    /// and in `LBLᵀ` (unregularized augmented ones), with `2×2` pivots,
    /// one of them closing its block; the same factor solved by both
    /// kernels.
    #[test]
    fn kernel_solve_path_returns_the_bits_of_the_loops() {
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let (mut hooked_ldl, mut pairs, mut pair_at_edge) = (0_usize, 0_usize, false);
        for (seed, spread, m, n) in [
            (1, 0.0, 6, 14),
            (2, 4.0, 12, 30),
            (3, 3.0, 20, 45),
            (4, 2.0, 9, 9),
            (5, 1.0, 25, 60),
        ] {
            let (aug, normal, form) = kkt(m, n, spread, seed);
            for opts in variants() {
                let plain = Naive::new(NaiveDense, opts);
                let hook = SupernodalLdl::<f64, HookKernel>::new(HookKernel, opts);
                let cases = [
                    (&aug, form, Regularization::default()),
                    (&normal, KktForm::NormalEquations, Regularization::default()),
                    (&aug, form, Regularization::none()),
                ];
                for (k, f, reg) in cases {
                    let nn = k.n_rows;
                    let sym = plain.analyze(&k.pattern(), f, &Amd::default()).unwrap();
                    let Ok((num, _)) = plain.factorize(&sym, k, reg) else {
                        continue; // a singular unregularized system
                    };
                    let b = rhs(nn, seed ^ 0x77);
                    let (mut x1, mut x2) = (b.clone(), b.clone());
                    plain.solve(&num, &mut x1);
                    hook.solve(&num, &mut x2);
                    assert_eq!(bits(&x1), bits(&x2), "seed {seed} {opts:?} {f:?} {reg:?}");
                    // Solved twice with the same work vector: the same bits.
                    let mut x3 = b.clone();
                    hook.solve(&num, &mut x3);
                    assert_eq!(bits(&x2), bits(&x3));
                    let starts = num.supernodes();
                    if num.is_pivoted() {
                        // (L8): pairs lie inside a block, so a block whose
                        // last column is in a pair ends with one.
                        pairs += num.pivot_2x2.iter().filter(|&&t| t).count() / 2;
                        pair_at_edge |= (0..num.n_supernodes()).any(|s| {
                            let s1 = starts[s + 1] as usize;
                            s1 > starts[s] as usize && num.pivot_2x2[s1 - 1]
                        });
                    } else {
                        hooked_ldl += (0..num.n_supernodes())
                            .filter(|&s| starts[s + 1] - starts[s] >= 2)
                            .count();
                    }
                }
            }
        }
        assert!(hooked_ldl > 0, "no LDLᵀ supernode took the kernel path");
        assert!(
            pairs > 0 && pair_at_edge,
            "pairs {pairs}, at an edge {pair_at_edge}"
        );
    }

    #[cfg(feature = "faer")]
    #[test]
    fn lblt_agrees_with_faer() {
        use crate::{FaerDense, FaerLdl};
        for (seed, spread, m, n) in [(1, 0.0, 12, 30), (2, 4.0, 25, 60), (3, 8.0, 40, 90)] {
            let (aug, _, form) = kkt(m, n, spread, seed);
            let nn = n + m;
            let faer = FaerLdl {
                supernodal: Some(true),
            };
            let ours = SupernodalLdl::<f64, FaerDense>::new(
                FaerDense,
                SupernodalOptions {
                    supernodal_switch: 0.0,
                    ..SupernodalOptions::default()
                },
            );
            let fs = faer.analyze(&aug.pattern(), form, &Amd::default()).unwrap();
            let os = ours.analyze(&aug.pattern(), form, &Amd::default()).unwrap();
            let Ok((fn_, fi)) = faer.factorize(&fs, &aug, Regularization::none()) else {
                // faer's intranodal pivoting has no delays: a dual leaf
                // alone in a supernode defeats it (that is the point of
                // step M5); nothing to compare on this seed.
                continue;
            };
            let (on, oi) = ours.factorize(&os, &aug, Regularization::none()).unwrap();
            assert_eq!(fi, oi);
            assert!(fn_.is_pivoted() && on.is_pivoted());
            let b = rhs(nn, seed);
            let (mut x, mut y) = (b.clone(), b.clone());
            faer.solve_refined(&fn_, &aug, &b, &mut x, Refinement::default());
            ours.solve_refined(&on, &aug, &b, &mut y, Refinement::default());
            let scale = x.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            assert!(
                x.iter()
                    .zip(&y)
                    .all(|(&a, &b)| approx_eq(a, b, 1e-8 * scale)),
                "seed {seed}"
            );
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(24))]
        /// (S6) and the refined residual on random KKT systems in the three
        /// IPM regimes, with every option set.
        #[test]
        fn random_kkt_systems(m in 1_usize..15, extra in 0_usize..20, regime in 0_usize..3, v in 0_usize..3, seed in any::<u64>()) {
            let n = m + extra;
            let spread = [0.0, 4.0, 9.0][regime];
            let s = Naive::new(NaiveDense, variants()[v]);
            let (aug, normal, form) = kkt(m, n, spread, seed);
            let (i, res, _, _) = solve_ok(&s, &aug, form, Regularization::default(), &rhs(n + m, seed));
            prop_assert_eq!(Some(i), form.expected_inertia(n + m));
            prop_assert!(le(res, 1e-10, 0.0), "augmented: {}", res);
            if regime == 2 {
                // Near the end of an interior-point method the unregularized
                // system may be numerically singular: an explicit error or a
                // finite solution, never a silent NaN.
                let sym = s.analyze(&aug.pattern(), form, &Amd::default()).unwrap();
                if let Ok((num, _)) = s.factorize(&sym, &aug, Regularization::none()) {
                    let mut x = rhs(n + m, seed);
                    s.solve(&num, &mut x);
                    prop_assert!(x.iter().all(|v| v.is_finite()));
                }
            } else if full_row_rank(&aug, n) {
                let (i, res, _, _) = solve_ok(&s, &aug, form, Regularization::none(), &rhs(n + m, seed));
                prop_assert_eq!(Some(i), form.expected_inertia(n + m));
                prop_assert!(le(res, 1e-10, 0.0), "augmented, LBLᵀ: {}", res);
            } else {
                let sym = s.analyze(&aug.pattern(), form, &Amd::default()).unwrap();
                let singular = s.factorize(&sym, &aug, Regularization::none());
                prop_assert!(matches!(singular, Err(KktError::ZeroPivot { .. } | KktError::WrongInertia { .. })), "rank-deficient A: {:?}", singular.map(|(_, i)| i));
            }
            let (i, _, _, _) = solve_ok(&s, &normal, KktForm::NormalEquations, Regularization::default(), &rhs(m, seed));
            prop_assert_eq!(Some(i), KktForm::NormalEquations.expected_inertia(m));
        }
    }
}
