//! # Chapter 5.18 — Nested dissection: [`NestedDissection`]
//!
//! *New with task ND5 (issue #5). Off by default: nothing in the crate or
//! the workspace uses it; a caller asks for it by passing it where it
//! passes [`crate::Amd`] today.*
//!
//! ## Purpose
//! Minimum degree (Chapters 5.10–5.11) is greedy and local; on graphs
//! with a geometry — grids, meshes, the normal equations of some network
//! LPs (pds-20 in issue #5) — a global order fills less: find a small set
//! `S` of vertices whose removal splits the graph into two parts `A` and
//! `B`, order `A`, then `B`, then `S`, and do the same inside `A` and `B`
//! (George 1973). No entry of `L` joins `A` to `B`, so the fill of the two
//! halves is independent and only `S` becomes dense. The quality is the
//! quality of the separators; we find them by multilevel bisection
//! (Karypis & Kumar 1998): contract the graph by matchings until it is
//! small, bisect the small graph, and refine the cut while undoing the
//! contractions. Small subgraphs are ordered by our AMD, which is better
//! than dissection at that scale.
//!
//! ## Notation
//! `G = (V, E)` is the graph of `S + Sᵀ` without its diagonal (for the
//! `Columns` target, of `SᵀS`). Every vertex `v` has a weight `w(v)` and
//! every edge `{u, v}` a weight `w(u, v)`, both `1` on `G`; on a
//! contracted graph they are the sums of what was merged. For a set `X`,
//! `w(X) = Σ_{v ∈ X} w(v)`, `W = w(V)`. A *bisection* is a map
//! `side: V → {0, 1}`; its *cut* is the weight of the edges with ends on
//! both sides. A *vertex separator* is a partition `V = A ∪ B ∪ S` with no
//! edge between `A` and `B`. The balance bound is
//! `w_max = max(⌈W/2⌉, ⌊(1 + ε) W / 2⌋)` with `ε = imbalance`; a side is
//! *feasible* when its weight is at most `w_max`. `κ(α, N)` is the dense
//! threshold of Chapter 5.10.
//!
//! ## Algorithm N (nested dissection)
//! N1. [Graph.] Form the lists of `G` as step A1 of Chapter 5.10 does
//!     (with its shortcut A1′). An error unless `S` is square for the
//!     `Symmetric` target.
//! N2. [Dense vertices.] Exclude every vertex of degree `> κ(dense, n)`,
//!     as step A2 does: they will be ordered last, the separator of the
//!     whole graph. The others form the first subproblem, which takes the
//!     positions `0..n'` of the order.
//! N3. [Next subproblem.] Pop a subproblem `(U, lo)` from a stack (none:
//!     go to N8): a set `U` of vertices, increasing, that takes the
//!     positions `lo..lo + |U|`. Form the subgraph `G[U]` induced by `U`.
//! N4. [Leaf?] If `|U| ≤ leaf_size`, order `G[U]` by Algorithm A on its
//!     lists, without dense detection (step A3 with `aggressive`; the
//!     *restricted* AMD), write the order at `lo..`, and go to N3.
//! N5. [Components.] If `G[U]` is disconnected, push each connected
//!     component (in increasing order of its least vertex, at consecutive
//!     positions) and go to N3.
//! N6. [Separate.] Find a vertex separator `(A, B, S)` of `G[U]` by
//!     Algorithm B. If it fails (one side empty), or `|S| > ⌊max_separator
//!     · |U|⌋` (dissection does not pay), treat `U` as a leaf (N4).
//! N7. [Dissect.] Write `S` at the last `|S|` positions of the range, in
//!     increasing order; remember `(U, lo)` for step N7′; push `(A, lo)`
//!     and `(B, lo + |A|)`. Go to N3.
//! N7′. [Guard.] (With `amd_guard`.) For every remembered `(U, lo)`, the
//!     latest first (so the subproblems inside `U` are final): let `H` be
//!     the neighbours of `U` outside it (vertices of the separators above,
//!     ordered later) and count `nnz(L)` of `G[U ∪ H]` with `U` in the
//!     dissection order, then `H` in increasing order (Algorithm E of
//!     Chapter 5.9); the same with `U` in the restricted AMD order of
//!     `G[U]` (N4). If AMD fills less, it replaces the range.
//! N8. [Finish.] Append the dense vertices of N2 in increasing order and
//!     return the [`Perm`] (`fwd` = pivot order).
//!
//! ## Algorithm B (multilevel vertex separator of a connected graph `H`)
//! For `t = 0, 1, …, separator_tries − 1` (stopping early once the target
//! reaches `|H|`), run B1–B4 with the coarsening target `c_t = coarsen_to
//! · try_growthᵗ`, and keep the separator of least key (the key of F′; the
//! first on ties). Return `(A, B, S)`, or failure when `A` or `B` is
//! empty.
//!
//! B1. [Coarsen.] `H₀ ← H`. While `|H_l| > c_t`: match the vertices of
//!     `H_l` by heavy edges (visit them by increasing degree, ties by
//!     index; match each unmatched `v` with the unmatched neighbour `u` of
//!     heaviest `w(v, u)`, ties by least index, provided `w(v) + w(u) ≤
//!     c_max = max(1, ⌊max_vertex_weight · W⌋ / c_t)`; else `v` stays
//!     alone), contract each pair into one vertex of `H_{l+1}` (summing
//!     vertex weights and the weights of parallel edges, dropping the edges
//!     inside a pair). Stop early when `|H_{l+1}| > ⌊coarsen_stall ·
//!     |H_l|⌋`: the matching no longer shrinks the graph.
//! B2. [Initial separator.] On the coarsest graph, for each of
//!     `initial_tries` seeds (a pseudo-peripheral vertex found by two
//!     breadth-first searches from vertex 0, then the vertices `t ⌊n/T⌋`,
//!     `t = 1, …`): grow side 0 from the seed greedily — always adding the
//!     vertex of side 1 whose move reduces the cut most, ties by least
//!     index — until `w(side 0) ≥ ⌊W/2⌋`; refine the bisection by
//!     Algorithm F; turn it into a separator by B3; refine that by
//!     Algorithm F′. Keep the best by the key of F′ (the first on ties).
//! B3. [Vertex cover.] Let `X` be the vertices of the heavier side with a
//!     neighbour across, `Y` those of the other side. The cut edges form a
//!     bipartite graph on `X ∪ Y`; a minimum vertex cover of it (by count,
//!     not weight: König's construction from a maximum matching by
//!     Hopcroft–Karp — `Z` = the vertices reachable from the unmatched
//!     vertices of `X` by alternating paths, cover `= (X ∖ Z) ∪ (Y ∩ Z)`)
//!     is a vertex separator: every edge across has an end in it.
//! B4. [Uncoarsen.] For `l` from the coarsest level down to `0`: project
//!     the separator to `H_l` (`side(v) = side(coarse(v))`; it still
//!     separates, since an edge of `H_l` between `A` and `B` would contract
//!     to one of `H_{l+1}`) and refine it by Algorithm F′.
//!
//! *Measured (task ND5), and why B is so:* refining an edge bisection on
//! every level and covering its cut only on `H₀` (the plain Karypis–Kumar
//! scheme) gave separators of the right size on grids but filled up to
//! 1.14× AMD on 2D grids and 3.0× on augmented KKT systems; carrying the
//! separator through the levels (B4) brought the 255 × 255 grid from
//! 1.07× to 0.95× AMD and the 30³ grid from 0.79× to 0.59×. The fill of
//! the KKT systems moved by ±30 % with `coarsen_to` alone (100 → 1000:
//! pds-20's normal equations 1.03× → 0.69× AMD; 3D grid 0.59× → 0.73×),
//! hence the tries of several targets. The guard N7′ exists because on
//! LP KKT systems whose graph has no small separator (cre-d, ken-13
//! augmented) dissection filled up to 3× AMD: AMD makes the largest
//! clique small there, dissection makes its top separator a clique.
//!
//! ## Algorithm F (Fiduccia–Mattheyses refinement of a bisection)
//! Up to `refine_passes` passes; each pass:
//! F1. The gain of `v` is the weight of its edges across minus that of its
//!     edges on its side (the decrease of the cut if `v` changes side).
//!     Every vertex with an edge across goes into the priority queue of its
//!     side (largest gain first, ties by least index).
//! F2. Take the best vertex of either queue (larger gain; ties: from the
//!     heavier side, then the least index) whose move is *allowed*: the
//!     destination stays feasible, or it stays lighter than the origin
//!     was. Move it, lock it for the pass, update the gains of its
//!     neighbours (and queue them). Moves with negative gain are taken
//!     (hill climbing).
//! F3. After each move compare the state with the best of the pass by the
//!     key `(infeasible, cut, max side weight)` when feasible and
//!     `(infeasible, max side weight, cut)` when not. Stop after `fm_stall`
//!     moves without a better key, or when no move is allowed.
//! F4. Undo the moves made after the best state. If the pass improved
//!     nothing, stop.
//!
//! ## Algorithm F′ (refinement of a vertex separator)
//! The same scheme with `separator_passes` passes, over the vertices of
//! `S` only: moving `v ∈ S` to side `s` takes `v` out of `S` and pulls
//! into `S` its neighbours on the other side `s̄`, so its gain is `w(v) −
//! w(N(v) ∩ s̄)`. Allowed: `w(s) + w(v) ≤ w_max`, or `s` stays lighter
//! than `s̄`. Key `(infeasible, w(S), max(w(A), w(B)))`. The selected
//! vertex is locked; the pulled ones may move again in the same pass.
//!
//! ## Invariants
//! (N1) The result is a [`Perm`] of `n` satisfying (P1) (by construction:
//!      every vertex is written once, checked by [`Perm::from_fwd`]).
//! (N2) Every separator of N7 separates: no edge of `G` joins its `A` and
//!      `B` (`debug_assert!`); hence the order of every subproblem puts
//!      its separator after both of its parts.
//! (N3) Every contracted graph is a valid weighted graph (symmetric with
//!      equal weights on both directions, no loop, no parallel edge,
//!      positive weights) of the same total vertex weight
//!      (`Graph::check_invariants`, in debug builds).
//! (N4) Algorithms F and F′ keep their incremental cut, side weights and
//!      gains equal to the recomputed ones (debug builds, at the end of
//!      every pass).
//! (N5) Determinism: no random number is drawn; every choice is a
//!      function of the graph (degrees, weights, indices), so a pattern
//!      gives the same order on every machine and word size.
//!
//! ## Complexity
//! One level of dissection is `O(separator_tries · |E| log |V|)` (the
//! coarsening is linear per level, the queues logarithmic); the depth is
//! `O(log |V|)` on graphs that dissect well. The leaves cost what AMD
//! costs on them; the guard N7′ costs one AMD and two counts of `nnz(L)`
//! per dissected subproblem, so `O(depth)` AMDs of the whole graph at
//! worst. In practice 3–15× the time of [`crate::Amd`] (ND5).
//!
//! ## Defaults and their source
//! The structure follows Karypis & Kumar (1998) and the METIS manual:
//! heavy-edge matching sorted by degree, greedy graph growing, boundary
//! FM, a vertex separator from an edge cut and its node refinement,
//! minimum degree on small subgraphs; the guard N7′ and the tries of B
//! are ours. The values (`leaf_size = 128`, `coarsen_to = 100`,
//! `separator_tries = 3`, `try_growth = 4`, `imbalance = 0.2`, …) were
//! chosen by the fill measured in task ND5 on a subset of the KKT systems
//! of issue #5 and on grids (see the crate's decision log); no code of
//! METIS or SCOTCH was read.
//!
//! ## References
//! A. George, "Nested dissection of a regular finite element mesh", SIAM
//! J. Numer. Anal. 10(2), 1973; G. Karypis & V. Kumar, "A fast and high
//! quality multilevel scheme for partitioning irregular graphs", SIAM J.
//! Sci. Comput. 20(1), 1998, §3–4; C. Ashcraft & J. W. H. Liu, "Robust
//! ordering of sparse matrices using multisection", SIAM J. Matrix Anal.
//! Appl. 19(3), 1998 (separators from edge cuts by vertex covers); F.
//! Pellegrini, *SCOTCH 6 user's guide* (nested dissection with minimum
//! degree leaves); C. M. Fiduccia & R. M. Mattheyses, DAC 1982; J. E.
//! Hopcroft & R. M. Karp, SIAM J. Comput. 2(4), 1973; D. König (1931).

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::factor::count_f64;
use crate::ordering::{
    Lists, Ordering, OrderingTarget, adjacency, dense_threshold, finish, square, sym_adjacency,
};
use crate::perm::idx32;
use crate::qgraph::{self, Input};
use crate::real::{is_nan, lt};
use crate::{Pattern, Perm, SparseError};

/// Nested dissection (George 1973) with multilevel vertex separators
/// (Karypis & Kumar 1998) and our [`crate::Amd`] on the small subgraphs,
/// Algorithm N of Chapter 5.18. Our own implementation, deterministic.
///
/// Every field is a policy knob; values out of range act as the nearest
/// valid one (a `leaf_size` of `0` as `1`, a negative ratio as `0`). The
/// struct is `#[non_exhaustive]` (knobs may be added): outside the crate,
/// create it with [`NestedDissection::new`] (or `Default`) and then set
/// the fields.
///
/// ```
/// use xingo_sparse::{KktForm, KktSolver, NestedDissection, Ordering, OrderingTarget, Pattern,
///                    SupernodalLdl};
/// // The 5-point grid graph of 40 × 40, both triangles and the diagonal.
/// let k = 40;
/// let mut col_ptr = vec![0];
/// let mut row_idx = Vec::new();
/// for v in 0..k * k {
///     let (r, c) = (v / k, v % k);
///     let mut col = vec![v];
///     if r > 0 { col.push(v - k) }
///     if c > 0 { col.push(v - 1) }
///     if c + 1 < k { col.push(v + 1) }
///     if r + 1 < k { col.push(v + k) }
///     col.sort_unstable();
///     row_idx.extend(col.iter().map(|&i| i as u32));
///     col_ptr.push(row_idx.len());
/// }
/// let g = Pattern::from_raw_parts(k * k, col_ptr, row_idx).unwrap();
///
/// let mut nd = NestedDissection::new();
/// nd.leaf_size = 64; // a knob, set after construction
/// let perm = nd.order(&g, OrderingTarget::Symmetric).unwrap();
/// assert_eq!(perm.len(), k * k);
/// assert_eq!(nd.name(), "nested-dissection");
///
/// // The KKT solvers take it where they take `Amd` (`analyze` accepts the
/// // full symmetric pattern or its lower triangle).
/// let solver = SupernodalLdl::<f64>::default();
/// let sym = solver.analyze(&g, KktForm::NormalEquations, &nd).unwrap();
/// assert!(sym.check_invariants().is_ok());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct NestedDissection {
    /// Vertices of degree above `max(16, dense · √n)` are ordered last
    /// (`None`: AMD's default `10`; negative: no dense detection).
    pub dense: Option<f64>,
    /// Subgraphs of at most this many vertices are ordered by AMD.
    pub leaf_size: usize,
    /// Coarsening stops at this many vertices.
    pub coarsen_to: usize,
    /// Coarsening stops when a level keeps more than this fraction of the
    /// vertices of the previous one.
    pub coarsen_stall: f64,
    /// The heaviest vertex a matching may form, as a multiple of
    /// `W / coarsen_to`.
    pub max_vertex_weight: f64,
    /// Seeds of the greedy initial bisection.
    pub initial_tries: usize,
    /// Passes of the edge refinement (Algorithm F) per level.
    pub refine_passes: usize,
    /// Moves without improvement after which a refinement pass stops.
    pub fm_stall: usize,
    /// `ε`: a side may weigh up to `(1 + ε) W / 2`.
    pub imbalance: f64,
    /// Passes of the separator refinement (Algorithm F′).
    pub separator_passes: usize,
    /// A separator with more than this fraction of the vertices of its
    /// subgraph is refused: the subgraph is ordered by AMD instead.
    pub max_separator: f64,
    /// Aggressive absorption in the AMD of the leaves.
    pub aggressive: bool,
    /// Step N7′: keep the AMD of a dissected subgraph when it fills less.
    pub amd_guard: bool,
    /// Separators tried per dissection (step B6), the `t`-th with
    /// `coarsen_to · try_growthᵗ`; the best is kept.
    pub separator_tries: usize,
    /// The growth of the coarsening target between tries.
    pub try_growth: usize,
}

impl Default for NestedDissection {
    fn default() -> Self {
        Self::new()
    }
}

impl NestedDissection {
    /// The defaults (Chapter 5.18, "Defaults and their source"); the same
    /// as [`Default::default`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            dense: None,
            leaf_size: 128,
            coarsen_to: 100,
            coarsen_stall: 0.9,
            max_vertex_weight: 1.5,
            initial_tries: 4,
            refine_passes: 10,
            fm_stall: 100,
            imbalance: 0.2,
            separator_passes: 10,
            max_separator: 0.4,
            aggressive: true,
            amd_guard: true,
            separator_tries: 3,
            try_growth: 4,
        }
    }
}

impl Ordering for NestedDissection {
    fn order(&self, pattern: &Pattern, target: OrderingTarget) -> Result<Perm, SparseError> {
        pattern.check_invariants()?;
        // N1.
        let lists = match target {
            OrderingTarget::Symmetric => {
                square(pattern)?;
                sym_adjacency(pattern)
            }
            OrderingTarget::Columns => adjacency(&pattern.ata()),
        };
        Ok(self.dissect(&lists))
    }
    fn name(&self) -> &'static str {
        "nested-dissection"
    }
}

/// "No vertex" in the `u32` maps.
const NONE: u32 = u32::MAX;

/// Side labels of a vertex separator.
const SEP: u8 = 2;

/// `⌊r · x⌋` for a ratio `r` (`0` when `r < 0` or NaN; saturating).
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // r·x ≥ 0, saturating
fn scaled(r: f64, x: usize) -> usize {
    if is_nan(r) || lt(r, 0.0) {
        return 0;
    }
    (r * count_f64(x)) as usize
}

/// `|S|` of a labelling.
fn separator_size(side: &[u8]) -> usize {
    side.iter().map(|&s| usize::from(s == SEP)).sum()
}

/// A weight as a signed gain.
fn signed(x: usize) -> i64 {
    i64::try_from(x).expect("weight fits i64")
}

impl NestedDissection {
    /// Algorithm N on the lists of `G` (steps N2–N8).
    fn dissect(&self, lists: &Lists) -> Perm {
        let (ptr, _) = lists;
        let n = ptr.len() - 1;
        // N2.
        let delta = dense_threshold(self.dense, n);
        let excluded: Vec<bool> = (0..n).map(|i| ptr[i + 1] - ptr[i] > delta).collect();
        let first: Vec<u32> = (0..n).filter(|&i| !excluded[i]).map(idx32).collect();
        let mut fwd = vec![NONE; first.len()];
        let mut local = vec![NONE; n];
        let mut stack = vec![(first, 0_usize)];
        let mut dissected: Vec<(Vec<u32>, usize)> = Vec::new();
        // N3.
        while let Some((verts, lo)) = stack.pop() {
            let g = Graph::induced(lists, &verts, &mut local);
            // N4.
            if verts.len() <= self.leaf_size.max(1) {
                self.leaf(&g, &verts, &mut fwd[lo..lo + verts.len()]);
                continue;
            }
            // N5.
            let (comp, nc) = g.components();
            if nc > 1 {
                let mut groups: Vec<Vec<u32>> = vec![Vec::new(); nc];
                for (k, &c) in comp.iter().enumerate() {
                    groups[c as usize].push(verts[k]);
                }
                let mut at = lo;
                for grp in groups {
                    let len = grp.len();
                    stack.push((grp, at));
                    at += len;
                }
                continue;
            }
            // N6.
            let side = match separate(&g, self) {
                Some(side) if separator_size(&side) <= scaled(self.max_separator, verts.len()) => {
                    side
                }
                _ => {
                    self.leaf(&g, &verts, &mut fwd[lo..lo + verts.len()]);
                    continue;
                }
            };
            debug_assert!(g.separates(&side), "(N2): the separator separates");
            // N7.
            if self.amd_guard {
                dissected.push((verts.clone(), lo));
            }
            let mut parts: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            for (k, &s) in side.iter().enumerate() {
                parts[s as usize].push(verts[k]);
            }
            let [a, b, s] = parts;
            let at_s = lo + a.len() + b.len();
            fwd[at_s..at_s + s.len()].copy_from_slice(&s);
            let at_b = lo + a.len();
            stack.push((b, at_b));
            stack.push((a, lo));
        }
        debug_assert!(fwd.iter().all(|&v| v != NONE));
        // N7′.
        for (verts, lo) in dissected.iter().rev() {
            self.guard(
                lists,
                &excluded,
                verts,
                &mut local,
                &mut fwd[*lo..*lo + verts.len()],
            );
        }
        // N8.
        finish(n, fwd, &[excluded.as_slice()])
    }

    /// Step N7′ for one dissected subproblem: `out` holds the order of
    /// `U = verts` by dissection; replace it by the restricted AMD of `G[U]`
    /// when that one fills less. The fill is counted on `G[U ∪ H]`, `H` the
    /// neighbours of `U` outside it (in the separators above), ordered
    /// after `U` in increasing order: the fill `U` causes in its halo counts.
    fn guard(
        &self,
        lists: &Lists,
        excluded: &[bool],
        verts: &[u32],
        local: &mut [u32],
        out: &mut [u32],
    ) {
        let (lptr, lidx) = lists;
        let mut ext = verts.to_vec();
        for &v in verts {
            local[v as usize] = 0;
        }
        let mut halo = Vec::new();
        for &v in verts {
            let v = v as usize;
            for &u in &lidx[lptr[v]..lptr[v + 1]] {
                if local[u as usize] == NONE && !excluded[u as usize] {
                    local[u as usize] = 0;
                    halo.push(u);
                }
            }
        }
        for &v in verts.iter().chain(&halo) {
            local[v as usize] = NONE;
        }
        halo.sort_unstable();
        ext.extend_from_slice(&halo);
        let g = Graph::induced(lists, verts, local);
        let mut amd = vec![NONE; verts.len()];
        self.leaf(&g, verts, &mut amd);
        let h = Graph::induced(lists, &ext, local);
        for (k, &v) in ext.iter().enumerate() {
            local[v as usize] = idx32(k);
        }
        let tail = verts.len()..ext.len();
        let with_halo = |order: &[u32]| -> Vec<u32> {
            order
                .iter()
                .map(|&v| local[v as usize])
                .chain(tail.clone().map(idx32))
                .collect()
        };
        let (nd_ext, amd_ext) = (with_halo(out), with_halo(&amd));
        for &v in &ext {
            local[v as usize] = NONE;
        }
        if h.fill(&amd_ext) < h.fill(&nd_ext) {
            out.copy_from_slice(&amd);
        }
    }

    /// Step N4: the restricted AMD of `g = G[U]`, written into `out` as
    /// global indices.
    fn leaf(&self, g: &Graph, verts: &[u32], out: &mut [u32]) {
        let n = g.n();
        let order = qgraph::order(Input {
            n,
            adj_ptr: g.ptr.clone(),
            adj_idx: g.adj.clone(),
            elem_ptr: vec![0],
            elem_idx: Vec::new(),
            excluded: vec![false; n],
            aggressive: self.aggressive,
            previous_degree: true,
            column_order: false,
        });
        debug_assert_eq!(order.len(), n);
        for (slot, &k) in out.iter_mut().zip(&order) {
            *slot = verts[k as usize];
        }
    }
}

/// A weighted undirected graph in compressed lists: the neighbours of `v`
/// are `adj[ptr[v]..ptr[v + 1]]`, with the edge weights in `ew` alongside.
#[derive(Clone, Debug)]
struct Graph {
    ptr: Vec<usize>,
    adj: Vec<u32>,
    ew: Vec<usize>,
    vw: Vec<usize>,
}

impl Graph {
    fn n(&self) -> usize {
        self.vw.len()
    }

    fn nbrs(&self, v: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        let r = self.ptr[v]..self.ptr[v + 1];
        self.adj[r.clone()]
            .iter()
            .zip(&self.ew[r])
            .map(|(&u, &w)| (u as usize, w))
    }

    fn degree(&self, v: usize) -> usize {
        self.ptr[v + 1] - self.ptr[v]
    }

    fn total(&self) -> usize {
        self.vw.iter().sum()
    }

    /// The subgraph of the lists induced by `verts` (unit weights), in the
    /// local numbering `k ↔ verts[k]`. `local` is all `NONE` on entry and
    /// on exit.
    fn induced(lists: &Lists, verts: &[u32], local: &mut [u32]) -> Self {
        let (lptr, lidx) = lists;
        for (k, &v) in verts.iter().enumerate() {
            local[v as usize] = idx32(k);
        }
        let mut ptr = Vec::with_capacity(verts.len() + 1);
        let mut adj = Vec::new();
        ptr.push(0);
        for &v in verts {
            let v = v as usize;
            adj.extend(
                lidx[lptr[v]..lptr[v + 1]]
                    .iter()
                    .map(|&u| local[u as usize])
                    .filter(|&u| u != NONE),
            );
            ptr.push(adj.len());
        }
        for &v in verts {
            local[v as usize] = NONE;
        }
        let ew = vec![1; adj.len()];
        let g = Self {
            ptr,
            adj,
            ew,
            vw: vec![1; verts.len()],
        };
        debug_assert_eq!(g.check_invariants(), Ok(()));
        g
    }

    /// The connected components: the component of each vertex (numbered by
    /// increasing least vertex) and their number.
    fn components(&self) -> (Vec<u32>, usize) {
        let n = self.n();
        let mut comp = vec![NONE; n];
        let mut queue = Vec::with_capacity(n);
        let mut nc = 0;
        for s in 0..n {
            if comp[s] != NONE {
                continue;
            }
            let c = idx32(nc);
            nc += 1;
            comp[s] = c;
            queue.clear();
            queue.push(s);
            let mut head = 0;
            while head < queue.len() {
                let v = queue[head];
                head += 1;
                for (u, _) in self.nbrs(v) {
                    if comp[u] == NONE {
                        comp[u] = c;
                        queue.push(u);
                    }
                }
            }
        }
        (comp, nc)
    }

    /// Breadth-first search from `s`: the last vertex reached (the
    /// farthest, ties by discovery order).
    fn farthest(&self, s: usize, seen: &mut [bool]) -> usize {
        seen.fill(false);
        let mut queue = vec![s];
        seen[s] = true;
        let mut head = 0;
        while head < queue.len() {
            let v = queue[head];
            head += 1;
            for (u, _) in self.nbrs(v) {
                if !seen[u] {
                    seen[u] = true;
                    queue.push(u);
                }
            }
        }
        queue[queue.len() - 1]
    }

    /// `nnz(L)` (diagonal included) of the Cholesky factor of `g` in the
    /// order `order` (local indices): Algorithm E of Chapter 5.9 on the
    /// lists.
    fn fill(&self, order: &[u32]) -> usize {
        let n = self.n();
        let mut pos = vec![0_usize; n];
        for (k, &v) in order.iter().enumerate() {
            pos[v as usize] = k;
        }
        let none = usize::MAX;
        let mut parent = vec![none; n];
        let mut mark = vec![none; n];
        let mut total = n;
        for (k, &v) in order.iter().enumerate() {
            mark[k] = k;
            for (u, _) in self.nbrs(v as usize) {
                let mut x = pos[u];
                if x >= k {
                    continue;
                }
                while mark[x] != k {
                    mark[x] = k;
                    total += 1;
                    if parent[x] == none {
                        parent[x] = k;
                        break;
                    }
                    x = parent[x];
                }
            }
        }
        total
    }

    /// Invariant (N2) for a labelling into sides `0`, `1` and [`SEP`].
    fn separates(&self, side: &[u8]) -> bool {
        (0..self.n()).all(|v| {
            side[v] == SEP
                || self
                    .nbrs(v)
                    .all(|(u, _)| side[u] == SEP || side[u] == side[v])
        })
    }

    /// Invariant (N3).
    fn check_invariants(&self) -> Result<(), String> {
        let n = self.n();
        if self.ptr.len() != n + 1
            || self.ptr[n] != self.adj.len()
            || self.ew.len() != self.adj.len()
        {
            return Err("(N3): array lengths".into());
        }
        if self.vw.contains(&0) || self.ew.contains(&0) {
            return Err("(N3): a zero weight".into());
        }
        let mut fwd = Vec::with_capacity(self.adj.len());
        let mut bwd = Vec::with_capacity(self.adj.len());
        for v in 0..n {
            for (u, w) in self.nbrs(v) {
                if u == v || u >= n {
                    return Err(format!("(N3): loop or bad index at {v}"));
                }
                fwd.push((v, u, w));
                bwd.push((u, v, w));
            }
        }
        fwd.sort_unstable();
        bwd.sort_unstable();
        if fwd != bwd {
            return Err("(N3): not symmetric with equal weights".into());
        }
        if fwd.windows(2).any(|p| p[0].0 == p[1].0 && p[0].1 == p[1].1) {
            return Err("(N3): parallel edges".into());
        }
        Ok(())
    }

    /// Step B1, one level: the heavy-edge matching and the contracted
    /// graph, with the map `coarse[v]`.
    fn coarsen(&self, cap: usize) -> (Vec<u32>, Self) {
        let n = self.n();
        let mut order: Vec<u32> = (0..n).map(idx32).collect();
        order.sort_by_key(|&v| (self.degree(v as usize), v));
        let mut mate = vec![NONE; n];
        for &v in &order {
            let v = v as usize;
            if mate[v] != NONE {
                continue;
            }
            let mut best: Option<(usize, usize)> = None;
            for (u, w) in self.nbrs(v) {
                if mate[u] != NONE || self.vw[v] + self.vw[u] > cap {
                    continue;
                }
                if best.is_none_or(|(bu, bw)| w > bw || (w == bw && u < bu)) {
                    best = Some((u, w));
                }
            }
            let u = best.map_or(v, |(u, _)| u);
            mate[v] = idx32(u);
            mate[u] = idx32(v);
        }
        let mut coarse = vec![NONE; n];
        let mut members: Vec<(u32, u32)> = Vec::new();
        for v in 0..n {
            if coarse[v] == NONE {
                let c = idx32(members.len());
                coarse[v] = c;
                coarse[mate[v] as usize] = c;
                members.push((idx32(v), mate[v]));
            }
        }
        let nc = members.len();
        let mut slot = vec![NONE; nc];
        let mut ptr = Vec::with_capacity(nc + 1);
        let mut adj: Vec<u32> = Vec::new();
        let mut ew: Vec<usize> = Vec::new();
        let mut vw = Vec::with_capacity(nc);
        ptr.push(0);
        for (c, &(a, b)) in members.iter().enumerate() {
            let start = adj.len();
            let (a, b) = (a as usize, b as usize);
            vw.push(if a == b {
                self.vw[a]
            } else {
                self.vw[a] + self.vw[b]
            });
            let pair: &[usize] = if a == b { &[a] } else { &[a, b] };
            for &x in pair {
                for (u, w) in self.nbrs(x) {
                    let cu = coarse[u];
                    if cu as usize == c {
                        continue;
                    }
                    let s = slot[cu as usize];
                    if s == NONE {
                        slot[cu as usize] = idx32(adj.len() - start);
                        adj.push(cu);
                        ew.push(w);
                    } else {
                        ew[start + s as usize] += w;
                    }
                }
            }
            for &cu in &adj[start..] {
                slot[cu as usize] = NONE;
            }
            ptr.push(adj.len());
        }
        let g = Self { ptr, adj, ew, vw };
        debug_assert_eq!(g.check_invariants(), Ok(()));
        debug_assert_eq!(g.total(), self.total(), "(N3): total weight kept");
        (coarse, g)
    }
}

/// `w_max` of the notation.
fn bound(total: usize, imbalance: f64) -> usize {
    total
        .div_ceil(2)
        .max(scaled(1.0 + imbalance.max(0.0), total) / 2)
}

/// Algorithm B on a connected graph `h` with more than one vertex: the
/// sides `0`, `1`, [`SEP`] of a vertex separator, or `None` when one side
/// is empty.
fn separate(h: &Graph, o: &NestedDissection) -> Option<Vec<u8>> {
    let wmax = bound(h.total(), o.imbalance);
    let mut best: Option<(Key, Vec<u8>)> = None;
    let mut coarsen_to = o.coarsen_to.max(2);
    for t in 0..o.separator_tries.max(1) {
        if t > 0 {
            if coarsen_to >= h.n() {
                break;
            }
            coarsen_to = coarsen_to.saturating_mul(o.try_growth.max(2));
        }
        let side = separate_once(h, o, coarsen_to);
        let k = separator_key(h, &side, wmax);
        if best.as_ref().is_none_or(|(bk, _)| k < *bk) {
            best = Some((k, side));
        }
    }
    let side = best.expect("at least one try").1;
    let (mut a, mut b) = (false, false);
    for &s in &side {
        a |= s == 0;
        b |= s == 1;
    }
    (a && b).then_some(side)
}

/// Steps B1–B5 with a given coarsening target.
fn separate_once(h: &Graph, o: &NestedDissection, coarsen_to: usize) -> Vec<u8> {
    let total = h.total();
    let wmax = bound(total, o.imbalance);
    let cap = (scaled(o.max_vertex_weight, total) / coarsen_to).max(1);
    // B1.
    let mut levels: Vec<(Vec<u32>, Graph)> = Vec::new();
    loop {
        let g = levels.last().map_or(h, |(_, g)| g);
        if g.n() <= coarsen_to {
            break;
        }
        let (coarse, c) = g.coarsen(cap);
        if c.n() > scaled(o.coarsen_stall, g.n()) || c.n() == g.n() {
            break;
        }
        levels.push((coarse, c));
    }
    // B2.
    let coarsest = levels.last().map_or(h, |(_, g)| g);
    let mut side = initial_bisection(coarsest, wmax, o);
    // B3.
    for l in (0..levels.len()).rev() {
        let fine = if l == 0 { h } else { &levels[l - 1].1 };
        let map = &levels[l].0;
        side = map.iter().map(|&c| side[c as usize]).collect();
        refine_separator(fine, &mut side, wmax, o);
    }
    side
}

/// Step B2.
fn initial_bisection(g: &Graph, wmax: usize, o: &NestedDissection) -> Vec<u8> {
    let n = g.n();
    let tries = o.initial_tries.max(1);
    let mut seen = vec![false; n];
    let first = g.farthest(g.farthest(0, &mut seen), &mut seen);
    let mut seeds = vec![first];
    for t in 1..tries {
        let s = t * (n / tries);
        if s < n && !seeds.contains(&s) {
            seeds.push(s);
        }
    }
    let mut best: Option<(Key, Vec<u8>)> = None;
    for s in seeds {
        let mut side = grow(g, s);
        refine(g, &mut side, wmax, o);
        vertex_cover(g, &mut side);
        refine_separator(g, &mut side, wmax, o);
        let k = separator_key(g, &side, wmax);
        if best.as_ref().is_none_or(|(bk, _)| k < *bk) {
            best = Some((k, side));
        }
    }
    best.expect("at least one seed").1
}

/// Greedy graph growing from `seed` (step B2).
fn grow(g: &Graph, seed: usize) -> Vec<u8> {
    let n = g.n();
    let target = g.total() / 2;
    let mut side = vec![1_u8; n];
    // gain[v]: cut decrease if v joins side 0.
    let mut gain: Vec<i64> = (0..n)
        .map(|v| -signed(g.nbrs(v).map(|(_, w)| w).sum()))
        .collect();
    let mut heap: BinaryHeap<(i64, Reverse<u32>)> = BinaryHeap::new();
    let mut w0 = 0;
    let mut next = Some(seed);
    let mut scan = 0;
    while let Some(v) = next {
        side[v] = 0;
        w0 += g.vw[v];
        if w0 >= target {
            break;
        }
        for (u, w) in g.nbrs(v) {
            if side[u] == 1 {
                gain[u] += 2 * signed(w);
                heap.push((gain[u], Reverse(idx32(u))));
            }
        }
        next = None;
        while let Some((gu, Reverse(u))) = heap.pop() {
            let u = u as usize;
            if side[u] == 1 && gain[u] == gu {
                next = Some(u);
                break;
            }
        }
        if next.is_none() {
            // Not connected at this level: the least vertex still on side 1.
            while scan < n && side[scan] != 1 {
                scan += 1;
            }
            next = (scan < n).then_some(scan);
        }
    }
    side
}

/// The comparison key of F3 (smaller is better).
type Key = (bool, usize, usize);

fn key(infeasible: bool, cost: usize, heaviest: usize) -> Key {
    if infeasible {
        (true, heaviest, cost)
    } else {
        (false, cost, heaviest)
    }
}

/// The key of a vertex separator, recomputed.
fn separator_key(g: &Graph, side: &[u8], wmax: usize) -> Key {
    let (_, w) = cut_and_weights(g, side);
    let heaviest = w[0].max(w[1]);
    key(heaviest > wmax, w[2], heaviest)
}

/// The key of a bisection, recomputed.
fn edge_key(g: &Graph, side: &[u8], wmax: usize) -> Key {
    let (cut, w) = cut_and_weights(g, side);
    let heaviest = w[0].max(w[1]);
    key(heaviest > wmax, cut, heaviest)
}

fn cut_and_weights(g: &Graph, side: &[u8]) -> (usize, [usize; 3]) {
    let mut w = [0; 3];
    let mut cut = 0;
    for v in 0..g.n() {
        w[side[v] as usize] += g.vw[v];
        for (u, ew) in g.nbrs(v) {
            if u > v && side[u] != side[v] {
                cut += ew;
            }
        }
    }
    (cut, w)
}

/// The best valid entry of a lazy queue: popped until its top is valid.
fn top(
    heap: &mut BinaryHeap<(i64, Reverse<u32>)>,
    valid: impl Fn(usize, i64) -> bool,
) -> Option<(i64, usize)> {
    while let Some(&(gv, Reverse(v))) = heap.peek() {
        if valid(v as usize, gv) {
            return Some((gv, v as usize));
        }
        heap.pop();
    }
    None
}

/// Algorithm F.
fn refine(g: &Graph, side: &mut [u8], wmax: usize, o: &NestedDissection) {
    let n = g.n();
    let mut gain = vec![0_i64; n];
    let mut locked = vec![false; n];
    for _ in 0..o.refine_passes {
        // F1.
        let (cut0, mut w) = cut_and_weights(g, side);
        let mut cut = signed(cut0);
        let mut heaps: [BinaryHeap<(i64, Reverse<u32>)>; 2] =
            [BinaryHeap::new(), BinaryHeap::new()];
        for v in 0..n {
            let (mut ext, mut int) = (0, 0);
            for (u, ew) in g.nbrs(v) {
                if side[u] == side[v] {
                    int += ew;
                } else {
                    ext += ew;
                }
            }
            gain[v] = signed(ext) - signed(int);
            if ext > 0 {
                heaps[side[v] as usize].push((gain[v], Reverse(idx32(v))));
            }
        }
        locked.fill(false);
        let mut moves: Vec<u32> = Vec::new();
        let heaviest = |w: &[usize; 3]| w[0].max(w[1]);
        let mut best = key(heaviest(&w) > wmax, cut0, heaviest(&w));
        let mut best_len = 0;
        loop {
            // F2.
            let mut pick: Option<(i64, usize, usize)> = None; // (gain, from, v)
            for from in 0..2 {
                let to = 1 - from;
                let found = top(&mut heaps[from], |v, gv| {
                    !locked[v] && side[v] as usize == from && gain[v] == gv
                });
                let Some((gv, v)) = found else { continue };
                let allowed = w[to] + g.vw[v] <= wmax || w[to] + g.vw[v] < w[from];
                if !allowed {
                    // Not for this pass (it returns if a neighbour moves).
                    heaps[from].pop();
                    continue;
                }
                let better = match pick {
                    None => true,
                    Some((pg, pf, pv)) => {
                        gv > pg || (gv == pg && (w[from] > w[pf] || (w[from] == w[pf] && v < pv)))
                    }
                };
                if better {
                    pick = Some((gv, from, v));
                }
            }
            let Some((gv, from, v)) = pick else {
                // Some queue may still hold disallowed tops: retry once
                // they are gone; stop when both are empty.
                if heaps.iter().all(BinaryHeap::is_empty) {
                    break;
                }
                continue;
            };
            let to = 1 - from;
            side[v] = idx8(to);
            w[from] -= g.vw[v];
            w[to] += g.vw[v];
            cut -= gv;
            locked[v] = true;
            moves.push(idx32(v));
            for (u, ew) in g.nbrs(v) {
                if side[u] as usize == to {
                    gain[u] -= 2 * signed(ew);
                } else {
                    gain[u] += 2 * signed(ew);
                }
                if !locked[u] {
                    heaps[side[u] as usize].push((gain[u], Reverse(idx32(u))));
                }
            }
            // F3.
            let cut_now = usize::try_from(cut).expect("(N4): a cut is nonnegative");
            let k = key(heaviest(&w) > wmax, cut_now, heaviest(&w));
            if k < best {
                best = k;
                best_len = moves.len();
            } else if moves.len() - best_len > o.fm_stall {
                break;
            }
        }
        // F4.
        for &v in moves[best_len..].iter().rev() {
            side[v as usize] ^= 1;
        }
        debug_assert_eq!(edge_key(g, side, wmax), best, "(N4): incremental key");
        if best_len == 0 {
            break;
        }
    }
}

fn idx8(s: usize) -> u8 {
    u8::try_from(s).expect("a side label")
}

/// Step B4: the edge bisection `side` (`0`/`1`) becomes a vertex
/// separator by a minimum vertex cover of the cut edges.
#[allow(clippy::too_many_lines)] // Hopcroft–Karp and König in one pass, as step B3 reads
fn vertex_cover(g: &Graph, side: &mut [u8]) {
    let n = g.n();
    let (_, w) = cut_and_weights(g, side);
    let xs = u8::from(w[1] > w[0]); // the heavier side
    let across = |v: usize| g.nbrs(v).any(|(u, _)| side[u] != side[v]);
    let x: Vec<usize> = (0..n).filter(|&v| side[v] == xs && across(v)).collect();
    if x.is_empty() {
        return;
    }
    // Hopcroft–Karp on X × Y (Y: the graph's vertices of the other side).
    let mut mate_x = vec![NONE; x.len()]; // the matched y (a vertex of g)
    let mut mate_y = vec![NONE; n]; // the matched index into x
    let ys = 1 - xs;
    let mut dist = vec![u32::MAX; x.len()];
    let mut it = vec![0_usize; x.len()];
    let mut queue = Vec::with_capacity(x.len());
    loop {
        // BFS layers from the free x.
        queue.clear();
        for (i, d) in dist.iter_mut().enumerate() {
            if mate_x[i] == NONE {
                *d = 0;
                queue.push(i);
            } else {
                *d = u32::MAX;
            }
        }
        let mut found = false;
        let mut head = 0;
        while head < queue.len() {
            let i = queue[head];
            head += 1;
            for (y, _) in g.nbrs(x[i]) {
                if side[y] != ys {
                    continue;
                }
                let j = mate_y[y];
                if j == NONE {
                    found = true;
                } else if dist[j as usize] == u32::MAX {
                    dist[j as usize] = dist[i] + 1;
                    queue.push(j as usize);
                }
            }
        }
        if !found {
            break;
        }
        // DFS along the layers, iterative.
        for (i, p) in it.iter_mut().enumerate() {
            *p = g.ptr[x[i]];
        }
        for root in 0..x.len() {
            if mate_x[root] != NONE {
                continue;
            }
            let mut stack = vec![root];
            while let Some(&i) = stack.last() {
                let xi = x[i];
                if it[i] == g.ptr[xi + 1] {
                    dist[i] = u32::MAX;
                    stack.pop();
                    continue;
                }
                let y = g.adj[it[i]] as usize;
                it[i] += 1;
                if side[y] != ys {
                    continue;
                }
                let j = mate_y[y];
                if j == NONE {
                    // Augment along the stack.
                    let mut yy = idx32(y);
                    for &k in stack.iter().rev() {
                        let prev = mate_x[k];
                        mate_x[k] = yy;
                        mate_y[yy as usize] = idx32(k);
                        yy = prev;
                    }
                    break;
                } else if dist[j as usize] == dist[i] + 1 {
                    stack.push(j as usize);
                }
            }
        }
    }
    // König: Z from the free x by alternating paths.
    let mut in_z_x = vec![false; x.len()];
    let mut in_z_y = vec![false; n];
    queue.clear();
    for i in 0..x.len() {
        if mate_x[i] == NONE {
            in_z_x[i] = true;
            queue.push(i);
        }
    }
    let mut head = 0;
    while head < queue.len() {
        let i = queue[head];
        head += 1;
        for (y, _) in g.nbrs(x[i]) {
            if side[y] != ys || in_z_y[y] {
                continue;
            }
            in_z_y[y] = true;
            let j = mate_y[y];
            debug_assert_ne!(j, NONE, "a maximum matching has no augmenting path");
            if j != NONE && !in_z_x[j as usize] {
                in_z_x[j as usize] = true;
                queue.push(j as usize);
            }
        }
    }
    for (i, &v) in x.iter().enumerate() {
        if !in_z_x[i] {
            side[v] = SEP;
        }
    }
    for y in 0..n {
        if in_z_y[y] {
            side[y] = SEP;
        }
    }
    debug_assert!(
        g.separates(side),
        "(N2): a vertex cover of the cut separates"
    );
}

/// Algorithm F′.
#[allow(clippy::too_many_lines)] // steps F1–F4 over the separator, as in the chapter
fn refine_separator(g: &Graph, side: &mut [u8], wmax: usize, o: &NestedDissection) {
    let n = g.n();
    // gain[s][v]: the decrease of w(S) when v ∈ S moves to side s.
    let gain_of = |side: &[u8], v: usize, s: u8| {
        let pulled: usize = g
            .nbrs(v)
            .filter(|&(u, _)| side[u] == 1 - s)
            .map(|(u, _)| g.vw[u])
            .sum();
        signed(g.vw[v]) - signed(pulled)
    };
    let mut gain = [vec![0_i64; n], vec![0_i64; n]];
    let mut locked = vec![false; n];
    let mut mark = vec![false; n];
    for _ in 0..o.separator_passes {
        let (_, mut w) = cut_and_weights(g, side);
        let mut heaps: [BinaryHeap<(i64, Reverse<u32>)>; 2] =
            [BinaryHeap::new(), BinaryHeap::new()];
        for v in (0..n).filter(|&v| side[v] == SEP) {
            for s in 0..2 {
                gain[s][v] = gain_of(side, v, idx8(s));
                heaps[s].push((gain[s][v], Reverse(idx32(v))));
            }
        }
        locked.fill(false);
        // (v, to, start of its pulled vertices)
        let mut moves: Vec<(u32, u8, usize)> = Vec::new();
        let mut pulled: Vec<u32> = Vec::new();
        let heaviest = |w: &[usize; 3]| w[0].max(w[1]);
        let mut best = key(heaviest(&w) > wmax, w[2], heaviest(&w));
        let mut best_len = 0;
        loop {
            // F2.
            let mut pick: Option<(i64, usize, usize)> = None; // (gain, to, v)
            for to in 0..2 {
                let other = 1 - to;
                let found = top(&mut heaps[to], |v, gv| {
                    !locked[v] && side[v] == SEP && gain[to][v] == gv
                });
                let Some((gv, v)) = found else { continue };
                let allowed = w[to] + g.vw[v] <= wmax || w[to] + g.vw[v] < w[other];
                if !allowed {
                    heaps[to].pop();
                    continue;
                }
                let better = match pick {
                    None => true,
                    Some((pg, pt, pv)) => {
                        gv > pg || (gv == pg && (w[to] < w[pt] || (w[to] == w[pt] && v < pv)))
                    }
                };
                if better {
                    pick = Some((gv, to, v));
                }
            }
            let Some((_, to, v)) = pick else {
                if heaps.iter().all(BinaryHeap::is_empty) {
                    break;
                }
                continue;
            };
            let other = idx8(1 - to);
            let start = pulled.len();
            side[v] = idx8(to);
            w[SEP as usize] -= g.vw[v];
            w[to] += g.vw[v];
            locked[v] = true;
            for (u, _) in g.nbrs(v) {
                if side[u] == other {
                    side[u] = SEP;
                    w[other as usize] -= g.vw[u];
                    w[SEP as usize] += g.vw[u];
                    pulled.push(idx32(u));
                }
            }
            moves.push((idx32(v), idx8(to), start));
            // The gains that changed: the separator vertices next to v or
            // to a pulled vertex, and the pulled ones.
            let mut touched: Vec<usize> = Vec::new();
            let vv = idx32(v);
            for &x in std::iter::once(&vv).chain(&pulled[start..]) {
                let x = x as usize;
                for y in std::iter::once(x).chain(g.nbrs(x).map(|(u, _)| u)) {
                    if side[y] == SEP && !mark[y] {
                        mark[y] = true;
                        touched.push(y);
                    }
                }
            }
            for &y in &touched {
                mark[y] = false;
                for s in 0..2 {
                    gain[s][y] = gain_of(side, y, idx8(s));
                    if !locked[y] {
                        heaps[s].push((gain[s][y], Reverse(idx32(y))));
                    }
                }
            }
            // F3.
            let k = key(heaviest(&w) > wmax, w[SEP as usize], heaviest(&w));
            if k < best {
                best = k;
                best_len = moves.len();
            } else if moves.len() - best_len > o.fm_stall {
                break;
            }
        }
        // F4.
        for &(v, to, start) in moves[best_len..].iter().rev() {
            let other = 1 - to;
            let end = pulled.len();
            for &u in &pulled[start..end] {
                side[u as usize] = other;
            }
            pulled.truncate(start);
            side[v as usize] = SEP;
        }
        debug_assert!(g.separates(side), "(N2): F′ keeps a separator");
        debug_assert_eq!(
            {
                let (_, w) = cut_and_weights(g, side);
                key(heaviest(&w) > wmax, w[2], heaviest(&w))
            },
            best,
            "(N4): incremental key of F′"
        );
        if best_len == 0 {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Amd;
    use proptest::prelude::*;

    /// xorshift64* (fixed seeds: the tests are deterministic).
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

    /// The `d`-dimensional `k × ⋯ × k` grid graph (5-/7-point stencil),
    /// with its diagonal, relabelled at random when `shuffle`.
    fn grid(d: u32, k: usize, shuffle: Option<u64>) -> Pattern {
        let n = k.pow(d);
        let mut label: Vec<usize> = (0..n).collect();
        if let Some(seed) = shuffle {
            let mut rng = Rng::new(seed);
            for i in (1..n).rev() {
                let j = rng.below(i + 1);
                label.swap(i, j);
            }
        }
        let mut e: Vec<(usize, usize)> = (0..n).map(|v| (v, v)).collect();
        for v in 0..n {
            let mut stride = 1;
            for _ in 0..d {
                if (v / stride) % k + 1 < k {
                    let (a, b) = (label[v], label[v + stride]);
                    e.push((a, b));
                    e.push((b, a));
                }
                stride *= k;
            }
        }
        pat(n, n, &e)
    }

    fn fill(s: &Pattern, p: &Perm) -> usize {
        s.cholesky_nnz(p).unwrap()
    }

    fn nd_fill(s: &Pattern, o: &NestedDissection) -> usize {
        fill(s, &o.order(s, OrderingTarget::Symmetric).unwrap())
    }

    fn amd_fill(s: &Pattern) -> usize {
        fill(
            s,
            &Amd::default().order(s, OrderingTarget::Symmetric).unwrap(),
        )
    }

    /// Pure dissection: no guard, small leaves (exercises the recursion).
    fn pure() -> NestedDissection {
        NestedDissection {
            amd_guard: false,
            leaf_size: 8,
            coarsen_to: 16,
            ..NestedDissection::default()
        }
    }

    #[test]
    fn errors_targets_and_empty() {
        let s = pat(2, 3, &[(0, 0), (1, 2)]);
        let nd = NestedDissection::default();
        assert!(nd.order(&s, OrderingTarget::Symmetric).is_err());
        assert_eq!(nd.order(&s, OrderingTarget::Columns).unwrap().len(), 3);
        assert!(
            nd.order(&Pattern::empty(0, 0), OrderingTarget::Symmetric)
                .unwrap()
                .is_empty()
        );
        assert_eq!(nd.name(), "nested-dissection");
        // Out-of-range knobs act as the nearest valid value.
        let odd = NestedDissection {
            leaf_size: 0,
            coarsen_to: 0,
            initial_tries: 0,
            separator_tries: 0,
            try_growth: 0,
            imbalance: -1.0,
            max_separator: f64::NAN,
            ..NestedDissection::default()
        };
        let g = grid(2, 9, Some(3));
        assert!(
            odd.order(&g, OrderingTarget::Symmetric)
                .unwrap()
                .check_invariants()
                .is_ok()
        );
    }

    /// A path of `n` vertices. Eliminating a vertex of a union of paths
    /// leaves a union of paths, so every column of `L` has at most two
    /// entries below the diagonal in any order: pure dissection fills at
    /// most `3n − 3` off the diagonal and more than the `n − 1` of the
    /// perfect order (its leaves meet the separators in their middle);
    /// with the guard (the default) the perfect order of AMD is kept.
    #[test]
    fn paths() {
        for n in [500_usize, 5000] {
            let mut e: Vec<(usize, usize)> = (0..n).map(|i| (i, i)).collect();
            for i in 1..n {
                e.push((i, i - 1));
                e.push((i - 1, i));
            }
            let s = pat(n, n, &e);
            assert_eq!(nd_fill(&s, &NestedDissection::default()), 2 * n - 1);
            let f = nd_fill(&s, &pure());
            assert!(f > 2 * n - 1 && f <= 3 * n - 2, "n = {n}: {f}");
        }
    }

    /// George (1973): nested dissection of the `k × k` grid fills
    /// `(31/4) n log₂ n + O(n)` entries, against `≈ k³` for the band
    /// order. With pure dissection (no AMD guard) our fill stays below
    /// `(31/4) n log₂ n` and below the band's on relabelled grids, and the
    /// default stays within 5 % of AMD.
    #[test]
    fn grids_2d_follow_george() {
        for k in [31_usize, 63] {
            let n = k * k;
            let s = grid(2, k, Some(k as u64));
            let band = fill(&grid(2, k, None), &Perm::identity(n));
            let george = 31.0 / 4.0 * count_f64(n) * count_f64(n).log2();
            let pure = nd_fill(
                &s,
                &NestedDissection {
                    amd_guard: false,
                    ..NestedDissection::default()
                },
            );
            assert!(
                pure < band && count_f64(pure) < george,
                "k {k}: nd {pure}, band {band}"
            );
            let nd = nd_fill(&s, &NestedDissection::default());
            assert!(count_f64(nd) <= 1.05 * count_f64(amd_fill(&s)), "k {k}");
        }
    }

    /// 3D grids, where minimum degree is known to lose to dissection
    /// (George & Liu 1981, ch. 8): our fill is below AMD's.
    #[test]
    fn grids_3d_beat_amd() {
        let s = grid(3, 20, Some(20));
        let amd = amd_fill(&s);
        let nd = nd_fill(&s, &NestedDissection::default());
        let pure = nd_fill(
            &s,
            &NestedDissection {
                amd_guard: false,
                ..NestedDissection::default()
            },
        );
        assert!(nd < amd && pure < amd, "amd {amd}, nd {nd}, pure {pure}");
    }

    /// End to end: the supernodal `LDLᵀ` analyzes, factorizes and solves
    /// the 7-point Laplacian of a 20³ grid (plus the identity) in the
    /// dissection order, with a residual as small as with AMD and less
    /// fill.
    #[test]
    fn kkt_solver_takes_the_order() {
        use crate::{CscMatrix, KktForm, KktSolver, Refinement, Regularization, SupernodalLdl};
        let s = grid(3, 20, Some(20));
        let n = s.n_cols();
        let mut t = Vec::new();
        for j in 0..n {
            for &i in s.col(j) {
                let i = i as usize;
                if i >= j {
                    let v = if i == j { 7.0 } else { -1.0 };
                    t.push((crate::Row::from_usize(i), crate::Col::from_usize(j), v));
                }
            }
        }
        let k = CscMatrix::from_triplets(n, n, &t).unwrap();
        let b: Vec<f64> = (0..n).map(|i| count_f64(i % 7) - 3.0).collect();
        let solver = SupernodalLdl::<f64>::default();
        let mut fills = Vec::new();
        for o in [
            &Amd::default() as &dyn Ordering,
            &NestedDissection::default(),
        ] {
            let sym = solver
                .analyze(&k.pattern(), KktForm::NormalEquations, o)
                .unwrap();
            let (num, _) = solver
                .factorize(&sym, &k, Regularization::default())
                .unwrap();
            let mut x = vec![0.0; n];
            let report = solver.solve_refined(&num, &k, &b, &mut x, Refinement::default());
            assert!(report.converged && report.residual <= 1e-12, "{}", o.name());
            fills.push(fill(&s, &o.order(&s, OrderingTarget::Symmetric).unwrap()));
        }
        assert!(fills[1] < fills[0], "{fills:?}");
    }

    /// The lists of a symmetric pattern as a unit-weight graph.
    fn graph_of(s: &Pattern) -> Graph {
        let lists = sym_adjacency(s);
        let n = s.n_cols();
        let all: Vec<u32> = (0..n).map(idx32).collect();
        Graph::induced(&lists, &all, &mut vec![NONE; n])
    }

    /// A random connected graph: a random tree plus `extra` random edges.
    fn connected(rng: &mut Rng, n: usize, extra: usize) -> Pattern {
        let mut e: Vec<(usize, usize)> = (0..n).map(|i| (i, i)).collect();
        let add = |a: usize, b: usize, e: &mut Vec<(usize, usize)>| {
            e.push((a, b));
            e.push((b, a));
        };
        for i in 1..n {
            let p = rng.below(i);
            add(i, p, &mut e);
        }
        for _ in 0..extra {
            let (a, b) = (rng.below(n), rng.below(n));
            if a != b {
                add(a, b, &mut e);
            }
        }
        pat(n, n, &e)
    }

    proptest! {
        /// (N1), (N5): a bijection, the same on a second call, for both
        /// targets, on random rectangular patterns with dense lines.
        #[test]
        fn orderings_are_permutations(m in 1_usize..60, n in 1_usize..60,
                                      e in prop::collection::vec((0_usize..60, 0_usize..60), 0..400),
                                      dense_line in 0_usize..3, small in any::<bool>()) {
            let mut e: Vec<(usize, usize)> = e.into_iter().map(|(i, j)| (i % m, j % n)).collect();
            if dense_line == 1 {
                e.extend((0..n).map(|j| (0, j)));
            } else if dense_line == 2 {
                e.extend((0..m).map(|i| (i, 0)));
            }
            let s = pat(m, n, &e);
            let sq = pat(n, n, &e.iter().map(|&(i, j)| (i % n, j)).collect::<Vec<_>>());
            let o = if small { pure() } else { NestedDissection::default() };
            let p = o.order(&s, OrderingTarget::Columns).unwrap();
            prop_assert_eq!(p.len(), n);
            prop_assert!(p.check_invariants().is_ok());
            let q = o.order(&sq, OrderingTarget::Symmetric).unwrap();
            prop_assert_eq!(q.len(), n);
            prop_assert!(q.check_invariants().is_ok());
            prop_assert_eq!(o.order(&sq, OrderingTarget::Symmetric).unwrap(), q);
        }

        /// (N2): Algorithm B returns a true separator with both sides
        /// nonempty, on random connected graphs, for several knobs.
        #[test]
        fn separators_separate(n in 2_usize..300, extra in 0_usize..600, seed in any::<u64>(),
                               coarsen_to in 2_usize..40, tries in 1_usize..4, imbalance in 0.0_f64..1.0) {
            let mut rng = Rng::new(seed);
            let s = connected(&mut rng, n, extra);
            let g = graph_of(&s);
            let o = NestedDissection { coarsen_to, separator_tries: tries, imbalance, ..NestedDissection::default() };
            if let Some(side) = separate(&g, &o) {
                prop_assert_eq!(side.len(), n);
                prop_assert!(g.separates(&side));
                prop_assert!(side.contains(&0) && side.contains(&1));
            }
        }

        /// Step B3: the cover of a cut separates, and is no larger than
        /// either boundary (each boundary alone is a cover).
        #[test]
        fn vertex_covers_are_small_separators(n in 2_usize..200, extra in 0_usize..400, seed in any::<u64>()) {
            let mut rng = Rng::new(seed);
            let g = graph_of(&connected(&mut rng, n, extra));
            let side0: Vec<u8> = (0..n).map(|_| u8::try_from(rng.below(2)).unwrap()).collect();
            let boundary = |s: u8| (0..n).filter(|&v| side0[v] == s && g.nbrs(v).any(|(u, _)| side0[u] != s)).count();
            let (b0, b1) = (boundary(0), boundary(1));
            let mut side = side0.clone();
            vertex_cover(&g, &mut side);
            prop_assert!(g.separates(&side));
            let sep = separator_size(&side);
            prop_assert!(sep <= b0.min(b1), "{} > min({}, {})", sep, b0, b1);
            // Only boundary vertices enter the separator.
            for v in 0..n {
                prop_assert!(side[v] == side0[v] || side[v] == SEP);
            }
        }

        /// (N3): contraction keeps a valid graph of the same weight.
        #[test]
        fn coarsening_keeps_a_graph(n in 2_usize..300, extra in 0_usize..600, seed in any::<u64>(), cap in 1_usize..8) {
            let mut rng = Rng::new(seed);
            let g = graph_of(&connected(&mut rng, n, extra));
            let (map, c) = g.coarsen(cap.max(2));
            prop_assert!(c.check_invariants().is_ok());
            prop_assert_eq!(c.total(), n);
            prop_assert!(map.iter().all(|&x| (x as usize) < c.n()));
            prop_assert!(c.vw.iter().all(|&w| w <= cap.max(2)));
        }
    }
}
