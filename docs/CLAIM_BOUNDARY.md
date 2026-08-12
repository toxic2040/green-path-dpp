# Claim boundary

Exact here has a narrow meaning, and we keep it narrow.

## Algebraic statements

The following statements are derived for every finite strictly decreasing
positive rational tail sequence `s_0 > ... > s_(n-1) > 0`:

- `B[i,j] = s[max(i,j)]` is positive definite;
- each principal minor has the displayed adjacent-difference product;
- `B^-1` is the stated tridiagonal grounded-path Laplacian;
- the cardinality recurrence computes `e_0(B), ..., e_k(B)` in `O(nk)` exact
  arithmetic operations;
- the backward branch probabilities multiply to the fixed-cardinality DPP
  law;
- preparing once and drawing repeatedly does not change that law; and
- the two-continuant formula returns every one-point marginal in `O(n)` exact
  arithmetic operations.

These are mathematical derivations in ordinary algebra. Most have not been
formalized in a proof assistant; the exceptions, as of 2026-08-03, are recorded
here so this boundary does not read stronger than it is.

A separate local Lean 4 development (`repos/DelannoyTP2`, local-only, no remote)
formalizes part of the algebraic spine above, with zero `sorry`:

- the principal-minor statement — *each principal minor has the displayed
  adjacent-difference product* — is proved **in the stated generality**, over an
  arbitrary strictly decreasing positive tail sequence
  (`Green.minKernel_principal_minor`, `Green.minKernel_principal_minor_pos`);
- positive definiteness and the tridiagonal grounded-path inverse are proved
  **only at the Delannoy specialization**, not for a general tail sequence
  (`Green.matrixA_posDef`, `Green.matrixA_mul_matrixG`,
  `Green.matrixB_eq_matrixG`);
- the cardinality recurrence, the backward branch probabilities, the
  prepare-once invariance, and the two-continuant marginal formula are **not
  formalized**.

Nothing above changes what this repository's own test suite and verification
scripts establish, which is stated in the next section.

## Implementation statements

The test suite and verification scripts compare the implementation with exact
alternative calculations on finite domains. The gates include subset
enumeration, explicit matrix inversion and determinants, independent
cardinality identities, recurrence evaluations, exact sampler decision paths,
and mutation rejection.

A passing finite gate supports the implementation. It is not reported as an
all-size computational census. A failed gate blocks a release; it does not by
itself refute the algebra until the source of the mismatch is located.

## Two-boundary checkpoint scope

For rational points `0 < t_1 < ... < t_n < T`, the Brownian-bridge matrix

`G[i,j] = min(t_i,t_j) - t_i*t_j/T`

is positive definite and has the principal-minor gap product stated in
`bridge-checkpoint-design.md`. That identity gives:

- an `O(nk)` exact-arithmetic preparation and backward sampler on an arbitrary
  ordered rational grid;
- every fixed-budget singleton inclusion probability in `O(nk)` exact
  arithmetic operations;
- on the regular grid, the exact symmetric Dirichlet--multinomial gap law with
  parameter two;
- a direct `O(n+k)` integer Pólya-urn draw, a binomial normalizer, and closed
  singleton marginals; and
- the stated one-gap variance reduction against a uniform size-`k` subset,
  strict only when `k > 0` and `n-k > 1`.

These are ordinary algebraic derivations. They have not been formalized in a
proof assistant. The independent replay verifies finite rational grids,
complete small Pólya decision trees, and targeted mutations; those finite
gates support the implementation rather than replacing the derivation.

The Brownian-bridge kernel, k-DPPs, Pólya urns, determinant-based experimental
design, and balanced-grid optimum are established prior art. Targeted searches
did not locate their exact composition used here, but that is not a novelty
proof. The application assumes that a Brownian-bridge prior is appropriate for
the bounded route or interval.

## Delannoy scope

For the particular tails returned by `green_tails(n)`, the package uses these
application-specific facts:

- the Green matrix splits into even and odd min-kernel blocks;
- the block inverses have integer path conductances;
- `det(B_n^-1) = (n!)^2`;
- with `t=2x+1` and `y=t^2-1`, `det(I+yB_n)=T(x,n)^2`;
- conditioning the L-ensemble on a fixed positive cardinality removes the
  activity parameter; and
- the signed two-node update preserves the audited complement identity and
  matches direct Green-kernel reconstruction.

These statements concern this Delannoy kernel. They are not asserted for an
arbitrary recurrence, arbitrary Green matrix, or arbitrary signed network.

## Cone-certificate scope

A `CERTIFIED` result proves the requested four-corner comparison for the one
quadruple in the record and for every `x>=1/2`, because its exact coefficient
list is nonnegative with a positive constant term.

A `CERTIFIED_STURM` result proves the same scoped comparison by an exact root
count after the coefficient cone was insufficient.

A `REFUTED` result carries a rational witness point where the comparison is
nonpositive.

`INCONCLUSIVE_CONE` means exactly that: the attempted certificate did not
decide the comparison. A negative coefficient alone is not a counterexample.

Neither one certificate nor a finite sweep is a universal theorem over all
ordered equal-product quadruples.

## Complexity scope

`O(n)`, `O(nk)`, and related bounds count arithmetic operations. They do not
assume that exact integers and rationals fit in a fixed machine word. Operand
growth can make wall time superlinear even when the recurrence has a linear
operation count.

No claim is made here that these algorithms are asymptotically optimal, faster
than every generic DPP method, or preferable when approximate floating-point
answers are acceptable.

## Randomness scope

Sampling probabilities are represented exactly, and each categorical decision
uses rational hazards backed by integer `randrange` calls. Correct sampling
assumes those integer draws are uniform.

Seeded `random.Random` examples are for repeatability. The default
`SystemRandom` source uses operating-system randomness. This release has not
received a cryptographic security audit and makes no cryptographic claim.

## Not claimed

This release does not claim:

- a new general definition of a DPP;
- a new Brownian-bridge or Green kernel;
- the first exact fixed-cardinality forest-root sampler;
- a universal eigendecomposition-free method for arbitrary dense kernels;
- a universal Delannoy equal-product theorem;
- formal verification of the Python runtime or source;
- fixed-width or constant-time exact arithmetic;
- benchmark records not reproduced in the release record; or
- correctness outside the validated input domains.

The useful claim is smaller: on a grounded path, the dense determinant has a
local product structure, and that structure is enough to sample and
marginalize exactly.
