# Exact determinantal sampling on a grounded path

*Algorithms and verification for `green-path-dpp` 0.1.0*

J. Councilman · [ORCID 0009-0003-6265-5168](https://orcid.org/0009-0003-6265-5168) · 3 August 2026

[doi:10.5281/zenodo.21778518](https://doi.org/10.5281/zenodo.21778518)

> **Abstract.** A dense Green matrix on a grounded path has local
> adjacent-difference structure. This note derives exact rational algorithms
> for its principal minors, fixed-cardinality sampling, and unconditioned
> L-ensemble inclusion marginals, then records a Delannoy specialization and the
> implementation-verification boundary.
>
> **Keywords.** Determinantal point processes; exact arithmetic; Green
> kernels; grounded paths; Delannoy polynomials.
>
> Documentation is licensed under [CC BY 4.0](../LICENSE-CC-BY-4.0).

## Summary

Generic exact DPP sampling can require dense linear algebra. Here the base
Green matrix has path structure:

$$
B_{ij}=s_{\max(i,j)},\qquad s_0>s_1>\cdots>s_{n-1}>0.
$$

Its entries fill a dense matrix, but its differences live on a line. Two facts
expose that line:

1. every principal minor factors into adjacent tail differences; and
2. the inverse of `B` is tridiagonal.

The first fact gives an $O(nk)$ dynamic program and an exact backward sampler
for the size-`k` DPP. The second gives all unconditioned L-ensemble inclusion
marginals with two continuant recurrences. A Delannoy Green kernel splits into
two such paths, one on the even indices and one on the odd indices.

All complexity statements in this note count exact arithmetic operations.
They do not treat arbitrarily large integers or rationals as constant-size
machine words.

## 1. The min-kernel factorization

Let the ground set be `0, 1, ..., n-1`, and let

$$
B_{ij}=s_{\max(i,j)}
$$

for a strictly decreasing positive rational sequence $s$. Take a subset

$$
S=\{i_1<i_2<\cdots<i_k\}.
$$

Inside its principal submatrix, write $t_r=s_{i_r}$. Subtract row $r+1$ from
row $r$, starting at the top. The matrix becomes lower triangular, with
diagonal

$$
t_1-t_2,\ t_2-t_3,\ \ldots,\ t_{k-1}-t_k,\ t_k.
$$

Therefore

$$
\boxed{
\det B_S=s_{i_k}\prod_{r=1}^{k-1}(s_{i_r}-s_{i_{r+1}})
}
$$

with the empty minor equal to $1$. Strict decrease and positivity make every
factor positive. This is the entire fixed-cardinality weight; no determinant
has to be evaluated during sampling.

There is a second useful factorization. Define

$$
\delta_i=s_i-s_{i+1}\quad(0\le i<n-1),\qquad
\delta_{n-1}=s_{n-1}.
$$

If $R$ is the upper-triangular matrix with $R_{i,r}=1$ when $r\ge i$, then

$$
B=R\,\operatorname{diag}(\delta_0,\ldots,\delta_{n-1})R^\mathsf{T}.
$$

Since $R^{-1}$ is the first-difference operator, $Q=B^{-1}$ is tridiagonal.
Put

$$
c_i=\frac{1}{s_i-s_{i+1}}\quad(0\le i<n-1),\qquad
g=\frac{1}{s_{n-1}}.
$$

Then the off-diagonal entries are $Q_{i,i+1}=-c_i$. For $n\ge2$, the diagonal is

$$
Q_{00}=c_0,\qquad
Q_{ii}=c_{i-1}+c_i\ (1\le i<n-1),\qquad
Q_{n-1,n-1}=c_{n-2}+g.
$$

For a one-point ground set, the single diagonal entry is $1/s_0$.

The dense matrix and the path Laplacian are two views of the same object. The
algorithms use whichever view leaves the least work.

## 2. Cardinality weights in $O(nk)$ operations

Let $h_{i,r}$ be the sum of the difference products for all $r$-element subsets
whose last index is $i$, leaving off the final factor $s_i$. Thus

$$
h_{i,1}=1
$$

and, for $r\ge2$,

$$
h_{i,r}=\sum_{j<i}h_{j,r-1}(s_j-s_i).
$$

The $r$th elementary symmetric sum of the eigenvalues of $B$—equivalently,
the sum of all $r$ by $r$ principal minors—is

$$
e_r(B)=\sum_i h_{i,r}s_i.
$$

A direct evaluation of the recurrence would revisit every predecessor. Two
prefix sums remove that extra loop:

$$
H_r(i)=\sum_{j<i}h_{j,r},\qquad
G_r(i)=\sum_{j<i}s_jh_{j,r}.
$$

Then

$$
h_{i,r}=G_{r-1}(i)-s_iH_{r-1}(i).
$$

One pass over $i=0,\ldots,n-1$, retaining columns through $k$, costs $O(nk)$
exact rational operations and $O(nk)$ storage. The resulting row table is both
a normalizer computation and a sampling plan.

For the DPP with L-ensemble matrix $yB$,

$$
\Pr(S)=\frac{y^{|S|}\det B_S}{\det(I+yB)}.
$$

Conditioning on $|S|=k$ cancels $y^k$ for every positive activity $y$. The
fixed-size normalizer is simply $e_k(B)$.

## 3. Exact backward sampling

The dynamic-programming table supplies exact conditional weights.

First choose the last index $i$ with weight

$$
h_{i,k}s_i.
$$

If the current index is $i$ and $r$ points remain in the partial chain, choose
its predecessor $j<i$ with weight

$$
h_{j,r-1}(s_j-s_i).
$$

The denominator of that conditional choice is exactly $h_{i,r}$. Repeating the
step reconstructs the subset from right to left. Multiplying the branch
probabilities telescopes to

$$
\frac{s_{i_k}\prod_{r=1}^{k-1}(s_{i_r}-s_{i_{r+1}})}{e_k(B)},
$$

which is the required size-`k` DPP law.

The implementation performs a rational categorical choice as a sequence of
uniform integer draws. It never converts a probability to floating point and
never forms a common denominator across the whole category.

### Prepare once, draw many

`prepare_min_kernel_k_dpp` stores the table and $e_k(B)$ in an immutable plan.
`sample_prepared_min_kernel_k_dpp` reuses it. The preparation costs $O(nk)$
operations. Indices considered during one backward draw occupy disjoint
segments of the path, so a draw takes $O(n+k)$ elementary steps, which is
$O(n)$ because $k\le n$.

The one-shot sampler builds the same plan internally. Preparation is worth
separating when several draws use the same tails and cardinality.

## 4. Every unconditioned L-ensemble marginal from the tridiagonal inverse

For the L-ensemble $yB$, the marginal kernel is

$$
K=yB(I+yB)^{-1}.
$$

With $Q=B^{-1}$,

$$
K=y(Q+yI)^{-1}.
$$

Only the diagonal of this inverse is needed. Set $A=Q+yI$, and write its
off-diagonal magnitudes as $c_i$. Define leading continuants by

$$
\theta_0=1,\qquad \theta_1=A_{00},
$$

$$
\theta_{r+1}=A_{rr}\theta_r-c_{r-1}^2\theta_{r-1}.
$$

Define trailing continuants by

$$
\psi_n=1,\qquad \psi_{n-1}=A_{n-1,n-1},
$$

$$
\psi_r=A_{rr}\psi_{r+1}-c_r^2\psi_{r+2}.
$$

The diagonal inverse formula is

$$
(A^{-1})_{ii}=\frac{\theta_i\psi_{i+1}}{\theta_n},
$$

so the exact inclusion probability is

$$
\boxed{\Pr(i\in S)=y\frac{\theta_i\psi_{i+1}}{\theta_n}.}
$$

The forward and backward passes cost $O(n)$ arithmetic operations and retain
$O(n)$ values. Exact operand growth still matters; this is not a linear
bit-complexity or wall-clock claim.

## 5. The Delannoy specialization

For nonnegative rational $x$, let

$$
T(x,0)=1,\qquad T(x,1)=t=2x+1,
$$

$$
(n+1)T(x,n+1)=tT(x,n)+nT(x,n-1).
$$

For a fixed positive dimension $n$, define tails by

$$
s_{n-1}^{(n)}=\frac1n.
$$

When $n\ge2$, the other seed is

$$
s_{n-2}^{(n)}=\frac{1}{n(n-1)}.
$$

The remaining entries satisfy

$$
s_j^{(n)}=\frac{1}{(j+1)(j+2)}+s_{j+2}^{(n)},
\qquad 0\le j\le n-3.
$$

The corresponding Green matrix has entries

$$
(B_n)_{ij}=
\begin{cases}
s_{\max(i,j)}^{(n)}, & i\equiv j\pmod 2,\\
0, & i\not\equiv j\pmod 2.
\end{cases}
$$

Even and odd indices therefore form two disjoint min-kernel blocks. The
unconditioned L-ensemble factors across them; conditioning on total size
couples their cardinalities. Their inverse conductances are integers:

$$
c_j=(j+1)(j+2)
$$

between nodes $j$ and $j+2$. Across both blocks,

$$
\det(B_n^{-1})=(n!)^2.
$$

With

$$
y=t^2-1,
$$

the Green-resolvent construction gives the scoped identity

$$
\boxed{\det(I+yB_n)=T(x,n)^2.}
$$

The package checks this identity against the defining three-term recurrence
and against exact determinant routes. It does not infer a wider Delannoy
theorem from those finite checks.

### Fixed cardinality on two paths

Let $e_r^+$ and $e_r^-$ be the cardinality weights for the even and odd
blocks. For total size $k$, the weight of assigning $r$ points to the even
block is

$$
e_r^+e_{k-r}^-.
$$

The sampler first chooses that allocation, then runs the one-path backward
sampler in each block. `prepare_path_k_dpp` stores both tables and the
allocation weights. It costs $O(nk)$ exact operations; each later draw scans
the two paths once.

The varying-cardinality sampler uses a separate one-pass endpoint recurrence
for each parity block. It reports the exact mass and probability of the subset
it returns.

### Evaluation and network audit

`certify_delannoy` evaluates rational $T(x,n)$ by a two-step ratio recurrence,
records every ratio and rational enclosure, and compares the final value with
the defining recurrence. `certified_delannoy_interval` evaluates rational
endpoints to enclose `T(x,n)` on a nonnegative rational interval.

The network module grows the two parity blocks by a signed pair of rank-one
updates. At every two-node step it checks:

- agreement with a directly rebuilt Green matrix;
- preservation of old pairwise effective resistances;
- the two opposite ground-resistance shifts;
- direct recomputation of both resolvent remainders; and
- the complement identity `q_plus + (1+y) q_minus = n`.

This audit belongs to the Delannoy application. It is not part of the generic
min-kernel API and is not a general network-reduction theorem.

## 6. The four-corner cone certifier

The companion command `delannoy-cone` handles a separate question. For one
integer quadruple satisfying

$$
ab=cd,\qquad a>c\ge d>b\ge1,
$$

it studies

$$
T(x,a)T(x,b)>T(x,c)T(x,d),\qquad x\ge\frac12.
$$

The default linear route sets $v=2x-1$, clears factorials, and constructs an
integer polynomial

$$
D(v)=a!b!c!d!\,[T(x,a)T(x,b)-T(x,c)T(x,d)].
$$

If every coefficient of $D$ is nonnegative and its constant term is positive,
then $D(v)>0$ for every $v\ge0$. That finite coefficient list is a certificate
for the supplied quadruple on the whole half-line.

The squared route reaches the same comparison through
$Z_n(y)=\det(I+yB_n)$ and the shift $y=3+w$. It is retained as a cross-check,
but its polynomial has twice the degree.

The outcome words are literal:

- `CERTIFIED`: coefficientwise nonnegative, with positive constant term;
- `CERTIFIED_STURM`: the coefficient cone failed, but an exact Sturm count
  proved that the polynomial has no positive root;
- `REFUTED`: an explicit rational point with nonpositive value was found;
- `INCONCLUSIVE_CONE`: this route did not decide the comparison.

A negative coefficient does not refute a positive polynomial. The optional
Sturm escalation can certify some such cases, and it can also remain
inconclusive. A finite sweep certifies only the quadruples enumerated by that
sweep.

The SHA-256 digest in a cone record identifies the exact integer coefficient
list. Use `--coefficients` when the list itself should travel with the record.
The reported margin is the minimum coefficient ratio between the two positive
sides; it measures slack in this coefficient cone, not geometric distance to
all possible proofs.

## 7. Cost and storage

| Operation | Arithmetic operations | Stored values | Scope |
| --- | ---: | ---: | --- |
| one principal-minor weight | $O(k)$ | $O(k)$ | one min kernel |
| cardinality weights through $k$ | $O(nk)$ | $O(nk)$ | one min kernel |
| prepare a size-$k$ sampler | $O(nk)$ | $O(nk)$ | one or two paths |
| draw from a prepared plan | $O(n+k)$ | $O(k)$ temporary | one or two paths |
| all unconditioned L-ensemble inclusion marginals | $O(n)$ | $O(n)$ | one min kernel; two passes |
| varying-size Delannoy draw | $O(n)$ | $O(n)$ | two parity paths |

These counts expose the structural saving over generic dense linear algebra.
They say nothing about an asymptotically optimal bit implementation. Fractions
can become large, and Python big-integer costs are visible at larger `n`.

## 8. Verification boundary

The unit tests and replay scripts use exact arithmetic to compare separately
implemented descriptions of the same objects: principal-minor enumeration,
explicit determinants and inverses, Newton identities, determinant interpolation,
closed Delannoy sums, recurrence evaluation, sampler branch probabilities,
and targeted mutations.

Those checks test the implementation on finite domains. They are not the
reason the factorization or dynamic program holds for all `n`; the derivations
above are. Conversely, a correct derivation is not enough to certify a Python
implementation. Both layers are kept visible.

The concise ledger in [CLAIM_BOUNDARY.md](CLAIM_BOUNDARY.md) states what this
release does and does not claim.

## 9. Prior work

This is a structural specialization of established DPP and tridiagonal-matrix
machinery, not a claim to have invented exact DPP sampling.

- Alex Kulesza and Ben Taskar, *Determinantal Point Processes for Machine
  Learning*, Foundations and Trends in Machine Learning 5(2–3), 2012,
  [doi:10.1561/2200000044](https://doi.org/10.1561/2200000044).
- Claire Launay, Bruno Galerne, and Agnès Desolneux, *Exact sampling of
  determinantal point processes without eigendecomposition*, Journal of
  Applied Probability 57(4), 2020,
  [doi:10.1017/jpr.2020.56](https://doi.org/10.1017/jpr.2020.56).
- Jack Poulson, *High-performance sampling of generic Determinantal Point
  Processes*, 2019, [arXiv:1905.00165](https://arxiv.org/abs/1905.00165),
  published as [doi:10.1098/rsta.2019.0059](https://doi.org/10.1098/rsta.2019.0059).
- Alexei Borodin, *Loop-free Markov chains as determinantal point processes*,
  Annales de l'Institut Henri Poincaré, Probabilités et Statistiques 44(1),
  2008, [doi:10.1214/07-AIHP115](https://doi.org/10.1214/07-AIHP115).
- J. W. Lewis, *Inversion of Tridiagonal Matrices*, Numerische Mathematik 38,
  1982, pp. 333–345,
  [doi:10.1007/BF01396436](https://doi.org/10.1007/BF01396436).
- Gérard Meurant, *A Review on the Inverse of Symmetric Tridiagonal and Block
  Tridiagonal Matrices*, SIAM Journal on Matrix Analysis and Applications
  13(3), 1992, [doi:10.1137/0613045](https://doi.org/10.1137/0613045).

The references above are orientation, not a complete history of Green
matrices, continuants, or determinantal processes.
