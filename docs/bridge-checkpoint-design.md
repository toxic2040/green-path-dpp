# Exact checkpoint design from a two-boundary Green kernel

## Status

This is an unreleased application candidate. The Brownian-bridge covariance,
fixed-cardinality DPPs, and Pólya urns are classical objects. The contribution
under evaluation is their exact path specialization: a gap-product law, direct
samplers, closed regular-grid marginals, and an auditable checkpoint-design API.

## The kernel and its minors

Fix rational candidate times

\[
0<t_1<\cdots<t_n<T
\]

and put

\[
G_{ij}=\min(t_i,t_j)-\frac{t_it_j}{T}.
\]

This is the covariance of a Brownian bridge pinned at both endpoints. Its
inverse is the Dirichlet path precision matrix: if
\(d_0=t_1\), \(d_i=t_{i+1}-t_i\), and \(d_n=T-t_n\), then

\[
Q_{ii}=d_{i-1}^{-1}+d_i^{-1},\qquad
Q_{i,i+1}=-d_i^{-1},\qquad Q=G^{-1}.
\]

For a selected set \(S=\{i_1<\cdots<i_k\}\), include the two boundary
points and write its gaps as

\[
g_0=t_{i_1},\quad
g_r=t_{i_{r+1}}-t_{i_r},\quad
g_k=T-t_{i_k}.
\]

The empty set has the single gap \(T\). Direct elimination gives

\[
\boxed{\det G_S=\frac1T\prod_{r=0}^{k}g_r.}
\]

Every factor is positive. Hence \(G\) is positive definite and, for \(y>0\),
defines the L-ensemble \(yG\). Conditioning on cardinality \(k\) cancels the
common factor \(y^k\).

## An exact dynamic program on an arbitrary grid

Let \(a_{i,r}\) be the total product of the first \(r\) gaps over all
length-\(r\) chains ending at candidate \(i\). Then

\[
a_{i,1}=t_i,
\qquad
a_{i,r}=\sum_{j<i}a_{j,r-1}(t_i-t_j).
\]

Two prefix sums make each cell constant-work:

\[
a_{i,r}=t_i\sum_{j<i}a_{j,r-1}
        -\sum_{j<i}t_ja_{j,r-1}.
\]

The fixed-size normalizer is

\[
z_k=\frac1T\sum_i a_{i,k}(T-t_i).
\]

This prepares a sampler in \(O(nk)\) exact rational operations. Choose the
last checkpoint with weight \(a_{i,k}(T-t_i)/T\), then choose each predecessor
\(j<i\) with weight \(a_{j,r-1}(t_i-t_j)\). The backward scan considers each
candidate at most once.

All fixed-budget inclusion probabilities follow from a second, suffix pass.
Put

\[
b_{i,0}=\frac{T-t_i}{T},
\qquad
b_{i,s}=\sum_{j>i}(t_j-t_i)b_{j,s-1}.
\]

Then

\[
\boxed{
\Pr(i\in S\mid |S|=k)
=\frac1{z_k}\sum_{r=1}^{k}a_{i,r}b_{i,k-r}.
}
\]

The same two-aggregate trick computes the suffix table, so all \(n\)
probabilities cost \(O(nk)\) exact operations rather than \(n\) dense
determinants.

## The regular grid collapses to a Pólya urn

Now take candidates \(1,\ldots,n\) and \(T=n+1\). Each selected set is in
bijection with \(k+1\) positive integer gaps whose sum is \(n+1\). Let

\[
h_r=g_r-1,\qquad N=n-k,\qquad m=k+1.
\]

Then \(h_r\ge0\), \(\sum h_r=N\), and the DPP assigns mass proportional to
\(\prod_r(h_r+1)\). This is exactly the symmetric Dirichlet--multinomial law

\[
(h_0,\ldots,h_k)\sim\operatorname{DM}(N;2,\ldots,2).
\]

Its normalizer follows from \([z^N](1-z)^{-2m}\):

\[
\sum_{h_0+\cdots+h_k=N}\prod_r(h_r+1)
=\binom{n+k+1}{n-k},
\]

so

\[
e_k(G)=\frac1{n+1}\binom{n+k+1}{n-k},
\qquad
\Pr(S)=\frac{\prod_r g_r}{\binom{n+k+1}{n-k}}.
\]

An exact draw needs no dynamic-program table:

1. initialize \(k+1\) urn colors with two balls of each color;
2. make \(n-k\) uniform integer draws, returning the selected ball and adding
   one ball of the same color;
3. add one to every color count and cumulatively sum the first \(k\) gaps.

The implementation stores the urn explicitly. A draw makes exactly \(n-k\)
uniform-integer calls and uses \(O(n+k)\) urn-list operations and storage; the
random-number generator's bit cost is outside this operation count.

For integers \(s\ge a\ge1\), define

\[
A(a,s)=\binom{s+a-1}{s-a},
\]

and set it to zero outside that domain. Splitting the gaps at checkpoint
\(i\) gives the closed marginal

\[
\Pr(i\in S)=
\frac{
\sum_{r=1}^{k}A(r,i)A(k+1-r,n+1-i)
}{\binom{n+k+1}{n-k}}.
\]

Uniform size-\(k\) selection corresponds to the same composition law with
Dirichlet--multinomial parameter one. Every gap has mean
\((n+1)/(k+1)\). With \(m=k+1\) and \(N=n-k\), the exact variance reduction is

\[
\operatorname{Var}_{\rm uniform}(g_r)
-\operatorname{Var}_{\rm bridge}(g_r)
=\frac{N(m-1)(N-1)}{m(m+1)(2m+1)}.
\]

It is strict only when \(k>0\) and \(n-k>1\). This is a one-gap variance
statement, not a claim that the DPP dominates uniform selection for every
dispersion loss.

## Application boundary

The intended use is a fixed-budget randomized design along a bounded route or
time interval whose endpoints are already observed: inspection stops, sensor
locations, audit checkpoints, or interpolation landmarks. Exact singleton
probabilities make the design auditable and permit Horvitz--Thompson point
estimates when \(k>0\). Variance estimation additionally needs pairwise
inclusion probabilities, which this API does not yet expose.

The kernel encodes a Brownian-bridge prior. A domain with a different
correlation model needs a different kernel; temporal order alone does not make
this choice physically correct. On a regular grid, balanced gaps maximize the
determinant, so deterministic balanced placement remains the MAP control. The
DPP is useful when randomized coverage and exact exposure probabilities are
part of the contract.

## Prior-art boundary

- General DPP and k-DPP machinery is reviewed by Kulesza and Taskar,
  [*Determinantal Point Processes for Machine Learning*](https://doi.org/10.1561/2200000044).
- Determinantal sampling designs and inclusion-probability estimators are
  established by Loonis and Mary,
  [*Determinantal Sampling Designs*](https://arxiv.org/abs/1510.06618).
- Triangular Gauss--Markov kernels and their Brownian time/space transforms are
  treated by Dette, Pepelyshev, and Zhigljavsky,
  [*Optimal designs in regression with correlated errors*](https://pmc.ncbi.nlm.nih.gov/articles/PMC4914140/).
- Equal spacing is already optimal for a Brownian-bridge interpolation error
  criterion; see Santin,
  [*A note on optimal sampling for Brownian-bridge interpolation*](https://arxiv.org/abs/2210.15959).
- Determinantal root sets of random forests are classical. Avena and
  Gaudillière's ungrounded forest law is related but is not the two-boundary
  checkpoint law here; see
  [*Random forests, Markov matrix spectra and well distributed points*](https://arxiv.org/abs/1310.1723).

Targeted searches through 11 August 2026 did not locate the exact
Brownian-bridge k-DPP/Dirichlet--multinomial correspondence. That is a bounded
search result, not proof of novelty. No claim is made that this is a new Green
kernel, a new definition of a DPP, the first exact fixed-root forest sampler,
or a new deterministic spacing optimum.
