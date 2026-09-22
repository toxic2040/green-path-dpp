# Green-path DPP

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21778518.svg)](https://doi.org/10.5281/zenodo.21778518)

The L-ensemble matrix is dense. The computation is a path.

`green-path-dpp` contains exact rational algorithms for finite determinantal
point processes whose base L-ensemble matrix has the form

$$
B_{ij}=s_{\max(i,j)},\qquad s_0>s_1>\cdots>s_{n-1}>0.
$$

That small piece of structure is enough to avoid eigendecomposition and dense
matrix inversion. It gives a product formula for every principal minor, a
tridiagonal inverse, an exact fixed-cardinality sampler, and all one-point
marginals for the unconditioned L-ensemble.

The package also carries one concrete application: the Green kernel attached
to the Delannoy recurrence. Its even and odd indices form two disjoint
min-kernel paths.

## What is here

- exact principal-minor and cardinality weights for rational min kernels;
- an `O(nk)` arithmetic-operation setup for an exact size-`k` sample;
- prepared plans for drawing repeatedly without rebuilding that setup;
- exact unconditioned L-ensemble inclusion marginals in `O(n)` arithmetic
  operations;
- an exact varying-cardinality sampler for the Delannoy Green-path
  L-ensemble;
- rational certificates for Delannoy values and intervals;
- an audited two-node Green-kernel update;
- a separate coefficient-cone certifier for one Delannoy four-corner
  comparison at a time.

The operation counts above are not bit-complexity claims. Exact numerators and
denominators grow with the problem, and that growth eventually governs wall
clock time.

## Install

Python 3.10 or newer is required. The package has no runtime dependencies
outside the standard library.

```bash
python -m pip install .
```

Floating-point inputs are rejected. Use integers, `fractions.Fraction`, or
rational strings such as `"7/3"`.

## A prepared fixed-size sampler

```python
import random
from fractions import Fraction

from green_path_dpp import (
    min_kernel_inclusion_probabilities,
    prepare_min_kernel_k_dpp,
    sample_prepared_min_kernel_k_dpp,
)

tails = (Fraction(7), Fraction(3), Fraction(1), Fraction(1, 4))
plan = prepare_min_kernel_k_dpp(tails, k=2)

first = sample_prepared_min_kernel_k_dpp(plan, random.Random(7))
second = sample_prepared_min_kernel_k_dpp(plan, random.Random(8))

print(first.subset, first.probability)
print(second.subset, second.probability)
print(min_kernel_inclusion_probabilities(tails, y=Fraction(3, 2)))
```

`plan.partition` is the exact normalizer for the size-`k` law. Each draw
reports its selected subset, determinant weight, normalizer, and probability
as `Fraction` values.

Preparing costs `O(nk)` exact rational operations and stores `O(nk)` values.
Once prepared, a draw scans the path once. The one-shot function
`sample_min_kernel_k_dpp` simply prepares and draws.

## The Delannoy path

For the Delannoy specialization, put `t = 2x + 1` and `y = t**2 - 1`. The
package uses the exact identity

$$
\det(I+yB_n)=T(x,n)^2.
$$

The fixed-cardinality law is independent of the choice of positive `y`: after
conditioning on `|S|=k`, the common factor `y**k` cancels.

```python
import random
from fractions import Fraction

from green_path_dpp import (
    certify_delannoy,
    prepare_path_k_dpp,
    sample_prepared_path_k_dpp,
)

certificate = certify_delannoy(Fraction(1, 2), 12)
plan = prepare_path_k_dpp(n=20, k=5)
sample = sample_prepared_path_k_dpp(plan, random.Random(7))

print(certificate.value)
print(sample.subset, sample.probability)
```

The command line emits JSON records:

```bash
green-path-dpp certify --x 1/2 --n 12
green-path-dpp sample-k --n 20 --k 5 --seed 7
green-path-dpp marginals --x 1/2 --n 20
delannoy-cone certify --a 6 --b 2 --c 4 --d 3
```

## What “exact” means

Every quantity that decides a result is an integer or a `Fraction`. Random
choices use uniform integer draws and rational hazards; no probability is
rounded to a float. Exactness still rests on ordinary software assumptions:
the Python runtime must behave correctly, and a supplied random-number source
must implement uniform `randrange` draws.

For reproducible examples, pass `random.Random(seed)`. With no source supplied,
the samplers use `random.SystemRandom`. This package makes no cryptographic
security claim.

## Verification

Install the verification extra and run the one authoritative source-tree
entry point:

```bash
python -m pip install -e '.[verify]'
python verify_all.py
```

The runner checks `RELEASE_MANIFEST.json`, runs all 39 unit-test methods and
both independent replay programs, then enforces Ruff lint and formatting. It
has no quick or skip mode and exits nonzero on the first missing tool, timeout,
or failed component.

The tests compare the path formulas with exact subset enumeration, explicit
matrix determinants and inverses, recurrence evaluations, sampler branch
probabilities, and deliberately damaged certificates. These are finite
implementation gates. The all-size statements come from the displayed
algebra, not from rounding a tested range into a theorem.

The derivation is in [docs/algorithm-note.md](docs/algorithm-note.md). The exact
claim ledger is in [docs/CLAIM_BOUNDARY.md](docs/CLAIM_BOUNDARY.md).

To rebuild the seven-page algorithm note, install Pandoc and LuaLaTeX, then
run:

```bash
./scripts/build_algorithm_note_pdf.sh
```

The PDF is written to `build/algorithm-note.pdf`. Pass another path as the
first argument if needed. The script fixes the source epoch and TeX date
controls so repeated builds are byte-identical.

## Archive and citation

Version 0.1.0 is archived at
[doi:10.5281/zenodo.21778518](https://doi.org/10.5281/zenodo.21778518).
Machine-readable citation metadata is in [CITATION.cff](CITATION.cff).

The other records in the same four-paper program:

- *Strict total positivity of a real Delannoy multiplication table: the sharp half-line threshold*, [doi:10.5281/zenodo.21778524](https://doi.org/10.5281/zenodo.21778524)
- *Odd cycles, sech spectra, and a square-tail inequality*, [doi:10.5281/zenodo.21853982](https://doi.org/10.5281/zenodo.21853982)
- *The sharp constant in the shift-wall bridge for odd-cycle polynomials*, [doi:10.5281/zenodo.21866366](https://doi.org/10.5281/zenodo.21866366)

## License

The code is MIT licensed. The documentation and verification records are
licensed under CC BY 4.0; see `LICENSE-CC-BY-4.0`.
