# Verification

The tests and the replay programs do different jobs.

The unit suite checks the public API, exact sampler laws on small state spaces,
prepared-plan reuse, tridiagonal inverses, exact marginals, domain guards, and
the Delannoy identities. The replay programs rebuild the same quantities by
separate routes: explicit inversion of `I - K^2`, principal-minor enumeration,
determinant interpolation, the defining three-term recurrence, independent
Taylor shifts, and targeted mutations.

Run the complete set from the repository root:

```console
PYTHONPATH=src python3.14t -m unittest discover -s tests -v
PYTHONPATH=src python3.14t verification/verify_fixed_cardinality.py
PYTHONPATH=src python3.14t verification/verify_cone.py
ruff check .
ruff format --check .
```

Reference run, 2026-08-03, `python3.14t`, one worker:

- 38 of 38 unit-test methods passed.
- The fixed-cardinality replay passed all five gates: 511 Delannoy subsets,
  16 generic min-kernel subsets, 29 exact sample records, 36 rational
  partition checks, and 5 of 5 rejected mutations.
- The cone replay passed 34 checks with no failures.

These are exact finite checks. They test the implementation and the stated
identities over the recorded ranges. They do not turn a finite sweep into a
general theorem. A `CERTIFIED` cone result proves the half-line comparison for
the quadruple named in that certificate; an `INCONCLUSIVE_CONE` result says the
coefficient test did not decide it.
