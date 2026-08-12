# Verification

The tests and the replay programs do different jobs.

The unit suite checks the public API, exact sampler laws on small state spaces,
prepared-plan reuse, tridiagonal inverses, exact marginals, domain guards, and
the Delannoy identities. The replay programs rebuild the same quantities by
separate routes: explicit inversion of `I - K^2`, inversion of the
two-boundary Dirichlet path precision, principal-minor enumeration, complete
small Pólya decision trees, determinant interpolation, the defining
three-term recurrence, independent Taylor shifts, an exact frozen BART
enumeration, and targeted mutations.

Run the complete set from the repository root:

```console
python -m pip install -e '.[verify]'
python verify_all.py
```

`verify_all.py` is the authoritative runner. It first checks the deterministic
`RELEASE_MANIFEST.json`, then runs the unit suite, all four replay programs,
lint, and formatting with fixed commands and no quick or skip mode. The
individual commands remain useful while developing:

```console
python scripts/build_release_manifest.py --check
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python verification/verify_fixed_cardinality.py
PYTHONPATH=src python verification/verify_bridge.py
PYTHONPATH=src python verification/verify_bart_benchmark.py
PYTHONPATH=src python verification/verify_cone.py
ruff check --no-cache .
ruff format --check --no-cache .
```

Reference run, 2026-08-11, `python3.14t`, one worker:

- 47 of 47 unit-test methods passed.
- The fixed-cardinality replay passed all five gates: 511 Delannoy subsets,
  16 generic min-kernel subsets, 29 exact sample records, 36 rational
  partition checks, and 5 of 5 rejected mutations.
- The cone replay passed 34 checks with no failures.
- The bridge replay checked 1,023 regular and 48 irregular principal minors,
  55 regular size laws, 330 marginals, 37 irregular backward-sampler paths,
  2,336 complete Pólya decision paths, 54 exact gap-moment laws, and 4 of 4
  rejected mutations.
- The BART replay independently enumerated 80,730 subsets, reconstructed all
  27 inclusion probabilities and both controls, enforced both declared kill
  criteria, and rejected 4 of 4 targeted artifact mutations.

These are exact finite checks. They test the implementation and the stated
identities over the recorded ranges. They do not turn a finite sweep into a
general theorem. A `CERTIFIED` cone result proves the half-line comparison for
the quadruple named in that certificate; an `INCONCLUSIVE_CONE` result says the
coefficient test did not decide it.
