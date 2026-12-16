# RBAPS formal release package

This package contains the reproducible code, fixed target manifest, raw search
traces, aggregate summaries, paper tables, and integrity records for the formal
28-target evaluation.

## Frozen evaluation

- Targets: 28
- Parent VHH sequences: 419
- Search policies: Greedy, GA+B, BO+B, A-only, B-only, and RBAPS
- Maximum unique oracle evaluations per parent and method: 140
- Interface trust-region budget: 0.35
- Maximum substitution depth: 2
- Elite population width: 6
- Rounds: 4, with post-root quotas `(35, 35, 35, 34)`
- Nativeness tolerance: 0.01
- Tm-drop tolerance: 0.25 degrees C

The target manifest and search parameters are in `config/`. The algorithm
implementations are in `src/`; predictor and structure adapters are in
`scripts/`. The six method-specific raw result directories are under
`results/raw/`. Aggregate summaries, convergence data, and paper-ready tables
are under `results/aggregate/` and `results/paper_results/`.

The Tm conformal quantity and the nativeness threshold are final audit
quantities. They are not used to rank search actions.

## Verification

Run:

```text
python scripts/verify_release.py
python scripts/validate_manifest.py config/target_manifest.json
```

`provenance/release_manifest.json` records the target/method counts and SHA-256
hashes for all payload files. `provenance/sha256sums.txt` provides the same
checksums in a line-oriented format.

The package contains the exact comparison implementation used for the reported
search policies. The packaged JSON traces and aggregate files can therefore be
checked exactly without rerunning the predictors. A full rerun additionally
requires the predictor weights, the external parent/complex structures, and
the project environment referenced by `scripts/project_adapter.py`; those
large external dependencies are not bundled in this release.
