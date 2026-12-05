# multiing-cosmological-model

N-node simulator of Multi-Tier Newtonian Gravity (MULTING, Buckholtz 2026, preprint DOI 10.20944/preprints202608.0943.v2) with physics checks and ArrowSpace spectral readouts.

This is research code. The paper computes one typical node pair; the N-node network, the value of m0 and the spectral experiments are extensions. See NOTES.md for status, findings and caveats.

```
uv sync
uv run pytest
uv run python scripts/run_experiments.py
```

Python 3.13, uv, no async code.

## Licence

BSD 3-Clause. See `LICENSE`.
