# Operator-based buckling research prototype

An initial implementation of the **operator-based generalized buckling solver** for thin-walled built-up members:

`(Ke + J.T @ Kc @ J) u = lambda * Kg u`

Sparse symmetric elastic stiffness `Ke`, positive-semidefinite geometric stiffness `Kg`, connector-observation operator `J`, and connector stiffness `Kc` are supplied by the caller.

## Implementation

- Sparse assembly of structural and connector matrices.
- Iterative generalized Rayleigh–Ritz estimate using SciPy `eigsh` and sparse LU applications; **no full eigendecomposition**.
- Ritz upper bound, valid in exact arithmetic.
- Lower bracket estimated by a **size-limited dense Cholesky** positive-definiteness test. This is **not rigorous floating-point certification**.
- Baseline and connected load brackets, combined into a connector-induced load increment.
- Explicit refusal to use the dense testing backend above its size limit.

This is **not fully matrix-free**: sparse matrices are assembled, the sparse LU of H is formed, and positive definiteness is checked using dense Cholesky. A reliable large-scale inertia-based LDLT backend and numerical verification of pivot/rounding errors are future tasks.

## Reproduce the local tests

```bash
python -m pip install numpy scipy
python -m unittest discover -s tests -v
```

## Limitations

- Numerical SPD tests do not provide strict IEEE-rounding interval guarantees.
- The PSD requirement on `Kg` is an assumption and the current regularized check is heuristic.
- Adaptive near-pole deflation and custom block-Krylov enrichment are **not implemented yet**; `eigsh` is the iterative reference solver for this initial code.
- Structural model mesh convergence and all 43 previous audit cases still require separate reproduction.
- The included algebraic unit tests are not a physical validation.
