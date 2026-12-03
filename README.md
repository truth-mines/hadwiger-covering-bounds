# Hadwiger covering bounds: verification suite

This repository holds the standalone exact-arithmetic verification scripts and independent audit suites for the paper *Improved Asymptotic and Finite-Dimensional Upper Bounds for Hadwiger's Covering Problem*.

## Summary of results

Let $H_d$ denote the least integer $m$ such that every compact convex body $K \subset \mathbb{R}^d$ with nonempty interior can be covered by $m$ translates of $\lambda K$ for some $0 < \lambda < 1$. All logarithms are natural.

1. **Asymptotic bound (Theorem 1.1).** As $d \to \infty$,
   $$H_d \le 2^{d-1} d\bigl(\log d + \log\log d + O(1)\bigr),$$
   with an absolute implicit constant and uniform homothety ratio $\lambda_d = 1 - \frac{1}{4 d \log d} - \frac{1}{8 d^2 (\log d)^2}$ for every $d \ge 3$. This halves the leading constant in Gorodzha's bound $H_d \le 2^d d(\log d + \log\log d + O(1))$ (`arXiv:2609.23913`).
2. **Finite-dimensional bounds (Theorem 1.2).** For arbitrary convex bodies in dimensions five through eight, all realized at common homothety ratio $\lambda_d = 1 - 10^{-7}/(d + 3)$:

| $d$ | Arman--Bondarenko--Prymak (2025) | Gorodzha eq. (8) | Self-contained $A_d^*$ fallback | Theorem 1.2 | Uniform scale $\lambda_d$ |
|---:|---:|---:|---:|---:|---:|
| 5 | 933 | 917 | 496 | **496** | $1 - 1/80{,}000{,}000$ |
| 6 | 6,137 | 2,277 | 1,322 | **1,319** | $1 - 1/90{,}000{,}000$ |
| 7 | 41,377 | 5,469 | 3,338 | **3,329** | $1 - 1/100{,}000{,}000$ |
| 8 | 284,096 | 12,811 | 8,126 | **8,073** | $1 - 1/110{,}000{,}000$ |

## Repository layout

```text
.
├── dim5/
│   ├── verify.py                 # Exact stdlib verifier for H_5 <= 496 (A_5^* lattice)
│   └── audit_independent.py      # Independent 41-check audit + 10 negative controls (NumPy)
├── higher_dim/
│   ├── verify.py                 # Exact stdlib verifier for H_6 <= 1319, H_7 <= 3329, H_8 <= 8073
│   ├── audit_finite.py           # Independent 36-check exact audit + A_d^* fallback + 10 negative controls
│   ├── verify_adfm_hadwiger.py   # Exact-rational tests and 7 counterexamples for the asymptotic route
│   └── AUDIT.md                  # Audit record for dimensions 6-8 and the asymptotic bound
├── .github/workflows/verify.yml  # Automated CI running all five scripts
├── CITATION.cff
├── LICENSE
└── .zenodo.json
```

## Quick start

Four of the five scripts require only the Python 3 standard library. Run them without `-O` so that every `assert` check executes:

```sh
python3 -I dim5/verify.py
python3 -I higher_dim/verify.py
python3 -I higher_dim/audit_finite.py
python3 -I higher_dim/verify_adfm_hadwiger.py
```

To run the independent five-dimensional geometric and Monte Carlo audit script (which requires NumPy):

```sh
python3 -m pip install numpy
python3 -B dim5/audit_independent.py
```

For a faster local smoke test of `dim5/audit_independent.py`, pass `--quick`.

## What each script verifies

- `dim5/verify.py`: verifies $(V_5 / D_5^*)^2 = 6{,}565{,}234{,}375 / 3{,}981{,}312$ for $A_5^*$ ($R_5^2 = 35/72$), certifies the shell count $N_5 = 1{,}816{,}252$ via integer square root, runs all 496 exact rational greedy steps and intermediate checkpoints (`191305, 20130, 2100, 201, 1, 0`), checks the full-body scale $1 - 1/80{,}000{,}000$, and certifies Gorodzha's equation (8) at $\delta = 1/27$ ($\le 917$).
- `dim5/audit_independent.py`: runs 41 checks independently re-deriving the $A_5^*$ Gram determinant ($1/6$) and deep-hole squared distance ($35/72$), testing the 5D averaging lemma and 2D end-to-end pipeline, recomputing prior bounds, and confirming rejection of 10 negative controls.
- `higher_dim/verify.py`: certifies $\pi > 3{,}141{,}592{,}653{,}589 / 10^{12}$ from Machin's identity, computes certified upper bounds $N_6 = 177{,}919{,}585$, $N_7 = 23{,}521{,}149{,}494$, and $N_8 = 3{,}803{,}928{,}871{,}120$ from the Schürmann--Vallentin covering densities ($\theta_d + 5 \times 10^{-6}$), verifies exact greedy counts $1{,}319$, $3{,}329$, and $8{,}073$, and verifies two-sided Taylor brackets certifying Gorodzha's equation (8) values $2{,}277$, $5{,}469$, and $12{,}811$ at $\delta = 1/32, 1/39, 1/45$.
- `higher_dim/audit_finite.py`: runs 36 exact-rational checks (zero floating point) deriving $V_d^2$ from the explicit simplex $\operatorname{conv}(e_0, \dots, e_d)$, checking step-count stability under $\pi > 3.14159$, solving the Freudenthal circumcenter system over $\mathbb{Q}$ to certify the self-contained $A_d^*$ fallback ($1{,}322$, $3{,}338$, $8{,}126$), bracketing $\log(4/\delta + 2)$ via $\operatorname{artanh}$, and checking 10 negative controls.
- `higher_dim/verify_adfm_hadwiger.py`: checks the rescaled-center identity and positive-translate overlap bound in exact rational arithmetic on an asymmetric pentagon in $\mathbb{R}^2$ (12,960 vertex checks) and an asymmetric tetrahedron in $\mathbb{R}^3$ (8,960 vertex checks), verifies $\int f_T^2 = \int f_{-T}^2$ by exact polygon clipping, and prints explicit counterexamples for 7 wrong variants.

## Trust boundaries

- **Theorem 1.1** is analytic and depends on Lemma 2.2 and Theorem 1 of Arya, da Fonseca, and Mount (`doi:10.1137/23M1568351`).
- **$H_5 \le 496$** and the **$A_d^*$ fallback bounds ($1{,}322, 3{,}338, 8{,}126$)** are self-contained given John's theorem and Ball's volume-ratio theorem (`doi:10.1112/jlms/s2-44.2.351`).
- **$H_6 \le 1{,}319$, $H_7 \le 3{,}329$, and $H_8 \le 8{,}073$** additionally depend on the published Schürmann--Vallentin lattice covering density upper bounds (`doi:10.1007/s00454-005-1202-2`, with the $+5 \times 10^{-6}$ safety margin of `doi:10.4153/S0008439525000384`).
- None of the proofs is formalized in Lean or another interactive proof assistant.

## License

MIT License. See [LICENSE](LICENSE).
