# Independent verification

Claude Opus 5.5 received the mathematical specifications and the relevant source papers in separate sessions for the finite and asymptotic bounds. Each session wrote its own verifier without the author's implementation. A third session reviewed the manuscript and the author's verifier against the cited papers.

## Dimensions six through eight

The finite-dimensional referee accepted all three bounds. Run `python3 audit_finite.py`. Its 36 checks include separate calculations of the John simplex volume, unit-ball volumes, both sides of the comparison ceilings, and the full-body scale.

| $d$ | Upper count using $\pi>3.14159$ | Greedy steps | Independent $A_d^*$ construction |
|---:|---:|---:|---:|
| 6 | 177,920,036 | 1,319 | 1,322 |
| 7 | 23,521,209,097 | 3,329 | 3,338 |
| 8 | 3,803,941,723,308 | 8,073 | 8,126 |

The coarser lower bound on $\pi$ increases the integer shell counts. The three stopping times agree with the author's verifier. The independent program also derives the $A_d^*$ alternative from the Gram matrix $G=I-J/(d+1)$. Permuting the basis gives congruent simplices covering a fundamental parallelepiped. Their vertices are zero and the successive partial sums of the permuted basis. The program solves the circumcenter equations over the rationals and obtains $R^2=d(d+2)/(12(d+1))$. Every point of a simplex lies within $R$ of some vertex, since the barycentric average of the squared distances to its vertices is $R^2$ minus the squared distance to its circumcenter. This gives the last column without a tabulated lattice density.

Negative controls include dropping strict shrinkage, replacing the ceiling by a floor, changing the dimension in the greedy update, using the wrong Gram matrix, and leaving representatives outside the convex body. The main finite certificate takes the upper bounds on Schürmann–Vallentin lattice densities from the published literature. [Arman–Bondarenko–Prymak](https://arxiv.org/abs/2404.00547)

## Asymptotic bound

The second referee accepted Theorem 1 for general convex bodies after checking the hypotheses in the economical covering theorem, the overlap estimate, the center identity, strict shrinkage and the asymptotic constants. Its independent verifier `verify_adfm_hadwiger.py` tested the center identity at 12,960 vertices of candidate pieces for an asymmetric pentagon and 8,960 for a tetrahedron. Both bodies were centered at their centroid. The verifier also computed the overlap integral for a rational polygon by exact clipping and maximized translate occupancy for finite anchor sets.

Each body supplies counterexamples to seven incorrect substitutions, including using the original center as an anchor, using $w/2$ as the final translation, omitting the dilation in the definition of $y$, and using $r^{-d}$ for the greedy denominator. For example, if the five vertices of the pentagon are the anchors and $r=9/10$, the latter substitution demands five vertices in one translate. Exact enumeration gives two.

The geometric checks and integer updates use rational or integer arithmetic. The independent program also prints floating-point diagnostics and compares stopping times with a logarithmic estimate. The asymptotic theorem follows analytically from the cited covering theorem and the proof in the manuscript. Its absolute additive constant depends on the constant in that covering theorem. The referee for this step checked the ADFM paper directly. The literature comparison with Gorodzha was checked separately in the manuscript review.

## Manuscript review

The referee traced the sign of the translate through the overlap integral, checked both changes of center, and checked the absolute dimensional constant under centroid normalization. The review prompted a two-sided certificate for each integer obtained from Gorodzha's expression. Increasing or decreasing any of the three comparison integers by one fails the corrected certificate.

The manuscript referee accepted the final version after checking the revised numerical comparisons and the distinction between the automated and supplementary literature searches.
