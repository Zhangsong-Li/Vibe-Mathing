# Verification records

The [companion paper](../robust-potts-bp.pdf) contains the reductions, the analytic estimates, and the finite inequalities. Its [TeX source](../robust-potts-bp.tex) gives searchable labels. The theorem and appendix numbers below refer to that paper. All uniqueness claims assume a fixed number of communities, an admissible Potts channel and $\rho=d\lambda^2>1$.

The programs check the finite steps of the proposed proofs. They do not formally verify the analytic arguments. The two graph simulations illustrate the algorithms and play no role in proving uniqueness.

## Start with the desired parameter range

| Question | Proof | Verifiers and outputs |
| --- | --- | --- |
| Why does $\rho\ge 3/2$ suffice at every $q\ge3$? | Theorem 25. Appendix C treats high signal, D covers $[8/5,4]$ and H covers $[3/2,8/5]$. | [C](verify_signal.txt), [curvature](verify_curvature.txt), [counts](verify_counts.txt), [features](verify_features.txt), [negative sign](verify_negative.txt), [H](verify_extension.txt) |
| What holds at large degree? | Theorems 20 and 24. The uniform cutoff is existential. | [Gaussian slope](verify_gaussian.txt) |
| What holds for three communities? | Theorems 41, 43 and 44. Both signs throughout. | [Positive](verify_three_positive.txt), [coloring](verify_three_coloring.txt), [negative, 44 sectors](verify_three_negative.txt) |
| What holds for four assortative communities? | Theorem 55, Appendix T. All positive channels above KS. | [37 bands, 163 charts](verify_four_positive.txt), [coefficient files](../tetrad/proof/) |
| What holds for four disassortative communities? | Proposition 56, Corollary 57 and Theorem 58, Appendices U and V. A single calculation at $d=9,\lambda=-1/3$ gives uniqueness for all $d>9$ at coloring. Compactness gives a one-sided neighborhood without a numerical width. | [897 supports and 33,732,562 controls](verify_boundary.txt), [inputs](../boundary/) |
| Why does every negative channel work for $q\ge5$? | Theorems 49, 50, 52, 53 and 54, Appendices N through S. | [Symmetric polynomials](verify_symmetric.txt), [Poisson](verify_poisson.txt), [Fisher](verify_fisher.txt), [7 and 8](verify_hybrid.txt), [6](verify_tilted.txt), [5](verify_cascade.txt) |
| Where does the cutoff 35 come from? | Theorem 45 gives 96. Theorem 48 lowers this to 35 for either sign. Both the Python check and the compiled cell check are needed in each appendix. | L [plurality](verify_plurality.txt) and [cells](frames-cells.txt), M [augmented estimators](verify_augmented.txt) and [cells](augmented-cells.txt) |
| What happens near the threshold? | Corollary 31 and Theorem 32. The critical cubic changes sign for four negative states. | [Expansion](check_coefficients.txt), [quartic coefficient](verify_quartic.txt), [three-state polynomial](verify_three.txt) |
| What is checked independently for the shorter article? | Sections 6, 7 and 9 of *Robust belief propagation for the symmetric stochastic block model*. | [Exact endpoint script](../verify_article_constants.py) and [38 comparisons](article-constants.txt) |

The outstanding parameter ranges are contained in $1<\rho<3/2$ with either $5\le q\le34$ and positive channel, or $q=4$ and negative channel away from the certified coloring neighborhood. The large-degree and other sufficient conditions remove further parameters. Appendix W describes the possible form of a gap. It does not prove a gap exists.

## How to run the checks

From the verification directory, use Python 3.10 or newer with NumPy and a C++17 compiler. The [build instructions](../README.md) specify the arithmetic and platform assumptions. Keep assertions enabled. The large three-color check requires about 42 GiB of temporary disk space. The complete computation can take several hours.

~~~sh
python3 verify_article_constants.py
python3 run_checks.py --build --full --examples
~~~

For a shorter first pass, use the following commands. The first builds the executables and runs the unit tests, an identity check and two graph examples. The second checks the four-coloring certificate.

~~~sh
python3 run_checks.py --build --examples
python3 verify_boundary.py
~~~

Some checkers use integer arithmetic. Others rely on the explicit floating-point error bounds in the corresponding appendices. Use ordinary binary64 arithmetic and a double-precision BLAS. Preserve the compiler flags in [run_checks.py](../run_checks.py). Coefficients and subdivision files are inputs to the checkers. They are included in the [original source and data manifest](../SHA256SUMS).

## Reading the transcripts

These are cumulative records. Each link below gives the output for a completed command. The [machine-readable index](records.json) lists the command, provenance and SHA-256 digest for every transcript. Paths to the interpreter and build directory are normalized. The command wrappers and elapsed-time footers are omitted from individual verifier transcripts. The build log includes the driver output.

* **Release run.** We rebuilt the C++ programs with Apple Clang 21 and ran the 86 tests, outlier check and both examples with Python 3.12.14 and NumPy 2.3.5. We also ran 16 of the 26 certificate commands, including all four users of the extended five-state coefficient routine and the four-coloring verifier. We ran the additional article checker separately.
* **Earlier full run.** Nine commands come from the earlier complete run through Appendix R. We checked their source and data against the release manifests. The later change to the allowed alphabet in the coefficient routine affects other programs, all of which were rerun.
* **Four-state positive.** The Appendix T transcript comes from its full run across all bands. The scalar tests covered 6,720,699 controls and the matrix tests covered 6,162,657 before local refinements. The checker and its input files match the release.

A line in a transcript may describe a trial subdivision or an intermediate bound. Success refers to the completed program. Elapsed times, subdivisions, and search choices can vary between machines.

## All commands

| Reference | Command | Recorded output | Run |
| --- | --- | --- | --- |
| Code | [`python3 run_checks.py --build --examples`](../run_checks.py) | [C++ builds, 86 unit tests, outlier identity and both examples](build-and-examples.txt) | release |
| 9, 14 | [`python3 check_coefficients.py`](../check_coefficients.py) | [Small-posterior expansion](check_coefficients.txt) | release |
| 14 | [`python3 verify_quartic.py`](../verify_quartic.py) | [Four-state quartic term](verify_quartic.txt) | release |
| A | [`python3 verify_gaussian.py`](../verify_gaussian.py) | [Gaussian slope](verify_gaussian.txt) | release |
| B | [`python3 verify_three.py`](../verify_three.py) | [Three-state two-observation polynomial](verify_three.txt) | release |
| C | [`python3 verify_signal.py`](../verify_signal.py) | [High-signal inequalities](verify_signal.txt) | release |
| D | [`python3 verify_curvature.py`](../verify_curvature.py) | [Curvature bounds](verify_curvature.txt) | release |
| D | [`python3 verify_counts.py`](../verify_counts.py) | [Count estimates](verify_counts.txt) | release |
| D | [`python3 verify_features.py`](../verify_features.py) | [Polynomial witnesses](verify_features.txt) | earlier full run |
| D | [`python3 verify_negative.py`](../verify_negative.py) | [Negative-channel witnesses](verify_negative.txt) | earlier full run |
| G | [`python3 verify_trees.py`](../verify_trees.py) | [Finite tree bounds](verify_trees.txt) | earlier full run |
| H | [`python3 verify_extension.py`](../verify_extension.py) | [Signal interval [3/2, 8/5]](verify_extension.txt) | earlier full run |
| I | [`python3 verify_three_positive.py`](../verify_three_positive.py) | [Three states, positive](verify_three_positive.txt) | earlier full run |
| J | [`python3 verify_three_coloring.py`](../verify_three_coloring.py) | [Three-coloring](verify_three_coloring.txt) | earlier full run |
| L | [`python3 verify_plurality.py`](../verify_plurality.py) | [Plurality bounds](verify_plurality.txt) | release |
| K | [`python3 verify_three_negative.py`](../verify_three_negative.py) | [Three states, negative](verify_three_negative.txt) | earlier full run |
| M | [`python3 verify_augmented.py`](../verify_augmented.py) | [Augmented estimators](verify_augmented.txt) | release |
| N | [`python3 verify_symmetric.py`](../verify_symmetric.py) | [Symmetric polynomial bounds](verify_symmetric.txt) | release |
| O | [`python3 verify_poisson.py`](../verify_poisson.py) | [Poisson comparison](verify_poisson.txt) | release |
| P | [`python3 verify_fisher.py`](../verify_fisher.py) | [Fisher comparison](verify_fisher.txt) | release |
| Q | [`python3 verify_hybrid.py`](../verify_hybrid.py) | [Seven and eight states, negative](verify_hybrid.txt) | release |
| R | [`python3 verify_tilted.py`](../verify_tilted.py) | [Six states, negative](verify_tilted.txt) | release |
| S | [`python3 verify_cascade.py`](../verify_cascade.py) | [Five states, negative](verify_cascade.txt) | release |
| T | [`python3 verify_four_positive.py`](../verify_four_positive.py) | [Four states, positive](verify_four_positive.txt) | four-state positive |
| U–V | [`python3 verify_boundary.py`](../verify_boundary.py) | [Four-coloring and its one-sided neighborhood](verify_boundary.txt) | release |
| L | [`./frames/cells`](../frames/cells.cpp) | [Rectangle checks for q ≥ 96](frames-cells.txt) | earlier full run |
| M | [`./augmented/cells`](../augmented/cells.cpp) | [Rectangle checks down to q = 35](augmented-cells.txt) | earlier full run |
| Article §§6, 7, 9 | [`python3 verify_article_constants.py`](../verify_article_constants.py) | [Rational endpoint checks in the article](article-constants.txt) | release |
