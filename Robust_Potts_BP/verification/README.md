# Robust belief propagation from a nonbacktracking subspace

A research note on Theorem 4.2 of Hopkins, Hua, Mohanty, Rajaraman and Steurer,
*Optimal Robust Community Detection*, arXiv:2611.25157v1. The accompanying
arguments beyond the cited literature are proposed proofs. The code checks the
finite inequalities and illustrates the algorithms. It does not mechanically
verify the mathematical proofs.

## What the theorem says

Start with short-proof.tex for a six-page proof of the postprocessing result
and a hand-checkable sufficient condition. The numbered sections, corollaries
and appendices referenced below are in robust-potts-bp.tex, the full note.

Use fixed q >= 3, r = q-1, mean degree d, channel parameter lambda in
[-1/r,1], and rho = d lambda^2 > 1. The edge probabilities are
d(1+r lambda)/n within a class and d(1-lambda)/n between classes.
Labels can be independent uniform or uniform with exactly equal class sizes.
Accuracy is the fraction correct after the best permutation. Convert to
chance-corrected overlap by (q accuracy-1)/r.

Appendix W gives an analytic reduction of the outstanding tree question.
At a fixed interior channel the set of degrees with unequal tree bounds
must be a finite union of nondegenerate intervals, closed relative to
the supercritical range. Each right endpoint requires a jump of the
least fixed point and a turning point of its analytic solution curve.
It remains to exclude such jumps in the outstanding ranges.

* Sections 1–5 give the postprocessor, including the simultaneous quantifier
  over edits and frames. The r-dimensional right nonbacktracking signal space
  is a reference on the clean graph. Only the edited graph and the supplied
  frame are used for postprocessing. At lambda = 1 use the centered space.
* The benchmark A_- is the limiting root accuracy from weak independent
  reports in the broadcast tree. The clean optimum is between A_- and the
  exact-leaf limit A_+ in the sense of Section 2. In the regimes of Corollary 2,
  including rho >= 3/2, all q = 3 or q >= 35 models above KS,
  all q = 4 models above KS with positive lambda or lambda near or equal to -1/3,
  and all negative channels above KS with q >= 5,
  the note gives proposed proofs of equality. Section 11.6 gives a
  proof by hand for rho >= 5. The absolute large-degree cutoff is
  existential. Possible gaps remain at 1 < rho < 3/2 with 5 <= q <= 34 for
  positive lambda or q = 4 for negative lambda.
  Appendix M gives a 1/128 lower bound on the
  fraction of the exact-leaf advantage obtained whenever q >= 5.
* Sections 6–7 treat one-dimensional alternatives and a converse restricted
  to fixed-radius postprocessing with o(n) bits of global calibration. A
  predetermined eigenvalue rank, even the second by modulus, can lose a
  color contrast. A carefully selected linear combination can work.
* Sections 8–15 and Appendices A–D and G–S concern tree optimality and rates.
  Section 15 gives the signed contraction test for any interior channel
  and bounds the set of exceptional degrees in Hausdorff dimension by 1/2.
  The dimension bound concerns failures of the local test. The degree
  range of possible tree nonuniqueness can be larger.
  Appendix E proves the fluctuation statement for the ranked eigenvectors.
  Appendix F gives a separate construction of a frame from the edited graph.
  This construction has a higher asymptotic running time than postprocessing.

## Reproduce the calculations

Use CPython 3.10 or newer with NumPy, and a C++17 compiler with signed and unsigned
128-bit integers, on a little-endian machine with IEEE binary64 and arithmetic
right shifts of negative integers (Clang or GCC). The calculations were tested with Python
3.12 and NumPy 2.3.5. No external data downloads, network or GPU are needed.
Run from the extracted directory. Leave assertions enabled. To run everything
including the demonstrations, use

~~~sh
python3 run_checks.py --build --full --examples
~~~

The --build flag compiles tree_core.cpp and three_field.cpp in this directory
and the C++ programs in coloring/, disassortative/, frames/, augmented/, poisson/,
hybrid/, tilted/, cascade/, tetrad/ and boundary/.
Set CXX to select a different compiler. For a quick test, omit --full and
--examples. The full checks take several hours. Allow 42 GiB of
temporary space for the negative three-color comparison. To run
individual parts, the equivalent build and unit test commands are

~~~sh
c++ -O3 -std=c++17 -Wall -Wextra tree_core.cpp -o tree_core
c++ -O3 -std=c++17 -Wall -Wextra three_field.cpp -o three_field
for name in grid profile matrices
do
  c++ -O3 -std=c++17 -Wall -Wextra "coloring/$name.cpp" -o "coloring/$name"
done
for name in makegrid faces normals compare
do
  c++ -O3 -std=c++17 -Wall -Wextra -ffp-contract=fast "disassortative/$name.cpp" -o "disassortative/$name"
done
c++ -O3 -std=c++17 -Wall -Wextra -ffp-contract=off frames/cells.cpp -o frames/cells
c++ -O3 -std=c++17 -Wall -Wextra -ffp-contract=off augmented/cells.cpp -o augmented/cells
c++ -O3 -std=c++17 -Wall -Wextra -ffp-contract=off poisson/reference.cpp -o poisson/reference
c++ -O3 -std=c++17 -Wall -Wextra -ffp-contract=off poisson/mass.cpp -o poisson/mass
for name in hybrid/check hybrid/mesh tilted/bound tilted/mesh cascade/recur cascade/powers cascade/field cascade/major cascade/radial cascade/transfer
do
  c++ -O3 -std=c++17 -Wall -Wextra -ffp-contract=off "$name.cpp" -o "$name"
done
c++ -O3 -std=c++17 -Wall -Wextra -fno-fast-math -ffp-contract=off -fPIC -shared tetrad/scanner.cpp -o tetrad/determinants.so
c++ -O3 -std=c++17 -Wall -Wextra -fno-fast-math -ffp-contract=off boundary/grid.cpp -o boundary/grid
python3 -m unittest discover -v
python3 check_outliers.py
~~~

The extra tests for 3/2 <= rho <= 8/5 can also be run with
`python3 verify_extension.py`. The eight named components of that script can
be checked individually, for example `python3 verify_extension.py fields`.
Together they verify the finite calculations for Appendix H. The moment
checks and the field checks are both necessary. The parts use no SciPy
or other optimization solver. The stored polynomial coefficients are
candidates whose signs and interval coverage are verified from scratch.

For three assortative communities, run
`python3 verify_three_positive.py` after compilation. The three components
`scalar`, `moments` and `fields` may be run individually. The field verifier
expands integer polynomials using 704-bit arithmetic. Its input bands,
coverage checks and integer inequalities are described in Appendix I.

For the three-coloring case, run `python3 verify_three_coloring.py`. The
parts `scalar` and `fields` can be run separately. Both are needed. Appendix J
uses bounded-error binary64 products only at the last stage of each chart
test. Keep ordinary round-to-nearest arithmetic. Do not use -ffast-math.
The program verifies the two stored coefficient files in coloring/, without
an LP solver or external data. It regenerates the large tables in a local
pipeline so the expanded tables need not be stored on disk. This test
took about 3.5 minutes here. The full run also includes five independent
tests of the formulas and the conversion to Bernstein control values.

For the entire negative three-community range, Appendix K uses 44 sectors
in xi = 1+2 lambda. Use the following commands after compilation. The first
checks the cover and constants. The second tests one sector. The third runs
the full comparison. The parts profiles, scalar and fields can also be
run separately. Use --workdir PATH to choose the parent directory for
the temporary tables. A successful partial run covers only its stated part.

~~~sh
python3 verify_three_negative.py metadata
python3 verify_three_negative.py --sectors A00
python3 verify_three_negative.py
~~~

The compressed profiles and coefficient rows in disassortative/cert are
witnesses, not precomputed signs. The verifier rebuilds the interpolation
grids, checks all faces and all field inequalities and removes temporary
tables on exit. Use ordinary round-to-nearest arithmetic. For Appendix L
run both commands below. The frames verifier requires binary64 without
reassociation, fused operations, excess precision or flushing subnormals.
It accepts parameter rectangles only by direct strict inequalities. The
auxiliary search for linear combinations can vary across machines.

~~~sh
python3 verify_plurality.py
./frames/cells
~~~

The same arithmetic conditions apply to the compiled programs for
Appendices M, O, P, Q, R and S. Appendix N checks integer polynomials
in symmetric/ with no optimization step. Appendix O uses its two small
channel bounds and additionally checks an independent-count comparison.
Appendix P compares Fisher information and verifies a scalar iteration.
Appendix Q uses a combination of the Euclidean and Fisher forms, with
integer Bernstein coefficients, Poisson quadrature and matrix inequalities.
Appendix R checks polynomial products for a diagonal field with six
colors, with an independent test of the associated reference integral.
Appendix S uses iterated Fisher comparisons at all priors to handle five
colors, including a reliability flag and two rates of independent counts.
Its 141 intermediate bands are specified in cascade/five.xz. Every
interval, matrix inequality and count integral is checked from the proposals.
The proofs of the analytic reductions and error estimates are in the PDF.
Run these commands after compilation. The augmented program is the
longest of these tests and prints its progress by parameter block.

~~~sh
python3 verify_augmented.py
./augmented/cells
python3 verify_symmetric.py
python3 verify_poisson.py
python3 verify_fisher.py
python3 verify_hybrid.py
python3 verify_tilted.py
python3 verify_cascade.py
~~~

Appendix T proves the four-state positive-channel result with a continuation
argument. Its 37 correlation bands and all refinements are in tetrad/proof/.
The verifier reads only coefficients and subdivision data. It checks the
Taylor cancellations exactly, encloses the moments on each rectangle,
verifies the transitions and covers the entire simplex with Bernstein
and tail bounds. Bounds on binary64 arithmetic assume the ordinary
round-to-nearest double precision operations described in the appendix.
Use a double precision NumPy BLAS without reduced precision or fast math.
A single band can be selected with --bands, using zero-based indices.
For the full verification use

~~~sh
python3 verify_four_positive.py
~~~

Appendices U and V treat four-coloring, including a general contraction
bound with three likelihood coordinates. Run `python3 verify_boundary.py`
to check the three polynomial signs, the scalar contradiction at d = 9
and the 897 pointwise supports. The regular panels are streamed through a
pipe, with the same floating-point requirements as in Appendix T.
The neighborhood of -1/3 is obtained by compactness, without a computed
width. In particular, all coloring channels are covered above KS.

To generate the paper use Tectonic, or run XeLaTeX enough times for the
cross-references to settle. Only standard TeX packages are used. System fonts
are optional. If missing, the pagination can change.

~~~sh
tectonic short-proof.tex
tectonic robust-potts-bp.tex
~~~

SHA256SUMS records the original source files in the archive. It excludes build
products and the PDF. For example, run shasum -a 256 -c SHA256SUMS on macOS.

## Running the detector

The graph has n vertices numbered 0 to n-1, with a simple integer edge list
of shape (m,2). Each undirected edge occurs once. For row j = (u,v) in that
list, row 2j of Y describes u -> v, and row 2j+1 describes v -> u. Thus Y has
shape (2m, q-1) and orthonormal columns. Class names in the output are 0 to
q-1. Any orthogonal basis of the supplied space works. The closeness of Y to
the clean subspace is a theorem hypothesis and cannot be tested here. Depth
counts the final readout, so depth t performs t-1 message updates.

~~~python
from robust_potts import robust_bp, estimate_parameters, trim_vertex_edits

labels = robust_bp(n, edges, Y, d, lam, depth=t, seed=7)
labels_id = robust_bp(n, edges, Y, d, lam, depth=t, deterministic=True)
labels_linear = robust_bp(n, edges, Y, d, lam, depth=t, linear=True, seed=7)
d_hat, lam_hat = estimate_parameters(n, Y)
~~~

The default rounding uses the distance probabilities and the pair statistic
of Section 5 with strength gamma = 1-1/rho. The linear option uses strength
gamma/(8r), as on page 3. Deterministic rounding uses vertex indices.
The finite-precision implementation uses logarithms for BP. Insufficient
signal in a small instance, ties, or small spectral gaps can affect numerical
results. The optimality statements are asymptotic for fixed parameters and
target accuracy. The examples' depth and tolerances are illustrative.
To preprocess arbitrary changes on a small number of vertices, use

~~~python
edges0, Y0, removed = trim_vertex_edits(n, edges, Y, cutoff=D)
labels = robust_bp(n, edges0, Y0, d, lam, depth=t, seed=7)
~~~

Keep n unchanged. If no frame is available, omit Y from the trimming call
and estimate a frame on edges0. The proof takes D sufficiently large before
choosing the corruption budget. The removed vertices stay in the loss.

* example_sbm.py uses a clean graph to *simulate a supplied frame*. It
  perturbs and rotates it before postprocessing. The reported residual is a
  diagnostic of the clean block iteration, not a robust spectral guarantee.
* example_graph_only.py uses graph_only.py on the edited graph alone. The
  model parameters are known. The finite Settings in the example, including
  its polynomial approximation and sketch size, are experimental. Appendix F
  specifies the asymptotic choices and analysis. Reusing the demonstration
  settings for arbitrary models is not covered by the theorem.
* scalar_potts.py supplies reference_score, choose_eigenvectors and scalar_bp.
  The first two select a clean reference without labels. The latter requires
  a separated scalar input and a specified clipping threshold. Its moment
  inversion is ill-conditioned at small separations and large q.
* check_outliers.py checks a path identity. The optional --simulate run is a
  Monte Carlo diagnostic for Appendix E and uses truth for initialization.
  It does not participate in the detector or in the proof.

## Bounds on the attainable accuracy

For q from 3 to 6, tree_bounds.py computes a lower and upper bound containing
both limits. Its lower endpoint is robustly attainable up to arbitrarily
small slack with a supplied frame, at a fixed depth. The upper endpoint also
bounds the limiting superior of clean graph accuracy. The result includes
trees that die out. The strict tests are sufficient conditions for equality,
so an inconclusive test leaves the interval valid.

~~~sh
python3 tree_bounds.py 3 3 7/10 --depth 12 --grid 24 --contract
python3 tree_bounds.py 3 4.8 -0.5 --depth 60 --grid 30 --grouping 3 --contract
python3 verify_trees.py
~~~

Use decimal numbers or exact fractions for d and lambda. For a negative
fraction put all options first and use -- before the three positional
arguments. The default lower channel rounds gamma down. Use --theta to
supply a weaker rational channel. Higher resolution, depth and q can be
costly. The grid and grouping affect tightness. All final comparisons use
integer or rational bounds, including directed rounding of Poisson tails.
The auxiliary floating-point choices of bins or candidate polynomials
need not match bit for bit across machines.

## Verification files

| Files | Role |
| --- | --- |
| check_coefficients.py, verify_quartic.py | Posterior expansions and the four-color coefficient |
| verify_gaussian.py | Appendix A, Gaussian slope inequality |
| verify_three.py | Appendix B, two-observation polynomial for q = 3 |
| verify_signal.py | Appendix C, uniform high signal estimate |
| verify_curvature.py, verify_counts.py | Appendix D, curvature and plurality bounds |
| verify_features.py, verify_negative.py | Appendix D, rational checks of polynomial witnesses on parameter boxes |
| tree_core.cpp, tree_bounds.py, verify_trees.py | Appendix G, ordered finite experiments and endpoint certificate |
| verify_extension.py, verify_field.py, field_data.json | Appendix H, interval coverage and integer Bernstein tests of the matrix fields |
| verify_three_positive.py, three_field.cpp, three_positive.json | Appendix I, full positive three-color range above KS |
| verify_three_coloring.py, coloring/ | Appendix J, planted three-coloring throughout d > 4 |
| verify_three_negative.py, disassortative/, test_disassortative.py | Appendix K, all negative three-color channels and independent tests |
| verify_plurality.py, frames/, test_frames.py | Appendix L, exact vote probabilities, estimator bounds and direct tests |
| verify_augmented.py, augmented/ | Appendix M, expanded estimator and count bounds |
| verify_symmetric.py, symmetric/ | Appendix N, exact polynomial estimates |
| verify_poisson.py, poisson/, test_symmetric.py | Appendix O, comparison and independent tests for Appendices N to P |
| verify_fisher.py, poisson/mass.cpp, poisson/pair.py | Appendix P, second moment and coloring bounds |
| verify_hybrid.py, hybrid/, test_hybrid.py | Appendix Q, all negative channels with seven or eight colors |
| verify_tilted.py, tilted/, test_tilted.py | Appendix R, all negative channels with six colors |
| verify_cascade.py, cascade/, test_cascade.py | Appendix S, all negative channels with five colors |
| verify_four_positive.py, tetrad/, test_tetrad.py | Appendix T, all positive channels with four colors |
| verify_boundary.py, boundary/, test_boundary.py | Appendices U–V, four-coloring above KS |
| test_robust_potts.py, test_graph_only.py, test_tree_bounds.py, test_extension.py, test_three_positive.py, test_coloring.py | BP, tensor, scalar, spectral, arithmetic and independent field tests |

The polynomial search in Appendix D uses NumPy to propose coefficients.
Acceptance is checked after conversion to integers. Appendix G represents
the channel laws by orbits of integer vectors. The tests include direct
enumeration of small-tree posteriors and independent exact products of small
orbits. All data in the examples are generated locally.
