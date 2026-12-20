# Robust belief propagation for the symmetric stochastic block model

[Read the article](Robust_Potts_BP.pdf) · [TeX](Robust_Potts_BP.tex) · [Full proofs](verification/robust-potts-bp.pdf) · [Verification records](verification/results/README.md) · [Six-page argument](verification/short-proof.pdf)

Suppose an adversary sees the communities and can change a small fraction of the edges. How accurately can we still label the vertices? The article extends the subspace initialization question in [Hopkins et al., Theorem 4.2](https://arxiv.org/abs/2611.25157v1) to the symmetric stochastic block model with $q\ge3$ communities.

For fixed parameters above the Kesten–Stigum threshold, the graph algorithm takes $O(n\log^2 n)$ arithmetic operations. It attains the tree accuracy from arbitrarily weak leaf information up to any prescribed additive error, with a sufficiently small edit budget. Given an approximate basis of the informative subspace, the remaining algorithm is deterministic and takes linear time.

## When does this match the clean optimum?

Put $\rho=d\lambda^2>1$ and $-1/(q-1)\le\lambda<1$. The proposed proofs give the following sufficient conditions, with no separation from the threshold in the entries marked **all**.

| Communities | Assortative | Disassortative |
| --- | --- | --- |
| 3 | **All** | **All** |
| 4 | **All** | $\rho\ge3/2$ or a one-sided neighborhood of $\lambda=-1/3$, including the endpoint |
| 5 through 34 | $\rho\ge3/2$ | **All** |
| 35 or more | **All** | **All** |

This covers every planted coloring with $d>(q-1)^2$. The proofs also cover sufficiently large degree uniformly in $q$, and $1-\lambda<c\min(1,d-1)$ for an absolute $c>0$. The size of the four-coloring neighborhood and the general large-degree cutoff are existential.

Individual parameters below the uniform bound can also be certified. For example, the strict entropy test proves equality at $q=5$, $d=2.5$, $\lambda=0.72$, with $\rho=1.296$. Section 9 of the article gives [six verified intervals](verification/results/verify_trees.txt) for the common accuracy. After pinning the verification revision we reran [the finite-tree checker](verification/verify_trees.py) for the article. Its output agrees line by line with the archived run.

The cases left open are contained in $1<\rho<3/2$ with positive channel and $5\le q\le34$, or negative channel and $q=4$, outside the other sufficient conditions. Appendix W describes the form any failure of uniqueness would have to take. No gap between the two accuracies is exhibited.

## Reading guide

* **Article, Sections 1–5.** The recovery algorithm, why a third moment determines the community directions, the converse for local postprocessing, and the limits of a prescribed eigenvector rank.
* **Sections 6–8.** A lower bound on the advantage for $q\ge5$, and proofs by hand at high signal and for large alphabets.
* **Sections 9–10.** How the finite checks enter the extended ranges, why a calculation at degree nine suffices for four-coloring, critical exponents and outstanding cases.
* **[Companion paper](verification/robust-potts-bp.pdf) and [source](verification/robust-potts-bp.tex).** Detailed derivations and Appendices A–W. These also treat balanced labels, the centered subspace at $\lambda=1$, parameter estimation and quantitative robustness for the supplied-frame algorithm.

## Reproduce the checks

The article cites the [fixed verification revision](https://github.com/Zhangsong-Li/Vibe-Mathing/tree/41148e81160f9d84bc88aee45c15a722eed27d34/Robust_Potts_BP/verification). The [results index](verification/results/README.md) connects the statements to the programs, data and transcripts. It distinguishes release checks from earlier runs on matching inputs. The [verification guide](verification/README.md) gives the prerequisites, arithmetic assumptions and commands for individual calculations. Full verification can take several hours and needs about 42 GiB of temporary disk space.

From this directory, with Python 3.10 or later, NumPy and a suitable C++17 compiler, run

~~~sh
shasum -a 256 -c SHA256SUMS
cd verification
python3 verify_article_constants.py
python3 run_checks.py --build --full --examples
~~~

For just the build, tests and graph examples, omit the flag for full verification. The article is a standalone LaTeX file with an embedded TikZ figure. Compile with Tectonic or two passes of pdfLaTeX. All computations for the proofs are separate from the recovery algorithm.
