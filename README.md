# The Feynman variational path integral for polarons

LaTeX source, figures and code for the review *The Feynman variational path integral for polarons:
continuum and lattice models, real-time dynamics, many-body extensions and a probabilistic perspective*
(B. A. A. Martin).

## Building the PDF

The source is plain LaTeX (`main.tex` plus one file per section, `s01_intro.tex` ... `sB_refs.tex`).
The bibliography is an inline `thebibliography` in `sB_refs.tex`, so no BibTeX run is needed.

```
latexmk -pdf main.tex        # or: pdflatex main.tex (three passes)
tectonic main.tex            # self-contained alternative
```

It compiles without errors, undefined references or overfull boxes.

## Layout

```
main.tex, s*.tex   paper source (preamble and section files)
figs/              every figure included by the paper (PDF)
code/              scripts and data that compute and draw the figures; see code/README.md
```

## Notation

The paper uses one set of symbols throughout, listed in its Table 2 ("Principal symbols"). In short:
`S_0`, `Z_0`, `F_0` and `<.>_0` are the trial action, partition function, free energy and average;
the variational free energy is `F_var = F_0 + <S - S_0>_0 / beta`, which for Gaussian trials splits into
`F_0`, `<S_0,int>_0 / beta` and `<S_int>_0 / beta` (Feynman's and Osaka's -A, C and -B).
`G` is a trial mean-square displacement and `W` the exact one; `Sigma(u)` is the imaginary-time trial
self-energy and `chi(Omega)` the memory function; `P`, `Q`, `Q*` are the reference, trial and exact path
measures.

## Code

`code/README.md` maps every figure to the script that draws it and the script that computes its data.
Python 3 with numpy, scipy and matplotlib; run each script from its own folder.
A maintained implementation of the continuum Feynman-FHIP method is
[PolaronMobility.jl](https://github.com/Frost-group/PolaronMobility.jl).
