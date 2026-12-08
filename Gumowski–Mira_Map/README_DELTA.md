# Gumowski–Mira Map – delta to the Hopalong README

`gumowski_mira_fast.py` is `hopalong_fast_fma.py` with a different map. The method is unchanged: pass 1 walks the orbit serially and records the extents plus checkpoints, pass 2 replays the segments in parallel into private histograms. Everything in the Hopalong README about checkpoints, lanes, counts vs. density, colour scales, memory and the Python interface still applies, except as listed below.

## The map

$$
f(x) = c\,x + \frac{2\,(1-c)\,x^{2}}{1+x^{2}}
$$

$$
x_{k+1} = y_k + a\,(1 - b\,y_k^{2})\,y_k + f(x_k), \qquad y_{k+1} = -x_k + f(x_{k+1})
$$

`a` = α, `b` = β, `c` = μ (Letellier's notation; Ambika & Ambika write `a`, `b`, μ). Note that the second equation uses `f` at the *new* `x`. Only `+ − × ÷` are used (no `sqrt`, no `sin`/`cos`), so the bit-exact replay argument holds exactly as for Hopalong.

- **Area-preserving for `a = 0`** (Jacobian determinant exactly 1). For `a > 0` the literature calls it a *quasi-conservative* map.
- The picture is the orbit from **one start point**, not a property of `a, b, c` alone.
- **`(0, 0)` and `(1, 0)` are fixed points for every `a, b, c`** (Ambika & Ambika list both; here an orbit started exactly on either point never moved in floating point). The script rejects both as start points.

## Historical background

Documented facts only; the source of each is in brackets (see References).

- **Authors.** Igor Gumowski (CERN, Geneva) and Christian Mira (University P. Sabatier, LAAS, Toulouse), as given on their 1971 paper [2].
- **Early work.** *Sensitivity problems related to certain bifurcations in non-linear recurrence relations*, Automatica 5, 303–317 (1969) [1]. R. M. May's 1976 Nature review of simple maps with complicated dynamics cites it, together with two Gumowski–Mira notes in *Comptes Rendus* (1975, 1976) [8]. Letellier et al. list control theory, with Mira and Gumowski, among the fields from which chaos research emerged in the 1960s [9].
- **1971.** Conference paper *Boundaries of stochasticity domains in Hamiltonian systems*, on area-preserving mappings [2].
- **The map.** In the early 1970s they studied families of maps obtained by applying a dissipative perturbation to a conservative map. Among them is a two-dimensional quasi-conservative map, published in 1973 (preprints of the CNRS colloquium *Transformations ponctuelles et applications*, Toulouse, September 1973; proceedings 1976) and republished in 1980 in their book [3, 4, 5]. Two chaotic attractors were presented there as "stochastic"; the word *chaos* in its modern sense came later.
- **"Mythic bird".** Mira named one attractor *Oiseau mythique* ("mythic bird"); a photograph of it was shot by Jean Dieuzaide at LAAS, Toulouse, in 1973 [5].
- **Patterns.** Computer simulations of the map are reported to give images resembling starfish, jellyfish, butterfly wings, sections of fruit and flowers [6]. For `a = 0.008`, `b = 0.05` Ambika & Ambika find that these patterns correspond to Type I intermittency near periodic cycles, with very sensitive dependence on μ, bounded behaviour for μ in [−1, 1] and escape beyond μ = +1 [6].
- **Recent use.** The map serves as node dynamics in ring networks of diffusively coupled maps [7].

## What changed

| Area | Hopalong (FMA) | Gumowski–Mira |
| --- | --- | --- |
| Step function | `y − sign(x)·sqrt(|b·x − c|)`, `a − x` | formula above |
| FMA | `@intrinsic` for `llvm.fma`, uses `llvmlite` | **removed** (it only served the `sign·sqrt` chain); the *FMA variant* section no longer applies |
| Start point | fixed `(0, 0)` | prompts `x0`, `y0`; `start=(x0, y0)` in Python; default `(0, 0.5)` |
| Prompts | `a b c n scale output` | `a b c x0 y0 n scale output`; Enter accepts the default for `a b c x0 y0` |
| Parameter check | rejects `a = 0` with `c = 0` | rejects the fixed points `(0, 0)` and `(1, 0)` as start |
| Defaults | – | `a = 0.008`, `b = 0.05`, `c = −0.496`, start `(0, 0.5)` (three-armed fan) |
| PNG name | `py_num=…_a=…_b=…_c=…` | `gm_num=…_a=…_b=…_c=…_x0=…_y0=…` (+ `_sqrt`/`_log`, `_density`) |
| Module | `import hopalong_fast_fma as hf` | `import gumowski_mira_fast as gm` |

## New safeguards

- **Replay check (new).** Pass 1 also stores the final state. At the end of each task, pass 2 compares every lane's state with the next checkpoint. Any difference raises a `RuntimeWarning` (`image is NOT exact`). It should never trigger; it guards against `fastmath` or a changed step function that is not identical in both passes.
- **`check_orbit` (new).** Raises `ValueError` if the orbit diverged (NaN/inf) or does not move (fixed point, or zero width in x or y), instead of drawing a meaningless picture.

## Internal signatures (only if you call the kernels directly)

- `first_pass(a, b, c, x0, y0, segments, seg, rem)` → `(extents, checkpoints)`; `checkpoints` has `segments + 1` rows (the last row is the final state).
- `second_pass(...)` → `(hists, bad)`; `bad[t] == 1` marks a task whose replay deviated.
- `compute_trajectory_image(a, b, c, n, image_size, uniform_bins=False, start=DEFAULT_START)` → `(counts, extents, (t_pass1, t_pass2))`. Same return value as before.

## Parameters worth trying (observed with this script; start `(0, 0.5)`, `a = 0.008`, `b = 0.05`, `n = 2·10⁷`)

| `c` (μ) | Result |
| --- | --- |
| `−0.496` | three-armed fan (default) |
| `−0.8` | five-to-six-petal fan |
| `−0.2`, `0.3` | only sparse dots from this start; try another `c` or start point |

## Notes

- `OUTPUT_DIR` is unchanged from your script; change it if needed.
- The limits from the original README remain: pass 1 is serial, the picture depends on the start point, the density is a histogram estimate, and `fastmath` must stay off.

## References

1. I. Gumowski, C. Mira, *Sensitivity problems related to certain bifurcations in non-linear recurrence relations*, Automatica 5, 303–317 (1969).
2. I. Gumowski, C. Mira, *Boundaries of stochasticity domains in Hamiltonian systems*, 1971 conference paper. <https://lss.fnal.gov/conf/C710920/p374.pdf>
3. Colloque International du CNRS no. 229, *Transformations ponctuelles et applications* (Toulouse, September 1973), Éditions du CNRS, 1976, pp. 195–226 (contribution *Quelques exemples du second ordre*), as cited in [5].
4. I. Gumowski, C. Mira, *Recurrences and Discrete Dynamic Systems: An Introduction*, Lecture Notes in Mathematics 809, Springer, 1980. doi:10.1007/BFb0089135
5. C. Letellier, *1973: The quasi-conservative Gumowski–Mira map*, atomosyd.net, 31 Dec 2010. <https://www.atomosyd.net/spip.php?article98>
6. G. Ambika, K. Ambika, *Intermittency and Synchronisation in Gumowski–Mira Maps*, arXiv:nlin/0606005.
7. H. O. Fatoyinbo, I. Ghosh, *Collective Phase Reorganization and Cluster Synchronization in Networks of Coupled Gumowski–Mira Maps*, arXiv:2607.03686.
8. R. M. May, *Simple mathematical models with very complicated dynamics*, Nature 261, 459–467 (1976) (reference list).
9. C. Letellier et al., *Some elements for a history of the dynamical systems theory*, Chaos (2021).