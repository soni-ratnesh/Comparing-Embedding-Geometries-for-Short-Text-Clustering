# embedding-geometries

A benchmark comparing six embedding geometries (Euclidean, Poincare ball,
Hyperboloid, Sphere, fixed Product H x S x E, learned Mixed-curvature) on
eight short-text clustering datasets. Output is a JSONL of per-run metrics,
a stats summary with paired t-tests, and six figures.

The hypothesis being tested: different datasets have different structural
shape, and the geometry that fits that shape clusters better. Hyperbolic
should win on hierarchical data, spherical on directional data, Euclidean
on flat data, product/mixed when the structure is ambiguous.

## Quickstart

```
pip install -r requirements.txt

python -m experiments.run_all
python -m experiments.stats --input runs/results.jsonl
python -m experiments.figures --input runs/results.jsonl --output figures/
```

The full grid (6 geometries x 8 datasets x 2 denoise x 3 seeds = 288 runs)
takes about 10 minutes on a laptop with SBERT, under 5 minutes with the
mock encoder.

## Real data

```
# One-time fetch. Downloads 5 datasets from HuggingFace + sklearn.
python -m experiments.prepare_data

# Three datasets are gated and need manual staging:
#   data/events2012.jsonl
#   data/events2018.jsonl
#   data/pheme.jsonl
# JSONL lines: {"text": "...", "label": <int>}
# See `python -m experiments.prepare_data --help` for citations.

python -m experiments.run_all --real
```

After `prepare_data`, the inner experiment loop has no internet calls.

## Real-data fallback

When you run with `--real`, datasets without a staged JSONL fall back to
mock data with a warning. Each row records its actual provenance:

- `data_source` is one of `real`, `mock`, `mock_fallback`
- `real` is True only if `data_source == "real"`

To filter results to only the real rows when generating stats and figures:

```
python -m experiments.stats   --input runs/results.jsonl --source real_only
python -m experiments.figures --input runs/results.jsonl --source real_only
```

This means `run_all --real` finishes the grid even when the gated three
aren't staged, and you can cleanly separate real from mock_fallback when
writing up.

## Repo layout

```
embedding-geometries/
  src/
    geometries/    base + euclidean / poincare / hyperboloid / sphere / product / mixed
    encoders/      SBERT (MiniLM) and a mock encoder
    denoisers/     identity, rule_based
    datasets/      8 datasets, each with a real loader and a mock loader
    clustering/    manifold k-means
    pipeline.py    the 5-stage pipeline
    metrics.py     NMI, ARI, Hungarian-mapped F1, distortion stats
  experiments/
    run_one.py     single-config runner
    run_all.py     full grid runner
    prepare_data.py
    stats.py
    figures.py
  tests/           200+ tests
```

## CLI

```
# Full grid on mock
python -m experiments.run_all

# Real data
python -m experiments.run_all --real

# Subset
python -m experiments.run_all \
    --geometries poincare,euclidean \
    --datasets events2012,pheme \
    --seeds 0,1,2

# Single run
python -m experiments.run_one --geometry poincare --dataset events2012 --seed 0

# Stats and figures from existing JSONL
python -m experiments.stats --input runs/results.jsonl
python -m experiments.figures --input runs/results.jsonl --output figures/

# Different metric
python -m experiments.stats --metric ari
python -m experiments.figures --metric macro_f1

# Filter by data source
python -m experiments.stats --input runs/results.jsonl --source real_only
```

## Mock vs real

Every dataset has a real loader and a mock loader. The mock loader generates
synthetic short-text data with the same structural shape as the real version
(hierarchical, directional, multi_class, flat). Mocks let the whole pipeline
run with no downloads.

Mock structural families:

- hierarchical (Events2012, Events2018, PHEME, 20Newsgroups): depth-3 random
  tree, branching 4-6, mixed leaf/parent/global vocabularies.
- directional (TweetEval Sentiment, TweetEval Irony): polar classes with
  disjoint per-class vocabularies and a shared neutral pool.
- flat (AG News): four classes with disjoint synthetic vocabularies.
- multi_class (CLINC150): 50 intents with shared verb and noun groups.

Caveat about the mock encoder. `--encoder mock` is a hashed bag-of-words
projection. It is deterministic and dependency-free, so it is good for
testing the plumbing, but it is too noisy for the geometry comparison to
show its predicted patterns. The real comparison needs SBERT. Use
`--encoder sbert` (default) when you want meaningful geometry differences.

The mock + mock encoder default is for: end-to-end pipeline sanity, CLI
smoke tests, CI-friendly verification that nothing is broken. It is not
for drawing scientific conclusions about which geometry is best.

## Result schema

Each JSONL row in `runs/results.jsonl`:

| field | type | meaning |
|---|---|---|
| `timestamp` | str | ISO timestamp |
| `geometry` | str | euclidean, poincare, hyperboloid, sphere, product[...], mixed[...] |
| `dataset` | str | dataset name |
| `dataset_family` | str | hierarchical / directional / flat / multi_class |
| `denoise` | bool | true if denoiser was rule_based |
| `denoiser` | str | identity or rule_based |
| `encoder` | str | sbert or mock |
| `encoder_dim` | int | encoder output dim |
| `seed` | int | RNG seed |
| `n_samples`, `n_samples_actual` | int | dataset size |
| `n_classes` | int | ground-truth class count |
| `manifold_dim` | int | intrinsic dim of the geometry |
| `k` | int | k used by k-means (defaults to n_classes) |
| `nmi`, `ari`, `macro_f1` | float | clustering metrics |
| `distortion_mean_abs_rel_err` | float | mean of \|d_M - d_R\| / d_R over sampled pairs |
| `distortion_log_ratio_mean` | float | mean log(d_M / d_R), captures global scale bias |
| `distortion_log_ratio_std` | float | std log(d_M / d_R), captures relative distortion |
| `kmeans_inertia` | float | within-cluster sum of squared geodesic distances |
| `kmeans_n_iter` | int | k-means iterations |
| `data_source` | str | real, mock, or mock_fallback |
| `real` | bool | true only if data_source == "real" |
| `wall_time_sec` | float | per-run wall time, set by run_all |

`d_M` is manifold geodesic distance, `d_R` is reference Euclidean distance
in encoder space. Distortion is over 5000 sampled index pairs by default.

## Pipeline

```
texts -> denoise -> encode (cached) -> project -> cluster -> evaluate
```

1. Denoise: identity (no-op) or rule_based (URL strip, mention strip,
   hashtag # strip, lowercase, repeat-char collapse, Unicode NFKC).
2. Encode: sbert (all-MiniLM-L6-v2, 384-dim, cached on disk by SHA-256 of
   texts) or mock (hashed bag-of-words, 128-dim).
3. Project: random Gaussian linear map from encoder_dim to manifold_dim,
   then exponential map onto the manifold via `manifold.project()`. For
   the mixed geometry this stage is replaced by a torch-based pretraining
   pass that fits per-component curvatures by minimizing log-ratio
   distance distortion.
4. Cluster: k-means with manifold geodesic distance for assignment and
   Frechet mean for centroid update. k-means++ init.
5. Evaluate: NMI, ARI, Hungarian-mapped macro-F1, three distortion stats
   over sampled point pairs.

## Geometry abstraction

```
class Manifold(ABC):
    dim: int
    name: str
    def project(x): ...
    def distance(x, y): ...
    def frechet_mean(points, weights=None): ...
    def ambient_dim(): ...
```

`distance` dispatches by shape. Same-shape inputs return elementwise (n,);
different-shape inputs return pairwise (n, m). K-means relies on this.

For Hyperboloid, `ambient_dim() == dim + 1` (the time coordinate). For
Product and Mixed, `ambient_dim()` is the sum across components. The
pipeline respects these.

## Mixed-curvature

The `mixed` geometry is the only one that needs PyTorch. It runs a short
pretraining pass to fit per-component curvatures and a linear projection
by minimizing pairwise distance distortion against the encoder embedding.
Two modes:

- `pretrain` (default): fit, freeze, cluster.
- `joint`: same fit but no freeze, curvatures keep updating during clustering.

Without PyTorch, the mixed geometry raises a clear ImportError. The
`product` geometry (fixed H x S x E with unit curvatures) is the natural
non-PyTorch alternative.

## Six figures

- `a_nmi_heatmap`: NMI by geometry x dataset, raw and denoised side by side,
  shared colormap.
- `b_per_dataset_bars`: one panel per dataset, error bars are seed-level std.
- `c_denoising_gain`: denoised minus raw NMI heatmap, diverging colormap.
- `d_distortion_vs_gain`: scatter, x is mean abs rel distortion, y is NMI
  gain over Euclidean. Pearson r in the corner.
- `e_gain_over_euclidean`: per-geometry mean gain averaged across cells.
- `f_avg_rank`: per-geometry rank averaged across cells, lower is better.

## Statistics

- Paired t-tests: for each (dataset, denoise) cell, the best non-Euclidean
  geometry by mean NMI is compared to Euclidean using `scipy.stats.ttest_rel`
  over common seeds.
- Average rank: for each cell, geometries are ranked 1 (best) to N (worst);
  ties get average ranks.

`python -m experiments.stats --output runs/stats.json` dumps the full
numerical summary.

## Tests

```
pytest

# If pytest isn't installed:
python run_tests.py tests/
```

200+ tests covering every geometry primitive (project, distance, Frechet
mean, k-means integration, manifold-membership), the metrics module
(NMI / ARI / F1 / distortion vs sklearn references), all 8 mock data
generators (determinism, label balance, structural recoverability), the
denoiser rule by rule, the pipeline contracts, the CLI runners, the stats
module (paired t-tests vs scipy directly, ties in ranking), the figures
pipeline, and the real-loader JSONL contract.

The Mixed-curvature pretraining test is gated on torch availability and
visibly skips when torch is missing.

## Limitations

- The geometry pattern only emerges with SBERT. Mock encoder runs produce
  valid JSONL and figures but will not show the hierarchical / directional /
  flat preferences this benchmark is designed to detect.
- Three datasets are gated (Events2012, Events2018, PHEME). They need
  manual staging. `prepare_data --datasets events2012` only validates a
  staged file; it does not fetch.
- The mixed geometry needs torch. Other geometries are pure numpy.
- k-means is local search. Different seeds and inits sometimes find
  different minima. This is intentional. The benchmark compares geometries
  under the same `n_init` budget. Increase `n_init` in `manifold_kmeans`
  if you want lower per-run variance at the cost of speed.

## Reproducibility

All randomness flows from explicit `seed` arguments. Encoder outputs are
cached under `cache/` keyed by SHA-256 of the input texts, so re-running
with the same encoder gives bit-identical embeddings. Re-running the
pipeline with the same seed gives bit-identical clusterings, modulo
last-bit fp noise from BLAS.

Mock data is deterministic given a seed. `mock_loader(seed=0)` twice
returns the same texts and labels.

## Decisions

These are choices that aren't obvious from reading the code:

1. SBERT model is `all-MiniLM-L6-v2` (384-dim). MiniLM is roughly 3x faster
   than mpnet for about 10% lower NMI on most short-text tasks. Within the
   10-minute laptop budget.
2. Mixed-kappa training defaults to `pretrain` mode. `joint` mode is
   available via `mode=`.
3. Manifold dim default is 30 (divisible by 3 for product / mixed). Override
   via `--manifold-dim`.
4. k defaults to ground-truth `n_classes`. The benchmark measures geometry
   quality, not k-selection quality.
5. Distortion reference is pairwise Euclidean distances in original SBERT
   space.
6. Cache format is JSONL for results and real datasets, .npy for embeddings.
   No parquet, no pickle.
