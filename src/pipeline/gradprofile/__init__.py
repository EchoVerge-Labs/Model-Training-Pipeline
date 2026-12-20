"""Layer-wise gradient sensitivity profiling: which encoder layers want adaptation capacity.

  scoring    model-agnostic: per-batch gradient sums, RMS / Taylor scores, normalisation,
             the bilingual profile, ranking, top-K, Spearman stability
  targets    the attention projections of a wav2vec2-family encoder; the weight fingerprint
  contrastive  the wav2vec 2.0 SSL objective (XLS-R, wav2vec2) -- model-specific
  analysis   profiles, rankings, selections and their CSV / JSON / plots
  profile    the profiler (CLI); select: re-selection from a saved profile (CLI)

See docs/gradient-layer-selection.md.
"""
