"""Abliteration edits (`method: abliterate`): one module per type of the weight edit.

The package splits the former monolith `trener/abliteration.py` by edit type:

* `targets.py` — the projection modules every edit writes into, the activation and module-I/O captures;
* `direction.py` — classic directional ablation (Arditi et al. 2024): the refusal direction is the
  difference of the mean `bad`/`good` activations, projected out of the output projections
  (`W − λ·u·(uᵀW)`, `u = normalize(γ ⊙ v)` on sandwich-norm architectures);
* `ncp.py` — nullspace-contrastive projection (`specs/nullspace-contrastive.md`): a closed-form move of
  the `bad` module outputs into the `good` cluster with the `good` forward pass kept exactly unchanged;
* `ara.py` — Arbitrary-Rank Ablation (heretic PR #211): per-module L-BFGS optimization of a three-term
  objective (preserve the `good` outputs, pull the `bad` outputs towards their nearest `good` outputs,
  push them away from their originals);
* `run.py` — the shared pipeline: baseline, eval filter, the Optuna study, trial selection, export.

`trener/abliteration.py` re-exports everything for compatibility.
"""

from .targets import (
    COMPONENTS,
    EDIT_COMPONENTS,
    AblationTarget,
    decoder_layers,
    find_targets,
    last_rows,
    mean_residuals,
    module_io,
    refusal_directions,
    render_prompt,
    select_targets,
)

__all__ = [
    "COMPONENTS",
    "EDIT_COMPONENTS",
    "AblationTarget",
    "decoder_layers",
    "find_targets",
    "last_rows",
    "mean_residuals",
    "module_io",
    "refusal_directions",
    "render_prompt",
    "select_targets",
]
