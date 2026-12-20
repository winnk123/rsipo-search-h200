"""Fixed Stage A experiment recipes and task settings."""
MODEL = "Qwen/Qwen2.5-3B-Instruct"

# Stage A, EP-RSI, and E01-E10 dual-branch projection ablation arms
# (all OPSD arms share the exact same Skill-SD k3 loss & lambda=0.001):
#   - pure_grpo:                  E01 pure GRPO baseline without OPSD distillation (lambda=0)
#   - pure_grpo_proj:             E02 pure GRPO with per-token GRPO entropy projection P(r)
#   - skillsd_base:               E03 plain Skill-SD without gradient projection (r + s)
#   - skillsd_code_local:         E04 Skill-SD + CoDe v1 local OPSD projection (r + P(s))
#   - skillsd_proj_opsd:          E04 alias for Skill-SD + local OPSD projection (r + P(s))
#   - skillsd_proj_grpo:          E05 Skill-SD + GRPO-only entropy projection (P(r) + s)
#   - skillsd_proj_both:          E06 Skill-SD + independent dual projection (P(r) + P(s))
#   - skillsd_proj_sum:           E07 Skill-SD + joint sum projection (P(r + s))
#   - skillsd_proj_opsd_both_drop: E08 Skill-SD + OPSD projection only when a < 0 and b < 0
#   - skillsd_proj_opsd_conflict:  E09 Skill-SD + OPSD projection only when a > 0 and b < 0
#   - skillsd_opsd_norm_match:    E10 Skill-SD + detached norm-matched OPSD scaling (r + k*s)
#   - skillsd_cord:               Skill-SD + CORD mini-batch parameter-level projection
#   - skillsd_code_causal:        Skill-SD + CoDe v2 within-prompt causal trajectory entropy projection
#   - skillsd_ent_bonus:          Skill-SD + static entropy bonus ablation
#   - ep_rsi:                     EP-RSI full dual-loop (Causal-Group CoDe + contrastive novelty skill evolution)
#   - rsi_naive:                  Naive RSI ablation (unprojected Skill-SD + unranked online skill summary)
# Legacy names ("skillsd_code", "skillsd", "sdar") are kept for backward compatibility.
METHOD_SPECS = {
    "pure_grpo": {"recipe": "none", "projection_mode": "none"},
    "pure_grpo_proj": {"recipe": "none", "projection_mode": "proj_grpo"},
    "skillsd_base": {"recipe": "skillsd", "projection_mode": "none"},
    "skillsd_cord": {"recipe": "skillsd", "projection_mode": "cord"},
    "skillsd_code": {"recipe": "skillsd", "projection_mode": "code"},
    "skillsd_code_local": {"recipe": "skillsd", "projection_mode": "code"},
    "skillsd_proj_opsd": {"recipe": "skillsd", "projection_mode": "proj_opsd"},
    "skillsd_proj_grpo": {"recipe": "skillsd", "projection_mode": "proj_grpo"},
    "skillsd_proj_both": {"recipe": "skillsd", "projection_mode": "proj_both"},
    "skillsd_proj_sum": {"recipe": "skillsd", "projection_mode": "proj_sum"},
    "skillsd_proj_opsd_both_drop": {"recipe": "skillsd", "projection_mode": "proj_opsd_both_drop"},
    "skillsd_proj_opsd_conflict": {"recipe": "skillsd", "projection_mode": "proj_opsd_conflict"},
    "skillsd_opsd_norm_match": {"recipe": "skillsd", "projection_mode": "opsd_norm_match"},
    "skillsd_code_causal": {"recipe": "skillsd", "projection_mode": "code_causal"},
    "skillsd_ent_bonus": {"recipe": "skillsd", "projection_mode": "none", "entropy_coeff": 0.005},
    "ep_rsi": {"recipe": "skillsd", "projection_mode": "code_causal", "rsi_enabled": True, "rsi_naive": False},
    "rsi_naive": {"recipe": "skillsd", "projection_mode": "none", "rsi_enabled": True, "rsi_naive": True},
    "skillsd": {"recipe": "skillsd", "projection_mode": "cord"},
    "sdar": {"recipe": "sdar", "projection_mode": "cord"},
}
METHODS = tuple(METHOD_SPECS.keys())
PROJECTION_MODES = (
    "none",
    "cord",
    "code",
    "code_causal",
    "proj_opsd",
    "proj_grpo",
    "proj_both",
    "proj_sum",
    "proj_opsd_both_drop",
    "proj_opsd_conflict",
    "opsd_norm_match",
)

TASKS = {
    "alfworld": {
        "env": "alfworld/AlfredTWEnv",
        "prompt_tokens": 2048,
        "mini_batch": 256,
        "max_steps": 50,
        "final_size": 128,
        "validation": "alfworld_validation.json",
        "test": "alfworld_validation.json",
    },
    "webshop": {
        "env": "Webshop",
        "prompt_tokens": 4096,
        "mini_batch": 64,
        "max_steps": 15,
        "final_size": 500,
        "validation": "webshop_validation.json",
        "test": "webshop_test.json",
    },
}
