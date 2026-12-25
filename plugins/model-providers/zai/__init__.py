"""ZAI / GLM provider profile.

GLM-4.5+ defaults to thinking ON, so ``reasoning_config`` is translated to
``extra_body.thinking``; GLM-5.2+ (5.2, 5.3, 5.4…) also take a native
``reasoning_effort`` (5.2: high/max; 5.3+: low..max).
"""

import re
from typing import Any

from agent import reasoning_effort as re_
from providers import register_provider
from providers.base import ProviderProfile

_GLM_VERSION_RE = re.compile(r"^glm-(\d+)(?:\.(\d+))?")
# Version-order lookup for the effort knob: also matches a relay-qualified id
# (``z-ai/glm-5.4``) and the dash/``p`` spellings (``glm-5-4``, ``glm-5p4``), while
# ``glm-130b`` (130 > 2 digits) and ``glm-4-32b-0414`` (size tag after the dash)
# must not read as versions.
_GLM_VERSION_SEARCH = re.compile(r"(?:^|/)glm-(\d{1,2})(?:[.p-](\d{1,2}))?(?![\db])")
# Alias spellings seen on relays (Fireworks ``glm-5p2``, ``zai-org-glm-5-2``…).
_GLM_5_3_TOKENS = ("glm-5.3", "glm-5-3", "glm-5p3")
_GLM_5_4_TOKENS = ("glm-5.4", "glm-5-4", "glm-5p4")
# Models on the graded low..max scale (5.3, 5.4…).
_GLM_GRADED_TOKENS = _GLM_5_3_TOKENS + _GLM_5_4_TOKENS
_GLM_5_2_TOKENS = ("glm-5.2", "glm-5-2", "glm-5p2") + _GLM_GRADED_TOKENS


def _model_supports_thinking(model: str | None) -> bool:
    """GLM thinking-capable model families: glm-4.5 and later (4.5, 4.6, 5…)."""
    match = _GLM_VERSION_RE.match((model or "").strip().lower())
    return bool(match) and (int(match.group(1)), int(match.group(2) or 0)) >= (4, 5)


def _has_token(model: str | None, tokens: tuple[str, ...]) -> bool:
    m = (model or "").strip().lower()
    return any(token in m for token in tokens)


def _glm_version_at_least(model: str | None, minimum: tuple[int, int]) -> bool:
    """Version-order the plain ``glm-X.Y`` id (and its relay-qualified / dash / ``p``
    spellings). Token lists only cover spellings seen so far; a new release
    (``glm-5.4`` after 5.3 shipped) must not wait for its alias spellings to be
    discovered before it gets its native effort knob. ``glm-5-turbo`` parses as
    5.0 and stays below 5.2."""
    match = _GLM_VERSION_SEARCH.search((model or "").strip().lower())
    return bool(match) and (int(match.group(1)), int(match.group(2) or 0)) >= minimum


def _takes_reasoning_effort(model: str | None) -> bool:
    """GLM-5.2+ expose a native ``reasoning_effort``."""
    return _has_token(model, _GLM_5_2_TOKENS) or _glm_version_at_least(model, (5, 2))


def _has_graded_scale(model: str | None) -> bool:
    """GLM-5.3+ accept the graded low..max scale (and reject disabled thinking)."""
    return _has_token(model, _GLM_GRADED_TOKENS) or _glm_version_at_least(model, (5, 3))


def _graded_efforts(model: str | None) -> tuple[tuple[str, ...], dict[str, str], str]:
    """``(efforts, overrides, floor)`` for a graded model: 5.4 drops ``medium`` (standard
    endpoint answers 1210 to it), 5.3 keeps the full low..max scale."""
    if _has_token(model, _GLM_5_4_TOKENS) or _glm_version_at_least(model, (5, 4)):
        return re_.GLM54_EFFORTS, re_.GLM54_OVERRIDES, "low"
    return re_.GLM53_EFFORTS, re_.GLM53_OVERRIDES, "low"


def _glm_5_2_reasoning_effort(reasoning_config: dict | None, *, model: str | None = None) -> str | None:
    """Hermes effort -> GLM vocabulary (5.2: high/max; 5.3: low..max; 5.4: low/high/max). Below-floor
    efforts clamp to the floor; disabled/unset leaves the server default."""
    effort = re_.requested_effort(reasoning_config)
    if effort is None or effort == "none":
        return None
    if _has_graded_scale(model):
        efforts, overrides, floor = _graded_efforts(model)
    else:
        efforts, overrides, floor = re_.GLM52_EFFORTS, re_.GLM52_OVERRIDES, "high"
    clamped = re_.clamp_effort(effort, efforts, overrides)
    return clamped if clamped in efforts else floor


class ZaiProfile(ProviderProfile):
    """Z.AI / GLM — extra_body.thinking on/off + GLM-5.2+ reasoning_effort."""

    def runtime_base_url(self, *, api_key: str, default: str, env_url: str) -> str:
        if env_url or not api_key:
            return env_url or default
        from hermes_cli.auth_zai_kimi import detect_cached_zai_base_url
        return detect_cached_zai_base_url(api_key, default)

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, model: str | None = None, **context
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        extra_body: dict[str, Any] = {}
        top_level: dict[str, Any] = {}
        is_5_2 = _takes_reasoning_effort(model)
        if not _model_supports_thinking(model) and not is_5_2:
            return extra_body, top_level
        # Only emit when the user expressed a preference (server default = enabled).
        if isinstance(reasoning_config, dict):
            enabled = reasoning_config.get("enabled") is not False
            if not enabled and _has_graded_scale(model):
                # GLM-5.3 rejects disabled thinking; low is its lightest supported mode.
                enabled = True
                top_level["reasoning_effort"] = "low"
            # Preserved Thinking: with thinking on, the standard endpoint drops replayed prior-turn
            # reasoning_content unless clear_thinking is false (docs.z.ai/guides/capabilities/thinking-mode).
            extra_body["thinking"] = {"type": "enabled", "clear_thinking": False} if enabled else {"type": "disabled"}
        if is_5_2:
            effort = _glm_5_2_reasoning_effort(reasoning_config, model=model)
            if effort is not None:
                top_level["reasoning_effort"] = effort
        return extra_body, top_level


zai = ZaiProfile(
    name="zai", aliases=("glm", "z-ai", "z.ai", "zhipu"),
    env_vars=("GLM_API_KEY", "ZAI_API_KEY", "Z_AI_API_KEY"), display_name="Z.AI (GLM)",
    description="Z.AI / GLM — Zhipu AI models", signup_url="https://z.ai/",
    fallback_models=("glm-5.2", "glm-5", "glm-4-9b"), base_url="https://api.z.ai/api/paas/v4",
    default_aux_model="glm-4.5-flash",
)

register_provider(zai)
