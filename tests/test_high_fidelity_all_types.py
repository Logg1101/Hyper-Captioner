"""
Unit tests verifying high-fidelity Danbooru-style captioning across all subject types,
presets, LoRA strategies, and mode contracts, regardless of what is selected.
"""

import pytest

from captioner import _SUBJECT_PROMPTS, build_final_caption, get_joycaption_prompt
from hyper_captioner.caption_modes.registry import get_caption_mode, list_caption_modes
from hyper_captioner.core.types import (
    CaptionFormat,
    CaptionMode,
    FactItem,
    LoRAStrategy,
    SemanticCategory,
    StructuredVisualFacts,
    TriggerConfig,
)
from hyper_captioner.engines.joycaption import build_stage1_extraction_prompt, build_system_prompt
from hyper_captioner.pipeline.presets import DEFAULT_PRESETS, PresetManager


# ============================================================================
# 1. Tests for captioner.py: _SUBJECT_PROMPTS and get_joycaption_prompt
# ============================================================================


def test_subject_prompts_contains_all_core_and_extended_types():
    """Verifies _SUBJECT_PROMPTS covers Character, Style, Pose, Concept, Lighting, Outfit, and General."""
    required_types = {"Character", "Style", "Pose", "Concept", "Lighting", "Outfit", "General"}
    assert required_types.issubset(set(_SUBJECT_PROMPTS.keys()))

    for st in required_types:
        prompt = _SUBJECT_PROMPTS[st]
        assert "Danbooru" in prompt or "booru-style" in prompt
        assert "comma-separated" in prompt
        assert "lowercase" in prompt
        assert "Do not write natural-language prose" in prompt or "Do not write natural-language" in prompt or "Do NOT write natural-language" in prompt
        assert "mermaid" not in prompt.lower()  # Ensure zero hardcoded concept bias


@pytest.mark.parametrize(
    "raw_type, expected_key",
    [
        ("Character", "Character"),
        ("character", "Character"),
        ("CHARACTER", "Character"),
        ("Style", "Style"),
        ("style", "Style"),
        ("Pose", "Pose"),
        ("pose", "Pose"),
        ("Concept", "Concept"),
        ("concept", "Concept"),
        ("Lighting", "Lighting"),
        ("lighting", "Lighting"),
        ("Outfit", "Outfit"),
        ("outfit", "Outfit"),
        ("clothing", "Outfit"),
        ("costume", "Outfit"),
        ("fashion", "Outfit"),
        ("General", "General"),
        ("general", "General"),
        ("standard", "General"),
        ("hybrid", "General"),
        ("tag", "General"),
        ("Danbooru Tag Only", "General"),
        ("custom", "General"),
        ("", "General"),
        (None, "General"),
    ],
)
def test_get_joycaption_prompt_case_insensitivity_and_aliases(raw_type, expected_key):
    """Ensures get_joycaption_prompt resolves any casing, alias, or preset name to high-fidelity prompts."""
    prompt = get_joycaption_prompt(
        subject_type=raw_type,
        text_style="High-Fidelity Danbooru (Multi-Layer / Illustrious / Pony)",
        trigger_word="",
    )
    assert prompt == _SUBJECT_PROMPTS[expected_key]
    assert "comma-separated" in prompt
    assert "lowercase" in prompt


def test_get_joycaption_prompt_flux_mode_remains_prose():
    """Ensures Flux Natural Language mode produces natural language instructions."""
    prompt = get_joycaption_prompt(
        subject_type="Character",
        text_style="Flux (Natural Language)",
        trigger_word="myhero",
    )
    assert "natural language prose" in prompt
    assert "myhero" in prompt


def test_build_final_caption_case_insensitive_handling():
    """Verifies build_final_caption handles subject_type casing without skipping filtering."""
    # Style mode lowercase
    raw_style = "cel_shading, 1girl, vibrant_colors, long_hair, soft_lighting"
    cleaned_style = build_final_caption(raw_style, subject_type="style", quality_boosters=False)
    assert "cel_shading" in cleaned_style
    assert "vibrant_colors" in cleaned_style
    assert "soft_lighting" in cleaned_style
    assert "1girl" not in cleaned_style
    assert "long_hair" not in cleaned_style

    # Outfit mode lowercase
    raw_outfit = "1girl, solo, maid_dress, white_apron, blue_eyes, frilled_collar"
    cleaned_outfit = build_final_caption(raw_outfit, subject_type="outfit", quality_boosters=False)
    assert "maid_dress" in cleaned_outfit
    assert "white_apron" in cleaned_outfit
    assert "frilled_collar" in cleaned_outfit
    assert "1girl" not in cleaned_outfit
    assert "blue_eyes" not in cleaned_outfit


# ============================================================================
# 2. Tests for hyper_captioner/engines/joycaption.py
# ============================================================================


@pytest.mark.parametrize(
    "mode, strategy",
    [
        (CaptionMode.TAG, LoRAStrategy.STYLE),
        (CaptionMode.TAG, LoRAStrategy.CONCEPT),
        (CaptionMode.TAG, LoRAStrategy.CHARACTER),
        (CaptionMode.TAG, LoRAStrategy.GENERAL),
        (CaptionMode.TAG, LoRAStrategy.CUSTOM),
        (CaptionMode.HYBRID, LoRAStrategy.STYLE),
        (CaptionMode.HYBRID, LoRAStrategy.CONCEPT),
        (CaptionMode.HYBRID, LoRAStrategy.CHARACTER),
        (CaptionMode.HYBRID, LoRAStrategy.GENERAL),
        (CaptionMode.HYBRID, LoRAStrategy.CUSTOM),
    ],
)
def test_hyper_joycaption_build_system_prompt_all_tag_modes(mode, strategy):
    """Verifies that all tag-based and hybrid generation combinations produce high-fidelity Danbooru prompts."""
    prompt = build_system_prompt(caption_mode=mode, lora_strategy=strategy)
    assert "high-fidelity" in prompt.lower() or "danbooru" in prompt.lower()
    assert "comma-separated" in prompt
    assert "lowercase" in prompt
    assert "No natural-language sentences" in prompt


def test_hyper_joycaption_build_stage1_extraction_prompt_specifies_danbooru():
    """Verifies Stage 1 extraction prompt explicitly requests Danbooru-style tags."""
    prompt = build_stage1_extraction_prompt()
    assert "Danbooru-style tags" in prompt
    assert "lowercase, snake_case" in prompt


# ============================================================================
# 3. Tests for hyper_captioner/caption_modes/general.py and aliases
# ============================================================================


def test_general_mode_registered_and_contract():
    """Checks that GeneralMode is registered in the registry and includes full category coverage."""
    mode = get_caption_mode("general")
    assert mode.name == "general"
    assert SemanticCategory.IDENTITY in mode.include_categories
    assert SemanticCategory.APPEARANCE in mode.include_categories
    assert SemanticCategory.CLOTHING in mode.include_categories
    assert SemanticCategory.POSE in mode.include_categories
    assert SemanticCategory.OBJECTS in mode.include_categories
    assert SemanticCategory.ENVIRONMENT in mode.include_categories
    assert SemanticCategory.LIGHTING in mode.include_categories
    assert SemanticCategory.STYLE in mode.include_categories
    assert SemanticCategory.QUALITY in mode.exclude_categories
    assert SemanticCategory.UNCERTAINTY in mode.exclude_categories

    instr = mode.build_extraction_instructions()
    assert "high-fidelity" in instr.lower()
    assert "danbooru" in instr.lower()


@pytest.mark.parametrize("alias", ["general", "standard", "hybrid", "tag", "lighting", "clothing", "costume", "fashion"])
def test_get_caption_mode_aliases(alias):
    """Verifies that mode aliases resolve cleanly without throwing KeyError."""
    mode = get_caption_mode(alias)
    assert mode is not None
    assert hasattr(mode, "name")


def test_default_presets_danbooru_uses_general_mode():
    """Ensures Danbooru Tag Only and General / Standard presets map to GeneralMode."""
    presets = DEFAULT_PRESETS
    assert "Danbooru Tag Only" in presets
    assert presets["Danbooru Tag Only"].caption_mode == "general"
    assert "General / Standard" in presets
    assert presets["General / Standard"].caption_mode == "general"
