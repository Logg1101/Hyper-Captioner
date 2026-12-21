"""
Comprehensive audit and regression test suite for JoyCaption training caption pipeline:
- Deterministic tag cleaning and deduplication
- Trigger-word insertion and underscore normalization
- Singular/plural and synonymous redundancy consolidation
- Preservation of distinct anatomical and descriptive tags
- Prompt validation (no hardcoded concept bias)
- Caption inspector status and persistence synchronization
- Regression test on original problematic mermaid caption
"""

import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from captioner import (
    _SUBJECT_PROMPTS,
    build_final_caption,
    clean_tags,
    get_joycaption_prompt,
)
from hyper_captioner.api.app import app


# ============================================================================
# 1. Tag Cleaning & Normalization Unit Tests
# ============================================================================

def test_clean_tags_exact_duplicates():
    """Exact duplicate tags must be removed preserving the first occurrence."""
    raw = "1girl, solo, 1girl, solo, smile, looking_at_viewer, smile"
    cleaned = clean_tags(raw)
    assert cleaned == "1girl, solo, smile, looking_at_viewer"


def test_clean_tags_case_and_whitespace():
    """Case variations and irregular whitespace must be normalized consistently."""
    raw = "  1Girl ,  SOLO  , looking_at_viewer ,   Smile  "
    cleaned = clean_tags(raw)
    assert cleaned == "1girl, solo, looking_at_viewer, smile"


def test_clean_tags_leading_trailing_underscores():
    """Leading and trailing underscores on tags must be stripped."""
    raw = "_mermaidconcept, _mercon_, __monster_girl__, fins_, _head_fins"
    cleaned = clean_tags(raw)
    assert cleaned == "mermaidconcept, mercon, monster_girl, fins, head_fins"


def test_clean_tags_strips_leaked_json_syntax():
    """Leaked model JSON/dict category key headers, quotes, and brackets must be sanitized."""
    raw = 'Rio, 1girl, solo, identity":_["1girl, solo"], breasts, appearance":_["long_black_hair, red_eyes"], clothing":_["frilled_bra"], pose":_["standing"]'
    cleaned = clean_tags(raw, trigger_word="Rio")
    assert "identity" not in cleaned
    assert "appearance" not in cleaned
    assert "clothing" not in cleaned
    assert "pose" not in cleaned
    assert '"' not in cleaned
    assert '[' not in cleaned
    assert ']' not in cleaned
    assert ':' not in cleaned
    assert cleaned == "rio, 1girl, solo, long_black_hair, red_eyes, frilled_bra, standing"


def test_clean_tags_formatting_variants_deduplicated():
    """Variants like _mermaidconcept and mermaidconcept must be treated as duplicates."""
    raw = "mermaidconcept, _mermaidconcept, mermaid_concept"
    cleaned = clean_tags(raw)
    # The first appearance establishes the token; formatting variants are collapsed
    tags = [t.strip() for t in cleaned.split(",")]
    assert len(tags) == 1
    assert tags[0] in {"mermaidconcept", "mermaid_concept"}


def test_clean_tags_trigger_deduplication_single():
    """Configured trigger word must appear exactly once at the beginning."""
    raw = "mercon, mermaid, mercon, underwater, fish_tail"
    cleaned = clean_tags(raw, trigger_word="mercon")
    assert cleaned.startswith("mercon,")
    assert cleaned.count("mercon") == 1
    assert "mermaid" in cleaned
    assert "underwater" in cleaned
    assert "fish_tail" in cleaned


def test_clean_tags_trigger_insertion_when_absent():
    """When the trigger word is absent from generated tags, it must be inserted once."""
    raw = "mermaid, underwater, fish_tail"
    cleaned = clean_tags(raw, trigger_word="mercon")
    assert cleaned == "mercon, mermaid, underwater, fish_tail"


def test_clean_tags_multiword_and_comma_trigger():
    """Multi-token trigger words must be inserted once without duplicate fragments."""
    raw = "mercon, mermaidconcept, mercon, _mermaidconcept, monster_girl, underwater"
    cleaned = clean_tags(raw, trigger_word="mercon, mermaidconcept")
    tags = [t.strip() for t in cleaned.split(",")]
    assert tags[:2] == ["mercon", "mermaidconcept"]
    assert tags.count("mercon") == 1
    assert tags.count("mermaidconcept") == 1
    assert "_mermaidconcept" not in tags
    assert "monster_girl" in tags
    assert "underwater" in tags


def test_clean_tags_trigger_does_not_corrupt_legitimate_substring_tags():
    """A trigger like 'cat' must not delete or corrupt tags like 'cat_ears' or 'black_cat'."""
    raw = "cat_ears, black_cat, sitting"
    cleaned = clean_tags(raw, trigger_word="cat")
    assert cleaned == "cat, cat_ears, black_cat, sitting"


def test_clean_tags_singular_plural_consolidation():
    """Singular and plural variants of the same concept must consolidate cleanly."""
    raw = "bubbles, bubble, scale, scales, fin, fins, sparkle, sparkles"
    cleaned = clean_tags(raw)
    tags = set(t.strip() for t in cleaned.split(","))
    assert "bubble" not in tags
    assert "bubbles" in tags
    assert "scale" not in tags
    assert "scales" in tags
    assert "fin" not in tags
    assert "fins" in tags
    assert "sparkle" not in tags
    assert "sparkles" in tags


def test_clean_tags_preserves_distinct_anatomical_descriptors():
    """Distinct anatomical modifiers such as 'fins' and 'head_fins' must both be kept."""
    raw = "fins, head_fins, fish_scales, pinkish_scales, iridescent_scales"
    cleaned = clean_tags(raw)
    tags = [t.strip() for t in cleaned.split(",")]
    assert "fins" in tags
    assert "head_fins" in tags
    assert "fish_scales" in tags
    assert "pinkish_scales" in tags
    assert "iridescent_scales" in tags


def test_clean_tags_redundant_texture_tags_removed():
    """Redundant <tag>_texture tags must be pruned when the base noun is present."""
    raw = "water, water_texture, lace, lace_texture, scales, scale_texture, gold"
    cleaned = clean_tags(raw)
    tags = set(t.strip() for t in cleaned.split(","))
    assert "water" in tags
    assert "water_texture" not in tags
    assert "lace" in tags
    assert "lace_texture" not in tags
    assert "scales" in tags
    assert "scale_texture" not in tags
    assert "gold" in tags


def test_clean_tags_empty_and_malformed_input():
    """Empty strings, whitespace, or pure punctuation tags must result in empty output."""
    assert clean_tags("") == ""
    assert clean_tags("   ") == ""
    assert clean_tags(",,, __ , -- , ...") == ""
    assert clean_tags(None) == ""


def test_clean_tags_idempotent():
    """Cleaning an already cleaned caption must produce the exact same result."""
    raw = "mercon, monster_girl, fins, head_fins, bubbles, scales, fish_scales, water, red"
    once = clean_tags(raw, trigger_word="mercon")
    twice = clean_tags(once, trigger_word="mercon")
    assert once == twice


# ============================================================================
# 2. Regression Test on Problematic Mermaid Caption
# ============================================================================

def test_problematic_mermaid_caption_regression():
    """
    Original problematic caption from user report:
    mercon, mermaidconcept, mercon, _mermaidconcept, monster_girl, fins, head_fins,
    bubbles, bubble, scales, stomach, air_bubble, gem, tiara, hand_up, bracelet,
    fish_scales, lace, gold, water, lace_texture, scale_texture, water_texture,
    pinkish_scales, red, white, fantasy_character, mermaid
    """
    problematic = (
        "mercon, mermaidconcept, mercon, _mermaidconcept, monster_girl, fins, head_fins, "
        "bubbles, bubble, scales, stomach, air_bubble, gem, tiara, hand_up, bracelet, "
        "fish_scales, lace, gold, water, lace_texture, scale_texture, water_texture, "
        "pinkish_scales, red, white, fantasy_character, mermaid"
    )

    cleaned = clean_tags(problematic, trigger_word="mercon")
    tags = [t.strip() for t in cleaned.split(",")]

    # 1. Trigger appears exactly once at the beginning
    assert tags[0] == "mercon"
    assert tags.count("mercon") == 1

    # 2. Conflicting malformed trigger variant is cleaned
    assert "_mermaidconcept" not in tags
    assert tags.count("mermaidconcept") == 1

    # 3. Duplicate bubble/bubbles consolidated
    assert "bubble" not in tags
    assert "bubbles" in tags

    # 4. Redundant texture tags pruned
    assert "lace_texture" not in tags
    assert "scale_texture" not in tags
    assert "water_texture" not in tags

    # 5. Meaningful descriptive and anatomical tags preserved
    expected_survivors = [
        "monster_girl", "fins", "head_fins", "scales", "stomach", "air_bubble",
        "gem", "tiara", "hand_up", "bracelet", "fish_scales", "lace", "gold",
        "water", "pinkish_scales", "red", "white", "fantasy_character", "mermaid"
    ]
    for tag in expected_survivors:
        assert tag in tags, f"Expected tag '{tag}' missing from cleaned output!"


# ============================================================================
# 3. build_final_caption Tests
# ============================================================================

def test_build_final_caption_does_not_duplicate_trigger():
    """build_final_caption must prepend trigger without duplicating it."""
    gen = "mercon, solo, long_hair, blue_eyes, smile"
    final = build_final_caption(gen, trigger_word="mercon")
    tags = [t.strip() for t in final.split(",")]
    assert tags[0] == "mercon"
    assert tags.count("mercon") == 1


def test_build_final_caption_integrates_custom_tags():
    """Custom tags must be merged cleanly without duplication."""
    gen = "1girl, solo, smile, standing"
    final = build_final_caption(gen, custom_tags="outdoors, sunlight", trigger_word="my_trigger")
    tags = [t.strip() for t in final.split(",")]
    assert tags[0] == "my_trigger"
    assert "outdoors" in tags
    assert "sunlight" in tags
    assert "1girl" in tags


# ============================================================================
# 4. Category Prompts Validation
# ============================================================================

def test_category_prompts_no_hardcoded_concept_bias():
    """The Concept prompt must not hardcode mermaid-specific or other specific bias."""
    concept_prompt = _SUBJECT_PROMPTS.get("Concept", "")
    assert "mermaid" not in concept_prompt.lower(), "Concept prompt must not contain hardcoded mermaid bias!"


def test_all_categories_defined_and_tag_focused():
    """All 6 required categories must be defined and specify Danbooru tag output."""
    required = ["Character", "Style", "Pose", "Lighting", "Concept", "General"]
    for cat in required:
        assert cat in _SUBJECT_PROMPTS, f"Category '{cat}' missing from _SUBJECT_PROMPTS!"
        p = _SUBJECT_PROMPTS[cat]
        assert "comma-separated" in p.lower()
        assert "tags" in p.lower()


def test_get_joycaption_prompt_flux_mode():
    """Flux mode must request natural language prose, not Danbooru tags."""
    flux_p = get_joycaption_prompt("General", "Flux (Natural Language)", trigger_word="test_char")
    assert "natural language prose" in flux_p.lower()
    assert "test_char" in flux_p


# ============================================================================
# 5. Inspector & Persistence State Synchronization Tests
# ============================================================================

@pytest.fixture
def client():
    return TestClient(app)


def test_api_review_item_has_caption_status_true(client, tmp_path):
    """When a .txt file exists with content, api_review_item must report has_caption=True."""
    img_p = tmp_path / "sample_img.png"
    Image.new("RGB", (32, 32), color="red").save(img_p)
    txt_p = tmp_path / "sample_img.txt"
    txt_p.write_text("1girl, solo, smiling", encoding="utf-8")

    res = client.get(f"/api/review/item?image_path={img_p.as_posix()}")
    assert res.status_code == 200
    data = res.json()
    assert data["has_caption"] is True
    assert data["caption"] == "1girl, solo, smiling"


def test_api_review_item_has_caption_status_false(client, tmp_path):
    """When no .txt file exists, api_review_item must report has_caption=False."""
    img_p = tmp_path / "uncaptioned_img.png"
    Image.new("RGB", (32, 32), color="blue").save(img_p)

    res = client.get(f"/api/review/item?image_path={img_p.as_posix()}")
    assert res.status_code == 200
    data = res.json()
    assert data["has_caption"] is False
    assert data["caption"] == ""


def test_api_review_save_synchronizes_status_and_audit(client, tmp_path):
    """Saving an edited caption writes to .txt and synchronizes audit provenance."""
    img_p = tmp_path / "edit_img.png"
    Image.new("RGB", (32, 32), color="green").save(img_p)

    save_payload = {
        "image_path": str(img_p.as_posix()),
        "caption": "my_char, 1girl, blue_dress, smiling",
        "locked_tags": ["my_char"],
    }
    save_res = client.post("/api/review/save", json=save_payload)
    assert save_res.status_code == 200
    save_data = save_res.json()
    assert save_data["status"] == "ok"

    # Now verify via /api/review/item
    item_res = client.get(f"/api/review/item?image_path={img_p.as_posix()}")
    assert item_res.status_code == 200
    item_data = item_res.json()
    assert item_data["has_caption"] is True
    assert item_data["caption"] == "my_char, 1girl, blue_dress, smiling"

    # Verify provenance tokens match the saved caption
    token_texts = [t["text"] for t in item_data["tokens"]]
    assert "my_char" in token_texts
    assert "1girl" in token_texts
    assert "blue_dress" in token_texts
    assert "smiling" in token_texts

# ============================================================================
# 6. Concept LoRA Training Pipeline & WD14 Isolation Tests
# ============================================================================

def test_clean_tags_trigger_hygiene_removes_concept_variants():
    """Redundant variants and trigger fragments like <trigger>_concept must be dropped."""
    raw = "mercon, mercon_concept, merconconcept, concept_mercon, underwater, bubbles"
    cleaned = clean_tags(raw, trigger_word="mercon")
    tags = [t.strip() for t in cleaned.split(",")]
    assert tags[0] == "mercon"
    assert tags.count("mercon") == 1
    assert "mercon_concept" not in tags
    assert "merconconcept" not in tags
    assert "concept_mercon" not in tags
    assert "underwater" in tags
    assert "bubbles" in tags


def test_build_final_caption_concept_blacklist_interception():
    """Concept blacklist must act as a hard interceptor across generated and WD14 tags."""
    gen_text = "1girl, solo, mermaid, fish_tail, fins, scales, long_blue_hair, looking_at_viewer"
    wd14_tags = ["mermaid", "fish_tail", "fins", "scales", "underwater", "bubbles", "upper_body"]
    
    # Blacklist with spaces and underscores mixed
    blacklist = "mermaid, fish tail, fins, scales"
    
    caption = build_final_caption(
        gen_text,
        trigger_word="mercon",
        wd14_tags=wd14_tags,
        subject_type="Concept",
        concept_blacklist=blacklist,
        quality_boosters=False,
    )
    tags = [t.strip() for t in caption.split(",")]
    
    # Trigger is first and single
    assert tags[0] == "mercon"
    assert tags.count("mercon") == 1
    
    # Zero blacklisted tokens slip through
    assert "mermaid" not in tags
    assert "fish_tail" not in tags
    assert "fish tail" not in tags
    assert "fins" not in tags
    assert "fin" not in tags
    assert "scales" not in tags
    assert "scale" not in tags
    
    # Legitimate non-concept tags survive
    assert "1girl" in tags
    assert "solo" in tags
    assert "long_blue_hair" in tags
    assert "looking_at_viewer" in tags
    assert "underwater" in tags
    assert "bubbles" in tags
    assert "upper_body" in tags


def test_build_final_caption_wd14_isolation_in_concept_mode():
    """In Concept mode, WD14 only contributes composition, framing, and environment tags."""
    gen_text = "1girl, solo, smile, standing"
    # WD14 includes character anatomy, clothing, concept traits, plus comp/env tags
    wd14_tags = [
        "mermaid", "fish_tail", "breasts", "maid_dress", "blue_eyes", "ponytail",
        "upper_body", "looking_at_viewer", "indoors", "underwater", "bubbles", "simple_background"
    ]
    caption = build_final_caption(
        gen_text,
        trigger_word="mercon",
        wd14_tags=wd14_tags,
        subject_type="Concept",
        concept_blacklist=["mermaid", "fish_tail"],
        quality_boosters=False,
    )
    tags = [t.strip() for t in caption.split(",")]
    
    # Character features from WD14 should NOT be injected in Concept mode
    assert "breasts" not in tags
    assert "maid_dress" not in tags
    assert "blue_eyes" not in tags
    assert "ponytail" not in tags
    assert "mermaid" not in tags
    assert "fish_tail" not in tags
    
    # Composition and environment tags from WD14 should be preserved
    assert "upper_body" in tags
    assert "looking_at_viewer" in tags
    assert "indoors" in tags
    assert "underwater" in tags
    assert "bubbles" in tags
    assert "simple_background" in tags


def test_subject_prompt_concept_surrounding_instructions():
    """Concept prompt must instruct model to describe surrounding context and NOT core concept traits."""
    prompt = _SUBJECT_PROMPTS["Concept"]
    prompt_lower = prompt.lower()
    
    assert "surrounding" in prompt_lower
    assert "demographics" in prompt_lower or "1girl" in prompt_lower
    assert "clothing" in prompt_lower or "outfit" in prompt_lower
    assert "gaze" in prompt_lower or "expression" in prompt_lower
    assert "pose" in prompt_lower or "posture" in prompt_lower
    assert "background" in prompt_lower or "environment" in prompt_lower
    assert "lighting" in prompt_lower
    assert "do not tag the core conceptual subject" in prompt_lower
    assert "trigger word represents" in prompt_lower or "trigger word" in prompt_lower


def test_is_composition_or_environment_tag_blocks_clothing_and_anatomy_suffixes():
    from captioner import is_composition_or_environment_tag

    assert is_composition_or_environment_tag("upper_body") is True
    assert is_composition_or_environment_tag("white_background") is True
    assert is_composition_or_environment_tag("brick_wall") is True
    assert is_composition_or_environment_tag("dress_room") is False
    assert is_composition_or_environment_tag("skirt_view") is False
    assert is_composition_or_environment_tag("arm_wall") is False
    assert is_composition_or_environment_tag("1girl_shot") is False

