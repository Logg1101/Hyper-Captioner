"""
Unit and integration tests for Style mode and tag system unpruning.
Verifies that:
1. Style tags are comprehensively retained and not pruned (art mediums, aesthetics, rendering, linework, etc.).
2. Character details (demographics, identity, physical traits, garments, props) are strictly excluded in Style mode.
3. WD14 style tags are enabled and properly ingested in Style mode.
4. Rich multi-descriptor tags in other modes are preserved without aggressive synonym pruning.
"""

import json
from unittest.mock import MagicMock
from PIL import Image
import pytest

from captioner import (
    build_final_caption,
    clean_tags,
    is_character_detail,
    is_style_tag,
    META_TAG_BLACKLIST,
)
from hyper_captioner.caption_modes.registry import get_caption_mode
from hyper_captioner.core.types import (
    CaptionFormat,
    FactItem,
    PresetConfig,
    SemanticCategory,
    StructuredVisualFacts,
    TriggerConfig,
    ValidationStatus,
)
from hyper_captioner.dataset.manager import DatasetPipeline
from hyper_captioner.pipeline.builder import CaptionBuilder
from hyper_captioner.pipeline.semantic_filter import SemanticFilter
from hyper_captioner.pipeline.stage1_extractor import Stage1Extractor
from hyper_captioner.pipeline.validator import SemanticValidator


# ============================================================================
# 1. captioner.py Tests
# ============================================================================

def test_captioner_photo_tags_not_blacklisted():
    """Photographic and visual style tags must not be blacklisted."""
    assert "photo" not in META_TAG_BLACKLIST
    assert "photo (medium)" not in META_TAG_BLACKLIST
    assert "screencap" not in META_TAG_BLACKLIST


def test_captioner_style_tag_classifiers():
    """Verify is_style_tag and is_character_detail accuracy."""
    # Style tags
    assert is_style_tag("monochrome")
    assert is_style_tag("watercolor_(medium)")
    assert is_style_tag("retro_artstyle")
    assert is_style_tag("traditional_media")
    assert is_style_tag("cel_shading")
    assert is_style_tag("clean_lineart")
    assert is_style_tag("ukiyo-e")
    assert is_style_tag("ukiyo_e")
    assert is_style_tag("woodblock_print")
    assert is_style_tag("rembrandt_lighting")
    assert is_style_tag("chiaroscuro")
    assert is_style_tag("baroque")
    assert is_style_tag("sfumato")

    # Character details
    assert is_character_detail("1girl")
    assert is_character_detail("solo")
    assert is_character_detail("blue_eyes")
    assert is_character_detail("pink_hair")
    assert is_character_detail("maid_dress")
    assert is_character_detail("holding_sword")
    assert is_character_detail("looking_at_viewer")


def test_captioner_build_final_caption_style_mode_unpruned_with_wd14():
    """
    In Style mode, build_final_caption must:
    - Retain all style tags from JoyCaption and WD14 without pruning.
    - Strictly exclude character identity, clothing, and bodily features.
    """
    gen_caption = "retro anime style, clean lineart, blue eyes, pink hair, maid dress, cel shading"
    wd14_sample = [
        "1girl",
        "solo",
        "traditional_media",
        "watercolor_(medium)",
        "monochrome",
        "large_breasts",
        "black_skirt",
        "sketch",
    ]

    final = build_final_caption(
        generated_caption=gen_caption,
        custom_tags="vintage aesthetic",
        trigger_word="AestheticLora",
        wd14_tags=wd14_sample,
        keep_underscores=True,
        subject_type="Style",
        allow_synonyms=True,
    )

    tags = [t.strip() for t in final.split(",")]

    # Style tags must be present
    assert "retro_anime_style" in tags
    assert "clean_lineart" in tags
    assert "cel_shading" in tags
    assert "vintage_aesthetic" in tags
    assert "traditional_media" in tags
    assert "watercolor_(medium)" in tags
    assert "monochrome" in tags
    assert "sketch" in tags

    # Character details must be strictly excluded
    assert "blue_eyes" not in tags
    assert "pink_hair" not in tags
    assert "maid_dress" not in tags
    assert "1girl" not in tags
    assert "solo" not in tags
    assert "large_breasts" not in tags
    assert "black_skirt" not in tags


def test_captioner_clean_tags_preserves_descriptors():
    """In other modes, rich descriptors and synonyms must be preserved."""
    raw = "large_breasts, medium_breasts, blue_eyes, glowing_eyes, black_dress, lace_dress"
    cleaned = clean_tags(raw, keep_underscores=True, allow_synonyms=True)
    tags = [t.strip() for t in cleaned.split(",")]

    assert "black_dress" in tags
    assert "lace_dress" in tags
    assert "blue_eyes" in tags


# ============================================================================
# 2. HyperCaptioner V2 Pipeline Tests
# ============================================================================

def test_stage1_extractor_categorizes_wd14_style_tags():
    """Stage1Extractor must categorize WD14 style tags as STYLE/RENDERING/TEXTURE instead of OBJECTS."""
    extractor = Stage1Extractor()
    wd14_data = [
        ("watercolor (medium)", 0.85, 0),
        ("traditional media", 0.90, 0),
        ("retro artstyle", 0.88, 0),
        ("sketch", 0.92, 0),
        ("cross-hatching", 0.80, 0),
        ("cel shading", 0.86, 0),
        ("canvas grain", 0.78, 0),
        ("1girl", 0.98, 4),
        ("maid dress", 0.89, 0),
    ]

    facts = extractor.extract(joycaption_raw="", wd14_tags=wd14_data)

    facts_by_cat = facts.facts_by_category
    style_facts = [f.text for f in facts_by_cat.get(SemanticCategory.STYLE, [])]
    rendering_facts = [f.text for f in facts_by_cat.get(SemanticCategory.RENDERING, [])]
    texture_facts = [f.text for f in facts_by_cat.get(SemanticCategory.TEXTURE, [])]

    # Verify style categorizations
    assert "watercolor (medium)" in style_facts
    assert "traditional media" in style_facts
    assert "retro artstyle" in style_facts
    assert "sketch" in style_facts

    assert "cel shading" in rendering_facts
    assert "cross-hatching" in style_facts or "cross-hatching" in rendering_facts
    assert "canvas grain" in texture_facts

    # Verify character details are NOT in style categories
    assert "1girl" not in style_facts
    assert "maid dress" not in style_facts


def test_semantic_filter_preserves_all_style_tags_without_pruning():
    """
    SemanticFilter in style mode must keep all style tags unpruned while
    strictly excluding character details.
    """
    facts = StructuredVisualFacts(
        facts_by_category={
            SemanticCategory.STYLE: [
                FactItem(id="s1", text="retro anime aesthetic", primary_category=SemanticCategory.STYLE),
                FactItem(id="s2", text="chibi artstyle", primary_category=SemanticCategory.STYLE),
                FactItem(id="s3", text="traditional media", primary_category=SemanticCategory.STYLE),
                FactItem(id="s4", text="manga linework", primary_category=SemanticCategory.STYLE),
            ],
            SemanticCategory.RENDERING: [
                FactItem(id="r1", text="soft cel shading", primary_category=SemanticCategory.RENDERING),
                FactItem(id="r2", text="clean line art", primary_category=SemanticCategory.RENDERING),
                FactItem(id="r3", text="subsurface scattering", primary_category=SemanticCategory.RENDERING),
            ],
            SemanticCategory.LIGHTING: [
                FactItem(id="l1", text="dramatic rim lighting", primary_category=SemanticCategory.LIGHTING),
                FactItem(id="l2", text="volumetric god rays", primary_category=SemanticCategory.LIGHTING),
            ],
            SemanticCategory.TEXTURE: [
                FactItem(id="t1", text="canvas grain", primary_category=SemanticCategory.TEXTURE),
            ],
            # Content leaks that must be rejected
            SemanticCategory.IDENTITY: [
                FactItem(id="i1", text="1girl", primary_category=SemanticCategory.IDENTITY),
                FactItem(id="i2", text="solo", primary_category=SemanticCategory.IDENTITY),
            ],
            SemanticCategory.APPEARANCE: [
                FactItem(id="a1", text="pink hair", primary_category=SemanticCategory.APPEARANCE),
                FactItem(id="a2", text="blue eyes", primary_category=SemanticCategory.APPEARANCE),
            ],
            SemanticCategory.CLOTHING: [
                FactItem(id="c1", text="maid dress", primary_category=SemanticCategory.CLOTHING),
            ],
        }
    )

    style_mode = get_caption_mode("style")
    filter_engine = SemanticFilter()
    result = filter_engine.filter_facts(style_mode, facts)

    accepted_texts = [f.text for f in result.accepted]

    # Every style, rendering, lighting, texture tag must be accepted
    assert "retro anime aesthetic" in accepted_texts
    assert "chibi artstyle" in accepted_texts
    assert "traditional media" in accepted_texts
    assert "manga linework" in accepted_texts
    assert "soft cel shading" in accepted_texts
    assert "clean line art" in accepted_texts
    assert "subsurface scattering" in accepted_texts
    assert "dramatic rim lighting" in accepted_texts
    assert "volumetric god rays" in accepted_texts
    assert "canvas grain" in accepted_texts

    # Every character detail must be excluded
    assert "1girl" not in accepted_texts
    assert "solo" not in accepted_texts
    assert "pink hair" not in accepted_texts
    assert "blue eyes" not in accepted_texts
    assert "maid dress" not in accepted_texts


def test_validator_style_mode_validates_rich_style_tags():
    """SemanticValidator must accept rich style tags in Style mode without error."""
    validator = SemanticValidator()
    style_mode = get_caption_mode("style")

    builder = CaptionBuilder()
    filter_engine = SemanticFilter()

    facts = StructuredVisualFacts(
        facts_by_category={
            SemanticCategory.STYLE: [
                FactItem(id="s1", text="retro anime style", primary_category=SemanticCategory.STYLE),
                FactItem(id="s2", text="traditional media", primary_category=SemanticCategory.STYLE),
            ],
            SemanticCategory.RENDERING: [
                FactItem(id="r1", text="cel shading", primary_category=SemanticCategory.RENDERING),
            ],
            SemanticCategory.LIGHTING: [
                FactItem(id="l1", text="rim lighting", primary_category=SemanticCategory.LIGHTING),
            ],
        }
    )

    filt_res = filter_engine.filter_facts(style_mode, facts)
    caption, tokens = builder.build(
        mode_or_tags=style_mode,
        filter_result=filt_res,
        format_type=CaptionFormat.TAGS,
    )

    report = validator.validate(caption=caption, tokens=tokens, mode=style_mode, facts=facts)

    assert report.status in (ValidationStatus.VALID, ValidationStatus.REPAIRED)
    assert not any(i.severity == "ERROR" for i in report.issues)
    assert "retro anime style" in report.repaired_caption
    assert "traditional media" in report.repaired_caption
    assert "cel shading" in report.repaired_caption


def test_end_to_end_pipeline_style_mode(tmp_path):
    """End-to-end dataset pipeline captioning in style mode with WD14 style tags."""
    img_path = tmp_path / "style_test_image.png"
    img = Image.new("RGB", (64, 64), color=(100, 150, 200))
    img.save(img_path)

    pipeline = DatasetPipeline()

    mock_wd14 = MagicMock()
    mock_wd14.predict.return_value = [
        ("watercolor (medium)", 0.90, 0),
        ("traditional media", 0.92, 0),
        ("1girl", 0.95, 4),
        ("maid dress", 0.88, 0),
    ]
    pipeline.wd14 = mock_wd14

    mock_joy = MagicMock()
    mock_joy.generate.return_value = [
        json.dumps({
            "style": ["retro anime style", "clean linework"],
            "rendering": ["cel shading"],
            "appearance": ["blonde hair", "blue eyes"],
            "clothing": ["school uniform"],
        })
    ]
    pipeline.joycaption = mock_joy

    preset = PresetConfig(
        caption_mode="style",
        caption_format="tags",
        keep_underscores=False,
    )

    result = pipeline.caption_image(
        image_path=img_path,
        preset=preset,
        write_txt=True,
    )

    assert result is not None
    cap = result.caption

    # Style tags preserved
    assert "watercolor (medium)" in cap or "watercolor" in cap
    assert "traditional media" in cap
    assert "retro anime style" in cap
    assert "cel shading" in cap

    # Character details strictly excluded
    assert "blonde hair" not in cap
    assert "blue eyes" not in cap
    assert "school uniform" not in cap
    assert "1girl" not in cap
    assert "maid dress" not in cap


def test_art_styles_ukiyo_e_rembrandt_end_to_end():
    """Verify ukiyo-e, woodblock print, rembrandt lighting, and chiaroscuro in pipeline and captioner."""
    extractor = Stage1Extractor()
    raw_joy = (
        "- Style: traditional ukiyo-e, woodblock print, baroque, impasto\n"
        "- Lighting: rembrandt lighting, chiaroscuro\n"
        "- Appearance: black hair, brown eyes\n"
        "- Clothing: kimono\n"
    )
    facts = extractor.extract(raw_joy)
    style_facts = facts.get_category(SemanticCategory.STYLE)
    lighting_facts = facts.get_category(SemanticCategory.LIGHTING)

    style_texts = [f.text for f in style_facts]
    lighting_texts = [f.text for f in lighting_facts]

    assert any("ukiyo" in t for t in style_texts)
    assert any("woodblock print" in t for t in style_texts)
    assert any("baroque" in t for t in style_texts)
    assert any("rembrandt lighting" in t for t in lighting_texts)

    # Filter in Style mode
    s_filter = SemanticFilter()
    mode = get_caption_mode("style")
    filtered = s_filter.filter_facts(mode, facts, trigger_cfg=TriggerConfig(word="MasterArtist"))
    accepted_texts = [f.text for f in filtered.accepted]

    assert any("ukiyo" in t for t in accepted_texts)
    assert any("woodblock print" in t for t in accepted_texts)
    assert any("rembrandt lighting" in t for t in accepted_texts)
    assert "kimono" not in accepted_texts
    assert "black hair" not in accepted_texts

    # Captioner build_final_caption in Style mode
    cap = build_final_caption(
        generated_caption="ukiyo-e, woodblock print, rembrandt lighting, chiaroscuro, black hair, kimono",
        custom_tags="traditional aesthetic",
        trigger_word="MasterArtist",
        keep_underscores=True,
        subject_type="Style",
    )
    tags = [t.strip() for t in cap.split(",")]
    assert "ukiyo-e" in tags or "ukiyo_e" in tags
    assert "woodblock_print" in tags
    assert "rembrandt_lighting" in tags
    assert "chiaroscuro" in tags
    assert "kimono" not in tags
    assert "black_hair" not in tags


def test_captioner_build_final_caption_style_mode_filters_non_style_wd14():
    """Style mode WD14 supplement must only include style/rendering/lighting tags, not environment/composition tags."""
    final = build_final_caption(
        generated_caption="watercolor_(medium)",
        wd14_tags=["cel_shading", "indoors", "simple_background", "upper_body", "1girl"],
        keep_underscores=True,
        subject_type="Style",
        quality_boosters=False,
    )
    tags = [t.strip() for t in final.split(",")]
    assert "watercolor_(medium)" in tags
    assert "cel_shading" in tags
    assert "indoors" not in tags
    assert "simple_background" not in tags
    assert "upper_body" not in tags
    assert "1girl" not in tags

