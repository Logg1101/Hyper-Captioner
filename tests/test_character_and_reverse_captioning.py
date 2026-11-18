"""
Tests for Character Captioning Tool, 7 Exclusion Rules, Universal Reverse Captioning,
and Target Model Formatting (SDXL vs. Anima).
"""

import pytest
from fastapi.testclient import TestClient
from hyper_captioner.api.app import app
from hyper_captioner.core.types import (
    TargetModel,
    CharacterExclusions,
    ReverseCaptionConfig,
    CharacterToolConfig,
)


class TestCoreTypes:
    def test_target_model_enum(self):
        assert TargetModel.SDXL == "sdxl"
        assert TargetModel.ANIMA == "anima"
        assert TargetModel("sdxl") == TargetModel.SDXL
        assert TargetModel("anima") == TargetModel.ANIMA

    def test_character_exclusions_defaults(self):
        exclusions = CharacterExclusions()
        assert exclusions.exclude_hair is True
        assert exclusions.exclude_eyes is True
        assert exclusions.exclude_facial_features is True
        assert exclusions.exclude_species_anatomy is True
        assert exclusions.exclude_clothing is True
        assert exclusions.exclude_accessories is True
        assert exclusions.exclude_body_characteristics is True

    def test_character_exclusions_serialization(self):
        exclusions = CharacterExclusions(exclude_clothing=False, exclude_hair=True)
        data = exclusions.to_dict()
        assert data["exclude_clothing"] is False
        assert data["exclude_hair"] is True
        assert data["exclude_eyes"] is True

        reconstructed = CharacterExclusions.from_dict(data)
        assert reconstructed.exclude_clothing is False
        assert reconstructed.exclude_hair is True
        assert reconstructed.exclude_eyes is True

    def test_reverse_caption_config(self):
        cfg = ReverseCaptionConfig(
            lora_category="style",
            target_suppress_description="watercolor wash, ink splashes",
        )
        assert cfg.lora_category == "style"
        assert cfg.target_suppress_description == "watercolor wash, ink splashes"
        data = cfg.to_dict()
        assert data["lora_category"] == "style"
        reconstructed = ReverseCaptionConfig.from_dict(data)
        assert reconstructed.lora_category == "style"
        assert reconstructed.target_suppress_description == "watercolor wash, ink splashes"

    def test_character_tool_config(self):
        cfg = CharacterToolConfig(
            trigger_word="Vivian",
            target_model=TargetModel.SDXL,
            exclusions=CharacterExclusions(exclude_clothing=False),
        )
        assert cfg.trigger_word == "Vivian"
        assert cfg.target_model == TargetModel.SDXL
        assert cfg.exclusions.exclude_clothing is False
        data = cfg.to_dict()
        assert data["trigger_word"] == "Vivian"
        assert data["target_model"] == "sdxl"
        assert data["exclusions"]["exclude_clothing"] is False
        reconstructed = CharacterToolConfig.from_dict(data)
        assert reconstructed.trigger_word == "Vivian"
        assert reconstructed.target_model == TargetModel.SDXL
        assert reconstructed.exclusions.exclude_clothing is False


class TestCharacterCaptionMode:
    def test_default_exclusions_filter_character_identity(self):
        from hyper_captioner.caption_modes.character import CharacterCaptionMode
        from hyper_captioner.core.types import FactItem, SemanticCategory, StructuredVisualFacts, TriggerConfig

        mode = CharacterCaptionMode()
        facts = StructuredVisualFacts(
            facts_by_category={
                SemanticCategory.IDENTITY: [
                    FactItem(id="1", text="1girl", primary_category=SemanticCategory.IDENTITY),
                    FactItem(id="2", text="solo", primary_category=SemanticCategory.IDENTITY),
                ],
                SemanticCategory.APPEARANCE: [
                    FactItem(id="3", text="purple hair", primary_category=SemanticCategory.APPEARANCE),
                    FactItem(id="4", text="red eyes", primary_category=SemanticCategory.APPEARANCE),
                    FactItem(id="5", text="elf ears", primary_category=SemanticCategory.APPEARANCE),
                    FactItem(id="6", text="pale skin", primary_category=SemanticCategory.APPEARANCE),
                ],
                SemanticCategory.CLOTHING: [
                    FactItem(id="7", text="sailor uniform", primary_category=SemanticCategory.CLOTHING),
                    FactItem(id="8", text="white shirt", primary_category=SemanticCategory.CLOTHING),
                    FactItem(id="9", text="navy blue skirt", primary_category=SemanticCategory.CLOTHING),
                    FactItem(id="10", text="hair ribbon", primary_category=SemanticCategory.CLOTHING),
                ],
                SemanticCategory.POSE: [
                    FactItem(id="11", text="standing", primary_category=SemanticCategory.POSE),
                    FactItem(id="12", text="facing viewer", primary_category=SemanticCategory.POSE),
                    FactItem(id="13", text="arms relaxed at sides", primary_category=SemanticCategory.POSE),
                ],
                SemanticCategory.EXPRESSION: [
                    FactItem(id="14", text="looking at viewer", primary_category=SemanticCategory.EXPRESSION),
                    FactItem(id="15", text="neutral expression", primary_category=SemanticCategory.EXPRESSION),
                    FactItem(id="16", text="slight blush", primary_category=SemanticCategory.EXPRESSION),
                ],
                SemanticCategory.COMPOSITION: [
                    FactItem(id="17", text="cowboy shot", primary_category=SemanticCategory.COMPOSITION),
                ],
                SemanticCategory.CAMERA: [
                    FactItem(id="18", text="front view", primary_category=SemanticCategory.CAMERA),
                ],
            }
        )

        filtered = mode.filter_facts(facts, trigger_cfg=TriggerConfig(word="Vivian"))
        accepted_texts = [f.text for f in filtered]

        # Pose, expression, gaze, framing, camera should be kept
        assert "1girl" in accepted_texts
        assert "solo" in accepted_texts
        assert "standing" in accepted_texts
        assert "facing viewer" in accepted_texts
        assert "looking at viewer" in accepted_texts
        assert "arms relaxed at sides" in accepted_texts
        assert "neutral expression" in accepted_texts
        assert "slight blush" in accepted_texts
        assert "front view" in accepted_texts
        assert "cowboy shot" in accepted_texts

        # Identity-defining appearance, species, clothing should be excluded by default
        assert "purple hair" not in accepted_texts
        assert "red eyes" not in accepted_texts
        assert "elf ears" not in accepted_texts
        assert "sailor uniform" not in accepted_texts
        assert "white shirt" not in accepted_texts
        assert "navy blue skirt" not in accepted_texts

    def test_selective_disable_clothing_exclusion(self):
        from hyper_captioner.caption_modes.character import CharacterCaptionMode
        from hyper_captioner.core.types import CharacterExclusions, FactItem, SemanticCategory, StructuredVisualFacts, TriggerConfig

        # Disabling clothing exclusion allows outfit tags to be learned
        exclusions = CharacterExclusions(exclude_clothing=False)
        mode = CharacterCaptionMode(exclusions=exclusions)

        facts = StructuredVisualFacts(
            facts_by_category={
                SemanticCategory.CLOTHING: [
                    FactItem(id="1", text="sailor uniform", primary_category=SemanticCategory.CLOTHING),
                    FactItem(id="2", text="navy blue skirt", primary_category=SemanticCategory.CLOTHING),
                ],
                SemanticCategory.APPEARANCE: [
                    FactItem(id="3", text="purple hair", primary_category=SemanticCategory.APPEARANCE),
                ],
                SemanticCategory.POSE: [
                    FactItem(id="4", text="standing", primary_category=SemanticCategory.POSE),
                ],
            }
        )

        filtered = mode.filter_facts(facts, trigger_cfg=TriggerConfig(word="Vivian"))
        accepted_texts = [f.text for f in filtered]

        assert "standing" in accepted_texts
        assert "sailor uniform" in accepted_texts
        assert "navy blue skirt" in accepted_texts
        assert "purple hair" not in accepted_texts

    def test_locked_facts_always_preserved(self):
        from hyper_captioner.caption_modes.character import CharacterCaptionMode
        from hyper_captioner.core.types import FactItem, SemanticCategory, StructuredVisualFacts, TriggerConfig

        mode = CharacterCaptionMode()
        facts = StructuredVisualFacts(
            facts_by_category={
                SemanticCategory.APPEARANCE: [
                    FactItem(id="1", text="elf ears", primary_category=SemanticCategory.APPEARANCE, locked=True),
                ],
            }
        )
        filtered = mode.filter_facts(facts, trigger_cfg=TriggerConfig(word="Vivian"))
        assert len(filtered) == 1
        assert filtered[0].text == "elf ears"


class TestUniversalReverseCaptioning:
    def test_style_reverse_captioning_describes_content_excludes_style(self):
        from hyper_captioner.caption_modes.style import StyleCaptionMode
        from hyper_captioner.core.types import FactItem, SemanticCategory, StructuredVisualFacts, TriggerConfig

        mode = StyleCaptionMode(reverse=True)
        facts = StructuredVisualFacts(
            facts_by_category={
                SemanticCategory.IDENTITY: [
                    FactItem(id="1", text="1girl", primary_category=SemanticCategory.IDENTITY),
                    FactItem(id="2", text="solo", primary_category=SemanticCategory.IDENTITY),
                ],
                SemanticCategory.APPEARANCE: [
                    FactItem(id="3", text="white hair", primary_category=SemanticCategory.APPEARANCE),
                    FactItem(id="4", text="red eyes", primary_category=SemanticCategory.APPEARANCE),
                    FactItem(id="5", text="long hair", primary_category=SemanticCategory.APPEARANCE),
                ],
                SemanticCategory.CLOTHING: [
                    FactItem(id="6", text="traditional dress", primary_category=SemanticCategory.CLOTHING),
                    FactItem(id="7", text="floral ornaments", primary_category=SemanticCategory.CLOTHING),
                ],
                SemanticCategory.POSE: [
                    FactItem(id="8", text="seated", primary_category=SemanticCategory.POSE),
                    FactItem(id="9", text="facing viewer", primary_category=SemanticCategory.POSE),
                ],
                SemanticCategory.EXPRESSION: [
                    FactItem(id="10", text="neutral expression", primary_category=SemanticCategory.EXPRESSION),
                ],
                SemanticCategory.ENVIRONMENT: [
                    FactItem(id="11", text="traditional architecture", primary_category=SemanticCategory.ENVIRONMENT),
                ],
                SemanticCategory.STYLE: [
                    FactItem(id="12", text="watercolor", primary_category=SemanticCategory.STYLE),
                    FactItem(id="13", text="ink wash", primary_category=SemanticCategory.STYLE),
                    FactItem(id="14", text="painterly", primary_category=SemanticCategory.STYLE),
                    FactItem(id="15", text="traditional painting", primary_category=SemanticCategory.STYLE),
                ],
                SemanticCategory.RENDERING: [
                    FactItem(id="16", text="expressive brushwork", primary_category=SemanticCategory.RENDERING),
                    FactItem(id="17", text="soft shading", primary_category=SemanticCategory.RENDERING),
                ],
                SemanticCategory.COLOR: [
                    FactItem(id="18", text="red and black palette", primary_category=SemanticCategory.COLOR),
                ],
            }
        )

        filtered = mode.filter_facts(facts, trigger_cfg=TriggerConfig(word="CHNINKWSH"))
        accepted_texts = [f.text for f in filtered]

        # Content must be preserved
        assert "1girl" in accepted_texts
        assert "solo" in accepted_texts
        assert "white hair" in accepted_texts
        assert "red eyes" in accepted_texts
        assert "long hair" in accepted_texts
        assert "traditional dress" in accepted_texts
        assert "floral ornaments" in accepted_texts
        assert "seated" in accepted_texts
        assert "facing viewer" in accepted_texts
        assert "neutral expression" in accepted_texts
        assert "traditional architecture" in accepted_texts

        # Style, rendering, brushwork, palette must be strictly excluded
        assert "watercolor" not in accepted_texts
        assert "ink wash" not in accepted_texts
        assert "painterly" not in accepted_texts
        assert "traditional painting" not in accepted_texts
        assert "expressive brushwork" not in accepted_texts
        assert "soft shading" not in accepted_texts
        assert "red and black palette" not in accepted_texts

    def test_concept_reverse_captioning_suppresses_target_concept(self):
        from hyper_captioner.caption_modes.concept import ConceptCaptionMode
        from hyper_captioner.core.types import FactItem, SemanticCategory, StructuredVisualFacts, TriggerConfig

        mode = ConceptCaptionMode(target_suppress_description="magical blue aura, swirling plasma energy")
        facts = StructuredVisualFacts(
            facts_by_category={
                SemanticCategory.IDENTITY: [
                    FactItem(id="1", text="1girl", primary_category=SemanticCategory.IDENTITY),
                    FactItem(id="2", text="solo", primary_category=SemanticCategory.IDENTITY),
                ],
                SemanticCategory.POSE: [
                    FactItem(id="3", text="outstretched arm", primary_category=SemanticCategory.POSE),
                ],
                SemanticCategory.ENVIRONMENT: [
                    FactItem(id="4", text="ruined stone temple", primary_category=SemanticCategory.ENVIRONMENT),
                ],
                SemanticCategory.CONCEPT: [
                    FactItem(id="5", text="magical blue aura", primary_category=SemanticCategory.CONCEPT),
                    FactItem(id="6", text="swirling plasma energy", primary_category=SemanticCategory.CONCEPT),
                ],
            }
        )

        filtered = mode.filter_facts(facts, trigger_cfg=TriggerConfig(word="ManaSurge"))
        accepted_texts = [f.text for f in filtered]

        assert "1girl" in accepted_texts
        assert "solo" in accepted_texts
        assert "outstretched arm" in accepted_texts
        assert "ruined stone temple" in accepted_texts

        # Target concept must be excluded
        assert "magical blue aura" not in accepted_texts
        assert "swirling plasma energy" not in accepted_texts

    def test_object_reverse_captioning_suppresses_object_traits(self):
        from hyper_captioner.caption_modes.object import ObjectCaptionMode
        from hyper_captioner.core.types import FactItem, SemanticCategory, StructuredVisualFacts, TriggerConfig

        mode = ObjectCaptionMode(target_suppress_description="plasma broadsword, glowing serrated edge")
        facts = StructuredVisualFacts(
            facts_by_category={
                SemanticCategory.IDENTITY: [
                    FactItem(id="1", text="1warrior", primary_category=SemanticCategory.IDENTITY),
                ],
                SemanticCategory.POSE: [
                    FactItem(id="2", text="holding weapon", primary_category=SemanticCategory.POSE),
                    FactItem(id="3", text="ready stance", primary_category=SemanticCategory.POSE),
                ],
                SemanticCategory.CAMERA: [
                    FactItem(id="4", text="low angle", primary_category=SemanticCategory.CAMERA),
                ],
                SemanticCategory.ENVIRONMENT: [
                    FactItem(id="5", text="neon alleyway", primary_category=SemanticCategory.ENVIRONMENT),
                ],
                SemanticCategory.OBJECTS: [
                    FactItem(id="6", text="plasma broadsword", primary_category=SemanticCategory.OBJECTS),
                    FactItem(id="7", text="glowing serrated edge", primary_category=SemanticCategory.OBJECTS),
                    FactItem(id="8", text="concrete barrier", primary_category=SemanticCategory.OBJECTS),
                ],
            }
        )

        filtered = mode.filter_facts(facts, trigger_cfg=TriggerConfig(word="CyberBlade"))
        accepted_texts = [f.text for f in filtered]

        assert "1warrior" in accepted_texts
        assert "holding weapon" in accepted_texts
        assert "ready stance" in accepted_texts
        assert "low angle" in accepted_texts
        assert "neon alleyway" in accepted_texts
        assert "concrete barrier" in accepted_texts

        # Object defining characteristics must be excluded
        assert "plasma broadsword" not in accepted_texts
        assert "glowing serrated edge" not in accepted_texts


class TestModelSpecificCaptionFormatting:
    def test_sdxl_formatting_produces_clean_tags(self):
        from hyper_captioner.core.types import CaptionToken, SemanticCategory, TargetModel, TriggerConfig
        from hyper_captioner.pipeline.builder import CaptionBuilder

        builder = CaptionBuilder()
        tokens = [
            CaptionToken(text="1girl", primary_category=SemanticCategory.IDENTITY),
            CaptionToken(text="solo", primary_category=SemanticCategory.IDENTITY),
            CaptionToken(text="standing", primary_category=SemanticCategory.POSE),
            CaptionToken(text="facing viewer", primary_category=SemanticCategory.POSE),
            CaptionToken(text="neutral expression", primary_category=SemanticCategory.EXPRESSION),
            CaptionToken(text="cowboy shot", primary_category=SemanticCategory.COMPOSITION),
        ]
        trigger_cfg = TriggerConfig(word="Vivian")

        caption = builder.format_model_caption(
            tokens=tokens,
            trigger_cfg=trigger_cfg,
            target_model=TargetModel.SDXL,
        )

        assert caption.startswith("Vivian, 1girl, solo")
        assert "standing" in caption
        assert "facing viewer" in caption
        assert "neutral expression" in caption
        assert "cowboy shot" in caption
        assert not caption.endswith(".")
        assert "is a" not in caption

    def test_anima_formatting_produces_tag_prefix_plus_declarative_prose(self):
        from hyper_captioner.core.types import CaptionToken, SemanticCategory, TargetModel, TriggerConfig
        from hyper_captioner.pipeline.builder import CaptionBuilder

        builder = CaptionBuilder()
        tokens = [
            CaptionToken(text="1girl", primary_category=SemanticCategory.IDENTITY),
            CaptionToken(text="solo", primary_category=SemanticCategory.IDENTITY),
            CaptionToken(text="standing", primary_category=SemanticCategory.POSE),
            CaptionToken(text="facing viewer", primary_category=SemanticCategory.POSE),
            CaptionToken(text="neutral expression", primary_category=SemanticCategory.EXPRESSION),
            CaptionToken(text="cowboy shot", primary_category=SemanticCategory.COMPOSITION),
        ]
        trigger_cfg = TriggerConfig(word="Vivian")

        caption = builder.format_model_caption(
            tokens=tokens,
            trigger_cfg=trigger_cfg,
            target_model=TargetModel.ANIMA,
        )

        # Anima format: Tag prefix (tags) + declarative prose sentence ending with period
        assert caption.startswith("Vivian,")
        assert "1girl, solo" in caption
        assert "." in caption
        assert caption.endswith(".")

    def test_trigger_word_protected_at_position_zero_exact_casing(self):
        from hyper_captioner.core.types import CaptionToken, SemanticCategory, TargetModel, TriggerConfig
        from hyper_captioner.pipeline.builder import CaptionBuilder

        builder = CaptionBuilder()
        tokens = [
            CaptionToken(text="vivian", primary_category=SemanticCategory.IDENTITY),  # Lowercase duplicate token
            CaptionToken(text="1girl", primary_category=SemanticCategory.IDENTITY),
            CaptionToken(text="solo", primary_category=SemanticCategory.IDENTITY),
        ]
        # Exact casing "Vivian_V2"
        trigger_cfg = TriggerConfig(word="Vivian_V2")

        caption = builder.format_model_caption(
            tokens=tokens,
            trigger_cfg=trigger_cfg,
            target_model=TargetModel.SDXL,
        )

        # Trigger word must be strictly at position 0 with exact spelling and casing preserved
        parts = [p.strip() for p in caption.split(",")]
        assert parts[0] == "Vivian_V2"
        # Duplicate matching trigger token should have been pruned
        assert parts.count("Vivian_V2") == 1
        assert "vivian" not in parts


class TestDatasetManagerIntegration:
    def test_pipeline_caption_image_with_character_tool(self, tmp_path):
        import json
        from unittest.mock import MagicMock
        from PIL import Image
        from hyper_captioner.core.types import CharacterExclusions, TargetModel, TriggerConfig
        from hyper_captioner.dataset.manager import DatasetPipeline

        img_path = tmp_path / "char_pipeline_test.png"
        img = Image.new("RGB", (64, 64), color="purple")
        img.save(img_path)

        pipeline = DatasetPipeline()
        mock_wd14 = MagicMock()
        mock_wd14.predict.return_value = [
            ("1girl", 0.99, 4),
            ("solo", 0.99, 4),
            ("purple hair", 0.95, 0),
            ("sailor uniform", 0.92, 0),
            ("standing", 0.90, 0),
        ]
        pipeline.wd14 = mock_wd14

        mock_joy = MagicMock()
        mock_joy.generate.return_value = [
            json.dumps({
                "identity": ["1girl", "solo"],
                "appearance": ["purple hair", "red eyes", "elf ears"],
                "clothing": ["sailor uniform", "navy blue skirt"],
                "pose": ["standing", "arms relaxed at sides"],
                "expression": ["neutral expression", "slight blush"],
                "composition": ["cowboy shot"],
                "camera": ["front view"],
            })
        ]
        pipeline.joycaption = mock_joy

        # Run Character Tool captioning with default exclusions (all True)
        result = pipeline.caption_image(
            image_path=img_path,
            caption_mode="dedicated_character",
            character_exclusions=CharacterExclusions(),
            trigger_config=TriggerConfig(word="Vivian"),
            target_model=TargetModel.SDXL,
            write_txt=True,
        )

        assert result.caption.startswith("Vivian,")
        assert "standing" in result.caption
        assert "cowboy shot" in result.caption
        # Excluded character identity traits should be absent
        assert "purple hair" not in result.caption
        assert "red eyes" not in result.caption
        assert "elf ears" not in result.caption
        assert "sailor uniform" not in result.caption

        # Sidecar file check
        txt_path = img_path.with_suffix(".txt")
        assert txt_path.exists()
        saved_caption = txt_path.read_text(encoding="utf-8")
        assert saved_caption == result.caption


class TestAPIEndpoints:
    def test_character_preview_api_endpoint(self, tmp_path, monkeypatch):
        import json
        from unittest.mock import MagicMock
        from PIL import Image
        from fastapi.testclient import TestClient
        from hyper_captioner.api.app import app

        img_path = tmp_path / "api_char_img.png"
        img = Image.new("RGB", (64, 64), color="purple")
        img.save(img_path)

        client = TestClient(app)

        mock_pipeline = MagicMock()
        mock_pipeline.generate_preview.return_value = [
            (
                img_path,
                MagicMock(
                    caption="Vivian, 1girl, solo, standing, cowboy shot",
                    tags=[],
                    execution_time=0.12,
                ),
            )
        ]
        monkeypatch.setattr("hyper_captioner.api.app.get_pipeline", lambda **kwargs: mock_pipeline)

        resp = client.post(
            "/api/character/preview",
            json={
                "dataset_path": str(tmp_path),
                "trigger_word": "Vivian",
                "target_model": "sdxl",
                "exclude_hair": True,
                "exclude_eyes": True,
                "sample_count": 1,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "previews" in data
        assert len(data["previews"]) == 1
        assert data["previews"][0]["caption"] == "Vivian, 1girl, solo, standing, cowboy shot"

    def test_reverse_preview_api_endpoint(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock
        from PIL import Image
        from fastapi.testclient import TestClient
        from hyper_captioner.api.app import app

        img_path = tmp_path / "api_rev_img.png"
        img = Image.new("RGB", (64, 64), color="teal")
        img.save(img_path)

        client = TestClient(app)

        mock_pipeline = MagicMock()
        mock_pipeline.generate_preview.return_value = [
            (
                img_path,
                MagicMock(
                    caption="CHNINKWSH, 1girl, solo, white hair, traditional dress",
                    tags=[],
                    execution_time=0.15,
                ),
            )
        ]
        monkeypatch.setattr("hyper_captioner.api.app.get_pipeline", lambda **kwargs: mock_pipeline)

        resp = client.post(
            "/api/reverse/preview",
            json={
                "dataset_path": str(tmp_path),
                "lora_category": "style",
                "trigger_word": "CHNINKWSH",
                "target_model": "sdxl",
                "sample_count": 1,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "previews" in data
        assert len(data["previews"]) == 1
        assert "CHNINKWSH" in data["previews"][0]["caption"]


class TestCyberDeckUIIntegration:
    """Task 7 verification: HTML elements and JS assets for CyberDeck UI."""

    def test_cyberdeck_index_html_contains_character_and_general_tabs(self):
        client = TestClient(app)
        resp = client.get("/")
        assert resp.status_code == 200
        html = resp.text

        # Navigation buttons
        assert 'data-tab="character-tab"' in html
        assert 'data-tab="general-tab"' in html
        assert "CHARACTER CAPTIONER" in html
        assert "GENERAL / REVERSE CAPTIONER" in html

        # Character tab controls & 7 exclusions
        assert 'id="character-tab"' in html
        assert 'id="char-trigger-input"' in html
        assert 'id="char-target-model-select"' in html
        assert 'id="char-ex-all-btn"' in html
        assert 'id="char-ex-none-btn"' in html
        assert 'id="char-ex-hair"' in html
        assert 'id="char-ex-eyes"' in html
        assert 'id="char-ex-face"' in html
        assert 'id="char-ex-species"' in html
        assert 'id="char-ex-clothing"' in html
        assert 'id="char-ex-accessories"' in html
        assert 'id="char-ex-body"' in html
        assert 'id="char-preview-btn"' in html
        assert 'id="char-start-btn"' in html
        assert 'id="char-cancel-btn"' in html
        assert 'id="char-progress-bar"' in html

        # General / reverse tab controls
        assert 'id="general-tab"' in html
        assert 'id="gen-lora-cat-select"' in html
        assert 'id="gen-target-model-select"' in html
        assert 'id="gen-trigger-input"' in html
        assert 'id="gen-suppress-group"' in html
        assert 'id="gen-suppress-input"' in html
        assert 'id="gen-preview-btn"' in html
        assert 'id="gen-start-btn"' in html
        assert 'id="gen-cancel-btn"' in html
        assert 'id="gen-progress-bar"' in html

    def test_cyberdeck_app_js_served_and_valid(self):
        client = TestClient(app)
        resp = client.get("/static/js/app.js")
        assert resp.status_code == 200
        js_content = resp.text

        # Ensure handlers and API endpoints are wired
        assert "/api/character/preview" in js_content
        assert "/api/character/start" in js_content
        assert "/api/reverse/preview" in js_content
        assert "/api/reverse/start" in js_content
        assert "charExAllBtn" in js_content
        assert "charExNoneBtn" in js_content
        assert "genLoraCatSelect" in js_content
        assert "updateBatchUI" in js_content






