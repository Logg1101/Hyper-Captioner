"""
General Mode contract for comprehensive image captioning across all visual categories.
"""

from typing import List

from hyper_captioner.caption_modes.base import BaseCaptionMode
from hyper_captioner.core.types import (
    CaptionFormat,
    CaptionToken,
    FactItem,
    SemanticCategory,
    StructuredVisualFacts,
    TriggerConfig,
)


class GeneralMode(BaseCaptionMode):
    """
    Mode contract for General / Standard LoRAs and full-dataset training.
    Provides balanced, comprehensive Danbooru-style tag coverage across all visual categories:
    identity, appearance, clothing, pose, expression, composition, camera, environment,
    lighting, material, texture, color, objects, rendering, and style.
    Suppresses subjective hype words, conversational fluff, and uncertainty.
    """

    def __init__(self):
        super().__init__(
            name="general",
            description=(
                "Captures a balanced, comprehensive description across all visible features: "
                "subjects, appearance, clothing, pose, expression, objects, environment, and lighting."
            ),
            include_categories={
                SemanticCategory.IDENTITY,
                SemanticCategory.APPEARANCE,
                SemanticCategory.EXPRESSION,
                SemanticCategory.CLOTHING,
                SemanticCategory.POSE,
                SemanticCategory.COMPOSITION,
                SemanticCategory.CAMERA,
                SemanticCategory.OBJECTS,
                SemanticCategory.ENVIRONMENT,
                SemanticCategory.LIGHTING,
                SemanticCategory.MATERIAL,
                SemanticCategory.TEXTURE,
                SemanticCategory.COLOR,
                SemanticCategory.RENDERING,
                SemanticCategory.STYLE,
                SemanticCategory.CONCEPT,
            },
            exclude_categories={
                SemanticCategory.QUALITY,
                SemanticCategory.UNCERTAINTY,
            },
        )

    def build_extraction_instructions(self) -> str:
        return (
            "Provide a balanced, comprehensive description of visible subject count and demographics, "
            "anatomy, physical appearance (hair, eyes, facial features), clothing and accessories, "
            "facial expression, body posture, interacting props/objects, environment background, "
            "shot composition, camera angle, and observable lighting. Output factual, high-fidelity "
            "Danbooru-style tags (lowercase, snake_case). Disregard subjective quality hype, "
            "ratings, metadata, and uncertain visual guesses."
        )

    def filter_facts(
        self, facts: StructuredVisualFacts, trigger_cfg: TriggerConfig
    ) -> List[FactItem]:
        accepted: List[FactItem] = []
        seen_ids = set()

        for fact in facts.all_facts():
            fid = fact.id if fact.id else f"{fact.primary_category}:{fact.text}"
            if fid in seen_ids:
                continue
            seen_ids.add(fid)

            # Inviolable user locks override all exclusions
            if fact.locked:
                accepted.append(fact)
                continue

            # Strict exclusion of uncertainty
            if fact.is_uncertain or fact.primary_category == SemanticCategory.UNCERTAINTY:
                continue

            # Check category contract
            if not self.is_category_allowed(fact.primary_category):
                continue

            accepted.append(fact)

        return accepted

    def format_tokens(
        self, tokens: List[CaptionToken], format_type: CaptionFormat
    ) -> str:
        return self._default_format_tokens(tokens, format_type)
