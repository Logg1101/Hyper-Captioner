"""
Concept Mode contracts for training specific concepts, themes, and Concept LoRAs.
Includes:
1. ConceptCaptionMode: Universal Reverse Captioning contract for Concept LoRAs.
   Identifies the target concept being trained and suppresses descriptions of that concept,
   while describing characters, poses, environments, and other visible elements.
2. ConceptMode: Backward-compatible concept mode contract.
"""

import re
from typing import List, Optional, Set

from hyper_captioner.caption_modes.base import BaseCaptionMode
from hyper_captioner.core.types import (
    CaptionFormat,
    CaptionToken,
    FactItem,
    SemanticCategory,
    StructuredVisualFacts,
    TriggerConfig,
)


class ConceptCaptionMode(BaseCaptionMode):
    """
    Universal Reverse Captioning contract for Concept LoRAs.
    Philosophy: The trigger word represents the target concept.
    The caption must describe the remaining visible information (characters, pose,
    environment, surrounding objects, composition) while excluding descriptions
    of the target concept itself.
    """

    def __init__(self, target_suppress_description: str = "", reverse: bool = True):
        self.target_suppress_description: str = target_suppress_description.strip()
        self.reverse: bool = reverse
        self._suppress_tokens: Set[str] = set()

        if self.target_suppress_description:
            # Tokenize target description into normalized chunks and phrases
            raw_parts = [
                p.strip().lower()
                for p in re.split(r"[,;]+", self.target_suppress_description)
                if p.strip()
            ]
            self._suppress_tokens = set(raw_parts)
            for part in raw_parts:
                for w in part.split():
                    if len(w) > 3:
                        self._suppress_tokens.add(w.lower())

        if reverse:
            super().__init__(
                name="reverse_concept",
                description=(
                    "Universal Reverse Concept LoRA Captioner: describes scene context, characters, "
                    "pose, and environment while suppressing visual descriptions of the learned target concept."
                ),
                include_categories={
                    SemanticCategory.IDENTITY,
                    SemanticCategory.APPEARANCE,
                    SemanticCategory.CLOTHING,
                    SemanticCategory.POSE,
                    SemanticCategory.EXPRESSION,
                    SemanticCategory.OBJECTS,
                    SemanticCategory.ENVIRONMENT,
                    SemanticCategory.COMPOSITION,
                    SemanticCategory.CAMERA,
                    SemanticCategory.LIGHTING,
                },
                exclude_categories={
                    SemanticCategory.CONCEPT,
                    SemanticCategory.QUALITY,
                    SemanticCategory.UNCERTAINTY,
                },
            )
        else:
            super().__init__(
                name="concept",
                description="Focuses on a specific visual concept, theme, and interacting objects.",
                include_categories={
                    SemanticCategory.CONCEPT,
                    SemanticCategory.OBJECTS,
                    SemanticCategory.MATERIAL,
                    SemanticCategory.TEXTURE,
                    SemanticCategory.COLOR,
                },
                exclude_categories={
                    SemanticCategory.IDENTITY,
                    SemanticCategory.APPEARANCE,
                    SemanticCategory.UNCERTAINTY,
                },
            )

    @property
    def is_reverse(self) -> bool:
        return self.reverse

    def build_extraction_instructions(self) -> str:
        if self.reverse:
            target_note = f"'{self.target_suppress_description}'" if self.target_suppress_description else "the target concept"
            return (
                f"Describe the scene surrounding {target_note}: character identity, body pose, "
                "facial expression, clothing, background environment, and composition. "
                f"Strictly avoid describing the visual appearance or mechanism of {target_note} itself, "
                "as this is learned through the concept trigger word."
            )
        focal = getattr(self, "focal_concept", "") or self.target_suppress_description
        if focal:
            return (
                f"Focus on the visual representation of '{focal}', including "
                "thematic visual elements, interacting objects, material characteristics, "
                "surface textures, and distinct color schemes. Suppress unrelated character "
                "identities, unrelated background noise, and uncertain visual guesses."
            )
        return (
            "Focus on the focal visual concept, thematic elements, interacting objects, "
            "material properties, surface textures, and color relationships. Suppress unrelated "
            "character identities, unrelated background noise, and uncertain visual guesses."
        )

    def is_target_concept_fact(self, text: str) -> bool:
        clean = text.strip().lower()
        if not self._suppress_tokens:
            return False
        if clean in self._suppress_tokens:
            return True
        for tok in self._suppress_tokens:
            if tok in clean:
                return True
        return False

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

            if self.reverse:
                # Suppress facts belonging to target concept
                if fact.primary_category == SemanticCategory.CONCEPT:
                    continue
                if self.is_target_concept_fact(fact.text):
                    continue
                if not self.is_category_allowed(fact.primary_category):
                    continue
                accepted.append(fact)
            else:
                if not self.is_category_allowed(fact.primary_category):
                    continue
                accepted.append(fact)

        return accepted

    def format_tokens(
        self, tokens: List[CaptionToken], format_type: CaptionFormat
    ) -> str:
        return self._default_format_tokens(tokens, format_type)


class ConceptMode(ConceptCaptionMode):
    """
    Backward-compatible ConceptMode defaulting to legacy forward mode (reverse=False)
    unless explicitly requested.
    """

    def __init__(self, focal_concept: str = "", reverse: bool = False):
        super().__init__(target_suppress_description=focal_concept, reverse=reverse)
        if not reverse:
            self.name = "concept"
            self.focal_concept = focal_concept
