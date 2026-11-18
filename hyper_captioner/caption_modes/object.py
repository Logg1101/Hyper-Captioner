"""
Object Mode contract for training Object LoRAs.
Includes:
1. ObjectCaptionMode: Universal Reverse Captioning contract for Object LoRAs.
   The trigger word represents the specific object being learned.
   Suppresses internal/defining physical characteristics of that object,
   while describing the surrounding environment, interactions, placement,
   camera angle, and other scene objects.
2. ObjectMode: Standard alias for ObjectCaptionMode.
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


class ObjectCaptionMode(BaseCaptionMode):
    """
    Universal Reverse Captioning contract for Object LoRAs.
    Philosophy: The trigger word represents the target object being learned.
    Do not unnecessarily describe its defining physical characteristics.
    Describe the surrounding environment, interactions, placement, camera angle,
    and other objects.
    """

    def __init__(self, target_suppress_description: str = ""):
        super().__init__(
            name="reverse_object",
            description=(
                "Universal Reverse Object LoRA Captioner: describes scene context, interactions, "
                "camera angles, and surrounding environment while suppressing internal characteristics "
                "of the learned object."
            ),
            include_categories={
                SemanticCategory.IDENTITY,
                SemanticCategory.POSE,
                SemanticCategory.EXPRESSION,
                SemanticCategory.OBJECTS,
                SemanticCategory.ENVIRONMENT,
                SemanticCategory.COMPOSITION,
                SemanticCategory.CAMERA,
                SemanticCategory.LIGHTING,
                SemanticCategory.CLOTHING,
                SemanticCategory.APPEARANCE,
            },
            exclude_categories={
                SemanticCategory.STYLE,
                SemanticCategory.RENDERING,
                SemanticCategory.QUALITY,
                SemanticCategory.UNCERTAINTY,
            },
        )
        self.target_suppress_description: str = target_suppress_description.strip()
        self._suppress_tokens: Set[str] = set()

        if self.target_suppress_description:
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

    @property
    def is_reverse(self) -> bool:
        return True

    def build_extraction_instructions(self) -> str:
        target_note = f"'{self.target_suppress_description}'" if self.target_suppress_description else "the target object"
        return (
            f"Describe how {target_note} is situated in the scene: characters interacting with or holding it, "
            "placement, posture, surrounding environment, camera angle, lighting, and other visible objects. "
            f"Strictly avoid describing the internal, defining physical details or decoration of {target_note} itself, "
            "as these are learned through the object trigger word."
        )

    def is_target_object_fact(self, text: str) -> bool:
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

            # Suppress facts describing the target object itself
            if self.is_target_object_fact(fact.text):
                continue

            if not self.is_category_allowed(fact.primary_category):
                continue

            accepted.append(fact)

        return accepted

    def format_tokens(
        self, tokens: List[CaptionToken], format_type: CaptionFormat
    ) -> str:
        return self._default_format_tokens(tokens, format_type)


class ObjectMode(ObjectCaptionMode):
    """Alias for ObjectCaptionMode."""
    def __init__(self, target_suppress_description: str = ""):
        super().__init__(target_suppress_description=target_suppress_description)
        self.name = "object"
