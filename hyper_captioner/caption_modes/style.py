"""
Style Mode contracts for training visual rendering, aesthetic, and Style LoRAs.
Includes:
1. StyleCaptionMode: Universal Reverse Captioning contract for Style LoRAs.
   Describes the image content (characters, clothing, pose, objects, environment)
   while strictly suppressing the visual characteristics of the trained style
   (medium, brushwork, linework, shading, rendering, palette, texture).
2. StyleMode: Backward-compatible style mode contract.
"""

import re
from typing import ClassVar, List, Optional

from hyper_captioner.caption_modes.base import BaseCaptionMode
from hyper_captioner.core.types import (
    CaptionFormat,
    CaptionToken,
    FactItem,
    SemanticCategory,
    StructuredVisualFacts,
    TriggerConfig,
)


class StyleCaptionMode(BaseCaptionMode):
    """
    Universal Reverse Captioning contract for Style LoRAs.
    Philosophy: The trigger word represents the learned artistic style.
    The caption must describe the subject content (characters, clothing, pose,
    expression, props, architecture, environment) while strictly avoiding
    describing the art medium, style, brushwork, linework, shading, rendering,
    color palette, or texture.
    """

    # Comprehensive style / rendering / medium suppression regexes
    STYLE_SUPPRESS_PATTERNS: ClassVar[List[str]] = [
        # Medium & Art Style
        r"\b(watercolor(\s+(wash|medium))?|watercolour|ink\s+wash|sumi-e|calligraphy)\b",
        r"\b(oil\s+(painting|medium)|acrylic|gouache|digital\s+(painting|illustration|medium))\b",
        r"\b(painterly|traditional\s+(painting|media)|ukiyo-e|woodblock\s*print)\b",
        r"\b(anime|manga|comic\s*book|pop\s*art|chibi|western\s*comic)\s+(style|artstyle|aesthetic)\b",
        r"\b(line\s*art|lineart|line-art|clean\s+lines?|thick\s+lines?|sketchy\s+lines?|lineless|linework)\b",
        r"\b(brushwork|brush\s*strokes?|palette\s*knife|cross\s*hatching|cross-hatching|hatching|stippling)\b",
        r"\b(cel|cell)\s+shading\b",
        r"\b(soft|flat|hard|smooth|gradient)\s+shading\b",
        r"\bshading\b",
        r"\b(raytracing|ray\s*tracing|subsurface\s+scattering|ambient\s+occlusion)\b",
        r"\b(rough|smooth|canvas|paper)\s+texture\b",
        r"\b(film|paper|canvas)\s+grain\b",
        r"\b(red\s+and\s+black|muted\s+earthy|pastel|vibrant|monochrome|grayscale|greyscale|sepia)\s+palette\b",
        r"\b(monochrome|grayscale|greyscale|sepia)\b",
        r"\b\w+\s+\(medium\)\b",
        r"\b(chiaroscuro|impasto|tenebrism|sfumato)\b",
    ]

    def __init__(self, reverse: bool = True):
        self.reverse = reverse
        self._compiled_suppress = [
            re.compile(p, re.IGNORECASE) for p in self.STYLE_SUPPRESS_PATTERNS
        ]

        if reverse:
            super().__init__(
                name="reverse_style",
                description=(
                    "Universal Reverse Style LoRA Captioner: describes scene content, characters, "
                    "clothing, and environment while strictly suppressing artistic medium, style, "
                    "brushwork, shading, and rendering technique."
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
                    SemanticCategory.STYLE,
                    SemanticCategory.RENDERING,
                    SemanticCategory.MATERIAL,
                    SemanticCategory.TEXTURE,
                    SemanticCategory.COLOR,
                    SemanticCategory.QUALITY,
                    SemanticCategory.UNCERTAINTY,
                },
            )
        else:
            super().__init__(
                name="style",
                description="Focuses on visual rendering and aesthetics for training style LoRAs.",
                include_categories={
                    SemanticCategory.RENDERING,
                    SemanticCategory.STYLE,
                    SemanticCategory.LIGHTING,
                    SemanticCategory.MATERIAL,
                    SemanticCategory.TEXTURE,
                    SemanticCategory.COLOR,
                    SemanticCategory.COMPOSITION,
                    SemanticCategory.CAMERA,
                },
                exclude_categories={
                    SemanticCategory.IDENTITY,
                    SemanticCategory.APPEARANCE,
                    SemanticCategory.CLOTHING,
                    SemanticCategory.OBJECTS,
                    SemanticCategory.UNCERTAINTY,
                },
            )

    @property
    def is_reverse(self) -> bool:
        return self.reverse

    def build_extraction_instructions(self) -> str:
        if self.reverse:
            return (
                "Focus on describing the visible content and subject matter of the image: "
                "characters, hair color, eye color, clothing, accessories, pose, facial expression, "
                "surrounding objects, and background architecture/environment. "
                "Strictly do NOT describe the artistic style, medium (e.g. watercolor, ink wash, oil painting), "
                "brushwork, linework, shading technique, rendering quality, or color palette, as these "
                "must be learned through the style trigger word."
            )
        return (
            "Focus strictly on artistic style, visual rendering techniques, shading behavior, "
            "surface material response, lighting behavior, and color treatment. "
            "Strictly exclude character identity traits, hair/eye color, specific clothing garments, "
            "narrative props, and uncertain visual guesses."
        )

    def is_style_characteristic(self, text: str) -> bool:
        clean = text.strip()
        return any(regex.search(clean) for regex in self._compiled_suppress)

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
                # Reverse captioning: exclude style, rendering, medium, brushwork, palette
                if fact.primary_category in self.exclude_categories:
                    continue
                if self.is_style_characteristic(fact.text):
                    continue
                if not self.is_category_allowed(fact.primary_category):
                    continue
                accepted.append(fact)
            else:
                # Legacy forward style mode
                if not self.is_category_allowed(fact.primary_category):
                    continue
                accepted.append(fact)

        return accepted

    def format_tokens(
        self, tokens: List[CaptionToken], format_type: CaptionFormat
    ) -> str:
        return self._default_format_tokens(tokens, format_type)


class StyleMode(StyleCaptionMode):
    """
    Backward-compatible StyleMode class defaulting to legacy forward mode (reverse=False)
    unless explicitly requested.
    """

    def __init__(self, reverse: bool = False):
        super().__init__(reverse=reverse)
        if not reverse:
            self.name = "style"
