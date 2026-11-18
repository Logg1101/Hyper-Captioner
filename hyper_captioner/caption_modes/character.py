"""
Character Mode contracts for training character and identity LoRAs.
Includes:
1. CharacterMode: General character mode contract for backward compatibility.
2. CharacterCaptionMode: Dedicated Character Captioning Tool contract featuring
   7 configurable exclusion categories (all enabled by default) to teach
   the model character identity through the trigger word rather than visual descriptions.
"""

import re
from typing import ClassVar, List, Optional, Set

from hyper_captioner.caption_modes.base import BaseCaptionMode
from hyper_captioner.core.types import (
    CaptionFormat,
    CaptionToken,
    CharacterExclusions,
    FactItem,
    SemanticCategory,
    StructuredVisualFacts,
    TriggerConfig,
)


class CharacterCaptionMode(BaseCaptionMode):
    """
    Dedicated Character Captioning Tool contract.
    Focuses strictly on:
    - What the character is doing (pose, posture, stance)
    - Facial expression and direction of gaze
    - Hand gestures and object/character interactions
    - Camera angle and shot framing
    - Scene composition and environmental context

    Suppresses by default (via 7 configurable exclusions):
    - Hair & hairstyle
    - Eyes
    - Facial features & skin
    - Species & non-human anatomy (horns, ears, tails, wings)
    - Clothing & garments
    - Character accessories
    - Body characteristics
    """

    # 1. Hair & Hairstyle
    HAIR_PATTERN: ClassVar[re.Pattern] = re.compile(
        r"\b((pink|blue|blonde|blond|brown|black|white|silver|red|green|purple|orange|yellow|golden|grey|gray|aqua|cyan|navy|two-tone|gradient|streaked)\s+hair|"
        r"(long|short|medium|very\s+long|shoulder-length|waist-length)\s+hair|"
        r"ponytail|twintails|twin\s+tails|side\s+ponytail|braid|braids|twin\s+braids|french\s+braid|"
        r"bun|hair\s+bun|double\s+bun|odango|bangs|blunt\s+bangs|swept\s+bangs|parted\s+bangs|"
        r"hair\s+between\s+eyes|hair\s+over\s+one\s+eye|sidelocks|ahoge|bob\s+cut|pixie\s+cut|"
        r"curly\s+hair|wavy\s+hair|straight\s+hair|messy\s+hair|drill\s+hair|spiky\s+hair|"
        r"dreadlocks|afro|hair\s+intakes?|hair\s+flaps?)\b",
        re.IGNORECASE,
    )

    # 2. Eye Attributes
    EYES_PATTERN: ClassVar[re.Pattern] = re.compile(
        r"\b((pink|blue|blonde|blond|brown|black|white|silver|red|green|purple|orange|yellow|golden|grey|gray|aqua|cyan|amber|hazel|violet)\s+eyes?|"
        r"heterochromia|slit\s+pupils?|empty\s+eyes?|glowing\s+eyes?|heart-shaped\s+pupils?|"
        r"gradient\s+eyes?|eyes?\s+color)\b",
        re.IGNORECASE,
    )

    # 3. Facial Features & Skin
    FACIAL_FEATURES_PATTERN: ClassVar[re.Pattern] = re.compile(
        r"\b(pale\s+skin|dark\s+skin|tanned(\s+skin)?|fair\s+skin|freckles?|facial\s+mark(ing)?s?|"
        r"mole(\s+under\s+eye)?|scar\s+on\s+face|facepaint|makeup|lipstick|eyeliner|eyeshadow)\b",
        re.IGNORECASE,
    )

    # 4. Species & Anatomy (horns, ears, tails, wings)
    SPECIES_ANATOMY_PATTERN: ClassVar[re.Pattern] = re.compile(
        r"\b(elf\s+ears?|pointed\s+ears?|animal\s+ears?|cat\s+ears?|fox\s+ears?|wolf\s+ears?|dog\s+ears?|"
        r"rabbit\s+ears?|bunny\s+ears?|horns?|demon\s+horns?|dragon\s+horns?|sheep\s+horns?|"
        r"tails?|demon\s+tail|cat\s+tail|fox\s+tail|wolf\s+tail|dragon\s+tail|"
        r"wings?|angel\s+wings?|demon\s+wings?|bat\s+wings?|feathered\s+wings?|dragon\s+wings?|"
        r"halos?|fangs?|sharp\s+teeth|claws?|scales?|fur|antennae)\b",
        re.IGNORECASE,
    )

    # 5. Clothing & Garments
    CLOTHING_PATTERN: ClassVar[re.Pattern] = re.compile(
        r"\b(sailor\s+uniform|uniform|school\s+uniform|military\s+uniform|suit|tuxedo|"
        r"dress|maid\s+dress|maid\s+outfit|sundress|gown|wedding\s+dress|evening\s+gown|"
        r"skirt|pleated\s+skirt|miniskirt|long\s+skirt|"
        r"jacket|leather\s+jacket|denim\s+jacket|pilot\s+jacket|bomber\s+jacket|coat|trench\s+coat|blazer|hoodie|sweater|cardigan|"
        r"shirt|t-shirt|blouse|tank\s+top|crop\s+top|corset|vest|waistcoat|"
        r"pants|trousers|jeans|shorts|short\s+shorts|leggings|tights|stockings|thighhighs|thigh\s+highs|thigh-highs|socks|"
        r"boots|shoes|sneakers|sandals|heels|high\s+heels|loafers|slippers|"
        r"gloves|fingerless\s+gloves|mittens|arm\s+warmers|leg\s+warmers|"
        r"swimsuit|bikini|one-piece\s+swimsuit|monokini|leotard|bodysuit|"
        r"kimono|yukata|robe|cape|cloak|armor|plate\s+armor|gauntlets|pauldrons|breastplate|apron|maid\s+apron|"
        r"underwear|panties|bra|lingerie|pajamas|sleepwear)\b",
        re.IGNORECASE,
    )

    # 6. Character Accessories
    ACCESSORIES_PATTERN: ClassVar[re.Pattern] = re.compile(
        r"\b(hair\s+ribbon|hair\s+bow|ribbon|bow|hair\s+ornament|hairpin|hair\s+clip|hair\s+flower|"
        r"headband|alice\s+band|tiara|crown|circlet|choker|collar|necklace|pendant|earrings?|"
        r"bracelet|wristband|ring|belt|buckle|sash|tie|necktie|bowtie|scarf|veil|"
        r"glasses|sunglasses|eyepatch|goggles|hat|cap|beret|beanie|helmet|mask|headwear)\b",
        re.IGNORECASE,
    )

    # 7. Body Characteristics
    BODY_CHARACTERISTICS_PATTERN: ClassVar[re.Pattern] = re.compile(
        r"\b(large\s+breasts?|medium\s+breasts?|small\s+breasts?|huge\s+breasts?|flat\s+chest|"
        r"cleavage|navel|muscular|toned|abs|six-pack|slender|slim|plump|chubby|"
        r"wide\s+hips?|thick\s+thighs?|tall|petite|curvy|hourglass\s+figure)\b",
        re.IGNORECASE,
    )

    # 3D engine / render passes jargon to suppress
    RENDERING_JARGON_PATTERN: ClassVar[re.Pattern] = re.compile(
        r"\b(octane\s+render|octane|unreal\s+engine(\s*[45])?|ue[45]|raytracing|"
        r"ray\s*tracing|ray-tracing|raytraced|ray-traced|subsurface\s+scattering|"
        r"cycles\s+render|blender\s+cycles|v-ray|vray|redshift|arnold\s+render|"
        r"lumion|rendered\s+in\s+blender|zbrush|cinema\s+4d|c4d|cg\s+render)\b",
        re.IGNORECASE,
    )

    def __init__(self, exclusions: Optional[CharacterExclusions] = None):
        super().__init__(
            name="dedicated_character",
            description=(
                "Dedicated Character LoRA Captioner: describes pose, expression, gaze, framing, "
                "and scene interactions while selectively suppressing identity-defining physical traits."
            ),
            include_categories={
                SemanticCategory.IDENTITY,
                SemanticCategory.POSE,
                SemanticCategory.EXPRESSION,
                SemanticCategory.COMPOSITION,
                SemanticCategory.CAMERA,
                SemanticCategory.ENVIRONMENT,
                SemanticCategory.LIGHTING,
                SemanticCategory.OBJECTS,
                SemanticCategory.APPEARANCE,
                SemanticCategory.CLOTHING,
            },
            exclude_categories={
                SemanticCategory.STYLE,
                SemanticCategory.RENDERING,
                SemanticCategory.QUALITY,
                SemanticCategory.UNCERTAINTY,
            },
        )
        self.exclusions: CharacterExclusions = (
            exclusions if exclusions is not None else CharacterExclusions()
        )

    def build_extraction_instructions(self) -> str:
        excluded_notes = []
        if self.exclusions.exclude_hair:
            excluded_notes.append("hair color/style")
        if self.exclusions.exclude_eyes:
            excluded_notes.append("eye color")
        if self.exclusions.exclude_facial_features:
            excluded_notes.append("facial marks/skin tones")
        if self.exclusions.exclude_species_anatomy:
            excluded_notes.append("species features like horns/ears/tails/wings")
        if self.exclusions.exclude_clothing:
            excluded_notes.append("clothing and outfit details")
        if self.exclusions.exclude_accessories:
            excluded_notes.append("character accessories")
        if self.exclusions.exclude_body_characteristics:
            excluded_notes.append("body characteristics")

        exclusion_str = ", ".join(excluded_notes)
        return (
            "Focus strongly on what the character is doing: body pose, posture, gestures, "
            "direction of gaze, facial expression, image framing (e.g. cowboy shot, portrait), "
            "camera angle, object interactions, and composition. "
            f"Do not describe character identity traits that should be learned by the trigger word ({exclusion_str}). "
            "Strictly avoid rendering jargon and uncertain guesses."
        )

    def is_fact_excluded_by_character_rules(self, text: str, cat: SemanticCategory) -> bool:
        """Check whether a text tag violates active character exclusions."""
        clean = text.strip()

        # 1. Hair
        if self.exclusions.exclude_hair and self.HAIR_PATTERN.search(clean):
            return True

        # 2. Eyes
        if self.exclusions.exclude_eyes and self.EYES_PATTERN.search(clean):
            return True

        # 3. Facial Features
        if self.exclusions.exclude_facial_features and self.FACIAL_FEATURES_PATTERN.search(clean):
            return True

        # 4. Species & Anatomy
        if self.exclusions.exclude_species_anatomy and self.SPECIES_ANATOMY_PATTERN.search(clean):
            return True

        # 5. Clothing
        if self.exclusions.exclude_clothing:
            if cat == SemanticCategory.CLOTHING:
                # If category is clothing, check if it's an accessory or garment
                if self.ACCESSORIES_PATTERN.search(clean):
                    if self.exclusions.exclude_accessories:
                        return True
                else:
                    return True
            elif self.CLOTHING_PATTERN.search(clean):
                return True

        # 6. Accessories
        if self.exclusions.exclude_accessories and self.ACCESSORIES_PATTERN.search(clean):
            return True

        # 7. Body Characteristics
        if self.exclusions.exclude_body_characteristics and self.BODY_CHARACTERISTICS_PATTERN.search(clean):
            return True

        # If category is Appearance and matches hair, eye, species, facial or body
        if cat == SemanticCategory.APPEARANCE:
            if self.exclusions.exclude_hair and self.HAIR_PATTERN.search(clean):
                return True
            if self.exclusions.exclude_eyes and self.EYES_PATTERN.search(clean):
                return True
            if self.exclusions.exclude_species_anatomy and self.SPECIES_ANATOMY_PATTERN.search(clean):
                return True
            if self.exclusions.exclude_facial_features and self.FACIAL_FEATURES_PATTERN.search(clean):
                return True
            if self.exclusions.exclude_body_characteristics and self.BODY_CHARACTERISTICS_PATTERN.search(clean):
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

            # Check category contract
            if not self.is_category_allowed(fact.primary_category):
                continue

            # Suppress 3D rendering jargon
            if self.RENDERING_JARGON_PATTERN.search(fact.text):
                continue

            # Check 7 configurable character exclusions
            if self.is_fact_excluded_by_character_rules(fact.text, fact.primary_category):
                continue

            # Absorb stable traits into trigger if configured
            if (
                trigger_cfg
                and trigger_cfg.word
                and trigger_cfg.absorb_stable_traits
                and fact.is_stable
            ):
                continue

            accepted.append(fact)

        return accepted

    def format_tokens(
        self, tokens: List[CaptionToken], format_type: CaptionFormat
    ) -> str:
        return self._default_format_tokens(tokens, format_type)


class CharacterMode(BaseCaptionMode):
    """
    General Character Mode contract (legacy/general workstation).
    Focuses on character identity, distinctive physical appearance, pose, framing,
    lighting context, and distinguishing clothing.
    Suppresses esoteric 3D/rendering jargon, subjective hype words, and redundant stable traits.
    """

    def __init__(self):
        super().__init__(
            name="character",
            description=(
                "Captures character identity, distinctive traits, pose, framing, "
                "lighting, and distinguishing clothing for training character/identity LoRAs."
            ),
            include_categories={
                SemanticCategory.IDENTITY,
                SemanticCategory.APPEARANCE,
                SemanticCategory.EXPRESSION,
                SemanticCategory.POSE,
                SemanticCategory.COMPOSITION,
                SemanticCategory.CAMERA,
                SemanticCategory.ENVIRONMENT,
                SemanticCategory.LIGHTING,
                SemanticCategory.CLOTHING,
            },
            exclude_categories={
                SemanticCategory.STYLE,
                SemanticCategory.RENDERING,
                SemanticCategory.QUALITY,
                SemanticCategory.UNCERTAINTY,
            },
        )

    def build_extraction_instructions(self) -> str:
        return (
            "Focus on character identity, distinctive physical appearance (hair style/color, "
            "eyes, distinctive facial features), facial expression, body pose, shot composition "
            "and camera framing, environmental context, lighting, and distinguishing clothing. "
            "Avoid esoteric rendering jargon (e.g., octane render, 3d engine tags), subjective "
            "quality hype, and uncertain visual guesses."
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

            # Absorb stable traits into trigger if configured
            if (
                trigger_cfg
                and trigger_cfg.word
                and trigger_cfg.absorb_stable_traits
                and fact.is_stable
            ):
                continue

            accepted.append(fact)

        return accepted

    def format_tokens(
        self, tokens: List[CaptionToken], format_type: CaptionFormat
    ) -> str:
        return self._default_format_tokens(tokens, format_type)
