"""
Caption Mode contracts and dynamic registry for Hyper Captioner.
"""

from hyper_captioner.caption_modes.base import BaseCaptionMode
from hyper_captioner.caption_modes.character import CharacterCaptionMode, CharacterMode
from hyper_captioner.caption_modes.concept import ConceptCaptionMode, ConceptMode
from hyper_captioner.caption_modes.general import GeneralMode
from hyper_captioner.caption_modes.object import ObjectCaptionMode, ObjectMode
from hyper_captioner.caption_modes.outfit import OutfitMode
from hyper_captioner.caption_modes.pose import PoseMode
from hyper_captioner.caption_modes.registry import (
    get_caption_mode,
    list_caption_modes,
    register_caption_mode,
)
from hyper_captioner.caption_modes.style import StyleCaptionMode, StyleMode

__all__ = [
    "BaseCaptionMode",
    "CharacterMode",
    "CharacterCaptionMode",
    "StyleMode",
    "StyleCaptionMode",
    "OutfitMode",
    "PoseMode",
    "ConceptMode",
    "ConceptCaptionMode",
    "ObjectMode",
    "ObjectCaptionMode",
    "GeneralMode",
    "get_caption_mode",
    "list_caption_modes",
    "register_caption_mode",
]
