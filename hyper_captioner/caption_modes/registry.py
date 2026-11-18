"""
Dynamic registry for Caption Modes with case-insensitive discovery.
"""

from typing import Dict, List, Type, Union

from hyper_captioner.caption_modes.base import BaseCaptionMode
from hyper_captioner.caption_modes.character import CharacterCaptionMode, CharacterMode
from hyper_captioner.caption_modes.concept import ConceptCaptionMode, ConceptMode
from hyper_captioner.caption_modes.general import GeneralMode
from hyper_captioner.caption_modes.object import ObjectCaptionMode, ObjectMode
from hyper_captioner.caption_modes.outfit import OutfitMode
from hyper_captioner.caption_modes.pose import PoseMode
from hyper_captioner.caption_modes.style import StyleCaptionMode, StyleMode
from hyper_captioner.core.types import CaptionModeType


_REGISTRY: Dict[str, BaseCaptionMode] = {}


def register_caption_mode(mode: Union[BaseCaptionMode, Type[BaseCaptionMode]]) -> None:
    """
    Register a caption mode instance or class into the dynamic registry.
    """
    if isinstance(mode, type) and issubclass(mode, BaseCaptionMode):
        instance = mode()
    elif isinstance(mode, BaseCaptionMode):
        instance = mode
    else:
        raise TypeError(
            f"Expected BaseCaptionMode instance or subclass, got {type(mode)}"
        )

    key = instance.name.lower().strip()
    _REGISTRY[key] = instance


def get_caption_mode(name: Union[str, CaptionModeType]) -> BaseCaptionMode:
    """
    Retrieve a caption mode by name or CaptionModeType (case-insensitive).
    Raises KeyError if the mode is not registered.
    """
    if isinstance(name, CaptionModeType):
        key = name.value.lower().strip()
    elif isinstance(name, str):
        key = name.lower().strip()
    else:
        raise ValueError(f"Invalid mode identifier type: {type(name)}")

    aliases = {
        "standard": "general",
        "hybrid": "general",
        "tag": "general",
        "lighting": "general",
        "clothing": "outfit",
        "costume": "outfit",
        "fashion": "outfit",
    }
    key = aliases.get(key, key)

    if key not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY.keys()))
        raise KeyError(f"Unknown caption mode: '{name}'. Available modes: [{available}]")

    return _REGISTRY[key]


def list_caption_modes() -> List[str]:
    """
    List all registered caption mode names.
    """
    return list(_REGISTRY.keys())


def _init_default_registry() -> None:
    """
    Initialize default core mode contracts.
    """
    register_caption_mode(CharacterMode())
    register_caption_mode(CharacterCaptionMode())
    register_caption_mode(StyleMode())
    register_caption_mode(StyleCaptionMode(reverse=True))
    register_caption_mode(OutfitMode())
    register_caption_mode(PoseMode())
    register_caption_mode(ConceptMode())
    register_caption_mode(ConceptCaptionMode())
    register_caption_mode(ObjectMode())
    register_caption_mode(ObjectCaptionMode())
    register_caption_mode(GeneralMode())


def _reset_registry() -> None:
    """
    Reset the registry back to default core 5 mode contracts (useful for tests).
    """
    _REGISTRY.clear()
    _init_default_registry()


# Initialize core registry on module load
_init_default_registry()
