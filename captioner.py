import csv
import json
import re

import torch
from PIL import Image
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    BitsAndBytesConfig,
    LlavaForConditionalGeneration,
)

META_TAG_BLACKLIST = {
    "highres", "absurdres", "superabsurdres", "incredibly absurdres", "lowres",
    "bad anatomy", "bad hands", "missing fingers", "watermark", "signature",
    "artist name", "username", "web address", "logo", "dated", "copyright",
    "character request", "translation request", "meta", "sample", "scan",
    "source anime", "source manga", "source game", "source original", "spoiler",
    "patreon username", "twitter username",
    # Common LLM hallucinated words that are not valid Danbooru tags:
    "bloodstain", "blood stain"
}

STYLE_TAG_KEYWORDS = {
    "monochrome", "greyscale", "grayscale", "sketch", "lineart", "line_art", "linework",
    "traditional_media", "traditional", "watercolor", "watercolour", "oil_painting",
    "acrylic", "pastel", "ink", "pencil_sketch", "cross_hatching", "cross-hatching",
    "hatching", "screentone", "halftone", "stippling", "impasto", "chiaroscuro",
    "brushwork", "palette_knife", "pop_art", "art_nouveau", "art_deco", "cyberpunk",
    "steampunk", "synthwave", "vaporwave", "retro", "retro_artstyle", "vintage",
    "classic", "chibi", "western", "cartoon", "graphic_novel", "lineless", "flat_color",
    "flat_colors", "textured", "painterly", "calligraphy", "sumi-e", "woodblock_print",
    "crayon", "gouache", "airbrush", "vector_art", "3d", "low_poly", "film_noir",
    "surrealism", "surrealist", "impressionism", "impressionist", "expressionism",
    "cubism", "realism", "hyperrealism", "hyperrealistic", "pointillism", "minimalism",
    "minimalist", "abstract", "matte_painting", "concept_art", "photo", "photograph",
    "photo_(medium)", "speedpaint", "cel_shading", "soft_shading", "hard_shading",
    "gradient_shading", "shading", "bloom", "lens_flare", "backlighting", "rim_light",
    "rim_lighting", "volumetric_light", "dramatic_lighting", "bokeh", "depth_of_field",
    "film_grain", "canvas_texture", "sepia", "dutch_angle", "ukiyo-e", "ukiyo_e",
    "baroque", "renaissance", "rococo", "fauvism", "neoclassicism", "romanticism",
    "constructivism", "bauhaus", "tenebrism", "sfumato", "rembrandt_lighting"
}

CHAR_DEMOGRAPHICS_PATTERN = re.compile(
    r"\b(\d+girls?|\d+boys?|solo|multiple girls|multiple boys|woman|women|man|men|female|male|girl|girls|boy|boys|child|children|baby|person|people|human|character)\b",
    re.IGNORECASE
)
CHAR_ANATOMY_PATTERN = re.compile(
    r"\b(hair|eyes?|breasts?|chest|cleavage|navel|belly|abs|waist|hips?|thighs?|legs?|feet|foot|arms?|hands?|fingers?|claws?|wings?|horns?|tails?|ears?|elf ears|pointed ears|lips?|mouth|nose|cheeks?|freckles?|scars?|tattoos?|face|body|collarbone)\b",
    re.IGNORECASE
)
CHAR_HAIRSTYLE_PATTERN = re.compile(
    r"\b(ponytail|twintails|twin tails|braids?|bun|bangs|bob cut|ahoge)\b",
    re.IGNORECASE
)
CHAR_CLOTHING_PATTERN = re.compile(
    r"\b(dress|skirt|miniskirt|pleated skirt|jacket|coat|blazer|hoodie|sweater|cardigan|shirt|blouse|corset|vest|pants|trousers|jeans|shorts|leggings|tights|stockings|thighhighs|socks|boots|shoes|sneakers|sandals|heels|gloves|mittens|hat|cap|beret|beanie|helmet|mask|scarf|cape|cloak|robe|kimono|yukata|swimsuit|bikini|uniform|suit|tuxedo|armor|belt|collar|choker|necklace|earrings|bracelet|ring|ribbon|bow|tie|necktie|bowtie|sash|apron|veil|panties|bra|underwear)\b",
    re.IGNORECASE
)
CHAR_ACTION_PATTERN = re.compile(
    r"\b(holding|carrying|wielding|wearing|sitting|standing|kneeling|lying|crouching|leaning|walking|running|jumping|dancing|looking at|looking away|smiling|laughing|crying|blushing|winking)\b",
    re.IGNORECASE
)
CHAR_PROP_PATTERN = re.compile(
    r"\b(sword|katana|blade|shield|gun|pistol|rifle|staff|wand|knife|dagger|weapon|book|cup|mug|bottle|food|flower|rose|guitar|phone|camera|umbrella|parasol|bag|backpack|chair|bed|table|desk|car|vehicle|motorcycle|bike)\b",
    re.IGNORECASE
)

COMPOSITION_ENVIRONMENT_KEYWORDS = {
    # Shot & Framing
    "upper_body", "lower_body", "full_body", "cowboy_shot", "close-up", "close_up", "portrait",
    "bust", "face_shot", "wide_shot", "medium_shot", "long_shot", "establishing_shot", "macro",
    "extreme_close_up", "full_length",
    # Viewpoint & Camera & Angle & Gaze
    "looking_at_viewer", "looking_away", "looking_back", "looking_down", "looking_up",
    "looking_to_the_side", "from_side", "from_behind", "from_above", "from_below",
    "straight-on", "straight_on", "facing_viewer", "facing_away", "three-quarter_view",
    "profile", "dutch_angle", "birds-eye_view", "worm's-eye_view", "multiple_views",
    "overhead", "side_view", "back_view", "front_view", "pov", "point_of_view",
    # Background / Scenery / Backdrop
    "simple_background", "white_background", "black_background", "grey_background", "gray_background",
    "transparent_background", "gradient_background", "blurry_background", "detailed_background",
    "monochrome_background", "depth_of_field", "bokeh", "out_of_focus", "border", "framing",
    # Environment & Setting
    "indoors", "outdoors", "scenery", "landscape", "interior", "exterior",
    # Indoor architecture & Furniture
    "room", "bedroom", "living_room", "bathroom", "kitchen", "classroom", "office", "hallway",
    "balcony", "rooftop", "window", "door", "curtains", "floor", "wooden_floor", "tiled_floor",
    "wall", "brick_wall", "ceiling", "bed", "couch", "sofa", "chair", "table", "desk", "tatami",
    "futon", "pillow", "sheets", "furniture", "bookshelf", "fireplace", "stairs", "pillar", "column",
    # Aquatic & Underwater
    "underwater", "water", "ocean", "sea", "beach", "sand", "waves", "bubble", "bubbles",
    "air_bubble", "air_bubbles", "pool", "swimming_pool", "river", "lake", "pond", "waterfall",
    "coral", "coral_reef", "aquarium", "seabed", "ocean_floor", "submerged", "floating", "ripples",
    # Sky, Weather & Time of Day
    "sky", "clouds", "cloudy_sky", "blue_sky", "night_sky", "starry_sky", "overcast",
    "sun", "sunlight", "sunbeam", "sunbeams", "sunburst", "sunset", "sunrise",
    "moon", "full_moon", "crescent_moon", "stars", "night", "day", "dusk", "dawn", "twilight",
    # Nature & Vegetation & Geology
    "nature", "forest", "woods", "tree", "trees", "grass", "field", "meadow", "flower", "flowers",
    "mountain", "mountains", "hill", "hills", "cliff", "cliffs", "rock", "rocks", "stone", "stones",
    "cave", "garden", "plant", "plants", "leaf", "leaves", "bush", "bushes", "path", "trail",
    "snow", "rain", "fog", "mist", "autumn_leaves", "cherry_blossoms", "petals", "moss",
    # Architecture & Urban
    "city", "cityscape", "street", "road", "building", "buildings", "skyscraper", "skyscrapers",
    "bridge", "ruins", "temple", "shrine", "torii", "castle", "park", "alley", "storefront",
    "fountain", "statue", "bench", "fence", "lamp_post", "streetlight",
    # Lighting & Environmental Particles
    "lighting", "shadow", "shadows", "backlighting", "rim_light", "rim_lighting",
    "ambient_lighting", "volumetric_lighting", "soft_lighting", "dramatic_lighting", "cinematic_lighting",
    "dim_lighting", "low-key_lighting", "high-key_lighting", "caustics", "crepuscular_rays",
    "light_rays", "light_particles", "sparkles", "sparkle", "floating_particles", "smoke", "fire",
    "flames", "reflection", "reflections", "glow", "glowing", "dappled_light"
}

def is_character_detail(tag: str) -> bool:
    t = tag.strip().lower().replace(" ", "_")
    # Quick exact check against known style keywords
    if t in STYLE_TAG_KEYWORDS:
        return False

    tw = re.sub(r"[\s_\-()]+", " ", tag.strip().lower()).strip()
    if not tw:
        return False

    # Demographics
    if CHAR_DEMOGRAPHICS_PATTERN.search(tw):
        return True

    # Anatomy & bodily features (unless stylistic rendering context like 'shading' or 'highlights')
    if CHAR_ANATOMY_PATTERN.search(tw):
        if not any(k in tw for k in ("strand", "rendering", "texture", "shading", "surface", "highlights", "specular", "reflection", "lineart", "linework")):
            return True

    # Hairstyle
    if CHAR_HAIRSTYLE_PATTERN.search(tw):
        return True

    # Clothing / garments / accessories
    if CHAR_CLOTHING_PATTERN.search(tw):
        return True

    # Actions / poses
    if CHAR_ACTION_PATTERN.search(tw):
        return True

    # Props / objects
    if CHAR_PROP_PATTERN.search(tw):
        return True

    return False

def is_identity_or_anatomy(tag: str) -> bool:
    tw = re.sub(r"[\s_\-()]+", " ", tag.strip().lower()).strip()
    if not tw:
        return False
    garment_keywords = (
        "dress", "skirt", "apron", "shirt", "collar", "sleeve", "cuff", "hat", "cap",
        "boot", "boots", "shoe", "shoes", "sock", "socks", "glove", "gloves", "ribbon",
        "belt", "tie", "bowtie", "jacket", "coat", "cape", "vest", "bra", "pant", "pants",
        "suit", "uniform", "outfit", "costume", "corset", "jewelry", "necklace", "earring",
        "bracelet", "tiara", "choker", "ring", "stocking", "thighhigh", "tights", "bikini"
    )
    if any(k in tw for k in garment_keywords):
        return False
    if CHAR_DEMOGRAPHICS_PATTERN.search(tw):
        return True
    if CHAR_HAIRSTYLE_PATTERN.search(tw):
        return True
    if CHAR_ANATOMY_PATTERN.search(tw):
        return True
    return False

def is_style_tag(tag: str) -> bool:
    t = tag.strip().lower().replace(" ", "_")
    if t in STYLE_TAG_KEYWORDS:
        return True
    if any(k in t for k in ("medium", "artstyle", "style", "shading", "lighting", "lines", "wash", "sketch", "painting", "texture", "lineart", "linework", "aesthetic", "print", "hatching", "brushwork")):
        return True
    return False

def is_composition_or_environment_tag(tag: str) -> bool:
    t = tag.strip().lower().replace(" ", "_").strip("_")
    if not t:
        return False
    if t in COMPOSITION_ENVIRONMENT_KEYWORDS:
        return True

    comp_env_suffixes = (
        "_background", "_angle", "_view", "_shot", "_lighting", "_light",
        "_sky", "_pool", "_room", "_wall", "_floor", "_scenery", "_landscape"
    )
    tw = re.sub(r"[\s_\-()]+", " ", t).strip()
    if any(t.endswith(sfx) for sfx in comp_env_suffixes):
        if not CHAR_ANATOMY_PATTERN.search(tw) and not CHAR_DEMOGRAPHICS_PATTERN.search(tw):
            return True

    if CHAR_ANATOMY_PATTERN.search(tw) or CHAR_DEMOGRAPHICS_PATTERN.search(tw) or CHAR_CLOTHING_PATTERN.search(tw):
        return False

    return False

SINGULAR_TO_PLURAL = {
    "bubble": "bubbles",
    "scale": "scales",
    "fin": "fins",
    "sparkle": "sparkles",
    "petal": "petals",
    "feather": "feathers",
    "stripe": "stripes",
    "cloud": "clouds",
    "wave": "waves",
    "chain": "chains",
    "horn": "horns",
    "wing": "wings",
    "earring": "earrings",
    "ribbon": "ribbons",
    "flower": "flowers",
    "drop": "drops",
    "droplet": "droplets",
    "air_bubble": "air_bubbles",
    "rock": "rocks",
    "seashell": "seashells",
}

def normalize_concept_blacklist(blacklist) -> set:
    """
    Normalizes a concept blacklist into a set of canonical keys (space, underscore, and no-separator forms)
    along with singular/plural variants for robust interception across all sources.
    Handles None, strings (comma or newline separated), lists, sets, and tuples.
    """
    if not blacklist:
        return set()

    if isinstance(blacklist, str):
        raw_items = re.split(r"[\r\n,]+", blacklist)
    elif isinstance(blacklist, (list, set, tuple)):
        raw_items = []
        for x in blacklist:
            if isinstance(x, str):
                raw_items.extend(re.split(r"[\r\n,]+", x))
            elif x:
                raw_items.append(str(x))
    else:
        raw_items = [str(blacklist)]

    normalized = set()
    for item in raw_items:
        clean = item.strip().strip("`'\"!?:;~. \t\n\r").strip("_")
        if not clean or not re.search(r"[a-zA-Z0-9]", clean):
            continue
        norm_space = re.sub(r"[\s_]+", " ", clean).strip().lower()
        canon_key = norm_space.replace(" ", "_")
        canon_no_sep = canon_key.replace("_", "")

        for form in (norm_space, canon_key, canon_no_sep):
            normalized.add(form)

        # Dictionary-based singular/plural expansion
        if canon_key in SINGULAR_TO_PLURAL:
            plur = SINGULAR_TO_PLURAL[canon_key]
            for f in (plur, plur.replace("_", " "), plur.replace("_", "")):
                normalized.add(f)
        for s, p in SINGULAR_TO_PLURAL.items():
            if p == canon_key:
                for f in (s, s.replace("_", " "), s.replace("_", "")):
                    normalized.add(f)

        # General s/es inflection
        if canon_key.endswith("s") and not canon_key.endswith("ss") and len(canon_key) > 3:
            sing = canon_key[:-1]
            for f in (sing, sing.replace("_", " "), sing.replace("_", "")):
                normalized.add(f)
        elif not canon_key.endswith("s") and len(canon_key) > 2:
            plur = canon_key + "s"
            for f in (plur, plur.replace("_", " "), plur.replace("_", "")):
                normalized.add(f)

    return normalized

def is_tag_blacklisted(tag: str, blacklist_set: set) -> bool:
    """
    Checks if a tag matches any token in the normalized concept blacklist set,
    including underscore vs space normalization, singular/plural, and concept suffix variants.
    """
    if not blacklist_set or not tag:
        return False
    t_clean = tag.strip().strip("`'\"!?:;~. \t\n\r").strip("_")
    if not t_clean:
        return False
    norm_space = re.sub(r"[\s_]+", " ", t_clean).strip().lower()
    canon_key = norm_space.replace(" ", "_")
    canon_no_sep = canon_key.replace("_", "")

    if (
        canon_key in blacklist_set
        or norm_space in blacklist_set
        or canon_no_sep in blacklist_set
    ):
        return True

    # Check for <blacklisted>_concept or concept_<blacklisted>
    if canon_key.endswith("_concept"):
        base = canon_key[:-8].strip("_")
        if base in blacklist_set or base.replace("_", "") in blacklist_set:
            return True
    if canon_key.startswith("concept_"):
        base = canon_key[8:].strip("_")
        if base in blacklist_set or base.replace("_", "") in blacklist_set:
            return True
    if canon_no_sep.endswith("concept"):
        base = canon_no_sep[:-7]
        if base in blacklist_set:
            return True
    if canon_no_sep.startswith("concept"):
        base = canon_no_sep[7:]
        if base in blacklist_set:
            return True

    return False

def clean_tags(tags_input, keep_underscores=True, filter_poisons=True, trigger_word="", allow_synonyms=True, concept_blacklist=None):
    if not tags_input:
        return ""

    blacklist_set = normalize_concept_blacklist(concept_blacklist)

    if isinstance(tags_input, str):
        # Strip JSON / dict category key headers, quotes, and brackets if model syntax leaked
        sanitized_input = re.sub(r'\b[a-zA-Z_]+["\']?\s*:\s*_?\[?', ' ', tags_input)
        sanitized_input = re.sub(r'["\'\[\]{}]', ' ', sanitized_input)
        raw_list = re.split(r"[\r\n,]+", sanitized_input)
    else:
        raw_list = []
        for item in tags_input:
            if item:
                s_item = re.sub(r'\b[a-zA-Z_]+["\']?\s*:\s*_?\[?', ' ', str(item))
                s_item = re.sub(r'["\'\[\]{}]', ' ', s_item)
                raw_list.extend(re.split(r"[\r\n,]+", s_item))

    # 1. Process trigger words
    trig_tokens = []
    trig_canonical_keys = set()
    trig_variants = set()
    if trigger_word and str(trigger_word).strip():
        for tw in re.split(r"[\r\n,]+", str(trigger_word)):
            tw_clean = tw.strip().strip("`'\"!?:;~. \t\n\r").strip("_")
            if tw_clean and re.search(r"[a-zA-Z0-9]", tw_clean):
                norm_tw = re.sub(r"[\s_]+", " ", tw_clean).strip().lower()
                canon_tw = norm_tw.replace(" ", "_")
                if canon_tw not in trig_canonical_keys:
                    trig_canonical_keys.add(canon_tw)
                    formatted_tw = canon_tw if keep_underscores else norm_tw
                    trig_tokens.append(formatted_tw)
                    # Track variants to eliminate redundant/synonym variants of the trigger word
                    tw_nosep = canon_tw.replace("_", "")
                    trig_variants.add(canon_tw)
                    trig_variants.add(tw_nosep)
                    trig_variants.add(norm_tw)
                    trig_variants.add(f"{canon_tw}_concept")
                    trig_variants.add(f"concept_{canon_tw}")
                    trig_variants.add(f"{tw_nosep}concept")
                    trig_variants.add(f"concept{tw_nosep}")

    # 2. First pass: sanitize, filter poisons & blacklists, extract canonical keys
    sanitized_items = []
    seen_canonical_all = set()

    for item in raw_list:
        raw = item.strip().strip("`'\"!?:;~. \t\n\r").strip("_")
        if not raw or not re.search(r"[a-zA-Z0-9]", raw):
            continue

        # Strip common LLM header artifacts
        raw = re.sub(r"^(danbooru\s+tags?|tags?|image\s+contains?|caption)\s*:\s*", "", raw, flags=re.IGNORECASE).strip()
        if not raw or not re.search(r"[a-zA-Z0-9]", raw):
            continue

        norm = re.sub(r"[\s_]+", " ", raw).strip().lower()
        canon_key = norm.replace(" ", "_")
        canon_no_sep = canon_key.replace("_", "")

        # Trigger word exact or variant matches are handled separately
        if canon_key in trig_canonical_keys or canon_no_sep in {k.replace("_", "") for k in trig_canonical_keys}:
            continue
        if canon_key in trig_variants or canon_no_sep in trig_variants:
            continue

        # Drop blacklisted tokens
        if blacklist_set and is_tag_blacklisted(canon_key, blacklist_set):
            continue

        if filter_poisons:
            if re.match(r"^(artist|copyright|meta)\s*:", norm):
                continue
            if re.match(r"^character\s*:", norm):
                if trigger_word:
                    continue
                norm = re.sub(r"^character\s*:\s*", "", norm, flags=re.IGNORECASE).strip()
                canon_key = norm.replace(" ", "_")
                canon_no_sep = canon_key.replace("_", "")
            if canon_key in META_TAG_BLACKLIST or norm in META_TAG_BLACKLIST:
                continue

        sanitized_items.append((norm, canon_key, canon_no_sep))
        seen_canonical_all.add(canon_key)

    # 3. Detect redundant variants in the whole tag set
    # - Singulars that have plurals present
    singulars_to_drop = set()
    for sing, plur in SINGULAR_TO_PLURAL.items():
        if sing in seen_canonical_all and plur in seen_canonical_all:
            singulars_to_drop.add(sing)

    # - Redundant texture tags: e.g. 'water_texture' when 'water' is present
    textures_to_drop = set()
    for _, canon, _ in sanitized_items:
        if canon.endswith("_texture"):
            base_noun = canon[:-8].strip("_")
            base_plural = SINGULAR_TO_PLURAL.get(base_noun, base_noun + "s")
            # If the base noun, its plural, or a parent descriptor is present
            if (
                base_noun in seen_canonical_all
                or base_plural in seen_canonical_all
                or any(k.endswith(f"_{base_noun}") or k.endswith(f"_{base_plural}") for k in seen_canonical_all)
            ):
                textures_to_drop.add(canon)

    # 4. Assemble deduplicated tags
    cleaned = []
    seen_canonical = set(trig_canonical_keys)
    seen_no_sep = {k.replace("_", "") for k in trig_canonical_keys}
    seen_no_sep.update(trig_variants)
    specified_eye_colors = set()
    specified_hair_colors = set()
    specified_breast_sizes = set()

    for norm, canon_key, canon_no_sep in sanitized_items:
        # Skip tokens matching trigger word or variants (will be placed at front)
        if canon_key in trig_canonical_keys or canon_no_sep in seen_no_sep:
            continue

        # Skip formatting variants / duplicates
        if canon_key in seen_canonical or canon_no_sep in seen_no_sep:
            continue

        # Skip singular duplicates when plural is present
        if canon_key in singulars_to_drop:
            continue

        # Skip redundant pseudo-texture tags
        if canon_key in textures_to_drop:
            continue

        # Attribute conflict handling
        eye_match = re.match(r"^(\w+)\s+eyes$", norm)
        if eye_match:
            color = eye_match.group(1)
            if not allow_synonyms:
                if specified_eye_colors and color not in specified_eye_colors:
                    continue
            specified_eye_colors.add(color)

        hair_color_match = re.match(r"^(\w+)\s+hair$", norm)
        if hair_color_match and hair_color_match.group(1) not in {"long", "short", "medium", "curly", "straight", "wavy", "spiky"}:
            color = hair_color_match.group(1)
            if not allow_synonyms:
                if specified_hair_colors and color not in specified_hair_colors:
                    continue
            specified_hair_colors.add(color)

        breast_match = re.match(r"^(flat chest|small breasts|medium breasts|large breasts|huge breasts)$", norm)
        if breast_match:
            size = breast_match.group(1)
            if specified_breast_sizes and size not in specified_breast_sizes:
                continue
            specified_breast_sizes.add(size)

        seen_canonical.add(canon_key)
        seen_no_sep.add(canon_no_sep)
        tag_str = canon_key if keep_underscores else norm
        cleaned.append(tag_str)

    # 5. Legacy redundancy pruning if strict mode requested
    final_tags = []
    if not allow_synonyms:
        has_specific_breasts = bool(specified_breast_sizes) or any(t in seen_canonical for t in ["large_breasts", "medium_breasts", "small_breasts", "huge_breasts", "flat_chest"])
        has_specific_dress = any(t.endswith("_dress") and t != "dress" for t in seen_canonical)
        has_specific_jewelry = any(t in seen_canonical for t in ["necklace", "gold_chain_necklace", "earrings", "bracelet", "ring", "choker", "wristband", "tiara"])
        has_specific_necklace = "gold_chain_necklace" in seen_canonical
        has_specific_hair = bool(specified_hair_colors) or any(t.endswith("_hair") and t != "hair" for t in seen_canonical) or any(t in seen_canonical for t in ["long_hair", "short_hair", "bangs", "ponytail", "twintails"])
        has_nurse = any(t in seen_canonical for t in ["nurse", "nurse_uniform", "nurse_cap"])
        is_single_subject = any(t in seen_canonical for t in ["1girl", "1boy", "solo"]) and not any(t in seen_canonical for t in ["2girls", "2boys", "multiple_girls", "multiple_boys"])

        for t in cleaned:
            tl = t.replace(" ", "_")
            if tl == "breasts" and has_specific_breasts:
                continue
            if tl == "dress" and has_specific_dress:
                continue
            if tl == "jewelry" and has_specific_jewelry:
                continue
            if tl == "gold_jewelry" and has_specific_necklace:
                continue
            if tl == "hair" and has_specific_hair:
                continue
            if tl == "doctor" and has_nurse and is_single_subject:
                continue
            final_tags.append(t)
    else:
        for t in cleaned:
            tl = t.replace(" ", "_")
            if tl in {"breasts", "hair"}:
                continue
            final_tags.append(t)

    # 6. Prepend triggers exactly once at the beginning
    result_tags = trig_tokens + final_tags
    return ", ".join(result_tags)

JOYCAPTION_MODEL = "fancyfeast/llama-joycaption-beta-one-hf-llava"
FLORENCE_MODEL = "microsoft/Florence-2-large"

_engines = {
    "joycaption": {"processor": None, "model": None},
    "florence": {"processor": None, "model": None}
}

def load_hf_resource(loader_fn, model_name_or_path, **kwargs):
    """
    Attempt to load from local cache first (local_files_only=True) to avoid unnecessary
    network requests, rate limits, or DNS/connection errors. Falls back to online hub if not found.
    """
    try:
        return loader_fn(model_name_or_path, local_files_only=True, **kwargs)
    except Exception:
        return loader_fn(model_name_or_path, local_files_only=False, **kwargs)

def get_device():
    if torch.cuda.is_available():
        return "cuda"
    try:
        import torch_directml
        if torch_directml.is_available():
            return torch_directml.device()
    except ImportError:
        pass
    return "cpu"

def load_engine(engine_choice):
    device = get_device()
    if engine_choice == "JoyCaption (4-bit)":
        if _engines["joycaption"]["processor"] is None:
            print("\nLoading Optimized JoyCaption (4-bit NF4 + SDPA)...")
            if torch.cuda.is_available():
                if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
                    torch.backends.cuda.matmul.allow_tf32 = True
                if hasattr(torch.backends, "cudnn") and torch.backends.cudnn.is_available():
                    torch.backends.cudnn.allow_tf32 = True

            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                llm_int8_skip_modules=["vision_tower", "multi_modal_projector"]
            )
            processor = load_hf_resource(AutoProcessor.from_pretrained, JOYCAPTION_MODEL)
            processor.tokenizer.padding_side = "left"
            if processor.tokenizer.pad_token_id is None:
                processor.tokenizer.pad_token_id = 128001

            model = load_hf_resource(
                LlavaForConditionalGeneration.from_pretrained,
                JOYCAPTION_MODEL, 
                quantization_config=quantization_config,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                attn_implementation="sdpa",
                device_map="auto" if torch.cuda.is_available() else None
            )
            model.eval()
            _engines["joycaption"]["processor"] = processor
            _engines["joycaption"]["model"] = model
        return _engines["joycaption"]["processor"], _engines["joycaption"]["model"]
        
    elif engine_choice == "Florence-2 (Large)":
        if _engines["florence"]["processor"] is None:
            print("\nLoading Florence-2...")
            processor = load_hf_resource(
                AutoProcessor.from_pretrained,
                FLORENCE_MODEL, trust_remote_code=True
            )
            model = load_hf_resource(
                AutoModelForCausalLM.from_pretrained,
                FLORENCE_MODEL, trust_remote_code=True, 
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
            ).to(device)
            # Tie missing embedding weights from shared weight (BART architecture)
            shared = model.language_model.model.shared.weight
            model.language_model.model.encoder.embed_tokens.weight = shared
            model.language_model.model.decoder.embed_tokens.weight = shared
            model.language_model.lm_head.weight = shared
            model.eval()
            _engines["florence"]["processor"] = processor
            _engines["florence"]["model"] = model
        return _engines["florence"]["processor"], _engines["florence"]["model"]

_SUBJECT_PROMPTS = {
    "Character": (
        "You are writing training captions for a CHARACTER LoRA intended for SDXL, especially the Illustrious/Anime Danbooru-tag ecosystem.\n"
        "Return detailed, comma-separated booru-style tags only; use lowercase tags and underscores for multiword tags.\n"
        "Describe the visible image with useful specificity, typically around 18-35 meaningful tags when supported by the image.\n"
        "Prioritize variable character details that may change between images: outfit pieces and their colors/patterns, accessories, expression, gaze, action, pose, hand/limb placement, props, framing, camera angle, and setting.\n"
        "Do not spend tags on stable identity features such as the character's usual hair color, eye color, or body type; the trigger word represents the character. Include unusual temporary changes to these features only when clearly visible and important.\n"
        "Use familiar Danbooru-style tags where appropriate (for example: 1girl, solo, looking_at_viewer, smile, standing, sitting, holding, dress, jacket, jewelry, outdoors). Prefer established tags over invented labels.\n"
        "Be specific about clothing layers, garment types, materials, colors, patterns, accessories, and visible interactions with objects. Include useful composition tags such as upper_body, full_body, close-up, from_side, or looking_away only when accurate.\n"
        "Do not write natural-language prose, full sentences, explanations, or flowery language. Do not repeat tags, list synonym piles, or add generic filler. Related tags may coexist only when they describe genuinely different visible features.\n"
        "Do not include the custom trigger word; it will be added separately by the application. Do not add quality boosters, ratings, artist names, watermarks, or metadata. Tag only visible details; when uncertain, omit the tag.\n"
        "Return ONLY comma-separated tags."
    ),
    "Style": (
        "You are writing training captions for a STYLE LoRA intended for SDXL, especially the Illustrious/Anime Danbooru-tag ecosystem.\n"
        "Return detailed, comma-separated booru-style tags only; use lowercase tags and underscores for multiword tags. Aim for around 12-25 meaningful style tags when the image supports them.\n"
        "Describe the image's actual rendering language: medium or medium imitation, lineart quality and weight, edge treatment, cel or soft shading, gradient use, painterly brushwork, surface texture, color palette and saturation, value range, detail density, highlights, and rendering of skin, hair, fabric, metal, or other materials.\n"
        "Prioritize recurring visual traits that define the style, not the depicted subject. Use established tags where appropriate (for example: anime_coloring, cel_shading, soft_shading, lineart, painterly, textured, limited_palette, high_contrast, gradient_shading, realistic, 2.5d). Only use a tag if it accurately fits the image.\n"
        "Do NOT tag character identity, specific hair/eye colors, clothing items, pose, named objects, or story content. Mention lighting only when it is part of the rendering treatment, not merely because a light source appears in the scene.\n"
        "Do not write natural-language prose or sentences. Do not repeat tags, list synonym piles, or use vague filler such as 'beautiful art'. Do not include quality boosters, ratings, artist names, watermarks, or metadata.\n"
        "Return ONLY comma-separated style tags."
    ),
    "Pose": (
        "You are writing training captions for a POSE LoRA intended for SDXL, especially the Illustrious/Anime Danbooru-tag ecosystem.\n"
        "Return detailed, comma-separated booru-style tags only; use lowercase tags and underscores for multiword tags. Aim for around 10-25 meaningful tags when the image supports them.\n"
        "Describe the visible body arrangement precisely: standing/sitting/kneeling/lying posture, torso orientation, head angle, gaze direction, arm and hand placement, leg position, crossed or bent limbs, weight distribution, gesture, interaction with props, and whether the pose is symmetrical, leaning, twisting, or dynamic.\n"
        "Include useful framing and viewpoint tags when clear (for example: upper_body, cowboy_shot, full_body, from_side, from_behind, three-quarter_view, dutch_angle, low_angle, high_angle). Distinguish the subject's pose from the camera angle.\n"
        "Use familiar Danbooru-style tags where appropriate (for example: standing, sitting, kneeling, lying, arms_up, arms_crossed, hand_on_hip, crossed_legs, looking_at_viewer, looking_away). Choose only tags supported by the visible pose; do not infer hidden limb positions.\n"
        "Do NOT tag character identity, physical appearance, hair/eye color, clothing details, art style, lighting, or background unless a prop interaction is necessary to explain the pose.\n"
        "Do not write natural-language prose or sentences. Do not repeat tags or list synonymous pose descriptions. Do not add generic filler, quality boosters, ratings, artist names, watermarks, or metadata.\n"
        "Return ONLY comma-separated pose tags."
    ),
    "Concept": (
        "You are writing training captions for a CONCEPT LoRA intended for SDXL, especially the Illustrious/Anime Danbooru-tag ecosystem.\n"
        "Return detailed, comma-separated booru-style tags only; use lowercase tags and underscores for multiword tags.\n"
        "Do NOT write natural-language prose, full sentences, explanations, or a paragraph.\n"
        "Describe what is visibly present around and surrounding the concept with useful specificity, typically around 15-30 meaningful tags when supported by the image.\n"
        "Focus on describing everything SURROUNDING the concept: subject demographics (e.g. 1girl, 1boy, solo), hair color and hairstyle, clothing and outfit components, gaze direction, facial expression, posture and pose, accessories, jewelry, background, setting, environment, framing, and lighting.\n"
        "CRITICAL: Do NOT tag the core conceptual subject, concept identity, or its defining anatomical markers or physical traits (for example, do not tag fantasy creature types, hybrid anatomy, monster limbs, tails, wings, horns, or signature concept features). The LoRA trigger word represents the entire concept, so omitting the core concept tags ensures the trigger word retains full representational weight during diffusion training.\n"
        "Use familiar Danbooru-style tags where appropriate (for example: 1girl, solo, looking_at_viewer, upper_body, outdoors, underwater, dress, jewelry, sitting, smile). Prefer established tags over invented labels.\n"
        "Do not force the same tags onto every image; tag only details that are clearly visible and directly supported by the image.\n"
        "Do not repeat tags, list synonym piles, or add generic filler. Related tags may coexist only when they describe genuinely different visible features.\n"
        "Do not include the custom trigger word; it will be added separately by the application. Do not add quality boosters, ratings, artist names, watermarks, or metadata.\n"
        "Return ONLY comma-separated tags."
    ),
    "Lighting": (
        "You are writing training captions for a LIGHTING LoRA intended for SDXL, especially the Illustrious/Anime Danbooru-tag ecosystem.\n"
        "Return detailed, comma-separated booru-style tags only; use lowercase tags and underscores for multiword tags. Aim for around 10-25 meaningful tags when supported by the image.\n"
        "Describe only the observable illumination: key-light direction and angle, fill light, backlight/rim light, top or under-lighting, hard versus soft light, diffuse or directional light, intensity, falloff, shadow depth and edge softness, highlight placement, contrast, color temperature, colored lighting, ambient light, bounce light, and visible light sources.\n"
        "Tag the lighting arrangement and its effect on illuminated surfaces, not the identity or intrinsic color of the subject. Use familiar tags where appropriate (for example: dramatic_lighting, soft_lighting, hard_lighting, backlighting, rim_light, volumetric_lighting, dappled_light, sunlight, moonlight, candlelight, low-key_lighting, high-key_lighting, chiaroscuro). Use only tags that fit what can be seen.\n"
        "Do NOT tag character identity, anatomy, clothing, pose, objects, or overall art style. Do not confuse a bright color in the image with colored illumination unless the light itself visibly casts that color.\n"
        "Do not write natural-language prose or sentences. Do not repeat tags, list synonym piles, or add generic filler. Do not include quality boosters, ratings, artist names, watermarks, or metadata.\n"
        "Return ONLY comma-separated lighting tags."
    ),
    "Outfit": (
        "You are writing training captions for an OUTFIT/CLOTHING LoRA intended for SDXL, especially the Illustrious/Anime Danbooru-tag ecosystem.\n"
        "Return detailed, comma-separated booru-style tags only; use lowercase tags and underscores for multiword tags. Aim for around 15-30 meaningful tags when supported by the image.\n"
        "Describe visible garments, costume structure, silhouette, fabric materials, textile textures, trims, patterns, collars, sleeves, cuffs, hemlines, fasteners (buttons, zippers, laces), and wearable accessories (belts, gloves, hats, footwear, jewelry, ribbons).\n"
        "Be specific about colors, color blocking, patterns (stripes, plaid, floral), and material finish (leather, silk, denim, lace, metallic, velvet).\n"
        "Do NOT tag character identity, facial hair/eyes, body anatomy, pose, art style, or background scenery unless directly interacting with the outfit.\n"
        "Do not write natural-language prose or sentences. Do not repeat tags, list synonym piles, or add generic filler. Do not include quality boosters, ratings, artist names, watermarks, or metadata.\n"
        "Return ONLY comma-separated clothing tags."
    ),
    "General": (
        "You are writing image captions for SDXL, especially the Illustrious/Anime Danbooru-tag ecosystem.\n"
        "Return detailed, comma-separated booru-style tags only; use lowercase tags and underscores for multiword tags.\n"
        "Describe the full visible image with useful specificity, typically around 18-35 meaningful tags when the image supports them.\n"
        "Cover the main subject and count, visible physical features, hair and eyes, expression and gaze, clothing and accessories, pose/action, held objects, background/environment, time or weather when clearly shown, composition, camera angle, and lighting. Prioritize salient details rather than mechanically filling every category.\n"
        "Use familiar Danbooru-style tags where appropriate (for example: 1girl, solo, long_hair, blue_eyes, smile, looking_at_viewer, dress, jewelry, standing, outdoors, underwater, upper_body, full_body). Be specific about colors, patterns, materials, and shapes when clearly visible.\n"
        "Use only tags supported by the image. Do not guess identity, setting, relationships, hidden anatomy, or implied events. Prefer established tags over invented labels, but use a clear descriptive tag when no established tag fits.\n"
        "Do not write natural-language prose, full sentences, explanations, or flowery language. Do not repeat tags, list synonym piles, or add generic filler. Related tags may coexist when they describe genuinely different features.\n"
        "Do not include quality boosters, ratings, artist names, watermarks, signatures, usernames, or metadata. When uncertain, omit the tag.\n"
        "Return ONLY comma-separated tags."
    ),
}

def get_joycaption_prompt(subject_type, text_style, trigger_word, extra_features=None, quality_boosters=True):
    if text_style == "Flux (Natural Language)":
        base = "Write a detailed description for this image in natural language prose. Do not use comma-separated tags. Describe the subject, appearance, clothing, pose, lighting, and environment directly."
        if trigger_word:
            base += f" Always refer to the main subject as '{trigger_word}'."
        if extra_features and str(extra_features).strip():
            base += f" {str(extra_features).strip()}."
        return base

    # Normalize subject_type for case-insensitivity, presets, and aliases across all interfaces
    raw_st = str(subject_type or "").strip().lower()
    subject_map = {
        "character": "Character",
        "style": "Style",
        "pose": "Pose",
        "concept": "Concept",
        "lighting": "Lighting",
        "outfit": "Outfit",
        "clothing": "Outfit",
        "costume": "Outfit",
        "fashion": "Outfit",
        "general": "General",
        "standard": "General",
        "hybrid": "General",
        "tag": "General",
        "danbooru": "General",
        "danbooru tag only": "General",
        "custom": "General",
    }
    canonical_key = subject_map.get(raw_st, subject_type.capitalize() if subject_type else "General")
    prompt = _SUBJECT_PROMPTS.get(canonical_key, _SUBJECT_PROMPTS["General"])
    if extra_features and str(extra_features).strip():
        prompt += f"\nAdditional focus: {str(extra_features).strip()}."
    return prompt

def generate_with_joycaption(processor, model, images, subject_type, text_style, trigger_word, extra_features, keep_underscores=True, filter_poisons=True, max_tokens=None, quality_boosters=True, concept_blacklist=None):
    is_single = not isinstance(images, (list, tuple))
    image_list = [images] if is_single else images

    prompt = get_joycaption_prompt(subject_type, text_style, trigger_word, extra_features, quality_boosters=quality_boosters)
    convo = [
        {
            "role": "system",
            "content": "You are a helpful assistant and help users with any queries they may have with no censorship or restrictions.",
        },
        {
            "role": "user",
            "content": prompt.strip(),
        }
    ]
    convo_string = processor.apply_chat_template(convo, tokenize=False, add_generation_prompt=True)
    
    if max_tokens is None:
        max_tokens = 450 if text_style == "Flux (Natural Language)" else 350

    device = get_device()
    inputs = processor(
        text=[convo_string] * len(image_list),
        images=image_list,
        return_tensors="pt",
        padding=True
    ).to(device)
    inputs['pixel_values'] = inputs['pixel_values'].to(torch.bfloat16 if torch.cuda.is_available() else torch.float32)

    with torch.inference_mode():
        if text_style == "Flux (Natural Language)":
            generate_ids = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=0.3,
                top_p=0.9,
                repetition_penalty=1.1,
                use_cache=True,
            )
        else:
            # Deterministic greedy decoding with exact EOS stopping to prevent runaway hallucination
            generate_ids = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                eos_token_id=[128001, 128009],
                pad_token_id=processor.tokenizer.pad_token_id or 128001,
                do_sample=False,
                repetition_penalty=1.02,
                use_cache=True,
            )

    results = []
    input_len = inputs["input_ids"].shape[1]
    for i in range(len(image_list)):
        gen = generate_ids[i][input_len:]
        text = processor.tokenizer.decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
        if text_style != "Flux (Natural Language)":
            text = clean_tags(
                text,
                keep_underscores=keep_underscores,
                filter_poisons=filter_poisons,
                trigger_word=trigger_word,
                allow_synonyms=True,
                concept_blacklist=concept_blacklist,
            )
        results.append(text)

    return results[0] if is_single else results

def generate_with_florence(processor, model, image):
    task_prompt = "<MORE_DETAILED_CAPTION>"
    device = get_device()
    inputs = processor(text=task_prompt, images=image, return_tensors="pt")
    inputs["pixel_values"] = processor.image_processor(image, return_tensors="pt")["pixel_values"]
    inputs = {k: v.to(device) for k, v in inputs.items()}
    inputs["pixel_values"] = inputs["pixel_values"].half() if torch.cuda.is_available() else inputs["pixel_values"].float()
    
    with torch.inference_mode():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            do_sample=False,
            use_cache=False
        )
    
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    parsed_answer = processor.post_process_generation(generated_text, task=task_prompt, image_size=(image.width, image.height))
    caption = parsed_answer.get(task_prompt, generated_text)
    return caption.strip()

def build_final_caption(
    generated_caption,
    custom_tags="",
    trigger_word="",
    wd14_tags=None,
    keep_underscores=True,
    filter_poisons=True,
    is_natural_language=False,
    subject_type="General",
    quality_boosters=True,
    allow_synonyms=True,
    concept_blacklist=None,
):
    if is_natural_language:
        parts = []
        if trigger_word and trigger_word.strip():
            parts.append(trigger_word.strip())
        if custom_tags and custom_tags.strip():
            parts.append(custom_tags.strip())
        if generated_caption and generated_caption.strip():
            parts.append(generated_caption.strip())
        return ", ".join(parts)

    blacklist_set = normalize_concept_blacklist(concept_blacklist)
    tag_sources = []

    # Custom tags (filtered with blacklist)
    if custom_tags and custom_tags.strip():
        ct_cleaned = clean_tags(
            custom_tags,
            keep_underscores=keep_underscores,
            filter_poisons=filter_poisons,
            trigger_word="",
            allow_synonyms=allow_synonyms,
            concept_blacklist=concept_blacklist,
        )
        if ct_cleaned:
            tag_sources.append(ct_cleaned)

    # Generated tags (filtered with blacklist)
    cleaned_gen = clean_tags(
        generated_caption,
        keep_underscores=keep_underscores,
        filter_poisons=filter_poisons,
        trigger_word="",
        allow_synonyms=allow_synonyms,
        concept_blacklist=concept_blacklist,
    )
    st_lower = str(subject_type or "").strip().lower()

    if cleaned_gen:
        gen_tokens = [
            t.strip() for t in cleaned_gen.split(",")
            if t.strip() and not is_tag_blacklisted(t.strip(), blacklist_set)
        ]
        if st_lower == "style":
            style_tags_gen = [
                t for t in gen_tokens
                if not is_character_detail(t)
            ]
            if style_tags_gen:
                tag_sources.append(", ".join(style_tags_gen))
        elif st_lower == "outfit":
            outfit_tags_gen = [
                t for t in gen_tokens
                if not is_character_detail(t)
            ]
            if outfit_tags_gen:
                tag_sources.append(", ".join(outfit_tags_gen))
            else:
                tag_sources.append(", ".join(gen_tokens))
        else:
            if gen_tokens:
                tag_sources.append(", ".join(gen_tokens))

    # WD14 supplement:
    # In Style mode: extract all style, rendering, aesthetic, medium, texture, and lighting tags while strictly excluding character details
    # In Concept mode: WD14 ONLY contributes composition, framing, and environment tags (e.g. upper_body, looking_at_viewer, indoors, underwater, bubbles)
    # In Pose/Lighting: skip character/clothing ground-truth tags
    if wd14_tags:
        existing = {
            t.strip().lower().replace(" ", "_")
            for t in (",".join(tag_sources)).split(",")
            if t.strip()
        }
        if st_lower == "style":
            additional_wd14 = [
                wt for wt in wd14_tags
                if (wt_clean := wt.strip().lower().replace(" ", "_"))
                and wt_clean not in existing
                and wt_clean not in META_TAG_BLACKLIST
                and not is_tag_blacklisted(wt_clean, blacklist_set)
                and (is_style_tag(wt_clean) or not is_character_detail(wt_clean))
                and not is_character_detail(wt_clean)
            ]
        elif st_lower == "concept":
            # WD14 strictly limited to composition, framing, and environment tags
            additional_wd14 = [
                wt for wt in wd14_tags
                if (wt_clean := wt.strip().lower().replace(" ", "_"))
                and wt_clean not in existing
                and wt_clean not in META_TAG_BLACKLIST
                and not is_tag_blacklisted(wt_clean, blacklist_set)
                and is_composition_or_environment_tag(wt_clean)
            ]
        elif st_lower not in {"pose", "lighting"}:
            additional_wd14 = [
                wt for wt in wd14_tags
                if (wt_clean := wt.strip().lower().replace(" ", "_"))
                and wt_clean not in existing
                and wt_clean not in META_TAG_BLACKLIST
                and not is_tag_blacklisted(wt_clean, blacklist_set)
            ]
        else:
            additional_wd14 = []

        if additional_wd14:
            cleaned_wd14 = clean_tags(
                additional_wd14,
                keep_underscores=keep_underscores,
                filter_poisons=filter_poisons,
                trigger_word="",
                allow_synonyms=allow_synonyms,
                concept_blacklist=concept_blacklist,
            )
            if cleaned_wd14:
                tag_sources.append(cleaned_wd14)

    if quality_boosters and st_lower in {"character", "general", "outfit"}:
        tag_sources.append("masterpiece, best_quality, highly_detailed, intricate_details")

    final_result = clean_tags(
        tag_sources,
        keep_underscores=keep_underscores,
        filter_poisons=filter_poisons,
        trigger_word=trigger_word,
        allow_synonyms=allow_synonyms,
        concept_blacklist=concept_blacklist,
    )

    # Final hard interceptor sweep to guarantee zero blacklisted tokens slip through
    final_tokens = [
        t.strip() for t in final_result.split(",")
        if t.strip() and not is_tag_blacklisted(t.strip(), blacklist_set)
    ]

    if st_lower == "style":
        final_tags = [
            t for t in final_tokens
            if not is_character_detail(t)
        ]
        return ", ".join(final_tags)
    elif st_lower == "outfit":
        final_tags = [
            t for t in final_tokens
            if not is_identity_or_anatomy(t)
        ]
        return ", ".join(final_tags)

    return ", ".join(final_tokens)

def caption_dataset(
    missing_images,
    caption_engine="JoyCaption (4-bit)",
    subject_type="General",
    text_style="High-Fidelity Danbooru (Multi-Layer / Illustrious / Pony)",
    trigger_word="",
    custom_tags="",
    extra_features=None,
    output_format="Sidecar (.txt)",
    batch_size=1,
    tag_format="clean_tags (underscores: blue_eyes)",
    filter_poisons=True,
    use_wd14=True,
    wd14_threshold=0.35,
    quality_boosters=True,
    max_tokens=None,
    progress_callback=None,
    concept_blacklist=None,
):
    created_count, skipped_count, failed_count = 0, 0, 0
    total_images = len(missing_images)
    
    processor, model = load_engine(caption_engine)
    
    # Store data for master files (CSV/JSON)
    dataset_captions = {}
    dataset_dir = missing_images[0].parent if missing_images else None

    # Filter out already existing captions if in sidecar mode
    to_process = []
    for img_path in missing_images:
        if output_format == "Sidecar (.txt)":
            txt_path = img_path.with_suffix(".txt")
            if txt_path.exists():
                skipped_count += 1
                continue
        to_process.append(img_path)

    processed_count = skipped_count
    actual_batch_size = max(1, int(batch_size)) if caption_engine == "JoyCaption (4-bit)" else 1
    keep_underscores = ("underscores" in tag_format.lower() or "clean_tags" in tag_format.lower()) if text_style != "Flux (Natural Language)" else False
    is_nat_lang = (text_style == "Flux (Natural Language)")

    for idx in range(0, len(to_process), actual_batch_size):
        batch_paths = to_process[idx:idx + actual_batch_size]
        batch_images = []
        valid_paths = []

        for p in batch_paths:
            try:
                img = Image.open(p).convert("RGB")
                batch_images.append(img)
                valid_paths.append(p)
            except Exception as e:
                failed_count += 1
                processed_count += 1
                print(f"\nERROR opening {p.name}: {e}")
                if progress_callback:
                    progress_callback(processed_count, total_images, p.name)

        if not batch_images:
            continue

        # Optional WD14 classifier pass for pose, garments, and lighting ground truth
        batch_wd14 = [[] for _ in batch_images]
        if use_wd14 and not is_nat_lang:
            try:
                from wd14 import predict_wd14_tags
                batch_wd14 = [predict_wd14_tags(img, threshold=wd14_threshold) for img in batch_images]
            except Exception as e:
                print(f"\nWarning: WD14 tagging failed: {e}")

        try:
            if caption_engine == "JoyCaption (4-bit)":
                batch_captions = generate_with_joycaption(
                    processor, model, batch_images, subject_type, text_style, trigger_word, extra_features,
                    keep_underscores=keep_underscores, filter_poisons=filter_poisons,
                    max_tokens=max_tokens, quality_boosters=quality_boosters,
                    concept_blacklist=concept_blacklist,
                )
                if isinstance(batch_captions, str):
                    batch_captions = [batch_captions]
            else:
                batch_captions = [generate_with_florence(processor, model, img) for img in batch_images]

            for i, (path, gen_text) in enumerate(zip(valid_paths, batch_captions)):
                wd14_current = batch_wd14[i] if i < len(batch_wd14) else None
                final_caption = build_final_caption(
                    gen_text,
                    custom_tags=custom_tags,
                    trigger_word=trigger_word,
                    wd14_tags=wd14_current,
                    keep_underscores=keep_underscores,
                    filter_poisons=filter_poisons,
                    is_natural_language=is_nat_lang,
                    subject_type=subject_type,
                    quality_boosters=quality_boosters,
                    concept_blacklist=concept_blacklist,
                )
                if output_format == "Sidecar (.txt)":
                    path.with_suffix(".txt").write_text(final_caption, encoding="utf-8")
                else:
                    dataset_captions[path.name] = final_caption

                created_count += 1
                processed_count += 1
                if progress_callback:
                    progress_callback(processed_count, total_images, path.name)

        except Exception as error:
            failed_count += len(valid_paths)
            processed_count += len(valid_paths)
            print(f"\nERROR processing batch: {error}")
            if progress_callback and valid_paths:
                progress_callback(processed_count, total_images, valid_paths[-1].name)
            
    # Write master files if selected
    if output_format == "Master Metadata (.csv)" and dataset_dir and dataset_captions:
        csv_path = dataset_dir / "captions.csv"
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["image", "caption"])
            for img_name, cap in dataset_captions.items():
                writer.writerow([img_name, cap])
                
    elif output_format == "Master Metadata (.json)" and dataset_dir and dataset_captions:
        json_path = dataset_dir / "captions.json"
        json_path.write_text(json.dumps(dataset_captions, indent=4), encoding="utf-8")
            
    return {"created": created_count, "skipped": skipped_count, "failed": failed_count}
