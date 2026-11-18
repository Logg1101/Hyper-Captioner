# Design Spec: Character Captioning & Universal Reverse Captioning System

**Date:** 2026-11-18  
**Status:** Approved  
**Author:** Antigravity  

---

## 1. Executive Summary

This specification upgrades Hyper Captioner with two major subsystems:
1. **Dedicated Character Captioning Tool**: Built specifically for Character LoRA dataset curation, focusing on what the character is doing (pose, expression, gaze, camera framing, interactions) while strictly excluding identity-defining traits (hair, eyes, facial features, species anatomy, clothing, accessories, body characteristics) through 7 configurable exclusions (all enabled by default).
2. **Universal Reverse Captioning System**: Applied to all other LoRA categories (Style, Concept, Object). It follows the principle: *describe the visible image content, but do not describe the visual characteristics that the LoRA is specifically being trained to learn through the trigger word*.
3. **Model-Specific Caption Formatting**: Native formatting for **SDXL** (comma-separated Danbooru tags) and **Anima** (hybrid: visual tag prefix + declarative prose sentence for spatial relationships and interactions).
4. **CyberDeck UI & Navigation**: Two separate primary destinations in the top navigation bar (`[🎭 CHARACTER CAPTIONER]` and `[🌌 GENERAL / REVERSE CAPTIONER]`) with dedicated controls, previewing, batch processing, review, and sidecar export.

---

## 2. Core Architecture & Philosophy

```
                              ┌──────────────────────────────────────────────────┐
                              │            INPUT IMAGE & USER CONFIG             │
                              └────────────────────────┬─────────────────────────┘
                                                       │
                           ┌───────────────────────────┴───────────────────────────┐
                           ▼                                                       ▼
            ┌─────────────────────────────┐                         ┌─────────────────────────────┐
            │ 🎭 CHARACTER CAPTIONING TOOL│                         │🌌 REVERSE CAPTIONING SYSTEM │
            ├─────────────────────────────┤                         ├─────────────────────────────┤
            │ • Trigger: Immutable Pos 0  │                         │ • LoRA Type: Style / Concept│
            │ • 7 Configurable Exclusions │                         │   / Object                  │
            │ • Focus: Pose, Expression,  │                         │ • Suppress target learned   │
            │   Gaze, Framing, Gestures   │                         │   traits via trigger        │
            └──────────────┬──────────────┘                         └──────────────┬──────────────┘
                           │                                                       │
                           └───────────────────────────┬───────────────────────────┘
                                                       │
                                                       ▼
                                      ┌─────────────────────────────────┐
                                      │  STAGE 1: MULTI-MODEL EXTRACTION│
                                      │  (JoyCaption JSON + WD14 Tags)  │
                                      └────────────────┬────────────────┘
                                                       │
                                                       ▼
                                      ┌─────────────────────────────────┐
                                      │   SEMANTIC EXCLUSION FILTER     │
                                      │  (Applies exclusion contracts   │
                                      │   & preserves locked tags)      │
                                      └────────────────┬────────────────┘
                                                       │
                                                       ▼
                                      ┌─────────────────────────────────┐
                                      │     MODEL FORMAT SYNTHESIS      │
                                      │  • SDXL: Danbooru Tag Progression│
                                      │  • Anima: Tags + Declarative    │
                                      │           Prose Clause          │
                                      └────────────────┬────────────────┘
                                                       │
                                                       ▼
                                      ┌─────────────────────────────────┐
                                      │  CONSERVATIVE SEMANTIC VALIDATOR│
                                      │  (Trigger lock & auto-repair)   │
                                      └────────────────┬────────────────┘
                                                       │
                                                       ▼
                                      ┌─────────────────────────────────┐
                                      │  CLEAN .TXT SIDECAR PERSISTENCE │
                                      │  (UTF-8, same basename as image)│
                                      └─────────────────────────────────┘
```

---

## 3. Data Contracts & Enums

### 3.1 Target Architecture
```python
class TargetModel(str, Enum):
    SDXL = "sdxl"
    ANIMA = "anima"
```

### 3.2 Character Exclusion Configuration
```python
@dataclass
class CharacterExclusions:
    exclude_hair: bool = True
    exclude_eyes: bool = True
    exclude_facial_features: bool = True
    exclude_species_anatomy: bool = True
    exclude_clothing: bool = True
    exclude_accessories: bool = True
    exclude_body_characteristics: bool = True
```

### 3.3 Reverse Captioning Configuration
```python
@dataclass
class ReverseCaptionConfig:
    lora_category: str = "style"  # "style", "concept", "object"
    target_suppress_description: str = ""  # Features/effects to suppress
    describe_environment: bool = True
    describe_composition: bool = True
```

### 3.4 Tool Request Models
- `CharacterToolConfig`: Trigger word, TargetModel, CharacterExclusions, keep_underscores.
- `ReverseToolConfig`: LoRA category, Trigger word, Target suppress description, TargetModel, keep_underscores.

---

## 4. Semantic Filtering & Mode Contracts

### 4.1 Dedicated Character Mode Contract (`CharacterCaptionMode`)
- **Always Describe**:
  - Subject counts & framing (`1girl, solo, cowboy shot, portrait, full body, close-up`).
  - Body posture & stance (`standing, sitting, kneeling, arms relaxed at sides`).
  - Facial expression & gaze (`looking at viewer, looking away, neutral expression, slight blush`).
  - Hand gestures & object interactions (`hands on hips, holding glass`).
  - Spatial composition & camera perspective (`front view, from side, low angle`).
- **Exclusion Rules (when enabled)**:
  - `exclude_hair`: Drops hair color, hair length, hairstyles (`twintails, bangs, ponytail, ahoge`).
  - `exclude_eyes`: Drops eye color, pupil shapes (`red eyes, blue eyes`).
  - `exclude_facial_features`: Drops freckles, distinctive facial marks, makeup.
  - `exclude_species_anatomy`: Drops elf ears, pointed ears, horns, animal ears, tails, wings, halos, fangs, claws.
  - `exclude_clothing`: Drops all clothing garments (`sailor uniform, skirt, dress, shirt, jacket, boots, socks`).
  - `exclude_accessories`: Drops character accessories (`hair ribbon, choker, glasses, necklace, earrings, belt`).
  - `exclude_body_characteristics`: Drops body traits (`large breasts, muscular, slender`).
- **Selective Override**: If any checkbox is unchecked (e.g. clothing in a multi-outfit dataset), those tags pass through to the caption.
- **Inviolable User Locks**: Any tag with `locked=True` is always preserved.

### 4.2 Universal Reverse Captioning Contracts

#### Style LoRA Mode (`StyleCaptionMode`)
- **Inverted Logic**: Trigger word represents the artistic style.
- **Always Describe**: Characters, hair color/style, eye color, physical appearance, clothing, accessories, pose, expression, props, environment, and framing.
- **Strictly Exclude**:
  - Artistic medium (`watercolor, ink wash, oil painting, digital painting, sketch`).
  - Art style & aesthetic (`anime style, painterly, manga, traditional painting`).
  - Brushwork & Linework (`line art, clean linework, expressive brushwork, cross-hatching`).
  - Shading & Rendering (`cel shading, soft shading, flat color, raytracing`).
  - Palette & Texture (`monochrome, red and black palette, paper grain, canvas texture`).

#### Concept LoRA Mode (`ConceptCaptionMode`)
- **Philosophy**: Trigger word represents the concept (e.g. magic aura, portal, explosion).
- **Behavior**: Uses `target_suppress_description` to identify and prune visual traits associated with the concept, while retaining character identity, actions, surrounding objects, and background.

#### Object LoRA Mode (`ObjectCaptionMode`)
- **Philosophy**: Trigger word represents the learned object.
- **Behavior**: Uses `target_suppress_description` to exclude internal details of the object, while describing who is holding/interacting with it, its placement in the scene, camera perspective, lighting, and context.

---

## 5. Model-Specific Caption Formatting (SDXL vs. Anima)

### 5.1 SDXL Formatter
- Comma-separated Danbooru-style tags.
- Trigger word strictly preserved at position 0 (`[Trigger, tag1, tag2, ...]`).
- Diffusion-friendly tag progression:
  `[Trigger] ➔ Demographics (1girl, solo) ➔ Pose/Stance ➔ Gaze/Expression ➔ Camera/Framing ➔ Environment/Objects`.
- Natural-language sentences, conversational fluff, and subjective hype buzzwords are omitted.

### 5.2 Anima Formatter
- **Option A Hybrid Structure**:
  `[Trigger], [Recognizable Tags]. [Declarative interaction/pose/spatial prose].`
- Tag prefix contains recognizable demographic tags, camera framing, and allowed visual attributes.
- Declarative prose sentence synthesizes complex interactions, directional gaze, and spatial positioning ending with a period.
- For Style LoRAs, the prose clause never describes the artistic rendering or style.

---

## 6. CyberDeck UI & API Specification

### 6.1 CyberDeck UI Layout
The main navigation bar provides two distinct primary destinations:
1. `[🎭 CHARACTER CAPTIONER]`
   - Dedicated Trigger Word input field.
   - Target Architecture: `SDXL` or `Anima`.
   - 7 Exclusion Checkboxes with "Select All (Recommended)" and "Clear All".
   - Sample Preview (5 images) and Full Batch Execution button.
   - Live execution stream, progress bar, and ETA.
2. `[🌌 GENERAL / REVERSE CAPTIONER]`
   - LoRA Category selector (`Style`, `Concept`, `Object`).
   - Dedicated Trigger Word input field.
   - Target Concept / Object to Suppress input field.
   - Target Architecture: `SDXL` or `Anima`.
   - Sample Preview and Full Batch Execution button.
   - Live execution stream and progress bar.
3. `[🔍 REVIEW]`
   - Side-by-side original image and generated caption.
   - In-place editing with `Ctrl+S` save to `.txt`.
   - Single-image `[🔄 Regenerate (R)]` button that respects the active tool's settings.
   - Provenance tag chips with `[🔒 Lock]` toggles.

### 6.2 REST API Endpoints
- `POST /api/character/preview`: Generate sample previews using character exclusions.
- `POST /api/character/start`: Initiate background batch character captioning.
- `POST /api/reverse/preview`: Generate sample previews using reverse captioning.
- `POST /api/reverse/start`: Initiate background batch reverse captioning.
- `POST /api/review/regenerate`: Extended to accept tool parameters for single-image regeneration.

---

## 7. Quality, Verification & Test Plan

1. **Unit Tests (`tests/test_character_and_reverse_captioning.py`)**:
   - `test_character_exclusions_defaults`: Verify all 7 exclusions are enabled by default.
   - `test_character_exclusions_filtering`: Verify hair, eyes, facial traits, species anatomy, clothing, and accessories are pruned.
   - `test_character_exclusions_selective_override`: Verify unchecking clothing retains garment tags.
   - `test_character_trigger_protection`: Verify trigger word is immutably placed at index 0 with exact casing.
   - `test_style_reverse_captioning`: Verify style/rendering/medium tags are pruned while subject/clothing/environment are preserved.
   - `test_concept_reverse_captioning`: Verify target concept traits are suppressed.
   - `test_object_reverse_captioning`: Verify object defining traits are suppressed.
   - `test_sdxl_formatting`: Verify clean comma-separated tags without prose.
   - `test_anima_formatting`: Verify hybrid tags prefix + declarative prose sentence.
2. **API Tests**:
   - Verify character and reverse endpoints with mock images.
   - Verify single-image regeneration endpoint.
3. **Regression Suite**:
   - Verify all 239 existing tests pass.
