# Character Captioning & Universal Reverse Captioning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a dedicated Character Captioning tool with 7 configurable exclusions and a Universal Reverse Captioning system for Style, Concept, and Object LoRAs, supporting both SDXL and Anima caption formatting.

**Architecture:** Extend Hyper Captioner's modular pipeline with typed configuration models, specialized character and reverse mode contracts, semantic filtering for target concept/object/character exclusions, model-specific formatting (SDXL tags vs. Anima hybrid), REST API endpoints, and a dual-destination CyberDeck UI navigation layout while maintaining 100% backward compatibility.

**Tech Stack:** Python 3.14 / 3.12, FastAPI, Pydantic, ONNX Runtime (WD14), PyTorch / Transformers (JoyCaption), Vanilla JavaScript / CSS (CyberDeck UI), Pytest.

**Spec:** `docs/superpowers/specs/2026-11-18-character-and-reverse-captioning-design.md`

## Global Constraints
- Preserve all existing functionality, UI architecture, captioning pipelines, queue management, progress tracking, resume functionality, and model integrations.
- Trigger words must be locked at position 0, preserved with exact spelling and casing, and never stripped or mutated.
- Character tool exclusions default to all 7 enabled (Hair, Eyes, Facial features, Species/Anatomy, Clothing, Accessories, Body characteristics).
- SDXL format: Comma-separated Danbooru tags.
- Anima format: Comma-separated visual tags prefix + declarative prose sentence for interactions/composition.
- Style LoRAs: Describe subject, clothing, environment, props; strictly exclude art medium, style, brushwork, linework, shading, rendering technique, color palette, texture.
- Sidecars: Save `.txt` sidecars matching image filenames in UTF-8 without altering image files.

---

## Tasks

### Task 1: Core Types & Exclusion Data Models
**Files to touch:** `hyper_captioner/core/types.py`

- [ ] **Step 1.1: Write unit tests for new types**
  - Add tests in `tests/test_character_and_reverse_captioning.py` checking `TargetModel`, `CharacterExclusions` defaults (all True), serialization/deserialization to/from dict, and `CharacterToolConfig`.
- [ ] **Step 1.2: Implement types in `hyper_captioner/core/types.py`**
  - Add `TargetModel(str, Enum)` with `SDXL = "sdxl"`, `ANIMA = "anima"`.
  - Add `CharacterExclusions` dataclass with 7 boolean flags defaulting to `True`.
  - Add `ReverseCaptionConfig` and `CharacterToolConfig`.
- [ ] **Step 1.3: Run tests to verify Task 1**
  - Run `py -3.14 -m pytest tests/test_character_and_reverse_captioning.py` and ensure they pass.

---

### Task 2: Dedicated Character Captioning Mode & 7 Exclusion Rules
**Files to touch:** `hyper_captioner/caption_modes/character.py`, `hyper_captioner/caption_modes/registry.py`

- [ ] **Step 2.1: Write failing tests for CharacterMode exclusions**
  - Test default exclusion of hair, eyes, facial features, species anatomy (horns, elf ears), clothing, accessories, and body characteristics.
  - Test retention of pose, expression, gaze, camera framing, and composition.
  - Test selective disable (e.g. `exclude_clothing=False` allows clothing tags through).
- [ ] **Step 2.2: Implement `CharacterCaptionMode` in `character.py`**
  - Add `CharacterCaptionMode` accepting `CharacterExclusions`.
  - Filter facts based on the 7 exclusion toggles while strictly preserving `locked=True` user locks.
  - Register mode in `hyper_captioner/caption_modes/registry.py`.
- [ ] **Step 2.3: Verify tests pass**
  - Run pytest on the new tests.

---

### Task 3: Universal Reverse Captioning Engine (Style, Concept, Object)
**Files to touch:** `hyper_captioner/caption_modes/style.py`, `hyper_captioner/caption_modes/concept.py`, `hyper_captioner/caption_modes/registry.py`, `hyper_captioner/pipeline/semantic_filter.py`

- [ ] **Step 3.1: Write unit tests for Style, Concept, and Object reverse captioning**
  - Test Style LoRA: subject, clothing, background kept; medium/shading/brushwork/palette stripped.
  - Test Concept LoRA: target concept suppressed based on `target_suppress_description`, scene kept.
  - Test Object LoRA: object traits suppressed based on `target_suppress_description`, placement/interactions kept.
- [ ] **Step 3.2: Update `StyleMode`, `ConceptMode`, and add `ObjectMode`**
  - Update `StyleMode` to enforce reverse captioning (exclude style/rendering/medium/palette, include content/clothing/environment).
  - Update `ConceptMode` and create `ObjectMode` to take target suppression parameters.
  - Update `SemanticFilter.filter_facts` to enforce reverse captioning rules cleanly.
- [ ] **Step 3.3: Verify tests pass**
  - Run pytest on the reverse captioning tests.

---

### Task 4: Model-Specific Caption Formatting (SDXL vs. Anima)
**Files to touch:** `hyper_captioner/pipeline/builder.py`

- [ ] **Step 4.1: Write unit tests for SDXL and Anima formatting**
  - SDXL test: comma-separated tags with trigger at position 0.
  - Anima test: tag prefix + declarative prose sentence ending with a period.
  - Trigger word immutability test: case and exact characters preserved.
- [ ] **Step 4.2: Implement `_format_sdxl` and `_format_anima` in `CaptionBuilder`**
  - Handle `TargetModel.SDXL` and `TargetModel.ANIMA`.
  - Implement declarative prose synthesis for Anima.
  - Protect trigger word at index 0.
- [ ] **Step 4.3: Verify tests pass**
  - Run pytest on builder format tests.

---

### Task 5: Dataset Pipeline & Manager Integration
**Files to touch:** `hyper_captioner/dataset/manager.py`

- [ ] **Step 5.1: Extend `DatasetPipeline.caption_image` & `process_dataset`**
  - Support `CharacterExclusions`, `target_model`, `target_suppress_description`, and dedicated tool modes.
  - Ensure single-image preview and batch processing pass through these configs.
- [ ] **Step 5.2: Test manager methods**
  - Write test in `tests/test_character_and_reverse_captioning.py` testing mock captioning flow with new parameters.

---

### Task 6: REST API Endpoints
**Files to touch:** `hyper_captioner/api/app.py`

- [ ] **Step 6.1: Add API request schemas and endpoints**
  - `POST /api/character/preview`
  - `POST /api/character/start`
  - `POST /api/reverse/preview`
  - `POST /api/reverse/start`
  - Extend `/api/review/regenerate` to accept character exclusions and reverse configuration.
- [ ] **Step 6.2: Write API endpoint tests**
  - Test endpoints via `TestClient`.

---

### Task 7: CyberDeck UI Layout & JavaScript
**Files to touch:** `hyper_captioner/ui/index.html`, `hyper_captioner/ui/js/app.js`

- [ ] **Step 7.1: Update `index.html` navigation and tabs**
  - Replace single `CAPTIONING` tab with `[🎭 CHARACTER CAPTIONER]` (`character-tab`) and `[🌌 GENERAL / REVERSE CAPTIONER]` (`general-tab`).
  - Add 7 exclusion checkboxes, trigger word field, model selector, preview and start batch buttons to Character tab.
  - Add LoRA category selector, trigger word, target suppressor, model selector, preview and start batch buttons to General/Reverse tab.
- [ ] **Step 7.2: Update `app.js`**
  - Add event listeners and handlers for Character tool preview and batch start.
  - Add event listeners and handlers for General/Reverse tool preview and batch start.
  - Update review regeneration to send active tool configuration.

---

### Task 8: Full Verification & Regression Test Suite
**Files to touch:** All test files

- [ ] **Step 8.1: Run full test suite**
  - Run `py -3.14 -m pytest` and verify all 239 existing tests + all new tests pass.
- [ ] **Step 8.2: Commit completed implementation**
  - Commit changes to git with a clear summary message.
