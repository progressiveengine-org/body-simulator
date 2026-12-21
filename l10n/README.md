# Localization Directory (`l10n/`)

This directory is the **only** location where non-English user-facing translations (UI strings and tutorial translations) are stored, while keeping the entire codebase, documentation, commit history, and English source strings strictly English-only.

## Rules

1. **English source of truth**: `l10n/ui/en.json` is the canonical English locale and is validated by `tools/check_english_only.py`.
2. **No code or technical documentation here**: Only localized UI strings, tutorial translations, and localization manifests belong in `l10n/`. All code comments, identifiers, build files, and specifications outside `l10n/` remain English-only.
3. **Community translations**: Translations are loaded at runtime by the `pe_i18n` subsystem when the user selects a locale.
