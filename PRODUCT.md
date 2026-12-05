# Product

<!-- impeccable:product-schema 1 -->

## Platform

Flutter (Android, iOS and desktop scaffolds present); proof-of-concept `flutter_gemma_poc` running Gemma on-device via `flutter_gemma` (MediaPipe backend), with the `.litertlm` model loaded through `flutter_gemma_litertlm` (LiteRT-LM backend, GPU preferred; `lib/services/gemma_service.dart:6-7, 35, 101`).

## Users

The owner, as a learner: comfortable with Flutter and the basic `flutter_gemma` API, wanting to understand on-device inference. End users of a shipped product: UNCONFIRMED: owner to fill.

## Product Purpose

Flutter projects running LLMs entirely on-device, with no API calls and no cloud dependency. The learning goal: be able to explain, reproduce and fix a multi-turn on-device inference failure (a generation-lifecycle race) and choose sensible context size, output length, temperature, top-k and stop conditions. Success: PROPOSED (inferred from Learning Mission Outcome): the owner reproduces and fixes a multi-turn generation-lifecycle race in this app and can justify the chosen context size, output length, temperature, top-k and stop conditions; owner to confirm.

## Non-goals

- Cloud or API-backed inference.
- Treating native errors as black boxes.
- Whether this becomes a shipped product: UNCONFIRMED: owner to fill.

## Product Principles

- Entirely on-device: no cloud dependency.
- Understand the native layer rather than only calling the package.
- `flutter analyze` clean before any commit; no force unwraps or casts (from AGENTS.md).
- PROPOSED (inferred from AGENTS.md and loop-constraints.md): shared test fakes in `test/helpers/`, never real platform channels; draft PR first, max 3 fix attempts per item; owner to confirm.
- Further principles: UNCONFIRMED: owner to fill.

## Learning Mission

Folded in from the retired `docs/MISSION.md` (2026-11-09).
- **Why:** the owner already downloads a model and calls Gemma through the Flutter package, and wants to understand what happens between a prompt, the native inference engine and the streamed response, to diagnose model behaviour instead of treating native errors as black boxes.
- **Outcome:** explain, reproduce and fix a multi-turn on-device inference failure (especially a generation-lifecycle race) and choose sensible context size, output length, temperature, top-k and stop conditions.
- **Starting point:** comfortable with Flutter, the basic `flutter_gemma` API and downloading and loading Gemma models. New focus: native session state, streaming cancellation, token budgets, sampling controls.
- **Learning style:** short, practical lessons grounded in this app's code and logs: a small mental model, a concrete trace, one exercise with immediate feedback.
