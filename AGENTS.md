# Repository agent notes

- Work directly on `main` and push framework commits to `origin/main` when the user asks. Do not stage notebook files unless the user explicitly includes them.
- GitHub credentials may be unavailable only because a command is sandboxed. If `gh auth status`, `git push`, or another GitHub operation reports missing or invalid credentials in the sandbox, retry that operation with privilege escalation before asking the user to reauthenticate.
- Never edit a notebook (`.ipynb`) the user is actively working on, including to revert an earlier change. Instead, describe the exact cell and replacement content for the user to apply. Modify such a notebook only when the user explicitly authorizes the exact edit.
- Reuse the retained Python 3.12 test environment at `/tmp/dataset-fixer-implementation-tests`. Refresh it with `/tmp/dataset-fixer-implementation-tests/bin/python -m pip install -e '.[test]'`; recreate it with `/Users/tristan/miniforge3/bin/python -m venv /tmp/dataset-fixer-implementation-tests` if it is missing.
- Never install test packages into the user's Miniforge environment or an active notebook kernel. Install only into the retained `/tmp` environment.
- Prefer one canonical implementation per concept. Before adding code, search for an existing model, view, controller, helper, renderer, validator, serializer, or layout engine that can be reused or generalized; use thin adapters at domain boundaries instead of duplicating the implementation.
- Keep domain preparation, orchestration, and presentation separated in an MVC-like structure. Prefer cohesive configuration objects over long or growing parameter lists. Refactors should normally reduce or roughly preserve production-code size; any material growth must represent genuinely new behavior, not parallel abstractions.
- After changing visualization code, render representative outputs and inspect the resulting pixels for alignment, clipping, legibility, and overlap before considering the change complete. Specification-only tests are not sufficient visual verification.

## Documentation examples

- Cover every applicable model family and task with each example. Show shared code once and use synchronized inline tabs only when code, configuration, input requirements or interpretation differ. Never split pages solely by task or model family.
- Keep executable examples in the documentation's shared example sources. Every example and applicable variant must run in release CI, including inline browser examples. A skipped, mocked or failing required example blocks release readiness.
