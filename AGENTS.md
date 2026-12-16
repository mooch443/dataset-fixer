# Repository agent notes

- Work directly on `main` and push framework commits to `origin/main` when the user asks. Do not stage notebook files unless the user explicitly includes them.
- GitHub credentials may be unavailable only because a command is sandboxed. If `gh auth status`, `git push`, or another GitHub operation reports missing or invalid credentials in the sandbox, retry that operation with privilege escalation before asking the user to reauthenticate.
- Never edit a notebook (`.ipynb`) the user is actively working on, including to revert an earlier change. Instead, describe the exact cell and replacement content for the user to apply. Modify such a notebook only when the user explicitly authorizes the exact edit.
- Reuse the retained Python 3.12 test environment at `/tmp/dataset-fixer-implementation-tests`. Refresh it with `/tmp/dataset-fixer-implementation-tests/bin/python -m pip install -e '.[test]'`; recreate it with `/Users/tristan/miniforge3/bin/python -m venv /tmp/dataset-fixer-implementation-tests` if it is missing.
- Never install test packages into the user's Miniforge environment or an active notebook kernel. Install only into the retained `/tmp` environment.
- Prefer one canonical implementation per concept. Before adding code, search for an existing model, view, controller, helper, renderer, validator, serializer, or layout engine that can be reused or generalized; use thin adapters at domain boundaries instead of duplicating the implementation.
- Keep domain preparation, orchestration, and presentation separated in an MVC-like structure. Prefer cohesive configuration objects over long or growing parameter lists. Refactors should normally reduce or roughly preserve production-code size; any material growth must represent genuinely new behavior, not parallel abstractions.
- After changing visualization code, render representative outputs and inspect the resulting pixels for alignment, clipping, legibility, and overlap before considering the change complete. Specification-only tests are not sufficient visual verification.
- Keep model source syntax identical at every entry point. Use `resolve_model_source` for model references and `filesystem_path` for paths including mounted `gdrive:` files. Never add a second parser to a trainer, loader or comparison function. Exercise each supported form through all applicable consumers when changing it.
- Public configuration and result objects must have a concise, readable printout. Avoid loading model weights, expanding large arrays or disclosing credentials when printing.

## Find and update the documentation

- Start with the [documentation index](https://fixer.potoo.dev/llms.txt) and fetch the relevant Markdown pages. The [full text](https://fixer.potoo.dev/llms-full.txt) includes all guides and the public API. Each documentation URL also has an `index.md` version, for example [Dataset](https://fixer.potoo.dev/api/dataset/index.md).
- For work in this checkout, use the matching source, [guides](docs/src/content/docs), [examples](docs/examples) and [maintenance instructions](docs/README.md). Run `make docs-prepare` to regenerate the reference in `docs/src/content/docs/api/`. Edit docstrings, examples and guides directly. Build outputs are generated.
- Check every new feature and API change against the documentation in the same change. Verify the affected guides, examples, public signatures, parameters, defaults, return values, API previews and agent-readable pages. Update any affected content and checks, including source forms and model/task support. Run `make docs-check` before release.

## Documentation examples

- Treat every page as an entry point. Every example must run independently in a fresh Python process and be safe to repeat. Include imports, inputs, prerequisites and task selection in the same example’s complete script. Explain source syntax and file requirements where readers supply them. Never assume variables, checkpoints or exports from another example.
- Explain only the code immediately above and its actual output. Each bullet should explain a line, printed value or visible detail. Link the exact API type, method, parameter or property. Omit unused settings. Use defaults for incidental options.
- Give every public method and function a prominent working example with complete setup. Reuse the bundled SAWIT photos for local dataset changes and the shared synthetic clips for tasks needing other labels. Run local examples in CI. Only examples that transfer data externally may be marked as such and checked without performing that transfer.
- Show a real result before readers press Run. Print relevant structures and explain the values directly under their example. Replace paragraphs that only refer to another page with a useful worked example or remove them. Reset restores the initial output and plot.
- Generate every documentation figure from its published example on every production build. Keep sample output alongside the code, link the figure to its full resolution and check that the tested script reproduces it.
- Cover every applicable model family and task with each example. Show shared code once and use synchronized inline tabs only when code, configuration, input requirements or interpretation differ. Never split pages solely by task or model family.
- Keep executable examples in the documentation's shared example sources. Every example and applicable variant must run in release CI, including inline browser examples. A skipped, mocked or failing required example blocks release readiness.
