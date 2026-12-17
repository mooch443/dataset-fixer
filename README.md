# dataset-fixer

[![Documentation](https://github.com/mooch443/dataset-fixer/actions/workflows/docs.yml/badge.svg)](https://github.com/mooch443/dataset-fixer/actions/workflows/docs.yml)
[![CI](https://github.com/mooch443/dataset-fixer/actions/workflows/ci.yml/badge.svg)](https://github.com/mooch443/dataset-fixer/actions/workflows/ci.yml)
[![License: AGPL-3.0-only](https://img.shields.io/badge/License-AGPL--3.0--only-blue.svg)](#license)

> **AI-generation disclosure:** This project is largely AI-generated. Its
> architecture, implementation, tests, and documentation were produced with
> substantial assistance from OpenAI's Codex under human direction and review.
> Users should independently validate behavior for their datasets and research
> workflows.

`dataset-fixer` validates computer vision datasets, prepares reproducible training splits and compares model predictions. Work with boxes, polygons, masks, keypoints, point labels and individual identities.

## Quickstart

With Git and Python 3.11 or newer installed, run

```bash
pip install git+https://github.com/mooch443/dataset-fixer.git@v1.2
```

[Download the 12-image SAWIT sample](docs/public/data/animals.zip) and extract it beside your script. You should have `animals/data.yaml`.

```python
from pprint import pprint

from dataset_fixer import Dataset

dataset = Dataset.open("animals")
print(dataset.task.value)
pprint(dataset.classes, width=1)
print(dataset.splits)
dataset.report(destination="overview.png")
```

Opening validates the labels immediately. Expect detection data with three classes (frog, lizard and bird) and one training split. [Split related frames together](docs/examples/data/split.py), [preview an export](docs/examples/data/dry_run.py) or [save a derivative](docs/examples/data/export.py). Planning operations leave your originals in place.

## Documentation

[Get started](https://fixer.potoo.dev/start/) · [Search the API](https://fixer.potoo.dev/api/) · [Build and update the website](docs/README.md)

For coding agents, use the [Markdown index](https://fixer.potoo.dev/llms.txt) to find a guide or API entry, or download the [full documentation](https://fixer.potoo.dev/llms-full.txt). See [AGENTS.md](AGENTS.md) for working in this repository.

- [Load and validate data](https://fixer.potoo.dev/loading/open/)
- [Explore, split and transform datasets](https://fixer.potoo.dev/exploration/inspect/)
- [Train a model](https://fixer.potoo.dev/training/train/) or [fine-tune an existing one](https://fixer.potoo.dev/training/train/#fine-tune-an-existing-model)
- [Predict and compare](https://fixer.potoo.dev/inference/predict/)
- [Plot labels and results](https://fixer.potoo.dev/plotting/datasets/)
- [Track experiments with W&B and back up models to Drive](https://fixer.potoo.dev/integrations/wandb/)

Browse the [executable examples](docs/examples), [generate labeled clips](https://fixer.potoo.dev/loading/synthetic/) or [match animals against a gallery](https://fixer.potoo.dev/api/model/#enroll).

## License

dataset-fixer · Copyright (c) 2026 Tristan Walter

dataset-fixer is licensed under [AGPL-3.0-only](LICENSE) with [additional terms under section 7](ADDITIONAL-TERMS.txt).

The [SAWIT sample](docs/public/data/SAWIT-LICENSE.txt) has its own MIT license.

## Build the documentation

Use Python 3.12, Node.js 24, pnpm 11.25.0 and Make. From the repository root in a clone with release tags, set up a dedicated build environment once.

```bash
python3.12 -m venv ~/.venvs/dataset-fixer-docs
source ~/.venvs/dataset-fixer-docs/bin/activate
python -m pip install --editable '.[test,id]' -r docs/requirements.txt
export PYTHON=python
make docs
```

Use `make docs-dev` for live editing. Before publishing, run `make docs-check` in place of `make docs` to build the site and verify the API and interactive examples in Google Chrome. Both production commands train small models and regenerate the figures.

Upload the static folder with `scp -r build/fixer.potoo.dev user@server:/var/www/`. Replace the SSH destination with your own. See [hosting and updates](docs/README.md#publish-to-netcup) for DNS, HTTPS and WebAssembly settings.
