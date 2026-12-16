# dataset-fixer

[![Documentation](https://github.com/mooch443/dataset-fixer/actions/workflows/docs.yml/badge.svg)](https://github.com/mooch443/dataset-fixer/actions/workflows/docs.yml)
[![CI](https://github.com/mooch443/dataset-fixer/actions/workflows/ci.yml/badge.svg)](https://github.com/mooch443/dataset-fixer/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **AI-generation disclosure:** This project is largely AI-generated. Its
> architecture, implementation, tests, and documentation were produced with
> substantial assistance from OpenAI's Codex under human direction and review.
> Users should independently validate behavior for their datasets and research
> workflows.

`dataset-fixer` validates computer vision datasets, prepares reproducible training splits and compares model predictions. Work with boxes, polygons, masks, keypoints, point labels and individual identities.

## Quickstart

Install [v1.0](https://github.com/mooch443/dataset-fixer/tree/v1.0) with Git and Python 3.11 or newer.

```bash
pip install git+https://github.com/mooch443/dataset-fixer.git@v1.0
```

[Download the 12-image SAWIT sample](docs/public/data/animals.zip) and extract it beside your script. You should have `animals/data.yaml`.

```python
from dataset_fixer import Dataset

dataset = Dataset.open("animals", workers=1, progress=False)
print(dataset.task.value)
print(dataset.classes)
print(dataset.splits)
```

Opening validates the labels immediately. Expect detection data with three classes (frog, lizard and bird) and one training split. [Split related frames together](docs/examples/data/split.py), [preview an export](docs/examples/data/dry_run.py) or [save a derivative](docs/examples/data/export.py). Planning operations leave your originals in place.

## Documentation

[Get started](https://fixer.potoo.dev/start/) · [Search the API](https://fixer.potoo.dev/api/) · [Build and update the website](docs/README.md)

- [Load and validate data](https://fixer.potoo.dev/loading/open/)
- [Explore, split and transform datasets](https://fixer.potoo.dev/exploration/inspect/)
- [Train a model](https://fixer.potoo.dev/training/train/)
- [Predict and compare](https://fixer.potoo.dev/inference/predict/)
- [Plot labels and results](https://fixer.potoo.dev/plotting/datasets/)

Browse the [executable examples](docs/examples), [synthetic data notes](docs/synthetic.md) and [identification notes](docs/identification.md) in this repository.

[MIT license](LICENSE) · [SAWIT image credits and license](docs/public/data/SAWIT-LICENSE.txt)
