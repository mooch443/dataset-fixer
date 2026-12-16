# Maintaining fixer.potoo.dev

This is a static [Astro Starlight](https://starlight.astro.build/) site using [Terminal](https://starlight-themes.netlify.app/terminal/). Run commands from the repository root in a Git checkout with the release tags. Use Python 3.12, Node.js 24, pnpm 11.25.0 and Make. The first build installs the locked JS dependencies and downloads the pinned Pyodide distribution and wheels, verifying their SHA-256 digests. Later builds reuse those files.

| Command | Result |
| --- | --- |
| `make docs-dev` | Live preview. Edit MDX, components and examples in place. Restart after changing Python API definitions or tags. |
| `make docs` | Build and check internal links. The entire website is in `build/fixer.potoo.dev/`. |
| `make docs-check` | Build, check signatures and links, run Chrome, then train and verify every native example. |

The build uses the repository test interpreter when available and otherwise `python3`. Pass `PYTHON=python` to Make to use an active virtual environment. For a build alone the Python standard library is enough. Full verification requires Google Chrome and the native dependencies. Install them in a dedicated environment with `python -m pip install -e '.[test,id]' -r docs/requirements.txt`. See the [CI configuration](../.github/workflows/docs.yml) for Linux CPU wheels.

## Edit content

- Edit the [Markdown pages](src/content/docs) and navigation in [astro.config.mjs](astro.config.mjs). Organize by operation. Never create pages solely for different model families or tasks.
- Every example must work for every applicable model family and task. Show identical code once. Add inline Starlight tabs only when code, configuration, input requirements or interpretation differ. Use `syncKey="model"` for YOLO, RF-DETR, nnU-Net and Identification. Use `syncKey="task"` independently for Detection, Instance segmentation, Semantic segmentation, Pose, POLO and Identification. Include only relevant choices and avoid nested tabs.
- Keep one executable Python source under [examples](examples). Embed with `<Example name="data/open" live />` for browser support or `<Example name="models/config" />` for local execution. The README quickstart mirrors the tested opening example and is checked for drift. The opening example's `open.txt` captures the real terminal output for display before the first run. Both Chrome and Python check it.
- Add every example to [data checks](check_data.py) or [model checks](check_models.py). Include all applicable variants in release CI. Browser examples must also have expected output in [the Chrome check](scripts/check_browser.mjs). No required example may be skipped or mocked. Use isolated temporary data and offline experiment tracking.
- Edit Python docstrings for API changes. [generate_api.py](generate_api.py) reads exported names, aliases, fields, signatures and docstrings. The generated reference and sidebar are disposable. [check_api.py](check_api.py) independently imports the public surface to catch drift.
- To refresh data figures, run `python docs/check_data.py --figures`. Add `--refresh-data /tmp/sawit` only to rebuild the licensed [sample](public/data/animals.zip) from the pinned upstream files. Inspect refreshed figures at desktop and mobile sizes in light and dark themes. Keep image attribution, `SOURCE.json` and [license](public/data/SAWIT-LICENSE.txt) intact.

## Release verification

The [Documentation workflow](../.github/workflows/docs.yml) checks every push to main and release tags matching `v*`. An ancestry check rejects revisions outside main. Manual runs accept a tag or commit via `revision`. The workflow installs that checkout, derives the API and browser package from it, and runs the current documentation tests against it. For the initial retrospective run, use `gh workflow run docs.yml --ref main -f revision=v1.0`. The framework test workflow stays manual.

[check_examples.py](check_examples.py) matches the training list to the framework's selection logic. Each native run uses new deterministic data and trains briefly on CPU. Keep its checkpoint for subsequent prediction, comparison, calibration and plotting. Each process runs in its own directory. W&B runs offline. A failure blocks release readiness. Wait for a green main run before tagging future releases and verify the tag run before uploading. The inaugural `v1.0` predates this workflow.

To reproduce one training case use `python docs/check_models.py --family rfdetr --task pose`. Add `--figures docs/public/figures/models` to refresh its published image. The POLO case fetches a pinned [POLO fork](https://github.com/gigumay/POLO/tree/b2f995e1d15edcf30b546fd45e8d25d159d633e2) into temporary storage or accepts `--polo-source` pointing to that clean revision. The standard Ultralytics package lacks its trainer. POLO trains from exported YAML with class radii and uses dataset-fixer for prediction and comparison. Its isolated worker loads only its newly generated checkpoint.

Build from committed framework sources. The site uses the nearest release tag when `src/` and `pyproject.toml` match it. Otherwise the install command pins the exact commit. To build for a historical checkout, set `DATASET_FIXER_SRC` to that checkout's absolute `src` directory. For local native verification, also install that checkout's extras in the test environment.

## Publish to Netcup

1. Create `fixer.potoo.dev` in the hosting panel and give it a dedicated [document root](https://www.netcup.com/en/helpcenter/documentation/web-hosting/hosting-settings), for example `/fixer.potoo.dev` relative to the webhosting account. On a self-managed server the equivalent is `/var/www/fixer.potoo.dev`. Keep other domains in separate folders.
2. In the authoritative DNS for `potoo.dev` check that `fixer` resolves to the hosting service. Set its A record to the web server IPv4 address and add AAAA only for a configured IPv6 address. Use the hosting provider's target if it specifies a CNAME instead. Check existing wildcard records first.
3. After DNS resolves, issue a [Let’s Encrypt certificate](https://www.netcup.com/en/helpcenter/documentation/web-hosting/enabling-ssl-tls) for the subdomain, then redirect HTTP to HTTPS. Use `index.html` for directory requests. Serve `.wasm` as `application/wasm` and `.mjs` and `.js` as `text/javascript`. If Apache needs overrides and permits them, use `AddType application/wasm .wasm` and `AddType text/javascript .mjs .js` in the site's `.htaccess`. Ensure `.whl`, `.zip` and Pagefind files are downloadable as static assets.
4. After verification, upload the folder. For a server with a writable `/var/www/` use the command below.

```sh
scp -r build/fixer.potoo.dev user@server:/var/www/
```

On Netcup Webhosting use [Web Hosting Access](https://www.netcup.com/en/helpcenter/documentation/web-hosting/interface) for the SSH/SFTP username and server address. If the account root contains `fixer.potoo.dev`, use `scp -r build/fixer.potoo.dev user@server:/` with that account, or copy the folder over SFTP. Check the resulting document root contains `index.html` directly. The [Passenger Python module](https://www.netcup.com/de/helpcenter/dokumentation/webhosting/python) can stay disabled. Chrome loads Python from the site only when someone presses Run.

For updates, rebuild and copy again. SCP overwrites files but leaves obsolete files in place. For a clean switch upload to a fresh sibling directory, check it, then change the subdomain's document root and retain the previous folder for rollback. Never upload the checkout, training runs or credentials. Verify the home page, a deep API link, search and an inline example over HTTPS. The workflow performs verification only and has no hosting credentials.
