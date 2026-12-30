# Packaging

Each `litellm-*` folder here is one PyPI project. The `litellm` project itself is the repository root

| Project | Folder | Stock backend | Ships |
| --- | --- | --- | --- |
| `litellm` | repository root | `uv_build` | the SDK, the Python proxy, the CLI, and the dashboard |
| `litellm-core` | `litellm-core` | `uv_build` | the same `litellm/` package with no extras, CLI, or dashboard |
| `litellm-runtime` | `litellm-runtime` | Maturin | the native extension that both SDKs pin at their own version |
| `litellm-proxy` | `litellm-proxy` | Maturin | the `litellm-gateway` executable |

## Release contract

Releases are built by a release workflow that lives outside this repository. That workflow reads this checkout and decides what to run from what it finds

- On a commit where both SDKs pin `litellm-runtime`, it builds every project with `uv build`, from the repository root

  ```shell
  uv build --out-dir dist
  uv build litellm/packaging/litellm-core --out-dir dist
  uv build litellm/packaging/litellm-runtime --sdist --out-dir runtime-source
  uv build litellm/packaging/litellm-proxy --sdist --out-dir proxy-source
  ```

- The folder names and `uv build <folder>` are the whole contract. Renaming a folder, or making a project need any other command, breaks the next release and fails no test here
- `.github/workflows/test-distributions.yml` builds every project the same way, so it is the check that the contract still holds. When the commands have to change, change the release workflow first, then that workflow and this file in one PR
- A release line cut before this layout has no build backends in these folders. The release workflow builds it with `litellm/scripts/build_core_distribution.py --package <name> --sdist-only --out-dir <dir>`, which it finds by that exact path. On a branch that still has that script, never rename or move it and never change those flags. Under any other name a release builds no `litellm-core` and no `litellm-proxy` and still publishes `litellm`. A backport must keep whichever of the two layouts its branch already has

## Why every project has its own build backend

A stock backend cannot build these projects from their folders

- `litellm-core` ships the repository root's `litellm/`, `README.md`, and `LICENSE` under its own manifest, so its sources are not in its folder
- The Rust crates live in `litellm/rust` and compile in files from outside it. `model_prices_and_context_window.json` sits at the repository root because Python reads the same file, and the gateway also embeds `litellm/proxy/auth/public_key.pem` and the Anthropic tokenizer. Maturin packs only what Cargo knows about, so a stock source archive leaves those files out and does not compile

`build_sdist` in each folder's `build_backend.py` copies the sources into a temporary folder laid out like the archive, writes the manifest there with the stock backend, and lets the stock backend build it. A source archive never carries these backends, so a wheel builds from it with no repository and no litellm code

- `staging.py` holds the copy for `litellm-core` and `litellm-proxy`. It honors `.gitignore`, so a local secret or build output never reaches an archive
- A manifest must keep `build-backend = "build_backend"` directly above `backend-path = ["."]`. The copy replaces exactly those two lines and stops the build when it cannot find them
- `litellm-core` and `litellm-proxy` take their version from the root manifest when they are built, and `litellm-core` takes its `litellm-runtime` pin from it too. `litellm-runtime` uses the version in its own manifest
- The backends run `uv version`, so these projects build with `uv build`. A frontend without `uv` on `PATH` cannot build them from the checkout. It can still build a wheel from a source archive
- `uv` warns that `tool.uv.build-backend` is configured while another backend is named. That table is read by `uv_build` when it builds the staged copy
- The root `litellm` backend is `.github/packaging/build_backend.py`. It maps the CLI and dashboard to their installed locations and stamps the wheel release

Both SDK wheels and the runtime wheel carry their release in `_release.py` inside the import package. Set the release in the manifests before building the archives. Editing the version inside an unpacked core or runtime archive leaves the old release in `_release.py`, and the wheel built from it is refused or reports the wrong version. The core and runtime backends stage the release alongside their Python sources for both wheels and source archives. The full SDK adds it when mapping the wheel and writing RECORD. The source SDK declares `version = None` in the same module so editable installs use metadata. A missing module means the SDK is incomplete.

The crates would build with stock Maturin if everything they compile in lived under `litellm/rust`. That would remove the `litellm-proxy` and `litellm-runtime` backends, and it means changing where the cost map is read from

## Tests

`tests/base_sdk_tests/test_core_distribution.py` and `test_runtime_distribution.py` build these projects with `uv build` and check the archives. The tests that read built files run only in the `core-distribution` job, which supplies `CORE_DISTRIBUTION_DIR`
