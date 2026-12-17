# Agent guide — Better Brush

Better Brush is a free, source-available desktop app for AI rotoscoping: a
PySide6 GUI over SAM 2 / EfficientTAM, with thin Adobe (CEP) and EffectCraft
panels that drive the same local engine. Everything runs locally.

**This repository is public** (`https://github.com/SnegOwo/Better-Brush`,
license FSL-1.1-MIT). Read the rules below before committing anything.

## Public-repo hygiene (non-negotiable)

- **Never commit secrets or credentials**: API tokens, Hugging Face tokens
  (`HF_TOKEN`), `.env` files, signed URLs, SSH keys, cookies.
- **Never commit weights, footage or build output**: `checkpoints/`,
  `For-Agent/` (bundled ffmpeg binaries), `dist/`, `dist-final/`, `build/`,
  `BetterbrushDist*/`, `*.exe`, `*.zip`, `clip*/`, `trailer*/`, `exports/`,
  `logs/`, `*.mp4`, `*.mov` and other media. The app writes exports to
  `src/exports/` when run from the repo root — it is local media, not source.
- **Never use `git add -f` / `git add -A` on ignored paths.** `.gitignore`
  already covers the items above, private maintainer notes, local AI-tool
  state and virtualenvs. Ignored means "stays on this machine", not
  "force-add if useful".
- **No machine-specific details in tracked files**: absolute paths such as
  `C:\Users\<name>\...`, local usernames, temp paths, personal notes, or
  anything copied from git-ignored maintainer files.
- Before committing: review `git status` and `git diff --cached --stat`, keep
  the change focused, and leave unrelated dirty files alone.
- Do not commit, push, rewrite history or switch branches unless asked. The
  maintenance branch in use is `feat/auto-roto-text-prompts`; `master` is the
  released line, so don't touch it without explicit approval. Nothing is
  pushed automatically.

## Environment

- Windows with PowerShell 5.1 (`&&` is unavailable; use `;` or separate
  commands). Python 3.11+ (CI/dev machine commonly 3.14); run everything with
  the project interpreter from the repo root.
- The app launches with `python src/main.py` (entry point `src/main.py` →
  `src.core.app:run`). `python -m src.main` also works.
- GPU features use CUDA; unit tests never require a GPU or network.

## Common commands

```powershell
python -m pytest -q                 # full suite, ~47 test files, no GPU/network
python -m ruff check src tests      # lint; src/vendor is excluded by pyproject
```

- Pytest quirk: on interpreter exit, mediapipe's `FaceDetector` /
  `FaceLandmarker` destructors may print a traceback to stderr after the
  summary. That is noise; judge the run by `python -m pytest` exit code and
  the pass/skip summary, not stderr.
- Qt tests run offscreen (`QT_QPA_PLATFORM=offscreen`); on a real Windows
  desktop, offscreen rendering can draw text as missing glyphs.
- Packaging (Windows):

```powershell
python -m PyInstaller --clean --noconfirm better_brush.spec
powershell -ExecutionPolicy Bypass -File tools\build_release.ps1
```

  `tools\build_release.ps1` runs PyInstaller (unless `-SkipBuild`), assembles
  `dist-final\BetterBrush-<version>-Windows\`, zips it with 7-Zip and compiles
  the Inno Setup installer via `tools\release\betterbrush-setup.iss` (pass
  `-ISCC <path>` if ISCC isn't found). All output is git-ignored. The script
  excludes `__pycache__` and `exports` when copying `src` — keep that, or
  local media ends up in the release.
  The spec bundles PyTorch/CUDA, PySide6, SAM 2, OpenCV, ffmpeg and the LaMa
  and face-landmarker models (`_internal\checkpoints` is relocated to
  `checkpoints\` next to the exe at assemble time).

## Repository map

| Path | What lives there |
| --- | --- |
| `src/main.py`, `src/core/` | Entry point, app bootstrap, constants/paths (`constants.py`: `APP_VERSION`, `CHECKPOINTS_DIR`, `EXPORTS_DIR`), project/config persistence |
| `src/ui/` | PySide6 desktop UI. `main_window.py` is the orchestrator; dialogs/components in `src/ui/components/` (e.g. `tutorial_dialog.py`, `welcome_dialog.py`); theme tokens in `src/ui/theme.py` |
| `src/hardware/` | GPU/CPU detection and model recommendations (`profiler.py` holds recommendation policies and warnings) |
| `src/models/` | Model management: `sam2_manager.py` (SAM 2 / EfficientTAM), `checkpoint_manager.py`, `sam2_compat.py`, `matting.py` (MatAnyone), `sam3_adapter.py` (optional SAM 3.1) |
| `src/processing/` | Workers and pipeline steps: inference workers, post-processing, mask refinement, subtitle/logo cleanup, matte QC |
| `src/export/` | Frame/video export and encoding helpers |
| `src/engine/` | Headless engine + local server used by the Adobe/EffectCraft panels |
| `src/vendor/` | Vendored model code: `efficienttam`, `matanyone`, `matanyone2`, `minimax`; edits here are rare |
| `after-effects/`, `premiere-pro/` | CEP panel folders (`CSXS/manifest.xml`, `index.html`, `js/panel.js`, `js/host.jsx`, `install.ps1`). Folder shape matters: CEP only scans `CSXS/manifest.xml` |
| `extensions/effectcraft/` | EffectCraft panel, Python bridge, and packaging scripts (`scripts/make_dist.ps1`) |
| `tools/` | Maintainer scripts; `tools/release/` holds release launchers and the Inno Setup `.iss`; `tools/build_release.ps1` builds the zip + installer |
| `tests/` | Pytest suite (synthetic frames, fake NVML, `tmp_path` persistence, offscreen Qt); includes `tests/test_panel_layout.py` guarding panel folder shape |
| `docs/` | User docs, `DEVELOPER-GUIDE.md` (architecture, threading rules, model policy, packaging details), `EFFECTCRAFT.md` |
| `assets/`, `docs-site/`, `website/` | Icons/logo, static documentation site |
| `better_brush.spec` | PyInstaller onedir bundle definition (Prune rules for dev-only payloads live here) |

## Working rules

- Read the surrounding code and `docs/DEVELOPER-GUIDE.md` before changing
  processing, export, threading or packaging behavior. Match local style.
- Make the smallest complete change: fix the root cause once in shared code
  and update every caller/test it touches. Avoid new dependencies, options or
  wrappers unless asked.
- Keep UI thread-safe: workers report back with Qt signals; never touch
  widgets from non-UI threads. Don't share readers/managers across workers.
- Model weights are downloaded at runtime into `checkpoints/` (git-ignored).
  `checkpoint_manager.py` / `constants.py` resolve paths; frozen builds use
  `checkpoints\` next to `BetterBrush.exe`. SAM 3.1 is optional and gated
  (`sam3` package + checkpoint, high VRAM) — don't assume it is available, and
  don't claim a fix was verified on hardware that wasn't tested.
- Update `CHANGELOG.md` under `[Unreleased]` for user-visible changes, and bump
  versions in `src/core/constants.py`, `better_brush.spec` and
  `tools/release/betterbrush-setup.iss` together when a release is asked for
  (the build script reads `APP_VERSION` from `constants.py`).
- After any code change, run the real checks: `python -m pytest -q` and
  `python -m ruff check src tests`. For adaptive behavior, run the real app
  or the relevant script and report actual output; say what was assumed.
- Don't commit generated artifacts, local test exports, logs, or the
  git-ignored private maintainer notes.
