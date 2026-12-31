# Contributing to CreatorOS

Thank you for your interest in contributing to **CreatorOS**! Whether you're fixing a bug, adding a new scene template, tuning Apple Silicon performance, or improving documentation, contributions are welcome.

## Development Setup

1. Fork the repository and create a branch from `main`:
   ```bash
   git clone https://github.com/<your-username>/CreatorOS.git
   cd CreatorOS
   git checkout -b feat/your-feature-name
   ```
2. Follow the setup steps in [README.md](README.md) (`./setup.sh` or manual `uv` venv setup).
3. Verify your environment and model licenses:
   ```bash
   .venv-core/bin/python -m creatoros.check_models
   ```

## Contribution Guidelines

- **Respect the 16 GB fanless Mac budget:** Any new model or pipeline stage should avoid keeping multiple heavy models in unified memory at once. Document approximate RAM usage and runtime if you add a model or engine.
- **Commercial vs. Non-Commercial license tagging:** If you add or reference a new AI model, register its license accurately in `creatoros/config.py` and update `creatoros/THIRD_PARTY_NOTICES.md`. Never mark a non-commercial model as commercial safe.
- **Zero-cloud default:** Local Studio and Levels `0`, `1`, `3`, `4`, and `2.5D` must continue working without paid APIs or cloud accounts.
- **No secrets or large artifacts:** Never commit API keys, Kaggle tokens, model weights, `.mp4`/`.wav`/`.mp3` renders, or `.venv-*` directories.
- **Keep changes focused:** One feature or fix per pull request makes review fast and easy.

## Ideas for Good First Contributions

- Additional smartphone UI templates in `creatoros/ui_scenes.py`
- New synthesized SFX presets in `creatoros/fx_overlays.py` or `creatoros/audio_fx.py`
- Example `project.json` storyboards under `projects/`
- Linux / Intel / CUDA compatibility notes and setup testing
- Additional automated checks or unit tests for `qa.py`, `director.py`, and manifest parsing

## Submitting a Pull Request

Before opening a PR, run the lightweight local checks:

```bash
python3 -m compileall -q creatoros
bash -n setup.sh
```

Then open a Pull Request and fill out the checklist in the PR template. For larger features or architectural changes, please open an issue first to discuss the approach.

## Code of Conduct

Please note that this project follows our [Code of Conduct](CODE_OF_CONDUCT.md). By participating, you are expected to uphold it.
