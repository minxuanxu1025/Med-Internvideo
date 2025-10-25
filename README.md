# Med-Internvideo

Repository for the InternVideo project adapted for medical CEUS data.

Contents
- model and training scripts
- data processing utilities
- visualization tools

Quick start
1. Create a Python environment and install dependencies (recommend conda)

2. Add dataset and model weights (not included in repo). See `weights/` and `data/`.

3. Run tests or training scripts, e.g.:

```bash
python my_model_0515.py  # example test runner in repo
```

Notes
- Large files (datasets, pretrained weights) are intentionally excluded via `.gitignore`.
- If you want to track model weight files in git, enable Git LFS and track `*.pth` or `*.pt`.

License
- Add your preferred license file (e.g. MIT) if you plan to open-source this repository.
