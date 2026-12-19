#!/usr/bin/env bash
set -euo pipefail

# Optional metadata refresh
# python paper-figure-scripts/generate-tags-csv.py data

# 1) Build the complete dataset (synthetic inputs + real_xray fields)
python preprocess.py

# 2) Create patched datasets:
#    - real-only: ...-real
#    - mixed counterpart written automatically by patch_dataset as ...-real_mixed
python paper-figure-scripts/patch_dataset.py \
	output/preprocess/GAN-dataset-complete-clipped-shifted \
	output/preprocess/GAN-dataset-complete-clipped-shifted-real

# 3) Reproduce the historical internal division, apply the LIDC-IDRI revision,
#    and preserve the versioned X2CT lists as fixed inputs.
python paper-figure-scripts/split_samples.py generate \
	--real-root output/preprocess/GAN-dataset-complete-clipped-shifted-real \
	--derived-root output/preprocess/GAN-dataset-complete-clipped-shifted \
	--x2ct-reference-dir splits \
	--output-dir splits \
	--report reports/lidc-split-audit.md \
	--conflicts reports/lidc-split-conflicts.json

# Optional previews/figures
# python paper-figure-scripts/preview-processed-dataset.py \
#     output/preprocess/GAN-dataset-complete-clipped-shifted \
#     output/preview/data/GAN-dataset-complete-clipped-shifted
#
# python paper-figure-scripts/preview-processed-dataset.py \
#     output/preprocess/GAN-dataset-complete-clipped-shifted-real \
#     output/preview/data/GAN-dataset-complete-clipped-shifted-real
#
# python paper-figure-scripts/generate-drr-processing-figures.py \
#     data output/processing-examples --full-unordered-samples
