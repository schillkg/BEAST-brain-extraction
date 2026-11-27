# Animal and human brain extraction tool with BEAST

**B**rain **E**xtraction **A**cross **S**pecies and **T**ypes

Give BEAST a 3D animal or human MRI in NIfTI format and get a binary brain mask on the same voxel grid.

## Install and run

Check that you have Python 3.12 with `python3.12 --version`. On a Mac with Homebrew, install it with `brew install python@3.12` if needed. Then open a terminal in the folder containing your scan and run:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install https://github.com/schillkg/BEAST-brain-extraction/releases/download/v0.1.1/animal_brainmask-0.1.1-py3-none-any.whl
beast scan.nii.gz --output scan_brain_mask.nii.gz
```

Replace `scan.nii.gz` with your scan filename. Use a new filename for the mask. [Download the wheel](https://github.com/schillkg/BEAST-brain-extraction/releases/download/v0.1.1/animal_brainmask-0.1.1-py3-none-any.whl) · [Apptainer / Singularity SIF](container/README.md)

`.venv` keeps BEAST and its dependencies in a project folder. Use `source .venv/bin/activate` again when you open a new terminal in that folder. On Apple Silicon Macs, BEAST uses the CPU.

The wheel includes the model. Installation downloads PyTorch and the other dependencies. After installation, inference works offline. BEAST uses CUDA when available and otherwise uses the CPU. Add `--device cpu` to select the CPU explicitly or `--device cuda` to require an NVIDIA GPU.

## What goes in and comes out

- **Input** is one MRI volume in `.nii` or `.nii.gz` format with valid voxel spacing and spatial transforms. For a 4D scan, extract a representative 3D volume first.
- **Output** is a binary NIfTI mask with values 0 for background and 1 for brain, on the input scan's voxel grid. The input file stays in place.
- BEAST normalizes intensities, resamples the field of view internally, and maps the prediction back to the input scan. Preprocessing runs automatically.

Run `beast --help` for options. `abet`, `anybrainseg`, `sab`, `unistrip`, `animalbrainseg`, `animalbrainmask`, and `animal-brainmask` also invoke the same command.

## Model and evaluation

This release bundles the 256-voxel working-grid model. It achieved **mean Dice 0.9784 on 369 held-out internal MRI scans** screened for exact image overlap with training and validation. It is a research tool. Review the mask overlaid on the input MRI before using it in analysis.

This project uses nnU-Net and is distinct from the earlier [BEaST nonlocal segmentation tool](https://github.com/BIC-MNI/BEaST).
