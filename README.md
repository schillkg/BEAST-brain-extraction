# Animal and human brain extraction tool with BEAST

**B**rain **E**xtraction **A**cross **S**pecies and **T**ypes

Give BEAST a 3D animal or human MRI in NIfTI format and get a binary brain mask on the same voxel grid.

The recommended [v0.2.0 release](https://github.com/schillkg/BEAST-brain-extraction/releases/tag/v0.2.0) includes the frozen nn-BEAST model from epoch 1,108. This checkpoint supersedes v0.2.1 following paired visual review. The installation command below selects v0.2.0 explicitly, including on systems with v0.2.1 installed. Run `beast --version` to confirm `nn-BEAST 0.2.0`.

## Install and run

Check that you have Python 3.12 with `python3.12 --version`. On a Mac with Homebrew, install it with `brew install python@3.12` if needed. Then open a terminal in the folder containing your scan and run these commands.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install https://github.com/schillkg/BEAST-brain-extraction/releases/download/v0.2.0/animal_brainmask-0.2.0-py3-none-any.whl
beast scan.nii.gz --mask scan_brain_mask.nii.gz
```

Replace `scan.nii.gz` with your scan filename. Use a new filename for the mask. [Download the wheel](https://github.com/schillkg/BEAST-brain-extraction/releases/download/v0.2.0/animal_brainmask-0.2.0-py3-none-any.whl) · [Apptainer / Singularity SIF](container/README.md)

`.venv` keeps BEAST and its dependencies in a project folder. Use `source .venv/bin/activate` again when you open a new terminal in that folder. On Apple Silicon Macs, BEAST uses the CPU.

The wheel includes the model. Installation downloads PyTorch and the other dependencies. After installation, inference works offline. BEAST uses CUDA when available and otherwise uses the CPU. Add `--device cpu` to select the CPU explicitly or `--device cuda` to require an NVIDIA GPU.

## Save the brain-extracted image too

Add `--brain-extracted` to save the MRI with its original intensities inside the mask and zeros outside. Both files use the input voxel grid.

```bash
beast scan.nii.gz --mask scan_mask.nii.gz --brain-extracted scan_brain.nii.gz
```

The default output is the binary mask. `--output` and `-o` are also accepted for the mask path.

## Run with Apptainer

From the folder containing your scan, set `SIF` to your container file.

```bash
SIF=path/to/animal-brainmask-0.2.0.sif
apptainer run --nv --cleanenv --bind "$PWD:/data" "$SIF" \
  /data/scan.nii.gz --mask /data/scan_brain_mask.nii.gz --device cuda
```

To also save the brain-extracted MRI, append `--brain-extracted /data/scan_brain.nii.gz`. For CPU, omit `--nv` and use `--device cpu`. [Container instructions](container/README.md)

## What goes in and comes out

- **Input** is one MRI volume in `.nii` or `.nii.gz` format. Use a 3D acquisition or an ordered stack of spatial slices. A single slice is unsupported. For a 4D scan, extract a representative 3D volume first.
- **Output** is a binary NIfTI mask with values 0 for background and 1 for brain, on the input scan's voxel grid. The input file stays in place.
- BEAST normalizes intensities, resamples the field of view internally, and maps the prediction back to the input scan. Preprocessing runs automatically. Relative voxel sizes guide resizing. The model uses voxel indices if those sizes are unusable or would flatten the volume. Shear or disagreement between spacing fields alone does not prevent inference. The output retains the original spatial header.

Run `beast --help` for options. `abet`, `anybrainseg`, `sab`, `unistrip`, `animalbrainseg`, `animalbrainmask`, and `animal-brainmask` also invoke the same command.
