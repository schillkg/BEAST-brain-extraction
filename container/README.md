# BEAST with Apptainer or Singularity

The recommended SIF uses nn-BEAST v0.2.0 (epoch 1,108). Check that `apptainer run --cleanenv "$SIF" --version` prints `nn-BEAST 0.2.0`. The SIF contains BEAST, the model, Python, and CUDA-enabled PyTorch. Use an x86-64 Linux machine. For GPU inference, the host NVIDIA driver must support CUDA 12.8.

## Run

From the folder containing your MRI, set `SIF` to your container file and run the following command.

```bash
SIF=path/to/animal-brainmask-0.2.0.sif
apptainer run --nv --cleanenv --bind "$PWD:/data" "$SIF" \
  /data/scan.nii.gz --mask /data/scan_brain_mask.nii.gz --device cuda
```

Add `--brain-extracted /data/scan_brain.nii.gz` to also write the brain-extracted MRI. The mask remains the default output. For CPU inference, omit `--nv` and use `--device cpu`. Use `singularity run` if your cluster provides Singularity. The output appears next to the scan.

## Get the SIF

Build the SIF from the [release wheel](https://github.com/schillkg/BEAST-brain-extraction/releases/download/v0.2.0/animal_brainmask-0.2.0-py3-none-any.whl) and the scripts in this directory. The build host needs internet access, Apptainer or Singularity, curl, and squashfs-tools. Run these commands from the repository directory.

```bash
base=https://github.com/schillkg/BEAST-brain-extraction/releases/download/v0.2.0
wheel=animal_brainmask-0.2.0-py3-none-any.whl
curl -fLO "$base/$wheel"
curl -fLsS "$base/SHA256SUMS" | grep -F "  $wheel" | sha256sum -c - &&
    bash container/build.sh "./$wheel" ./animal-brainmask-0.2.0.sif
apptainer run --cleanenv ./animal-brainmask-0.2.0.sif --version
```

Preprocessing is part of every inference run. The [preprocessing script](preprocess.py) is also available inside the container for inspecting the working grid.

```bash
apptainer exec --cleanenv --bind "$PWD:/data" "$SIF" \
  python /opt/animal-brainmask/preprocess.py /data/scan.nii.gz /data/working.nii.gz
```
