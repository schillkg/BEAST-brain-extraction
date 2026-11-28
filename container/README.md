# BEAST with Apptainer or Singularity

The SIF contains BEAST, the model, Python, and CUDA-enabled PyTorch. Use an x86-64 Linux machine. For GPU inference, the host NVIDIA driver must support CUDA 12.8.

## Run

From the folder containing your MRI, set `SIF` to your container file and run:

```bash
SIF=path/to/animal-brainmask-0.1.2.sif
apptainer run --nv --cleanenv --bind "$PWD:/data" "$SIF" \
  /data/scan.nii.gz --mask /data/scan_brain_mask.nii.gz --device cuda
```

Add `--brain-extracted /data/scan_brain.nii.gz` to also write the brain-extracted MRI. The mask remains the default output. For CPU inference, omit `--nv` and use `--device cpu`. Use `singularity run` if your cluster provides Singularity. The output appears next to the scan.

## Get the SIF

Public hosting for the prebuilt SIF is pending. You can build it with the [release wheel](https://github.com/schillkg/BEAST-brain-extraction/releases/download/v0.1.2/animal_brainmask-0.1.2-py3-none-any.whl) and the scripts in this directory. The build host needs internet access, Apptainer or Singularity, curl, and squashfs-tools. From the repository directory:

```bash
bash container/build.sh ./animal_brainmask-0.1.2-py3-none-any.whl ./beast.sif
```

Preprocessing is part of every inference run. The [preprocessing script](preprocess.py) is also available inside the container for inspecting the working grid:

```bash
apptainer exec --cleanenv --bind "$PWD:/data" "$SIF" \
  python /opt/animal-brainmask/preprocess.py /data/scan.nii.gz /data/working.nii.gz
```
