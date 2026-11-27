# BEAST with Apptainer or Singularity

The SIF contains BEAST, the model, Python, and CUDA-enabled PyTorch. Use an x86-64 Linux machine. For GPU inference, the host NVIDIA driver must support CUDA 12.8.

## Run

Once you have a SIF, put it in the same folder as the MRI and run:

```bash
apptainer run --nv --cleanenv --bind "$PWD:/data" beast.sif \
  /data/scan.nii.gz --output /data/scan_brain_mask.nii.gz --device cuda
```

For CPU inference, omit `--nv` and use `--device cpu`. The output appears next to the scan.

## Get the SIF

Public hosting for the prebuilt SIF is pending. You can build it with the [release wheel](https://github.com/schillkg/BEAST-brain-extraction/releases/download/v0.1.1/animal_brainmask-0.1.1-py3-none-any.whl) and the scripts in this directory. The build host needs internet access, Apptainer or Singularity, curl, and squashfs-tools. From the repository directory:

```bash
bash container/build.sh ./animal_brainmask-0.1.1-py3-none-any.whl ./beast.sif
```

Preprocessing is part of every inference run. The [preprocessing script](preprocess.py) is also available inside the container for inspecting the working grid:

```bash
apptainer exec --cleanenv --bind "$PWD:/data" beast.sif \
  python /opt/animal-brainmask/preprocess.py /data/scan.nii.gz /data/working.nii.gz
```
