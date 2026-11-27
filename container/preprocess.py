"""Save the inference preprocessing grid for inspection inside the container."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

import animal_brainmask
from animal_brainmask.animal_preprocess import prepare_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('working_image', type=Path, help='New working-grid .nii or .nii.gz')
    args = parser.parse_args()
    if args.working_image.exists() or args.working_image.is_symlink():
        parser.error('Choose a new working-grid image filename.')
    if not args.working_image.name.endswith(('.nii', '.nii.gz')):
        parser.error('Use a .nii or .nii.gz output.')
    config_path = Path(animal_brainmask.__file__).parent / 'model/config.json'
    data, _, mapping = prepare_image(args.image, json.loads(config_path.read_text()))
    scale = np.asarray(mapping['scale'])
    native_from_working = np.diag([*scale, 1.0])
    native_from_working[:3, 3] = mapping['offset']
    affine = np.asarray(mapping['original_affine']) @ native_from_working
    working = nib.Nifti1Image(data, affine)
    working.header.set_xyzt_units(nib.load(args.image).header.get_xyzt_units()[0])
    with args.working_image.open('xb') as stream:
        payload = working.to_bytes()
        if args.working_image.name.endswith('.gz'):
            import gzip
            with gzip.GzipFile(fileobj=stream, mode='wb') as compressed:
                compressed.write(payload)
        else:
            stream.write(payload)


if __name__ == '__main__':
    main()
