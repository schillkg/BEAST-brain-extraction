"""Command-line brain masking on the input MRI grid."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path

from .inference import configure, predict_image


def main():
    parser = argparse.ArgumentParser(
        description='Create a binary brain mask from a 3D MRI, with an optional brain-extracted image.')
    parser.add_argument('--version', action='version',
                        version='nn-BEAST ' + version('animal-brainmask'))
    parser.add_argument('image', type=Path, help='3D MRI in .nii or .nii.gz format')
    parser.add_argument('--mask', '-o', '--output', type=Path, required=True, metavar='PATH',
                        help='New .nii or .nii.gz mask file (-o and --output also work)')
    parser.add_argument('--brain-extracted', type=Path, metavar='PATH',
                        help='Also save the MRI with voxels outside the mask set to zero')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto',
                        help='Compute device. Auto uses CUDA when available, otherwise CPU.')
    parser.add_argument('--threads', type=int, default=4, help='CPU thread count (default 4)')
    args = parser.parse_args()
    if not args.image.is_file() or not args.image.name.endswith(('.nii', '.nii.gz')):
        parser.error('Provide an existing .nii or .nii.gz MRI.')
    for option, path in (('--mask', args.mask), ('--brain-extracted', args.brain_extracted)):
        if path is not None and (path.exists() or path.is_symlink()
                                 or not path.name.endswith(('.nii', '.nii.gz'))):
            parser.error(f'{option} must name a new .nii or .nii.gz file.')
    if args.brain_extracted is not None and args.mask.resolve() == args.brain_extracted.resolve():
        parser.error('--mask and --brain-extracted must use different filenames.')
    if args.threads < 1:
        parser.error('--threads must be at least 1.')

    model_dir = Path(__file__).parent / 'model'
    config = json.loads((model_dir / 'config.json').read_text())
    config['cpu_threads'] = args.threads
    configure(model_dir, config)
    import torch

    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable in this Python environment. Use --device cpu.')
    try:
        result = predict_image(args.image, args.mask, model_dir, config, device=device)
        print(f'Mask written to {args.mask}', flush=True)
        if args.brain_extracted is not None:
            from .animal_preprocess import save_brain_extracted

            save_brain_extracted(args.image, args.mask, args.brain_extracted)
            print(f'Brain-extracted image written to {args.brain_extracted}')
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')
    for warning in result['warnings']:
        print(f'Input geometry or intensity warning: {warning}')
