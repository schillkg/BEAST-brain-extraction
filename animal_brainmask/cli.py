"""Command-line brain masking on the input MRI grid."""
import argparse
import json
from pathlib import Path

from .inference import configure, predict_image


def main():
    parser = argparse.ArgumentParser(
        description='Create a binary brain mask from one animal MRI. The mask uses the input voxel grid.')
    parser.add_argument('image', type=Path, help='3D MRI in .nii or .nii.gz format')
    parser.add_argument('-o', '--output', type=Path, required=True, help='New .nii or .nii.gz mask path')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto',
                        help='Compute device. Auto uses CUDA when available, otherwise CPU.')
    parser.add_argument('--threads', type=int, default=4, help='CPU thread count (default 4)')
    args = parser.parse_args()
    if not args.image.is_file() or not args.image.name.endswith(('.nii', '.nii.gz')):
        parser.error('Provide an existing .nii or .nii.gz MRI.')
    if args.output.exists() or args.output.is_symlink() or not args.output.name.endswith(('.nii', '.nii.gz')):
        parser.error('Output must be a new .nii or .nii.gz file.')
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
        result = predict_image(args.image, args.output, model_dir, config, device=device)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')
    print(f'Mask written to {args.output}')
    for warning in result['warnings']:
        print(f'Input geometry or intensity warning: {warning}')
