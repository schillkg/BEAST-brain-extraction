"""Run the frozen nnU-Net model on a native-grid MRI."""
import os
import time


def configure(output, config, cache=None):
    # Must precede nnU-Net and numerical-library imports, including in spawned workers.
    cache = cache or output
    os.environ.update(nnUNet_raw=str(cache / 'raw'),
                      nnUNet_preprocessed=str(cache / 'preprocessed'),
                      nnUNet_results=str(output / 'results'), nnUNet_compile='false',
                      nnUNet_wandb_enabled='0', nnUNet_def_n_proc=str(config['preprocess_workers']),
                      nnUNet_n_proc_DA=str(config['augmentation_workers']),
                      OMP_NUM_THREADS=str(config['cpu_threads']),
                      MKL_NUM_THREADS=str(config['cpu_threads']),
                      OPENBLAS_NUM_THREADS=str(config['cpu_threads']))


def model_folder(output, config):
    return output / 'results' / config['dataset_name'] / (
        'nnUNetTrainer__' + config['plans_name'] + '__3d_fullres')


def predictor(output, config, device):
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    torch.set_num_threads(config['cpu_threads'])
    model = nnUNetPredictor(device=torch.device(device), use_mirroring=False,
                           perform_everything_on_device=device == 'cuda', allow_tqdm=False)
    model.initialize_from_trained_model_folder(str(model_folder(output, config)), (0,),
                    checkpoint_name=config.get('inference_checkpoint', 'checkpoint_final.pth'))
    return model


def predict_image(image, destination, output, config, model=None, device='cpu'):
    from .animal_preprocess import prepare_image, save_native_mask
    started = time.monotonic()
    includes_model_loading = model is None
    model = model or predictor(output, config, device)
    data, _, mapping = prepare_image(image, config)
    _, probability = model.predict_single_npy_array(
        data.transpose(2, 1, 0)[None], {'spacing': (1., 1., 1.)},
        save_or_return_probabilities=True)
    save_native_mask(probability[1].transpose(2, 1, 0), mapping, image, destination,
                     threshold=config['threshold'])
    return dict(seconds=time.monotonic() - started, device=device,
                includes_model_loading=includes_model_loading,
                spatial_header_verified=True, working_shape=mapping['working_shape'],
                original_shape=mapping['original_shape'], warnings=mapping['warnings'])
