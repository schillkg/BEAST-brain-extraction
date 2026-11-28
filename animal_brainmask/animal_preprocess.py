#!/usr/bin/env python3
"""Shared image-only preprocessing and exact native-grid mask export.

Arrays keep their original XYZ axis order. The working grid covers the complete
FOV at one isotropic spacing, with no anatomical registration or mask-derived
crop. Original files and spatial headers are never modified.
"""
import errno
import hashlib
import os
from pathlib import Path
import shutil
import tempfile

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter


DEFAULT_CONFIG = dict(working_size=512, geometry_policy='strict',
                      intensity_percentiles=[0.5, 99.5], anti_alias=True)
SPATIAL_FIELDS = ('dim', 'pixdim', 'qform_code', 'sform_code', 'quatern_b',
                  'quatern_c', 'quatern_d', 'qoffset_x', 'qoffset_y', 'qoffset_z',
                  'srow_x', 'srow_y', 'srow_z', 'xyzt_units', 'dim_info',
                  'slice_start', 'slice_end', 'slice_code', 'slice_duration', 'toffset')


def settings(config):
    """Accept a larger run config, retaining only these preprocessing options."""
    result = {key: (config or {}).get(key, value) for key, value in DEFAULT_CONFIG.items()}
    size = result['working_size']
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 1:
        raise ValueError('working_size must be a positive integer')
    if result['geometry_policy'] != 'strict':
        raise ValueError('Only geometry_policy=strict is supported; ambiguous headers need review')
    bounds = np.asarray(result['intensity_percentiles'], dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or not 0 <= bounds[0] < bounds[1] <= 100:
        raise ValueError('intensity_percentiles must contain two ordered percentages')
    if not isinstance(result['anti_alias'], (bool, np.bool_)):
        raise ValueError('anti_alias must be boolean')
    result.update(working_size=int(size), intensity_percentiles=bounds.tolist(),
                  anti_alias=bool(result['anti_alias']))
    return result


def working_grid(shape, spacing, size):
    """Map working voxel centers to native centers; isotropic full-FOV coverage."""
    shape, spacing = np.asarray(shape, dtype=int), np.asarray(spacing, dtype=float)
    step = float(np.max(shape * spacing) / size)
    new_shape = np.maximum(1, np.ceil(shape * spacing / step - 1e-10).astype(int))
    scale = step / spacing
    offset = (shape - 1) / 2 - scale * (new_shape - 1) / 2
    return tuple(int(n) for n in new_shape), scale, offset


def raw_header(path, image):
    # nib.load consumes scaling and may normalize malformed header fields.
    # Reading without checks preserves the spatial bytes used for output.
    with nib.openers.ImageOpener(str(path)) as stream:
        return image.header.__class__.from_fileobj(stream, check=False)


def spatial_fingerprint(header):
    return hashlib.sha256(b''.join(header[key].tobytes() for key in SPATIAL_FIELDS)).hexdigest()


def geometry(image):
    """Reject ambiguous relative geometry, while recording other header warnings."""
    if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)):
        raise ValueError('Input must be NIfTI; source conversion is a separate reviewed step')
    if len(image.shape) < 3 or any(n < 1 for n in image.shape) or any(n != 1 for n in image.shape[3:]):
        raise ValueError('Expected a 3D image, optionally with trailing singleton axes')
    spacing = np.asarray(image.header.get_zooms()[:3], dtype=float)
    affine = np.asarray(image.affine, dtype=float)
    if not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('Invalid voxel spacing')
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError('Nonfinite or invalid affine')
    lengths = np.linalg.norm(affine[:3, :3], axis=0)
    if np.any(lengths <= 0):
        raise ValueError('Singular affine')
    directions = affine[:3, :3] / lengths
    if np.linalg.matrix_rank(directions) < 3:
        raise ValueError('Singular affine')
    if not np.allclose(lengths, spacing, rtol=1e-4, atol=1e-6):
        raise ValueError('Affine and pixdim spacing disagree; explicit header review required')
    if not np.allclose(directions.T @ directions, np.eye(3), rtol=0, atol=1e-4):
        raise ValueError('Sheared affine; explicit header review required')
    warnings = []
    if image.header.get_xyzt_units()[0] == 'unknown':
        warnings.append('unknown_spatial_units; relative spacing used unchanged')
    q, qc = image.get_qform(coded=True)
    s, sc = image.get_sform(coded=True)
    if qc and sc and not np.allclose(q, s, rtol=0, atol=1e-4):
        warnings.append('qform_sform_disagree; selected affine used, both original forms preserved')
    if len(image.shape) > 3:
        warnings.append('trailing_singleton_axes; restored on output')
    if 1 in image.shape[:3]:
        warnings.append('single_slice_spatial_axis')
    return spacing, warnings


def normalize(data, percentiles):
    """Clip and z-score finite, nonzero IMAGE voxels; masks never enter statistics."""
    nonfinite = ~np.isfinite(data)
    count_bad = int(nonfinite.sum())
    data[nonfinite] = 0
    support = data != 0
    values = data[support]
    if not len(values):
        raise ValueError('Image contains no finite nonzero signal')
    lower, upper = np.percentile(values, percentiles)
    np.clip(values, lower, upper, out=values)
    mean = float(values.mean(dtype=np.float64))
    std = float(values.std(dtype=np.float64))
    denominator = std if std > 1e-8 else 1.0
    # Divide first to avoid overflow when finite float32 inputs span +/-3e38.
    values /= denominator
    values -= mean / denominator
    data.fill(0)
    data[support] = values
    return data, dict(lower=float(lower), upper=float(upper), mean=mean, std=std,
                      denominator=denominator, support_voxels=int(support.sum()),
                      nonfinite_voxels=count_bad)


def prepare_image(image_path, config=None, mask_path=None):
    """Return working image, optional binary mask, and JSON-serializable mapping."""
    config = settings(config)
    image_path = Path(image_path)
    image = nib.load(image_path)
    spacing, warnings = geometry(image)
    header = raw_header(image_path, image)
    # Do not allow a loader's repair to change the spacings we use silently.
    if not np.array_equal(header['pixdim'][1:4], image.header['pixdim'][1:4]):
        raise ValueError('Loader altered voxel spacings; explicit header review required')
    changed = [key for key in SPATIAL_FIELDS if header[key].tobytes() != image.header[key].tobytes()]
    if changed:
        warnings.append('loader_normalized_header_fields=' + ','.join(changed) +
                        '; original raw fields preserved on output')
    native_shape = tuple(image.shape[:3])
    shape, scale, offset = working_grid(native_shape, spacing, config['working_size'])
    data = image.get_fdata(dtype=np.float32, caching='unchanged').reshape(native_shape).copy()
    data, normalization = normalize(data, config['intensity_percentiles'])
    if normalization['nonfinite_voxels']:
        warnings.append('nonfinite_image_values_replaced_with_zero_in_temporary_input')
    if normalization['std'] <= 1e-8:
        warnings.append('constant_image_support')
    sigma = np.maximum((scale - 1) / 2, 0) if config['anti_alias'] else np.zeros(3)
    if np.any(sigma):
        gaussian_filter(data, sigma=sigma, output=data, mode='nearest')
    # Working centers cover the original outer voxel half-cells. Clamp to edge
    # centers there: interpolating with zero would invent a dark FOV boundary.
    data = affine_transform(data, np.diag(scale), offset, output_shape=shape,
                            output=np.float32, order=1, mode='nearest',
                            cval=0, prefilter=False)
    mask = None
    if mask_path is not None:
        label = nib.load(mask_path)
        label_spacing, _ = geometry(label)
        if (label.shape[:3] != native_shape
                or not np.allclose(label.affine, image.affine, rtol=0, atol=1e-5)
                or not np.allclose(label_spacing, spacing, rtol=0, atol=1e-6)):
            raise ValueError('Image and mask geometry differ')
        image_unit = image.header.get_xyzt_units()[0]
        mask_unit = label.header.get_xyzt_units()[0]
        if image_unit != mask_unit:
            if 'unknown' not in (image_unit, mask_unit):
                raise ValueError('Image and mask have conflicting known spatial units')
            warnings.append('image_mask_units_unknown_on_one_side; matched voxel grid used, '
                            'original image geometry authoritative')
        values = np.asanyarray(label.dataobj).reshape(native_shape)
        if not np.all((values == 0) | (values == 1)):
            raise ValueError('Training mask must already contain only binary 0 and 1')
        mask = affine_transform(values, np.diag(scale), offset, output_shape=shape,
                                output=np.uint8, order=0, mode='grid-constant',
                                cval=0, prefilter=False)
    mapping = dict(version=1, config=config, original_image_path=str(image_path.resolve()),
                   original_shape=list(image.shape), native_shape=list(native_shape),
                   working_shape=list(shape), scale=scale.tolist(), offset=offset.tolist(),
                   original_spacing=spacing.tolist(), original_affine=image.affine.tolist(),
                   spatial_header_sha256=spatial_fingerprint(header),
                   normalization=normalization, anti_alias_sigma=sigma.tolist(), warnings=warnings)
    return data, mask, mapping


def restore_probability(probability, mapping):
    """Linearly map working-grid probabilities to the original spatial array."""
    if mapping.get('version') != 1:
        raise ValueError('Unsupported preprocessing mapping version')
    probability = np.asarray(probability, dtype=np.float32)
    if probability.shape != tuple(mapping['working_shape']):
        raise ValueError('Probability shape does not match the working grid')
    if not np.isfinite(probability).all() or np.any(probability < -1e-6) or np.any(probability > 1 + 1e-6):
        raise ValueError('Expected finite probabilities in [0, 1]')
    scale, offset = np.asarray(mapping['scale']), np.asarray(mapping['offset'])
    # Edge clamping retains the outer voxel half-cells of the original FOV.
    restored = affine_transform(probability, np.diag(1 / scale), -offset / scale,
                                output_shape=tuple(mapping['native_shape']), output=np.float32,
                                order=1, mode='nearest', prefilter=False)
    np.clip(restored, 0, 1, out=restored)
    return restored


def save_native_mask(probability, mapping, original_image_path, output_path, threshold=.5):
    """Restore WORKING probabilities and exclusively write a uint8 native mask.

    Spatial header fields are copied verbatim, including uncoded forms. Avoid
    set_qform/set_sform: reconstructing those matrices can change raw quaternions.
    """
    if not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError('threshold must be strictly between 0 and 1')
    original_image_path, output_path = Path(original_image_path), Path(output_path)
    if str(original_image_path.resolve()) != mapping['original_image_path']:
        raise ValueError('Original image path differs from the preprocessing mapping')
    if output_path.resolve() == original_image_path.resolve() or os.path.lexists(output_path):
        raise FileExistsError('Refusing to replace an existing file: ' + str(output_path))
    if not output_path.name.endswith(('.nii', '.nii.gz')):
        raise ValueError('Output must end in .nii or .nii.gz')
    image = nib.load(original_image_path)
    header = raw_header(original_image_path, image)
    if (list(image.shape) != mapping['original_shape']
            or spatial_fingerprint(header) != mapping['spatial_header_sha256']):
        raise ValueError('Original spatial header changed since preprocessing')
    values = (restore_probability(probability, mapping) >= threshold).astype(np.uint8)
    write_native_image(image, header, values.reshape(image.shape), output_path, calibration=(0, 1))
    return output_path


def save_brain_extracted(original_image_path, mask_path, output_path):
    """Keep original MRI intensities inside the saved mask and set the exterior to zero."""
    original = nib.load(original_image_path)
    header = raw_header(original_image_path, original)
    mask = nib.load(mask_path)
    mask_values = np.asanyarray(mask.dataobj)
    if (mask.shape != original.shape
            or spatial_fingerprint(raw_header(mask_path, mask)) != spatial_fingerprint(header)
            or mask_values.dtype != np.dtype('uint8')
            or np.any(mask_values > 1)):
        raise ValueError('Expected a binary mask on the original MRI grid')
    values = np.where(mask_values != 0, np.asanyarray(original.dataobj), 0)
    write_native_image(original, header, values, Path(output_path))


def write_native_image(image, header, values, output_path, *, calibration=None):
    """Verify a temporary NIfTI before publishing it without replacing an existing file."""
    output = image.__class__(values, affine=None, header=header.copy())
    # The constructor can normalize the header. Restore the original spatial fields.
    for key in SPATIAL_FIELDS:
        output.header[key] = header[key]
    output.header.set_data_dtype(values.dtype)
    # The proxy already applied the input image's scaling.
    output.header.set_slope_inter(1, 0)
    if calibration is not None:
        output.header['cal_min'], output.header['cal_max'] = calibration
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = '.nii.gz' if output_path.name.endswith('.nii.gz') else '.nii'
    fd, name = tempfile.mkstemp(prefix='.' + output_path.stem + '.', suffix=suffix, dir=output_path.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        nib.save(output, temporary)
        saved = nib.load(temporary)
        saved_header = raw_header(temporary, saved)
        if (saved.shape != image.shape or spatial_fingerprint(saved_header) != spatial_fingerprint(header)
                or saved.get_data_dtype().newbyteorder('=') != values.dtype.newbyteorder('=')
                or float(saved_header['scl_slope']) != 1 or float(saved_header['scl_inter']) != 0
                or not np.array_equal(np.asanyarray(saved.dataobj), values, equal_nan=True)):
            raise ValueError('Saved output failed native-grid/header/voxel verification')
        try:
            os.link(temporary, output_path)
        except OSError as error:
            if error.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS):
                raise
            # exFAT has no hard links. Exclusive creation still forbids replacement.
            with temporary.open('rb') as source, output_path.open('xb') as destination:
                shutil.copyfileobj(source, destination, 1024 * 1024)
                destination.flush()
                os.fsync(destination.fileno())
    finally:
        temporary.unlink(missing_ok=True)
