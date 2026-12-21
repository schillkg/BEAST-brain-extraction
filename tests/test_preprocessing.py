"""Small synthetic checks. Run with python -m unittest discover -s tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import nibabel as nib
import numpy as np

from animal_brainmask.animal_preprocess import (
    prepare_image, raw_header, save_brain_extracted, save_native_mask, spatial_fingerprint,
)


class NativeGridTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name) / 'image.nii.gz'

    def write(self, shape, spacing):
        affine = np.eye(4)
        affine[0, 1] = .2
        values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        image = nib.Nifti1Image(values, affine)
        image.header['pixdim'][1:4] = spacing
        nib.save(image, self.source)

    def test_native_round_trip(self):
        self.write((20, 18, 6, 1), (1, 1, 2))
        data, _, grid = prepare_image(self.source, {'working_size': 32})
        self.assertEqual(data.shape, (32, 29, 20))
        mask = self.source.with_name('mask.nii.gz')
        brain = self.source.with_name('brain.nii.gz')
        probabilities = (data > 0).astype(np.float32)
        save_native_mask(probabilities, grid, self.source, mask)
        save_brain_extracted(self.source, mask, brain)
        x, m, y = [np.asanyarray(nib.load(p).dataobj) for p in (self.source, mask, brain)]
        self.assertEqual(x.shape, m.shape)
        self.assertEqual(set(np.unique(m)), {0, 1})
        np.testing.assert_array_equal(y, np.where(m, x, 0))
        for path in (mask, brain):
            header = raw_header(path, nib.load(path))
            self.assertEqual(grid['spatial_header_sha256'], spatial_fingerprint(header))
        with self.assertRaises(FileExistsError):
            save_native_mask(probabilities, grid, self.source, mask)

    def test_spacing_fallback(self):
        self.write((24, 18, 3), (1e9, 1, 1))
        data, _, _ = prepare_image(self.source, {'working_size': 32})
        self.assertEqual(data.shape, (32, 24, 4))

    def test_single_slice_and_time_series(self):
        for shape in ((10, 9, 1), (10, 9, 3, 2)):
            self.write(shape, (1, 1, 1))
            with self.assertRaisesRegex(ValueError, '3D'):
                prepare_image(self.source, {'working_size': 32})
