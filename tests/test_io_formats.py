"""Format-adapter tests use only generated synthetic phantom volumes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import nrrd
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.pixels import get_decoder
from pydicom.uid import (
    ExplicitVRLittleEndian,
    JPEGBaseline8Bit,
    JPEGLossless,
    JPEGLosslessSV1,
    MRImageStorage,
    generate_uid,
)

from src.core.io_utils import ImageIOError, ImageVolume, load_volume, save_volume
from src.core.schemas import ImageMetadata


class ClinicalFormatIOTests(unittest.TestCase):
    def setUp(self) -> None:
        self.array = np.arange(3 * 4 * 5, dtype=np.float32).reshape((3, 4, 5))
        self.metadata = ImageMetadata(
            shape=self.array.shape,
            spacing_mm=(2.0, 1.5, 1.2),
            origin_mm=(-10.0, 5.0, 7.0),
            direction=(0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0),
            sequence="synthetic_phantom",
            source_path="synthetic://io-format-phantom",
        )
        self.volume = ImageVolume(self.array, self.metadata)

    def test_nifti_round_trip_preserves_array_and_spatial_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "phantom.nii.gz"
            save_volume(path, self.volume)
            loaded = load_volume(path)
        np.testing.assert_array_equal(loaded.array, self.array)
        self.assertEqual(loaded.metadata.shape, self.metadata.shape)
        self.assertEqual(loaded.metadata.coordinate_system, "LPS")
        np.testing.assert_allclose(loaded.metadata.spacing_mm, self.metadata.spacing_mm, atol=1e-6)
        np.testing.assert_allclose(loaded.metadata.origin_mm, self.metadata.origin_mm, atol=1e-5)
        np.testing.assert_allclose(loaded.metadata.direction, self.metadata.direction, atol=1e-6)

    def test_nrrd_round_trip_preserves_array_and_spatial_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "phantom.nrrd"
            save_volume(path, self.volume)
            loaded = load_volume(path)
        np.testing.assert_array_equal(loaded.array, self.array)
        self.assertEqual(loaded.metadata.shape, self.metadata.shape)
        self.assertEqual(loaded.metadata.coordinate_system, "LPS")
        np.testing.assert_allclose(loaded.metadata.spacing_mm, self.metadata.spacing_mm, atol=1e-6)
        np.testing.assert_allclose(loaded.metadata.origin_mm, self.metadata.origin_mm, atol=1e-6)
        np.testing.assert_allclose(loaded.metadata.direction, self.metadata.direction, atol=1e-6)

    def test_dicom_series_loads_in_physical_slice_order_with_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            series_directory = Path(directory) / "synthetic-series"
            series_directory.mkdir()
            study_uid = generate_uid()
            series_uid = generate_uid()
            values_by_slice = (100, 200, 300)
            for physical_index in reversed(range(len(values_by_slice))):
                instance_uid = generate_uid()
                file_meta = FileMetaDataset()
                file_meta.MediaStorageSOPClassUID = MRImageStorage
                file_meta.MediaStorageSOPInstanceUID = instance_uid
                file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
                dataset = FileDataset(
                    str(series_directory / f"slice-{physical_index}.dcm"),
                    {},
                    file_meta=file_meta,
                    preamble=b"\0" * 128,
                    is_implicit_VR=False,
                    is_little_endian=True,
                )
                dataset.SOPClassUID = MRImageStorage
                dataset.SOPInstanceUID = instance_uid
                dataset.StudyInstanceUID = study_uid
                dataset.SeriesInstanceUID = series_uid
                dataset.Modality = "MR"
                dataset.SeriesDescription = "synthetic_phantom"
                dataset.ImageType = ["ORIGINAL", "PRIMARY", "OTHER"]
                dataset.ImagePositionPatient = ["10", "-5", str(physical_index * 2)]
                dataset.ImageOrientationPatient = ["1", "0", "0", "0", "1", "0"]
                dataset.PixelSpacing = ["1.5", "1.2"]
                dataset.SliceThickness = "2"
                dataset.Rows = 4
                dataset.Columns = 5
                dataset.SamplesPerPixel = 1
                dataset.PhotometricInterpretation = "MONOCHROME2"
                dataset.BitsAllocated = 16
                dataset.BitsStored = 16
                dataset.HighBit = 15
                dataset.PixelRepresentation = 0
                dataset.BurnedInAnnotation = "NO"
                pixels = np.full((4, 5), values_by_slice[physical_index], dtype="<u2")
                dataset.PixelData = pixels.tobytes()
                dataset.save_as(series_directory / f"slice-{physical_index}.dcm", enforce_file_format=True)
            loaded = load_volume(series_directory)
        expected = np.stack(
            [np.full((4, 5), value, dtype=np.float32) for value in values_by_slice], axis=0
        )
        np.testing.assert_array_equal(loaded.array, expected)
        self.assertEqual(loaded.metadata.shape, (3, 4, 5))
        self.assertEqual(loaded.metadata.spacing_mm, (2.0, 1.5, 1.2))
        self.assertEqual(loaded.metadata.origin_mm, (10.0, -5.0, 0.0))
        self.assertEqual(loaded.metadata.direction, (0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0))
        self.assertEqual(loaded.metadata.coordinate_system, "LPS")
        self.assertEqual(loaded.metadata.modality, "MR")
        self.assertEqual(loaded.metadata.sequence, "synthetic_phantom")

    def test_pylibjpeg_decoders_are_registered_for_jpeg_transfer_syntaxes(self) -> None:
        for transfer_syntax in (JPEGBaseline8Bit, JPEGLossless, JPEGLosslessSV1):
            with self.subTest(transfer_syntax=str(transfer_syntax)):
                decoder = get_decoder(transfer_syntax)
                self.assertTrue(decoder.is_available)
                self.assertIn("pylibjpeg", decoder.available_plugins)

    def test_nrrd_requires_declared_spatial_units(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing-units.nrrd"
            nrrd.write(
                str(path),
                self.array.transpose(2, 1, 0),
                {
                    "space": "left-posterior-superior",
                    "space directions": np.eye(3),
                    "space origin": np.zeros(3),
                },
                index_order="F",
            )
            with self.assertRaisesRegex(ImageIOError, "space units must be declared"):
                load_volume(path)


if __name__ == "__main__":
    unittest.main()
