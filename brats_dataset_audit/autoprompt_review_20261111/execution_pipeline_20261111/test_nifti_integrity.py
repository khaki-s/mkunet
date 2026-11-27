"""Regression checks for the corruption that previously escaped path/hash checks."""
import gzip
import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

import nibabel as nib
import numpy as np

from nifti_integrity import inspect, scan


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.path=self.root/'image.nii.gz'
        nib.save(nib.Nifti1Image(np.arange(24,dtype=np.int16).reshape(2,3,4),np.eye(4)),self.path)
        self.original=self.path.read_bytes()

    def tearDown(self):
        self.temp.cleanup()

    def test_valid_nifti(self):
        result=inspect(self.path)
        self.assertEqual(result['status'],'ok')
        self.assertEqual(result['shape'],[2,3,4])
        self.assertEqual(result['required_bytes'],400)

    def test_truncated_gzip(self):
        self.path.write_bytes(self.original[:-8])
        result=inspect(self.path)
        self.assertEqual(result['status'],'bad')
        self.assertIn('EOFError',result['error'])

    def test_valid_gzip_with_missing_voxels(self):
        payload=gzip.decompress(self.original)
        self.path.write_bytes(gzip.compress(payload[:370]))
        result=inspect(self.path)
        self.assertEqual(result['status'],'bad')
        self.assertIn('Incomplete NIfTI payload',result['error'])

    def test_crc_mismatch(self):
        blob=bytearray(self.original);blob[-8]^=1
        self.path.write_bytes(blob)
        result=inspect(self.path)
        self.assertEqual(result['status'],'bad')
        self.assertIn('CRC',result['error'])

    def test_cached_success_does_not_hide_changed_corrupt_file(self):
        report=self.root/'report.json'
        with redirect_stdout(io.StringIO()):
            scan([self.path],report,workers=1)
            self.path.write_bytes(self.original[:len(self.original)//2])
            with self.assertRaises(RuntimeError):
                scan([self.path],report,workers=1)
            self.path.write_bytes(self.original)
            result=scan([self.path],report,workers=1)
        self.assertEqual(result['n_bad'],0)


if __name__=='__main__':
    unittest.main()
