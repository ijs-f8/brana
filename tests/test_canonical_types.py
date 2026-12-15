"""Focused tests for the canonical Brana Python/HDF5 mapping.

Run: python -m unittest discover -s tests -p 'test_canonical_types.py'
"""

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from brana.aux_functions import (
	_append_to_mf_log,
	hdf5_to_py,
	normalize_types,
	py_to_hdf5,
)
from brana.meshtal import MeshtallyFile


class CanonicalMappingTests(unittest.TestCase):
	def roundtrip(self, value):
		canonical = normalize_types(value)
		with tempfile.TemporaryDirectory() as tmp:
			path = Path(tmp) / 'roundtrip.h5'
			with h5py.File(path, 'w') as f:
				py_to_hdf5(f, 'value', canonical)
			with h5py.File(path, 'r') as f:
				restored = hdf5_to_py(f['value']) if 'value' in f else normalize_types(f.attrs['value'])
		return canonical, restored

	def assertSame(self, a, b):
		self.assertIs(type(a), type(b))
		if isinstance(a, np.ndarray):
			self.assertEqual(a.dtype, b.dtype)
			self.assertEqual(a.shape, b.shape)
			np.testing.assert_array_equal(a, b)
		elif isinstance(a, dict):
			self.assertEqual(a.keys(), b.keys())
			for k in a:
				self.assertSame(a[k], b[k])
		elif isinstance(a, list):
			self.assertEqual(len(a), len(b))
			for x, y in zip(a, b):
				self.assertSame(x, y)
		else:
			self.assertEqual(a, b)

	def test_numeric_and_scalar(self):
		for value in (1, 2.75, False, 1 + 2j, np.array(3.0),
					  np.arange(5, dtype=np.int16),
					  np.ones((1, 2, 3), dtype=np.float32),
					  np.empty((0, 3), dtype=np.float64)):
			with self.subTest(value=repr(value)[:50]):
				a, b = self.roundtrip(value)
				self.assertSame(a, b)
		self.assertIs(type(normalize_types(np.int32(15))), int)
		self.assertIs(type(normalize_types(np.float32(1.5))), float)

	def test_regular_sequences(self):
		for value in ((1, 2, 3), [[1.0, 2.0], [3.0, 4.0]],
					  ['one', 'two'], ('a', 'b'),
					  np.asarray(['short', 'longer'], dtype='U6'),
					  np.asarray([b'alpha', b'beta'], dtype='S5'),
					  np.asarray(['α', 'beta'], dtype='T'),
					  np.asarray(['a', 'b'], dtype=object)):
			with self.subTest(value=repr(value)[:50]):
				a, b = self.roundtrip(value)
				self.assertIsInstance(a, np.ndarray)
				self.assertSame(a, b)
		x = normalize_types(['one', 'two'])
		self.assertEqual(x.dtype, object)
		self.assertTrue(all(isinstance(item, str) for item in x))

	def test_ragged_and_mixed_list(self):
		for value in ([[1, 2, 3], [4], []],
					  [1, 'one', True, None, {'x': ['a', 'b']}],
					  [[1, 'two'], ['three'], None],
					  [[], [3]],
					  {'deep': [{'nested': [1, 2]}, [3, 4, 5], None]}):
			with self.subTest(value=repr(value)[:60]):
				a, b = self.roundtrip(value)
				self.assertSame(a, b)
		a, b = self.roundtrip([1, 'one'])
		self.assertIsInstance(a, list)
		self.assertIs(type(b[0]), int)
		self.assertIs(type(b[1]), str)

	def test_empty_sequences(self):
		for value in ([], np.asarray([], dtype=object),
					  np.empty((0, 2), dtype=object)):
			with self.subTest(dtype=str(getattr(value, 'dtype', None))):
				a, b = self.roundtrip(value)
				self.assertSame(a, b)

	def test_utf8_bytes_and_hdf5_import(self):
		value = {'scalar': b'hello', 'greek': ['alpha', 'βeta'],
				 'words': np.asarray(['bonjour', '世界'], dtype='U7')}
		a, b = self.roundtrip(value)
		self.assertSame(a, b)
		self.assertEqual(a['scalar'], 'hello')
		self.assertEqual(a['words'].dtype, object)

	def test_structured_numpy_array(self):
		dtype = np.dtype([('r', [('x', 'f8'), ('y', 'f8')]), ('E', 'f8')])
		value = np.zeros(3, dtype=dtype)
		value['r']['x'] = [1, 2, 3]
		a, b = self.roundtrip(value)
		self.assertSame(a, b)

	def test_tally_names(self):
		a, b = self.roundtrip({'results': {14: {'mean': np.ones((1, 2))}}})
		self.assertSame(a, b)
		self.assertIn(14, b['results'])

	def test_log_same_as_other_strings(self):
		mf = MeshtallyFile()
		self.assertEqual(mf.metadata['log'].dtype, object)
		self.assertEqual(mf.metadata['log'].shape, (0,))
		for entry in ['read', 'export', 'import']:
			_append_to_mf_log(mf, entry)
		self.assertEqual(mf.metadata['log'].dtype, object)
		self.assertEqual(mf.metadata['log'].tolist(), ['read', 'export', 'import'])
		a, b = self.roundtrip({'log': mf.metadata['log'],
							   'any_other_text': np.asarray(['x', 'y'], dtype=object)})
		self.assertSame(a, b)


if __name__ == '__main__':
	unittest.main()
