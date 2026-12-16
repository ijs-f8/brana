"""Regression tests for the MeshtallyFile overview and tally tree."""

import unittest
from collections import UserDict

import numpy as np

from brana import MeshtallyFile
from brana.aux_functions import recursive_print_dict


class MeshtallyPrintTests(unittest.TestCase):
	def setUp(self):
		self.mf = MeshtallyFile()

	def test_unloaded_and_empty_are_distinct(self):
		self.assertIn('mf.results = None', str(self.mf))
		with self.assertRaises(KeyError):
			self.mf.Describe(34)
		self.mf.results = {}
		self.assertIn('mf.results (dict, len=0)', str(self.mf))
		self.assertNotIn('mean.shape', str(self.mf))

	def test_overview_and_full_index(self):
		self.mf.results = {
			k: {'name': f'tally {k}', 'mean': np.empty((1, 2, 3))}
			for k in range(8)
		}
		brief = str(self.mf)
		self.assertIn('mf.results[5]', brief)
		self.assertIn('(1, 2, 3)', brief)
		self.assertIn('2 more tallies', brief)
		self.assertNotIn('mf.results[6]', brief)
		self.assertIn('mf.results[7]', self.mf.Describe())
		self.assertNotIn('more tallies', self.mf.Describe())
		self.assertFalse(brief.endswith('\n'))

	def test_single_tally_with_text_labels(self):
		labels = np.array(['energy', 'x', 'y', 'z'], dtype=object)
		info = {'axis labels': labels, 'axis bins': {'energy': np.arange(4)}}
		self.mf.results = {4: {}, np.int64(34): {'info': info}}
		detail = self.mf.Describe(np.int64(34))
		self.assertNotIn('mf.results[4]', detail)
		self.assertIn("mf.results[34]['info']['axis bins']['energy']", detail)
		self.assertIn("['energy', 'x', 'y', 'z']", detail)
		self.assertIn('dtype=object', detail)
		self.assertIs(info['axis labels'], labels)
		with self.assertRaises(KeyError):
			self.mf.Describe(99)

	def test_metadata_depth_and_escaping(self):
		self.mf.metadata['parents'] = {'A': {'comment': 'first\nsecond'}}
		self.mf.metadata['header'] = np.array(['MCNP', 'Δ'], dtype=object)
		self.assertNotIn("['parents']['A']", str(self.mf))
		self.assertIn("['MCNP', 'Δ']", str(self.mf))
		self.assertIn(r"['parents']['A']['comment'] = 'first\nsecond'", self.mf.Describe())

	def test_array_summaries_do_not_print_mesh_values(self):
		# A broadcast view is large enough to catch an accidental dump.
		mesh = np.broadcast_to(np.float32(123.25), (30, 40, 50))
		self.mf.results = {4: {'mean': mesh, 'rel unc': mesh}}
		with np.printoptions(threshold=np.inf):
			text = self.mf.Describe(4)
		self.assertEqual(text.count('shape=(30, 40, 50), dtype=float32'), 2)
		self.assertNotIn('123.25', text)
		self.assertEqual(len(text.splitlines()), 3)

	def test_object_array_preview_is_bounded(self):
		log = np.array(['x' * 1000] * 6 + ['last'], dtype=object)
		text = recursive_print_dict({'log': log})
		self.assertIn('log[5]', text)
		self.assertNotIn('last', text)
		self.assertTrue(text.endswith('1 more item\n'))
		self.assertLess(len(text), 800)

	def test_nontext_objects_are_not_formatted(self):
		class Unprintable:
			def __repr__(self):
				raise AssertionError('An unknown object was formatted')
		values = np.array([Unprintable()], dtype=object)
		text = recursive_print_dict({'x': values, 'empty': np.array([])})
		self.assertIn('x (ndarray, shape=(1,), dtype=object)', text)
		self.assertIn('shape=(0,)', text)

	def test_ragged_sequences_and_mapping_keys(self):
		data = UserDict({np.int32(3): (np.array(2), [np.int32(4), None]), "a'b": []})
		text = recursive_print_dict({'data': data}, 1, '  ')
		self.assertTrue(text.startswith('  data (UserDict, len=2)\n'))
		self.assertIn('data[3][0] (ndarray, shape=(), dtype=', text)
		self.assertIn('data[3][1][0] = 4\n', text)
		self.assertIn('data[3][1][1] = None\n', text)
		self.assertTrue(text.endswith("""data["a'b"] (list, len=0)\n"""))
		self.assertIn('2 more items', recursive_print_dict({'data': list(range(8))}))

	def test_partial_tally_and_numpy_key(self):
		self.mf.results = {np.int64(34): {'info': {}}}
		text = str(self.mf)
		self.assertIn('mf.results[34]', text)
		self.assertIn('mf.Describe(34)', text)
		self.assertNotIn('np.int64', text)
		self.assertIn('?', text)


if __name__ == '__main__':
	unittest.main()
