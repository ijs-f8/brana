
from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
	from .meshtal import MeshtallyFile

import numpy as np
import h5py
import re
from collections.abc import Mapping, Iterable

def _split_list(list, splitpoints):
	"""
	Used by MeshtallyFile.SplitMeshtallies().
	"""
	sublists = []
	last_sp = 0
	for sp in splitpoints:
		sublists.append(list[last_sp:sp])
		last_sp = sp
	sublists.append(list[last_sp:])
	return sublists

def opt_merge_arrays(A:np.ndarray, B:np.ndarray,
					 sigmaA:np.ndarray, sigmaB:np.ndarray):
	"""
	Optimal merging is a weighted average which consideres
	uncertainties when asigning the weights.

	Arrays `A`, `B`, `sigmaA` and `sigmaB` must have the
	same shape.

	Returns tuple `(M, sigmaM)` where M is optimally merged
	array and sigmaM are standard deviations.
	"""

	u = np.square(sigmaA) + np.square(sigmaB)
	u_nonzero = np.not_equal(u, 0)

	_div = np.zeros(shape=u.shape)
	np.divide(
		np.multiply(np.square(sigmaA), np.square(sigmaB)),
		u,
		where=u_nonzero,
		out=_div)
	opt_sigma = np.sqrt(_div)

	opt_value = np.zeros(shape=u.shape)
	np.divide(
			np.multiply(A, np.square(sigmaB)) +
			np.multiply(B, np.square(sigmaA)),
		u,
		where=u_nonzero,
		out=opt_value)

	# We need to determine where these arrays have values zero.
	# If one of the two arrays has value zero for some voxel,
	# we cannot optimaly merge them.
	# We should instead take the non zero value of the two.
	# If both arrays have a zero value at some voxel,
	# we shoud just return (0,0) as the optimaly merged value.

	# if element i is:
	# A_i == 0 and B_i == 0 --> M_i = 0
	# A_i != 0 and B_i == 0 --> M_i = A_i
	# A_i == 0 and B_i != 0 --> M_i = B_i
	# A_i != 0 and B_i != 0 --> M_i = merge(A_i, B_i)

	zeroA = np.equal(A, 0)
	zeroB = np.equal(B, 0)
	AnonzeroBzero 	= np.logical_and( np.logical_not(zeroA), zeroB)
	BnonzeroAzero 	= np.logical_and( np.logical_not(zeroB), zeroA)
	ABnonzero		= np.logical_and( np.logical_not(zeroA), np.logical_not(zeroB))

	shape = A.shape
	zeros = np.zeros(shape)	

	M = ( np.where(ABnonzero, opt_value, zeros)
		+ np.where(AnonzeroBzero, A, zeros)
		+ np.where(BnonzeroAzero, B, zeros)
		+ zeros)
	sigmaM = ( np.where(ABnonzero, opt_sigma, zeros)
		+ np.where(AnonzeroBzero, sigmaA, zeros)
		+ np.where(BnonzeroAzero, sigmaB, zeros)
		+ zeros)

	return (M, sigmaM)

def recursive_print_dict(_dict:dict, indent_level:int=0, indent_str:str='| '):
	_s = ''
	for k,v in _dict.items():
		if isinstance(v, dict):
			_s += f'{indent_level*indent_str}{k} (dict):\n'
			if not v: # empty dict
				_s += f'{(indent_level+1)*indent_str}empty dict\n'
			else:
				_s += recursive_print_dict(v, indent_level=indent_level+1, indent_str=indent_str)
		elif isinstance(v, list):
			_s += f'{indent_level*indent_str}{k} (list)=\n'
			_s += f'{(indent_level+1)*indent_str}'
			_s += f'\n{(indent_level+1)*indent_str}'.join(v) + '\n'
		elif isinstance(v, tuple):
			_s += f'{indent_level*indent_str}{k} (tuple)=\n'
			_s += f'{(indent_level+1)*indent_str}'
			_s += f'\n{(indent_level+1)*indent_str}'.join(v) + '\n'
		else:
			_s += f'{indent_level*indent_str}{k}={v}\n'
	return _s

def py_to_hdf5(h5_root, name, value):
	"""
	Converts python objects to hdf5 objects.

	Python	 HDF5
	dict --> group
	str ---> attribute
	int ---> attribute
	float -> attribute
	bool --> attribute
	np.ndarray -> dataset
	list -------> dataset
	tuple ------> dataset

	Exceptions
	----------
	list of str --> dataset of utf-8 string (*)
	dict with name results and int keys --> f'tally {int}' keys (**)
	"""
	if isinstance(value, (int, float, bool, complex, bytes)):	# attribute
		h5_root.attrs.create(name=name, data=value)
		return h5_root
	elif isinstance(value, np.ndarray) and value.ndim ==0:			# attribute
		h5_root.attrs.create(name=name, data=value[()])
		return h5_root
	elif isinstance(value, Mapping):								# group
		h5_group = h5_root.create_group(name=name)
		for k,v in value.items():
			if name == 'results': # (**) convert key <number> (int) to 'Tally <number>' (str)
				print(f'{k = }  {type(k) = }')
				py_to_hdf5(h5_group, f'tally {str(k)}', v)
			else:
				py_to_hdf5(h5_group, k, v)
		return h5_root
	elif np.isscalar(value):										# dataset
		if isinstance(value, str):
			h5_root.attrs.create(name=name, data=str(value))
		else:
			h5_root.attrs.create(name=name, data=value)
		return h5_root
	elif isinstance(value, Iterable):								# dataset
		arr = np.asarray(value)

		if arr.dtype.kind in ('U', 'S'):
			if arr.dtype.kind == 'S':
				arr = np.char.decode(arr, 'utf-8')

			h5_root.create_dataset(
				name=name,
				data=arr.astype(object),
				dtype=h5py.string_dtype('utf-8')
			)

		elif arr.dtype.kind == 'O' and arr.size > 0 and all(
			isinstance(x, (str, bytes, np.str_, np.bytes_))
			for x in arr.flat
		):
			arr = np.array([
				x.decode('utf-8') if isinstance(x, bytes) else x
				for x in arr.flat
			], dtype=object).reshape(arr.shape)

			h5_root.create_dataset(
				name=name,
				data=arr,
				dtype=h5py.string_dtype('utf-8')
			)

		else:
			h5_root.create_dataset(name=name, data=arr)

		return h5_root
	else:
		raise TypeError(f"Unsupported type for variable {name=} {type(value)=}")

def _hdf5_attrs_to_py(attrs:dict):
	"""
	Converts HDF5 attributes to python dict.

	Returns
	-------
	Dictionary with formated and decoded values.
	"""
	py_dict = {}
	for k,v in attrs.items():
		if isinstance(v, bytes):
			v = v.decode('utf-8')
		elif isinstance(v, np.ndarray) and v.dtype.kind == 'S':
			v = np.char.decode(v, 'utf-8')
		py_dict[k] = v
	return py_dict

def _hdf5_dataset_to_py(dataset:h5py.Dataset):
	"""
	Converts HDF5 dataset:
	Numerical scalar -------> NumPy scalar
	Numerical array --------> np.ndarray
	Single string (scalar) -> str
	Array of strings -------> np.ndarray containing str

	Returns
	-------
	Dictionary with formated and decoded values.
	"""
	if h5py.check_string_dtype(dataset.dtype) is not None:
		return dataset.asstr()[()]
	else:
		return dataset[()]

def _hdf5_group_to_py(group:h5py.Group):
	"""
	Converts HDF5 group to python dictionary.

	Exceptions
	----------
	subgroup with name r'tally <number>' --> dict with int keys (**)
	"""
	py_dict = {}
	if group.attrs.items():								# attributes
		py_dict = _hdf5_attrs_to_py(group.attrs)
	for k,v in group.items():
		if isinstance(v, h5py.Dataset):					# datasets
			py_dict[k] = _hdf5_dataset_to_py(v)
		elif isinstance(v, h5py.Group):					# groups
			m = re.match(r'tally (\d+)', k)
			if m: # (**) convert key 'tally <number>' (str) to <numer> (int)
				tid = int(m.group(1))
				py_dict[tid] = _hdf5_group_to_py(v)
			else:
				py_dict[k] = _hdf5_group_to_py(v)
	return py_dict

def hdf5_to_py(h5entry:h5py.Group|h5py.Dataset):
	"""
	Converts HDF5 entry to python dictionary.

	HDF5	 Python
	group -> dict
	attirbute -> python default (int, float or str)
	dataset ---> np.array

	Exceptions
	----------
	dataset with ObjectDType -> list of str (*)
	group with name r'tally <number>' --> dict with int keys (**)
	"""
	# TODO - make more resilient. Make it except also datasets and attrs.
	if isinstance(h5entry, h5py.Dataset):
		""" # print(f'dset: {h5entry.__repr__=}')
		if h5py.check_string_dtype(h5entry.dtype) is not None:
			# print('  ... is string')
			return h5entry.asstr()[...].tolist()
		else:
			# print('  ... is NOT string')
			return np.array(h5entry) """
		return _hdf5_dataset_to_py(h5entry)
	elif isinstance(h5entry, h5py.Group):
		return _hdf5_group_to_py(h5entry)
		#_# py_dict = {}
		#_# if h5entry.attrs.items():							# attributes
		#_# 	for k,v in h5entry.attrs.items():
		#_# 		# py_dict[k] = v
		#_# 		print(f'attr: {k}={v}\t{v.dtype=}')
		#_# 		if h5py.check_string_dtype(v.dtype) is not None:
		#_# 			py_dict[k] = v.asstr()
		#_# 			print('  ... is string')
		#_# 		else:
		#_# 			py_dict[k] = v
		#_# 			print('  ... is NOT string')
		#_# for k,v in h5entry.items():
		#_# 	if isinstance(v, h5py.Dataset):					# datasets
		#_# 		py_dict[k] = hdf5_to_py(v)
		#_# 	elif isinstance(v, h5py.Group):					# groups
		#_# 		m = re.match(r'tally (\d+)', k)
		#_# 		if m: # (**) convert key 'tally <number>' (str) to <numer> (int)
		#_# 			tid = int(m.group(1))
		#_# 			py_dict[tid] = hdf5_to_py(v)
		#_# 		else:
		#_# 			py_dict[k] = hdf5_to_py(v)
		#_# return py_dict

def _mean_and_rel_unc(results:np.ndarray, n_realizations:int):
	sum_ = results[..., 0]
	sum_sq = results[..., 1]

	mean = sum_ / n_realizations
	std_dev = np.sqrt((sum_sq / n_realizations - mean**2) / (n_realizations - 1))

	rel_unc = np.zeros(shape=mean.shape)
	np.divide(std_dev, mean,
		where=mean!=0,
		out=rel_unc)

	return (mean, rel_unc)


def _move_elements(a, source, destination, axis=0):
	a = np.asarray(a)
	indices = np.arange(a.shape[axis])

	# Normalize indexes (also supports negative indexes)
	source = indices[np.atleast_1d(source).astype(int)]
	destination = indices[np.atleast_1d(destination).astype(int)]

	if len(source) != len(destination):
		raise ValueError("Source and destination must have equal lengths")

	if len(np.unique(source)) != len(source):
		raise ValueError("Duplicate source indexes")

	if len(np.unique(destination)) != len(destination):
		raise ValueError("Duplicate destination indexes")

	# Construct the new index order
	order = np.empty_like(indices)
	order[destination] = source

	# Fill remaining positions with remaining indexes
	mask = np.ones(len(indices), dtype=bool)
	mask[destination] = False
	order[mask] = np.delete(indices, source)

	return np.take(a, order, axis=axis)

def _append_to_mf_log(mf : MeshtallyFile, log_text : str):
	"""
	Log is a numpy array of str.
	It should stay an array -- this is for data structure consistency when
	doing I/O file operations with Meshtallyfile.

	Here we convert it to list and back to numpy array after appending an
	element.
	"""
	log = mf.metadata['log']

	if isinstance(log, list):
		pass
	elif isinstance(log, np.ndarray):
		log = log.tolist()
	else:
		print(f'Warning! Unknown data type used for MeshtallyFile.metadata["log"]: type={type(log)}.')

	log.append(log_text)

	mf.metadata['log'] = log


class OpenMCMeshtallyFile:

	def __init__(self):	
		self.header = {}
		self.tallies = {}
		self.filters = {}
		self.meshes = {}

	def _header_from_hdf5(self, sp:h5py.Group):
		if sp.attrs.items():
			self.header = _hdf5_attrs_to_py(sp.attrs)
		for k,v in sp.items():
			if k == 'tallies': continue
			self.header[k] = hdf5_to_py(v)

	def _filters_from_hdf5(self, filters:h5py.Group):
		filter_ids = filters.attrs['ids']
		for fid in filter_ids:
			_filter = filters[f'filter {fid}']
			_dict = hdf5_to_py(_filter)
			self.filters[int(fid)] = _dict

	def _meshes_from_hdf5(self, meshes:h5py.Group):
		mesh_ids = meshes.attrs['ids']
		for mid in mesh_ids:
			_mesh = meshes[f'mesh {mid}']
			_dict = hdf5_to_py(_mesh)
			self.meshes[int(mid)] = _dict		

	def _tallies_from_hdf5(self, tallies:h5py.Group):
		tally_ids = tallies.attrs['ids']
		for tid in tally_ids:
			_tally = tallies[f'tally {tid}']
			_dict = hdf5_to_py(_tally)

			mean, rel_unc = _mean_and_rel_unc(_dict['results'], _dict['n_realizations'])

			_dict['results'] = {'mean' : mean, 'rel unc' : rel_unc}

			_dict['expanded dimensions'] = False

			self.tallies[int(tid)] = _dict


	@staticmethod
	def from_statepoint(filename:str):
		"""
		Load file from filename.
		"""

		h5file = h5py.File(filename, mode='r')

		# filter_ids = h5file['tallies/filters'].attrs['ids']

		mtf = OpenMCMeshtallyFile()

		mtf._header_from_hdf5(h5file)
		mtf._filters_from_hdf5(h5file['tallies/filters'])
		mtf._meshes_from_hdf5(h5file['tallies/meshes'])
		mtf._tallies_from_hdf5(h5file['tallies'])

		h5file.close()

		return mtf

	def _mesh_grid(self, mesh_id:int):
		"""
		Handler for meshes.

		Returns
		-------
		dict with mesh bin boundaries.
		"""
		mesh = self.meshes[mesh_id]
		_type = mesh['type']

		mesh_dict = {
			# 'dimension' : mesh['dimension'],
			'type'		: _type,
			'system'	: 'none', # will be either 'cartesian', 'cylinrical' or 'spherical'
		}

		if _type == 'regular': # x,y,z regular grid
			x0, y0, z0 = np.array(mesh['lower_left'])
			x1, y1, z1 = np.array(mesh['upper_right'])
			nx, ny, nz = np.array(mesh['dimension'])

			mesh_dict['axis labels'] = ('x', 'y', 'z')
			mesh_dict['bin edges'] = (
				tuple(np.linspace(x0, x1, nx+1).tolist()),
				tuple(np.linspace(y0, y1, ny+1).tolist()),
				tuple(np.linspace(z0, z1, nz+1).tolist()))
			mesh_dict['dimension'] = tuple(np.array(mesh['dimension']))
			mesh_dict['system'] = 'cartesian'
		else:
			raise NotImplementedError(f"mesh type {_type} not yet implemented. {mesh_id=}.")

		return mesh_dict

	def _tally_expand_dims(self, tally_id:int):
		"""
		Expand dims of a single tally (like OpenMC does). 

		self.tallies[tally_id]['results']['mean'] and
		self.tallies[tally_id]['results']['mean'] will have M dimensions:
		M = prod(F_i) * N * S where F_i is the number of bins for filter F_i,
		N is the number of nuclides and S is the number of scores.
		"""

		# Warning: Expand the normal dimensions using order="C",
		# while expanding the mesh dimensions with order = "F".

		if self.tallies[tally_id]['expanded dimensions']:
			print(f'Warning! Tally {tally_id=}, already has expanded dimensions. Skiping tally ...')
			return
		else:
			pass

		filter_types  = []
		filter_n_bins = [] # number of bins -- size of axis
		filter_bins   = {} # bin instances or bin edges of filter
		# filter_bins must be a dict, as it will most likely be a ragged array otherwise.
		# We will map it to an HDF5 group not a dataset!
		# changes tagged with #a#

		mesh_dim       = () # dimensions of mesh
		mesh_ax_labels = () # 'x', 'y', ... 'phi', 'rho', ...
		mesh_bins      = {} # bin edges for given axis -- must be a dict as above (see #a#)

		has_mesh = False

		for f_id in self.tallies[tally_id]['filters']:
			_type = self.filters[f_id]['type']

			if _type == 'mesh':									# mesh based filters will have bins based on mesh grid

				m_id = int(self.filters[f_id]['bins'])
				mesh = self._mesh_grid(m_id)
				_mesh_size = np.prod(mesh['dimension']) # total number of mesh voxels

				filter_types.append(_type)
				filter_n_bins.append(_mesh_size)
				#a# filter_bins.append(None) # we will fix this later
				filter_bins[_type] = 'none'

				mesh_dim       = mesh['dimension']
				mesh_ax_labels = mesh['axis labels']
				#a# mesh_bins      = mesh['bin edges']
				mesh_bins = {k : v for k,v in zip(mesh_ax_labels, mesh['bin edges'])}

				has_mesh = True

			elif 'bins' in list(self.filters[f_id].keys()):		# other filters with bins (eg. energy, cell, ...)
				filter_types.append(_type)
				filter_n_bins.append(self.filters[f_id]['n_bins'])
				#a# filter_bins.append(self.filters[f_id]['bins'])
				filter_bins[_type] = self.filters[f_id]['bins']

			else:												# filters without bins (eg. energyfunction)					
				filter_types.append(_type)
				filter_n_bins.append(self.filters[f_id]['n_bins'])
				#a# filter_bins.append(None)
				filter_bins[_type] = 'none'

		nuclides = list(self.tallies[tally_id]['nuclides'])
		scores   = list(self.tallies[tally_id]['score_bins'])

		############################################################
		#
		# We will reshape in steps:
		# 1. reshape with mesh as single 1d dimension with order="C"
		# 2. reshape just mesh with order="F"
		#

		_to_shape  = filter_n_bins + [len(nuclides)] + [len(scores)]
		_ax_labels = filter_types  + ['nuclides']    + ['scores']
		#a# _ax_bins   = filter_bins   + nuclides        + scores
		_ax_bins = {}
		for k,v in filter_bins.items():
			_ax_bins[k] = v
		_ax_bins['nuclides'] = nuclides
		_ax_bins['scores']   = scores

		# 1. here all mesh voxels are in a single dimension
		_mean    = np.reshape(self.tallies[tally_id]['results']['mean'],    shape=_to_shape, order='C')
		_rel_unc = np.reshape(self.tallies[tally_id]['results']['rel unc'], shape=_to_shape, order='C')

		# 2. if mesh --> reshape just the mesh using order="F"
		if has_mesh:
			mesh_axis_idx = np.argwhere([bool(re.match(r'mesh', dl)) for dl in _ax_labels]).flatten()[0]

			to_shape    = _to_shape[:mesh_axis_idx]  + list(mesh_dim)       + _to_shape[mesh_axis_idx+1:]
			axis_labels = _ax_labels[:mesh_axis_idx] + list(mesh_ax_labels) + _ax_labels[mesh_axis_idx+1:]
			#a# axis_bins   = _ax_bins[:mesh_axis_idx]   + list(mesh_bins)      + _ax_bins[mesh_axis_idx+1:]
			axis_bins = {}
			for k in list(_ax_bins.keys())[:mesh_axis_idx]:
				axis_bins[k] = _ax_bins[k]
			for k in mesh_bins.keys():
				axis_bins[k] = mesh_bins[k]
			for k in list(_ax_bins.keys())[mesh_axis_idx+1:]:
				axis_bins[k] = _ax_bins[k]
			# print(f'{axis_bins = }')

			axis_is_mesh = [False for i in range(mesh_axis_idx)] + [
				True for i in range(len(mesh_dim))] + [
				False for i in range(len(_to_shape)-mesh_axis_idx-1)]

			#a# mesh_grid = {ax_lbl : ax_bin_edg for ax_lbl, ax_bin_edg in
			#a# 			 zip(mesh_ax_labels, mesh_bins)}

			mean    = np.reshape(_mean,    shape=to_shape, order="F")
			rel_unc = np.reshape(_rel_unc, shape=to_shape, order="F")

		else:

			axis_labels  = _ax_labels
			axis_bins    = _ax_bins
			axis_is_mesh = [False for i in _ax_labels]
			mean    = _mean
			rel_unc = _rel_unc

		# APPLY CHANGES
		self.tallies[tally_id]['results']['mean']    = mean
		self.tallies[tally_id]['results']['rel unc'] = rel_unc
		self.tallies[tally_id]['axis labels']  = tuple(axis_labels)
		self.tallies[tally_id]['axis bins']    = axis_bins #a#
		self.tallies[tally_id]['axis is mesh'] = tuple(axis_is_mesh)
		if has_mesh:
			self.tallies[tally_id]['mesh grid']   = mesh_bins #a# mesh_grid
			self.tallies[tally_id]['mesh system'] = mesh['system']
		else:
			self.tallies[tally_id]['mesh grid'] = 'none'
			self.tallies[tally_id]['mesh system'] = 'none'

		self.tallies[tally_id]['expanded dimensions'] = True

	def expand_dims(self):
		"""
		Expand dims of tallies (like OpenMC does).

		Actions
		-------
		Reshapes `tally['results']['mean']` and `tally['results']['rel unc']`
		for `tally` in `self.tallies`.

		Assigns the following attributes to `tally`:

			`axis labels` is a tuple of length M, describing each axis with a
			string value.

			`axis bins`  a tuple of of length M, where each element is a tuple
			of bins in the filter, nuclides and scores.

			`axis is mesh` a tuple of bool. Is used when moving mesh axis.

			`expanded dimensions` is a bool to indicate if reshaping has been
			performed.
		"""
		for tid in self.tallies.keys():
			self._tally_expand_dims(tid)


	def _tally_move_mesh_axis(self, tally_id, place_mesh:str='last'):

		tally = self.tallies[tally_id]
		axis_is_mesh = tally['axis is mesh']

		mesh_axis_idxs = np.squeeze(np.argwhere(axis_is_mesh))
		# print(mesh_axis_idxs)
		N_mesh = len(mesh_axis_idxs)

		mean    = tally['results']['mean']
		rel_unc = tally['results']['rel unc']

		if place_mesh == 'last':
			dest_axis = [-1*(N_mesh-i) for i in range(len(mesh_axis_idxs))]
		elif place_mesh == 'first':
			dest_axis = [i for i in range(len(mesh_axis_idxs))]
		else:
			raise ValueError(f'Unrecognized parameter {place_mesh=}. {tally_id=}')

		# for mai in mesh_axis_idxs:
		mean    = np.moveaxis(mean, mesh_axis_idxs, dest_axis)
		rel_unc = np.moveaxis(rel_unc, mesh_axis_idxs, dest_axis)
		axis_is_mesh = _move_elements(axis_is_mesh, mesh_axis_idxs, dest_axis)

		# we also need to fix axis labels and axis bins
		axis_labels = tally['axis labels']
		axis_bins   = tally['axis bins']
		axis_labels = _move_elements(axis_labels, mesh_axis_idxs, dest_axis)
		axis_bins   = {al : axis_bins[al] for al in axis_labels}

		# assign updated values
		self.tallies[tally_id]['results']['mean']    = mean
		self.tallies[tally_id]['results']['rel unc'] = rel_unc
		self.tallies[tally_id]['axis is mesh'] = axis_is_mesh
		self.tallies[tally_id]['axis labels']  = axis_labels
		self.tallies[tally_id]['axis bins']    = axis_bins


	def move_mesh_axis(self, place_mesh:str='last'):
		"""
		Reshuffles mesh dimensions.

		Parameters
		----------
		`place_mesh` is either
			`'first'` - if geometric mesh should be before other dimensions,
			`'last'`  - if geometric mesh should be afrter other dimensions
		"""
		for tid in self.tallies.keys():
			self._tally_move_mesh_axis(tid, place_mesh=place_mesh)

	def _tally_squeeze_axis(self, tally_id:int, dont_squeeze_mesh:bool=True):

		tally = self.tallies[tally_id]
		axis_is_mesh = tally['axis is mesh']

		shape = tally['results']['mean'].shape

		if dont_squeeze_mesh:
			_squeeze_idxs = np.squeeze(np.argwhere(
				np.logical_and(
					np.equal(shape, 1),
					np.logical_not(axis_is_mesh)
				)))
		else:
			_squeeze_idxs = np.squeeze(np.argwhere(
				np.equal(shape, 1)))

		squeeze_idxs = tuple(int(i) for i in _squeeze_idxs)

		# assign reshaped results to self
		self.tallies[tally_id]['results']['mean'] = np.squeeze(
			tally['results']['mean'], axis=squeeze_idxs)
		self.tallies[tally_id]['results']['rel unc'] = np.squeeze(
					tally['results']['rel unc'], axis=squeeze_idxs)

		# assign reshaped labels to self
		_axis_labels  = self.tallies[tally_id]['axis labels']
		_axis_bins    = self.tallies[tally_id]['axis bins']
		_axis_is_mesh = self.tallies[tally_id]['axis is mesh']
		axis_labels = np.delete(_axis_labels, obj=squeeze_idxs)
		axis_is_mesh = np.delete(_axis_is_mesh, obj=squeeze_idxs)
		axis_bins = {
			al : _axis_bins[al] for al in axis_labels}
		squeezed_bins = []
		for i in squeeze_idxs:
			_al = _axis_labels[i]
			squeezed_bins.append(f'{_al}:[{', '.join(_axis_bins[_al])}]')
		axis_bins['__squeezed__'] = ', '.join(squeezed_bins)

		self.tallies[tally_id]['axis labels']    = axis_labels
		self.tallies[tally_id]['axis bins']      = axis_bins
		self.tallies[tally_id]['axis is mesh']   = axis_is_mesh



		# print(f'{tally_id = }. Results shape {tally['results']['mean'].shape = }. Will squeeze {squeeze_idxs=}.')

	def squeeze_axis(self, dont_squeeze_mesh:bool=True):
		"""
		Squeeze axis with len=1. 

		Parameters
		----------
		`dont_squeeze_mesh` if True, mesh axis don't get squeezed.
		"""
		for tid in self.tallies.keys():
			self._tally_squeeze_axis(tally_id=tid, dont_squeeze_mesh=dont_squeeze_mesh)

	def _tally_norm_by_mesh_vol(self, tally_id):

		# print(f'{tally_id = }')

		tally = self.tallies[tally_id]

		mesh_grid = tally['mesh grid'] # this is a dictionary with axis labels as keys and bin edges as values
		
		if mesh_grid != 'none':
			pass
		else:
			print(f'Warning: Tally {tally_id} has no mesh.')
			return

		mesh_system = tally['mesh system']

		# HOW WE CALCULATE THE VOLUME DEPENDS ON THE COORDINATE SYSTEM
		if mesh_system == 'cartesian':
			dx = np.diff(mesh_grid['x'])
			dy = np.diff(mesh_grid['y'])
			dz = np.diff(mesh_grid['z'])
			volume = dx[:, None, None] * dy[None, :, None] * dz[None, None, :]
		else:
			raise NotImplementedError(f'Volume normalization for mesh in coordiante system "{mesh_system}" not yet supported.')

		# print(f'{volume.shape = }')

		mesh_dim = (len(dx), len(dy), len(dz))
		vol_to_shape = []
		n = 0
		for b in tally['axis is mesh']:
			if b: # axis is mesh
				vol_to_shape.append(mesh_dim[n])
				n += 1
			else:
				vol_to_shape.append(1)

		volume = np.reshape(volume, shape=vol_to_shape)

		# print(f'{volume.shape = }')
		# print(f'{tally['results']['mean'].shape = }')

		mean = tally['results']['mean']

		# just divide the mean -- the rel unc will not change
		np.divide(
			mean, volume,
			out=self.tallies[tally_id]['results']['mean'],
			where=mean != 0
		)

	def normalize_by_mesh_volume(self):
		"""
		Normalize all tallies to the voxel volume.

		Do this after expanding dimensions.
		"""
		for tid in self.tallies.keys():
			self._tally_norm_by_mesh_vol(tally_id=tid)