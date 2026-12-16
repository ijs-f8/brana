"""
Module for reading MCNP meshtally files and converting them into the HDF5 format.

Reading from MCNP tallies output (ASCII):
	`mf = MeshtallyFile.FromMCNP('my_file.t')`

Results are available as:
	`mf.results` -- python dictionary

Export to HDF5:
	`mf.ToHDF5('my_file.h5')`

Import from HDF5:
	`mf = MeshtallyFile.FromHDF5('my_file.h5')`

Warning:
	The last index of 0-th axis (energy spectra) is sum over energy bins.
"""

#  TO DO:
#	- Update help text at begining of module (begining of this file)
#	- Time bins
#	- Add function to find tallies by their name
#	- Add non-cartesian geometries
#	- Add function for plotting

# TODO -- rename SOME 'results' keys to 'tallies': in python objects and HDF5 !!!
# L--> not all, just those which are keys of meshtallyFile objects
#   -> OpenMCMeshtallyFile has tallies['results']['mean']

import numpy as np
import h5py
import re
import os
import datetime
from itertools import islice
import brana.aux_functions as af
from brana.aux_functions import OpenMCMeshtallyFile
from . import __version__


class MeshtallyFile:
	""" 
	`MeshtallyFile object` is used to parse, store, export and merge meshtally data.

	Initialization from MCNP meshtally output (ASCII):
		`meshtally = MeshtallyFile.FromMCNP('my_meshtally.t')`
		Parsing results:
		`meshtally.GetResults()`
		Results are stored in python dictionary`meshtally.results`.

	Exporting to HDF5 file:
		`meshtally.ToHDF5('my_meshtally.h5')`

	Loading from HDF5 file
		`meshtally = MeshtallyFile.FromHDF5('my_meshtally.h5')`

	A merged meshtally file can be created from two HDF5 files:
		`merged = MeshtallyFile.Merge('my_mt_A.h5', 'my_mt_B.h5')`
	"""

	def __init__(self):

		# temporary attributes
		self.file_text = None # this will be removed once GetResults() is run
		self.text_blocks = None # this will be removed once GetResults() is run

		# permanent attributes
		self.results = None # TODO -- rename to tallies !
		self.metadata = {
			'name'		: '',	# used to be stored in self.name
			'header'	: np.asarray([], dtype=object),	# canonical empty string array
			'log' : np.asarray([], dtype=object), # canonical string array
			# <date_time> <file_operation> <file_path>
			#   <date_time> = datetime.datetime.now()
			# eg.: ['2026-12-03 13:02:14.23531 read filename=/home/iter/111/a/ITER.t brana_version=8',
			#	    '2026-12-03 13:02:17.23531 export to filename=/home/iter/111/a/ITER.h5 brana_version=8',
			#	    '2026-12-03 17:02:17.23531 import from C:\my_files\ITER.h5',
			#	    '2026-12-03 20:02:17.23531 merged from C:\my_files\ITER_A.h5 and C:\my_files\ITER_A.h5']
			'parents' : {},		# --> HDF5 groups
			#	parent A : parentA.metadata, parent B : parentB.metadata
			'comment' : '',		# can be anything specified by the user - should be UTF-8 compatible

		}

		# state attributes
		self.is_converted_to_hdf5 = False
		self.is_read = False
		self.is_split_meshtallies = False
		self.parsed_results = False
		self.is_imported_from_hdf5 = False

	def __str__(self):
		"""Keep print(mf) short even when many tallies share the same fields."""
		return self.Describe(brief=True)

	def Describe(self, tally_id: int | None = None, *, brief: bool = False) -> str:
		"""Return an overview, or the tree for a single tally.

		print(mf)              shows a preview of the first six tallies.
		print(mf.Describe())   lists every tally and expands nested metadata.
		print(mf.Describe(34)) shows the fields of tally 34, including array shapes.
		Paths use mf as an example variable name. Unknown tally IDs raise KeyError.
		"""
		# Expand only the selected tally, including nested OpenMC info.
		if tally_id is not None:
			if self.results is None:
				raise KeyError(tally_id)
			return af.recursive_print_dict(
				{f'mf.results[{af._display_key(tally_id)}]': self.results[tally_id]}
			).rstrip('\n')

		# A fresh instance has no results yet. A parsed file may have zero tallies.
		metadata = af.recursive_print_dict(
			{'mf.metadata': self.metadata}, indent_level=1,
			max_depth=1 if brief else None,
		)
		lines = ['MeshtallyFile (shown as mf)', metadata.rstrip('\n')]
		if self.results is None:
			lines.append('| mf.results = None')
			return '\n'.join(lines)

		# Keep names and shapes together without walking every tally's contents.
		count = len(self.results)
		lines.append(f'| mf.results ({type(self.results).__name__}, len={count})')
		if self.results:
			limit = 6 if brief else count
			rows = islice(self.results.items(), limit)
			lines.append(f"| | {'Tally':<18} {'mean.shape':<20} name")
			for key, tally in rows:
				path = f'mf.results[{af._display_key(key)}]'
				shape = getattr(tally.get('mean'), 'shape', '?')
				lines.append(f"| | {path:<18} {str(shape):<20} {tally.get('name', '')!r}")
			if count > limit:
				noun = 'tally' if count - limit == 1 else 'tallies'
				lines.append(f'| | ... {count - limit} more {noun}')

			# Show one real set of keys, without assuming all tallies are alike.
			first = next(iter(self.results))
			fields = ', '.join(map(str, self.results[first]))
			example = af._display_key(first)
			lines.append(f'| Fields in mf.results[{example}]: {fields}')
			lines.append(f'Tally details: print(mf.Describe({example}))')
		if brief:
			lines.append('Full index and metadata: print(mf.Describe())')
		return '\n'.join(lines)

	@staticmethod
	def FromMCNP(filename:str, print_progress:bool=False, skip_tallies:list=[]): # (***)
		"""
		Returns a `MeshtallyFile` object generated by reading a MCNP output file (ASCII).
		eg.:
		`mf = MeshtallyFile.FromMCNP('my_mcnp.t')`

		Results are available as
		`mf.results`

		Tally IDs provided in `skip_tallies` will be skipped when parsing with _get_results().
		This is ment for debuging large meshtally files.
		"""
		mf = MeshtallyFile()
		mf.metadata['name'] = '.'.join(filename.split('.')[:-1]) # remove suffix from filename
		file_handle = open(filename, 'r')
		mf.file_text = file_handle.read()
		file_handle.close()

		mf.is_read = True
		_abs_path = os.path.abspath(filename) # TODO: replace all with os.path.abspath(filename)
		af._append_to_mf_log(mf,
			log_text=f'{(datetime.datetime.now())} read MCNP file={_abs_path} brana_version={__version__}')
		# mt.metadata['log'].append(
		# 	f'{(datetime.datetime.now())} read MCNP file={_abs_path} brana_version={__version__}')

		mf._split_meshtallies()

		mf._get_results(print_progress=print_progress, skip_tallies=skip_tallies) # (***)

		mf.metadata = af.normalize_types(mf.metadata)
		mf.results = af.normalize_types(mf.results)
		return mf


	def _split_meshtallies(self):
		"""
		Function for method `MeshtallyFile.FromMCNP()` to parse MCNP output.
		"""
		tally_block_matches = re.finditer(r'\n\s*Mesh Tally Number\s+(\d+)', self.file_text)
		block_splitpoints = [tbm.start() for tbm in tally_block_matches]
		self.text_blocks = af._split_list(self.file_text, block_splitpoints)
		self.metadata['header'] = re.split(r'\s*\n\s*', self.text_blocks[0]) # -- TODO if this is a np.array we get an error -- find out why
		# self.is_split_meshtallies = True

	def _get_results(self, print_progress:bool=False, skip_tallies:list=[]): # (***)
		"""
		Function for method `MeshtallyFile.FromMCNP()` to parse MCNP output.

		Results are stored in `MeshtallyFile.results` attribute.
		"""
		#	Warning: should only be used for small files. -- is this true ??
		#	`save_asattr` if true, the results will be saved as -- not implemented ??
		#	  `MeshtallyFile.results`. Otherwise as above

		results = {}
		# results['info'] = self.header

		for tb in self.text_blocks[1:]:

			mt = MeshTally(tb, print_progress=print_progress, skip_tallies=skip_tallies) # (***)
			if mt.skip: # (***)
				print(f'Warning! Skipping tally {mt.id}, as it was specified in {skip_tallies=}.') # (***)
				continue  # (***)

			mt.ReshapeResults()

			# print(f'{mt.info_text = }')

			results[mt.id] = {
				'name' : mt.name,
				'info' : re.findall(r'[^\n]+', mt.info_text), # re.split(r'\s*\n+\s*\n*\s*', mt.info_text, ),
				'x bins' : mt.x_bins,
				'y bins' : mt.y_bins,
				'z bins' : mt.z_bins,
				'en bins' : mt.en_bins,
				'mean' : mt.mean_4d,
				'rel unc' : mt.rel_unc_4d,
			}

		self.file_text = 'removed by MeshtallyFile.GetResults()'
		self.text_blocks = 'removed by MeshtallyFile.GetResults()'

		self.results = results
		self.parsed_results = True

		# return results

	@staticmethod
	def FromOpenMC(filename:str, name:str|None=None,
				   normalize_by_volume:bool = True):
		"""
		Load MeshtallyFile from openmc StatePoint.
		Will load only tallies that include a mesh filter.
		Warning, only tallies with scores = ['flux'] should be provided.


		Parameters
		----------
		`name` will be used for default export savename. 

		`normalize_by_volume` if set to True it will devide all results
		by the voxel volume. Useful for OpenMC-MCNP comparisons.
		"""



		mf = MeshtallyFile()
		if not name:
			# TODO = replace with handle which only changes the name if no savename is provided
			mf.metadata['name'] = '.'.join(filename.split('.')[:-1]) + '.mtf'
			# "mtf" is appended to avoid overrriding the initial statepoint.100.h5 file
		else:
			mf.metadata['name'] = name

		omf = OpenMCMeshtallyFile.from_statepoint(filename)

		omf.expand_dims()
		omf.move_mesh_axis(place_mesh='last') # TODO -- missing update for axis bins and axis labels in results[tally_id]['info']
		omf.squeeze_axis(dont_squeeze_mesh=True) # TODO -- missing update for axis bins and axis labels in results[tally_id]['info']
		if normalize_by_volume:
			omf.normalize_by_mesh_volume()

		mf.metadata['header'] = omf.header

		mf.results = {}
		for tid, tally in omf.tallies.items():
			mf.results[tid] = {
				'name' : tally['name'],
				'info' : {k : v for k,v in tally.items() if k not in ['results', 'name']},
				'mean' : tally['results']['mean'],
				'rel unc' : tally['results']['rel unc'],
			}
			for ax_label, ax_bins in tally['mesh grid'].items():
				mf.results[tid][f'{ax_label} bins'] = ax_bins

		_abs_path = os.path.abspath(filename)
		af._append_to_mf_log(mf,
			log_text=f'{(datetime.datetime.now())} read OpenMC file={_abs_path} brana_version={__version__}')

		mf.metadata = af.normalize_types(mf.metadata)
		mf.results = af.normalize_types(mf.results)
		return mf


	def ToHDF5(self, savename:str|None=None): #  print_structure=False
		"""
		Export `MeshtallyFile` object to HDF5 file.
		"""

		if not self.results: # TODO -- should we allow an export even if there are no results ?
			raise ValueError(
			"""Nothing to export to HDF5 since `MeshtallyFile.results` are not available.
			Has the meshtally been read from MCNP output yet? Use either:
				`MEshtallyFile.FromMCNP(filename)`
				OR
				`MeshtallyFile.FromHDF5(filename)`""")

		if not savename:
			savename = f'{self.metadata['name']}.h5'

		_abs_path = os.path.abspath(savename)
		af._append_to_mf_log(self,
			log_text=f'{(datetime.datetime.now())} export file={_abs_path} brana_version={__version__}')
		# self.metadata['log'].append(
		#	f'{(datetime.datetime.now())} export file={_abs_path} brana_version={__version__}')

		export_dict = {
			'metadata'				: self.metadata,
			'results'				: self.results,
			# 'is_converted_to_hdf5'	: self.is_converted_to_hdf5,
			# 'is_read'				: self.is_read,
			# 'is_split_meshtallies'	: self.is_split_meshtallies,
			# 'is_imported_from_hdf5'	: self.is_imported_from_hdf5,
		}

		with h5py.File(savename, 'w') as h5file:
			af.py_to_hdf5(h5file, name='MeshtallyFile', value=export_dict)

		self.is_converted_to_hdf5 = True

	@staticmethod
	def FromHDF5(filename:str):
		"""
		Initialize `MeshtallyFile` object from HDF5 file.
		"""

		with h5py.File(filename, mode='r') as h5file:
			import_dict = af.hdf5_to_py(h5file)

		meshtally_file = MeshtallyFile()

		meshtally_file.metadata = af.normalize_types(import_dict['MeshtallyFile']['metadata'])
		meshtally_file.results = af.normalize_types(import_dict['MeshtallyFile']['results'])

		# meshtally_file.is_read = True
		meshtally_file.is_imported_from_hdf5 = True
		_abs_path = os.path.abspath(filename)
		af._append_to_mf_log(meshtally_file,
			log_text=f'{(datetime.datetime.now())} import file={_abs_path} brana_version={__version__}')
		# meshtally_file.metadata['log'].append(
		# 	f'{(datetime.datetime.now())} import file={_abs_path} brana_version={__version__}')

		return meshtally_file

	@staticmethod
	def Merge(files:list, _level_of_recursion:int = 0):
		"""
		List of meshtally files, h5 files or list of `MeshtallyFile` object instances.

		Returns merged `MeshtallyFile` object.
		"""

		print('| '*_level_of_recursion + f'{files=}')

		if len(files) == 0:
			raise ValueError("MeshtalFile.Merge() function takes a list of multiple meshtally files as input.")

		elif len(files) == 1:
			return MeshtallyFile.init_from_type(files[0])

		elif len(files) > 2: # solve recursion tree
			N = len(files)
			print('| '*_level_of_recursion + f'first half: {files[:N//2]}')
			print('| '*_level_of_recursion + f'second half: {files[N//2:]}')
			first_half = MeshtallyFile.Merge(files[:N//2], _level_of_recursion=_level_of_recursion+1)
			second_half = MeshtallyFile.Merge(files[N//2:], _level_of_recursion=_level_of_recursion+1)
			return MeshtallyFile.Merge(files=[first_half, second_half], _level_of_recursion=_level_of_recursion+1)

		else:
			pass

		fileA = MeshtallyFile.init_from_type(files[0])
		fileB = MeshtallyFile.init_from_type(files[1])

		meshtally_file = MeshtallyFile()

		meshtally_file.metadata['name'] = f'({fileA.metadata['name']} merge {fileB.metadata['name']})'
		# meshtally_file.metadata['info'] = f'merged from {fileA.metadata['name']} and {fileB.metadata['name']}'
		meshtally_file.metadata['header'] = ['see header of parents']
		# _abs_path_A = os.path.join(os.getcwd(), 
		# _abs_path_B = os.path.join(os.getcwd(), fileB._get_merge_name())
		af._append_to_mf_log(meshtally_file,
			log_text=f'{(datetime.datetime.now())} merge file_A={fileA._get_merge_name()} file_B={fileA._get_merge_name()} brana_version={__version__}')
		# meshtally_file.metadata['log'].append(
		# 	f'{(datetime.datetime.now())} merge file_A={fileA._get_merge_name()} file_B={fileA._get_merge_name()} brana_version={__version__}')
		meshtally_file.metadata['parents'] = {
			'parent A' : fileA.metadata,
			'parent B' : fileB.metadata
		}

		results = {}
		for tally_id in fileA.results.keys():

			results[tally_id] = {}

			# copy all tally quantities except 'mean' and 'rel unc' from fileA
			for k in fileA.results[tally_id].keys():
				if k not in ['mean', 'rel unc']:
					try:
						results[tally_id][k] = fileA.results[tally_id][k]
					except KeyError:
						print(f'Tally {tally_id} is not abailable') # TODO fix -- fix what?

			# calculate optimally merged arrays
			merged, merged_std_dev = af.opt_merge_arrays(
				# mean values
				A=fileA.results[tally_id]['mean'],
				B=fileB.results[tally_id]['mean'],
				# standad deviation -- calcualted from rel uncertainty
				sigmaA=np.multiply(
					fileA.results[tally_id]['mean'],
					fileA.results[tally_id]['rel unc']),
				sigmaB=np.multiply(
					fileB.results[tally_id]['mean'],
					fileB.results[tally_id]['rel unc'])
			)

			results[tally_id]['mean'] = merged
			# where_non_zero = np.not_equal(merged, 0)
			results[tally_id]['rel unc'] = np.zeros(shape=merged.shape) # (****)
			np.divide( # (****)
				merged_std_dev, merged, # calculate rel unc form standard deviation # (****)
				out=results[tally_id]['rel unc'], # (****)
				where=merged != 0, # (****)
			) # (****)
			# results[tally_id]['rel unc'] = # CALCIULATE AND KEEP MCNP NOTATION FOR 0 PARTICLE RESULTS

		meshtally_file.results = af.normalize_types(results)
		meshtally_file.metadata = af.normalize_types(meshtally_file.metadata)

		return meshtally_file

	@staticmethod
	def init_from_type(meshtally):
		if isinstance(meshtally, MeshtallyFile):
			return meshtally

		if isinstance(meshtally, (os.PathLike, str)):
			pass
		else:
			raise TypeError(f'Meshtally object type not supported. You provided {type(meshtally)=}.')

		# Function argument is filename

		if meshtally.endswith(('.h5', '.H5', '.hdf5', '.HDF5')):
			# HDF5 filename
			h5file = h5py.File(meshtally)
			if 'MeshtallyFile' in list(h5file.keys()):
				# This is an exported MeshtallyFile
				h5file.close()
				mf = MeshtallyFile.FromHDF5(meshtally)
				return mf
			else:
				# This is an OpenMC statepoint file
				h5file.close()
				mf = MeshtallyFile.FromOpenMC(meshtally)
				return mf
		else:
			# non-HDF5 filename
			mf = MeshtallyFile.FromMCNP(meshtally)
			return mf


	def _get_merge_name(self):
		for l in self.metadata['log']:
			m = re.match(r'read (\w+) file=(.*) brana_version=', l)
			# group 1 is 'OpenMC' or 'MCNP'
			if m:
				return os.path.join(os.getcwd(), m.group(2))
		# else -- FromMCNP name not found. MeshtallyFile object was was made as merger.
		return self.metadata['name']
		# print('Warning! No birth name found in self.metadata["log"]. Searched for "read file=(.*) brana_version="')

	def SetComment(self, comment:str):
		"""
		User specified comment which will be stored in `MeshtallyFile.metadata['comment']`.

		Should be UTF-8 compatible.
		"""
		self.metadata['comment'] = comment

	def GetComment(self):
		"""
		Retrive user specified comment which is stored in `MeshtallyFile.metadata['comment']`.
		"""
		return self.metadata['comment']

	def Plot(self, tally_id, plt_axes, origin, ):
		raise NotImplementedError

	def ErrorHistogram(self, histogram_kwargs : dict = {'bins' : 10}):
		"""
		Retrives distribution of errors in Meshtally results.
		Used to evaluate the statistics of meshtally results.
		Recomended to be used after running MeshtallyFile.Merge().

		Paranmeters
		-----------
		`histogram_kwargs` are passed to `np.histogram()`

		Returns
		-------
		tuple `(hist, bin_edges)` from `np.histogram()`.

		Examples
		--------
		>>> import matplotlib.pyplot as plt
		>>> mf = MeshtallyFile.fromMCNP('my_file')
		>>> h, be = mf.error_histogram()
		>>> plt.stairs(h, be)
		"""
		errors = np.array([])
		for tally in self.results.values():
			errors = np.concat((errors, tally['rel unc'].flatten()))
		bin_edges, histogram = np.histogram(errors, **histogram_kwargs)
		return (bin_edges, histogram)


class MeshTally:
	"""
	This is ment for parsing only. Not for storing tally data by the user.

	Used by `MeshtallyFile._get_results()`.
	"""

	def __init__(self, whole_tally_text:str, print_progress:bool=True, skip_tallies:list=[]): # (***)

		match_split = re.search(r'\s+Result\s+Rel Error\s*\n', whole_tally_text)
		self.info_text = whole_tally_text[:match_split.end()]

		self.id = int(re.search(r'Mesh Tally Number\s+(\d+)\s*\n', self.info_text).group(1))

		self.skip = False # (***)
		if self.id in skip_tallies: # (***)
			self.skip = True # (***)
			return # (***)

		_name = re.search(r'Mesh Tally Number\s+\d+\s*\n\s*([^\n]+)', self.info_text).group(1)
		_empty_spaces = re.search(r'\s*$', _name)
		self.name = _name[:_empty_spaces.start()]

		if print_progress: print(f'\nmesh tally {self.id} : {self.name}')

		# TODO -- accept also cylindrical meshes -- there is the same pattern here

		self.x_bins = np.array([float(s) for s in re.split(r'\s+', re.search(r'X direction:\s+(.*)\n', self.info_text).group(1))])
		self.y_bins = np.array([float(s) for s in re.split(r'\s+', re.search(r'Y direction:\s+(.*)\n', self.info_text).group(1))])
		self.z_bins = np.array([float(s) for s in re.split(r'\s+', re.search(r'Z direction:\s+(.*)\n', self.info_text).group(1))])
		self.en_bins = np.array([float(s) for s in re.split(r'\s+', re.search(r'Energy bin boundaries:\s+(.*)\n', self.info_text).group(1))])

		self.x_locs = np.average(np.array([self.x_bins[:-1], self.x_bins[1:]]), axis=0)
		self.y_locs = np.average(np.array([self.y_bins[:-1], self.y_bins[1:]]), axis=0)
		self.z_locs = np.average(np.array([self.z_bins[:-1], self.z_bins[1:]]), axis=0)

		rows = []
		results_lines = re.split(r'\n', whole_tally_text[match_split.end():])
		N = len(results_lines)
		for n,line in enumerate(results_lines):
			try:
				if n % int(N/100) == 0 and print_progress:
					print(f'  reading results ... {n/N*100:.0f} %', end='\r')
			except ZeroDivisionError: pass # this occurs for 1-voxel meshtallies
			# SKIP BLANK LINE
			if re.search(r'\S', line):
				# KEEP ONLY RESULT AND RELATIVE ERROR
				rows.append(  [ float(s) for s in re.split(r'\s+', line)[-2:] ]  )
			else:
				continue
		if print_progress: print('  reading results ... 100 %', end='\r')
		if print_progress: print('\n')

		self.results = np.array(rows)

	def ReshapeResults(self):
		"""
		Used by `MeshtallyFile._get_results()`.
		"""

		if len(self.en_bins) <= 2:
			en_lines = 1
		else:
			en_lines = len(self.en_bins)

		mesh_shape = (en_lines, len(self.x_bins)-1, len(self.y_bins)-1, len(self.z_bins)-1) # not considering energy bins
		meshtally_shape = (en_lines, mesh_shape[1], mesh_shape[2], mesh_shape[3], -1)  # not considering energy bins

		results_4d = self.results.reshape(meshtally_shape)

		self.mean_4d = results_4d[:,:,:,:,-2]
		self.rel_unc_4d =   results_4d[:,:,:,:,-1]


