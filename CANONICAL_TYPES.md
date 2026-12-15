# Canonical Python and HDF5 types in Brana

Brana uses a **canonical in-memory representation** for `MeshtallyFile.metadata`
and `MeshtallyFile.results`. It is independent of the source file format:
`FromMCNP()` and `FromOpenMC()` normalize their final Python payloads, and
`FromHDF5()` normalizes values from the HDF5 reader.

The conversion is performed by `brana.aux_functions.normalize_types()`.
It is applied **after the input parser has finished its numerical operations**
(reshaping, mesh-axis movement and optional volume normalization).
The general-purpose `py_to_hdf5()` and `hdf5_to_py()` functions do not have a
special branch for a value named `log`.

## Type mapping

| Incoming Python/HDF5 value | Canonical Python representation | Brana HDF5 export |
| --- | --- | --- |
| `dict` / ordinary HDF5 group | `dict` (keys preserved) | Group |
| Built-in number or Boolean | `int`, `float`, `bool`, `complex` | Attribute |
| NumPy numerical scalar / scalar dataset, shape `()` | Built-in numerical scalar | Attribute |
| Scalar `str` / UTF-8 bytes / scalar string dataset | Built-in Unicode `str` | UTF-8 string attribute |
| Regular numerical `list` or `tuple` | Numeric `np.ndarray` | Dataset |
| Numeric or Boolean `np.ndarray` (non-scalar) | Same array, shape and dtype preserved | Dataset |
| Regular string `list` or `tuple` | `np.ndarray`, dtype `object`, elements are Python `str` | UTF-8 string dataset |
| NumPy Unicode (`U`), byte string (`S`), native string (`T`), or object string array | `np.ndarray`, dtype `object`, elements are Python `str` | UTF-8 string dataset |
| Rectangular nested list/tuple | Multidimensional `np.ndarray` | Dataset |
| Ragged or heterogeneous sequence | `list` with recursively normalized members | Tagged group; see below |
| `None` | `None` | Tagged group; see below |
| Structured NumPy array (compound dtype) | Array with original compound dtype and shape | HDF5 compound dataset |

- A zero-dimensional array becomes a scalar. A shape `(1,)` array **remains**
  a one-element array, and all non-scalar array dimensions are retained.
- Regular non-string arrays keep their NumPy dtype, including numerical width.
  Python scalar values intentionally have built-in types; an original NumPy
  scalar's exact `float32`/`uint32` etc. type is not retained.
- Plain Python sequences are normalized only when they can be stored in a
  regular array. Mixed text and numbers, such as `[1, 'one']`, remain a list:
  the integer is **not** silently converted into `'1'`.
- An empty bare `[]` is taken to mean an empty `float64` array, as for NumPy's
  `np.asarray([])`. To express an empty string array, use
  `np.asarray([], dtype=object)`; this is also the default type of `log`.
- Invalid UTF-8 byte strings raise decoding errors; arbitrary binary blobs
  need an explicit separate representation.

## Log entries

`metadata['log']` is **not a serialization exception**. It is an ordinary
one-dimensional object-dtype string array and uses exactly the same HDF5
string-dataset handling as any other string array. The application-specific
`_append_to_mf_log()` function adds an entry while preserving this dtype:

```python
import numpy as np
mf.metadata['log']  # np.ndarray, dtype=object, elements are Python str
```

Each `FromMCNP()` / `FromOpenMC()` adds one read entry. Every `ToHDF5()` adds
one export entry, and `FromHDF5()` adds one import entry. The five stages of
the regression test contain 1, 2, 3, 4 and 5 log entries respectively.

## Ragged / heterogeneous lists and None

HDF5 datasets are rectangular and homogeneous. A list that cannot safely be
represented as an ordinary array is written as an HDF5 group with reserved
attributes:

```text
my_ragged_list/                 (group)
	attrs['__brana_kind__']   = 'list'
	attrs['__brana_length__'] = 3
	0                         (dataset/group/attribute)
	1                         (dataset/group/attribute)
	2                         (dataset/group/attribute)
```

Each list element is recursively written; scalar elements are attributes of
the list group, and compound elements are child datasets/groups. The loader
reads them by their numeric index, never by HDF5 name sorting. `None` uses a
small group whose `__brana_kind__` attribute is `'none'`.
These two attribute names are reserved by Brana on tagged groups.

Nested lists that *are* rectangular are converted to real NumPy arrays. For a
ragged list, inner regular sequences may separately become NumPy arrays.
This preserves the canonical representation, not the original sequence type.

## Application-specific naming, separate from types

The existing `MeshtallyFile.results` dictionary has integer tally IDs. On
export, an integer key `14` in `results` is named `tally 14` in HDF5;
import reverses that naming only within `results`. This is a key naming rule,
not a rule for how Python values map to HDF5 datasets. (The upstream source
included in this archive still calls the attribute **`results`**, not `tallies`.)

## What the round trip preserves

Strict equality here means the same keys, Python container types, NumPy array
dtypes and shapes, and identical stored values for `metadata` (excluding the
intentional log additions) and `results`. The `metadata['log']` container type
itself is also required to remain an object-dtype NumPy array of strings.

Transient parsing/import flags (`is_read`, `parsed_results`,
`is_imported_from_hdf5`, etc.) and temporary input-file buffers are not in
the HDF5 payload. They describe the *current object's lifecycle* and are not
expected to match between newly parsed and re-imported instances.

The Brana HDF5 file is not intended to reproduce the original OpenMC
statepoint HDF5 schema, HDF5 chunking/compression, or arbitrary HDF5 special
types (references, variable-length numeric datasets, etc.).

## Regression tests

Install in editable mode:

```bash
python -m pip install -e .
```

Run the focused serialization tests (no external files needed):

```bash
python -m unittest discover -s tests -p 'test_canonical_types.py'
```

Run the complete 5-stage round trip for the two sample output files:

```bash
python tests/test_brana_roundtrip.py \\
	--openmc /path/to/statepoint.100.h5 \\
	--mcnp /path/to/meshtal_for_testing.t \\
	--output-dir ./test_output
```

This test is **strict by default** and verifies parse -> export -> import ->
export -> import. Use `--values-only` if exact type checks are intentionally
not required for some experiment. The sample input files are not included in
the source archive.
