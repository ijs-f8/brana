#!/usr/bin/env python3
"""End-to-end Brana serialization test.

Sequence for each input:
	FromOpenMC/FromMCNP -> ToHDF5 -> FromHDF5 -> ToHDF5 -> FromHDF5

Compares ALL persistent MeshtallyFile attributes, recursively, excluding only
metadata['log']. Checks that each operation appends the expected log message.
Runtime/lifecycle flags are reported separately because these change by design.

Examples:
	python test_brana_roundtrip.py \
		--openmc statepoint.100.h5 --mcnp meshtal_for_testing.t
	python test_brana_roundtrip.py --openmc statepoint.100.h5 --strict-types
"""

from __future__ import annotations

import argparse
import copy
import contextlib
import sys
import traceback
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import brana
from brana import MeshtallyFile


# These describe the process, not the payload stored by ToHDF5().
TRANSIENT_ATTRIBUTES = {
	"file_text", "text_blocks", "is_converted_to_hdf5", "is_read",
	"is_split_meshtallies", "parsed_results", "is_imported_from_hdf5",
}


class Comparison:
	def __init__(self, *, strict_types: bool = False, limit: int = 20):
		self.strict_types = strict_types
		self.limit = limit
		self.errors: list[str] = []
		self.changes: Counter[str] = Counter()
		self.examples: list[str] = []
		self.compared_arrays = 0

	def fail(self, path: str, message: str):
		self.errors.append(f"{path}: {message}")

	def representation_change(self, path: str, before: Any, after: Any):
		a, b = type(before).__name__, type(after).__name__
		if a == b and isinstance(before, np.ndarray) and isinstance(after, np.ndarray):
			if before.dtype == after.dtype:
				return
			description = f"ndarray {before.dtype} -> {after.dtype}"
		elif a != b:
			description = f"{a} -> {b}"
		else:
			return
		self.changes[description] += 1
		if len(self.examples) < self.limit:
			self.examples.append(f"{path}: {description}")
		if self.strict_types:
			self.fail(path, f"type changed ({description})")

	def compare(self, before: Any, after: Any, path: str = "object"):
		if isinstance(before, Mapping) and isinstance(after, Mapping):
			self.representation_change(path, before, after)
			missing, extra = before.keys() - after.keys(), after.keys() - before.keys()
			if missing:
				self.fail(path, f"missing keys {sorted(map(repr, missing))[:8]}")
			if extra:
				self.fail(path, f"unexpected keys {sorted(map(repr, extra))[:8]}")
			for key in before.keys() & after.keys():
				self.compare(before[key], after[key], f"{path}[{key!r}]")
			return

		# Any ndarray stays shape-sensitive. A list/tuple may be reloaded as an
		# ndarray by the current Brana HDF5 writer; that is reported separately.
		if isinstance(before, np.ndarray) or isinstance(after, np.ndarray):
			self.representation_change(path, before, after)
			try:
				a = np.asarray(before)
				b = np.asarray(after)
			except (TypeError, ValueError) as exc:
				self.fail(path, f"cannot compare as arrays: {exc}")
				return
			if a.shape != b.shape:
				self.fail(path, f"array shape {a.shape} != {b.shape}")
				return
			self.compared_arrays += 1
			try:
				if a.dtype.names is not None or b.dtype.names is not None:
					equal = np.array_equal(a, b)
				elif a.dtype.kind in "fc" and b.dtype.kind in "fc":
					equal = np.array_equal(a, b, equal_nan=True)
				else:
					equal = np.array_equal(a, b)
			except (TypeError, ValueError) as exc:
				self.fail(path, f"array equality failed: {exc}")
				return
			if not equal:
				self.fail(path, f"array values differ (shape={a.shape}, dtype={a.dtype} / {b.dtype})")
			return

		if isinstance(before, (list, tuple)) or isinstance(after, (list, tuple)):
			if not isinstance(before, (list, tuple)) or not isinstance(after, (list, tuple)):
				self.fail(path, f"sequence changed to non-sequence: {type(before)} / {type(after)}")
				return
			self.representation_change(path, before, after)
			if len(before) != len(after):
				self.fail(path, f"sequence length {len(before)} != {len(after)}")
				return
			for i, (a, b) in enumerate(zip(before, after)):
				self.compare(a, b, f"{path}[{i}]")
			return

		self.representation_change(path, before, after)
		try:
			equal = bool(before == after)
			if not equal and isinstance(before, (float, complex, np.floating, np.complexfloating)):
				# Identically located NaNs count as equal in a round trip.
				equal = bool(np.array_equal(np.asarray(before), np.asarray(after), equal_nan=True))
		except (TypeError, ValueError) as exc:
			self.fail(path, f"scalar equality failed: {exc}")
			return
		if not equal:
			self.fail(path, f"values differ: {before!r} != {after!r}")


def persistent_payload(mf: MeshtallyFile) -> dict:
	"""All instance attributes except known lifecycle state and the log."""
	payload = {k: v for k, v in vars(mf).items() if k not in TRANSIENT_ATTRIBUTES}
	if "metadata" not in payload:
		raise AssertionError("MeshtallyFile has no .metadata")
	payload["metadata"] = {k: v for k, v in mf.metadata.items() if k != "log"}
	return payload


def log_as_list(mf: MeshtallyFile) -> list[str]:
	"""Assert log uses the same canonical object string array as other text."""
	log = mf.metadata["log"]
	if not isinstance(log, np.ndarray) or log.ndim != 1 or log.dtype != object:
		raise AssertionError(f"metadata['log'] must be a 1D object-dtype ndarray, got {type(log).__name__} ({getattr(log, 'dtype', None)})")
	if not all(isinstance(item, str) for item in log):
		raise AssertionError("metadata['log'] contains a non-str entry")
	return log.tolist()


def check_log_update(before: list[str], after: list[str], operation: str):
	if len(after) != len(before) + 1:
		raise AssertionError(f"{operation}: expected 1 new log entry, found {len(after) - len(before)}")
	if after[:len(before)] != before:
		raise AssertionError(f"{operation}: earlier log entries changed")
	if f" {operation} file=" not in after[-1]:
		raise AssertionError(f"{operation}: unexpected new entry: {after[-1]!r}")


def report_comparison(label: str, baseline: dict, mf: MeshtallyFile,
					  *, strict_types: bool) -> int:
	cmp = Comparison(strict_types=strict_types)
	cmp.compare(baseline, persistent_payload(mf), path="MeshtallyFile")
	status = "PASS" if not cmp.errors else "FAIL"
	print(f"  {label}: {status}; {cmp.compared_arrays} array comparisons; "
		  f"{sum(cmp.changes.values())} representation changes", flush=True)
	if cmp.changes:
		print("    Representation changes:", dict(cmp.changes.most_common(6)), flush=True)
		for example in cmp.examples[:5]:
			print("      ", example, flush=True)
	for issue in cmp.errors[:20]:
		print("    ERROR:", issue, flush=True)
	if len(cmp.errors) > 20:
		print(f"    ... {len(cmp.errors) - 20} additional errors", flush=True)
	return len(cmp.errors)


def report_lifecycle(original: MeshtallyFile, final: MeshtallyFile):
	differences = [
		f"{key}: {vars(original).get(key)!r} -> {vars(final).get(key)!r}"
		for key in sorted(TRANSIENT_ATTRIBUTES)
		if vars(original).get(key) != vars(final).get(key)
	]
	if differences:
		print("  Lifecycle attributes (not serialized; expected to differ):")
		for item in differences:
			print("   ", item)


def run_one(label: str, input_file: Path, output_dir: Path,
			*, strict_types: bool = False) -> int:
	print(f"\n=== {label} ===", flush=True)
	print(f"  Input: {input_file}", flush=True)
	if not input_file.is_file():
		print(f"  ERROR: input file not found: {input_file}")
		return 1
	loader = MeshtallyFile.FromOpenMC if label == "OpenMC" else MeshtallyFile.FromMCNP
	path1 = output_dir / f"{label.lower()}_export1.h5"
	path2 = output_dir / f"{label.lower()}_export2.h5"
	try:
		with (output_dir / f"{label.lower()}_read.stdout.log").open("w") as output:
			with contextlib.redirect_stdout(output):
				original = loader(str(input_file))
		tally_dict = getattr(original, "tallies", None)
		if tally_dict is None:
			tally_dict = getattr(original, "results", None)
		print(f"  Read: PASS ({len(tally_dict)} tallies)", flush=True)
		baseline = copy.deepcopy(persistent_payload(original))
		log0 = log_as_list(original)

		with (output_dir / f"{label.lower()}_export1.stdout.log").open("w") as output:
			with contextlib.redirect_stdout(output):
				original.ToHDF5(str(path1))
		log1 = log_as_list(original)
		check_log_update(log0, log1, "export")
		print(f"  Export 1: PASS ({path1.stat().st_size:,} bytes)", flush=True)
		errors = report_comparison("Original after export 1", baseline, original,
								   strict_types=strict_types)

		with (output_dir / f"{label.lower()}_import1.stdout.log").open("w") as output:
			with contextlib.redirect_stdout(output):
				restored1 = MeshtallyFile.FromHDF5(str(path1))
		log2 = log_as_list(restored1)
		check_log_update(log1, log2, "import")
		print("  Import 1: PASS", flush=True)
		errors += report_comparison("Original vs import 1", baseline, restored1,
									strict_types=strict_types)

		with (output_dir / f"{label.lower()}_export2.stdout.log").open("w") as output:
			with contextlib.redirect_stdout(output):
				restored1.ToHDF5(str(path2))
		log3 = log_as_list(restored1)
		check_log_update(log2, log3, "export")
		print(f"  Export 2: PASS ({path2.stat().st_size:,} bytes)", flush=True)
		errors += report_comparison("Import 1 after export 2", baseline, restored1,
									strict_types=strict_types)

		with (output_dir / f"{label.lower()}_import2.stdout.log").open("w") as output:
			with contextlib.redirect_stdout(output):
				restored2 = MeshtallyFile.FromHDF5(str(path2))
		log4 = log_as_list(restored2)
		check_log_update(log3, log4, "import")
		print("  Import 2: PASS", flush=True)
		errors += report_comparison("Original vs import 2", baseline, restored2,
									strict_types=strict_types)
		errors += report_comparison("Import 1 vs import 2", persistent_payload(restored1),
									restored2, strict_types=strict_types)

		print(f"  Log lengths: {len(log0)} -> {len(log1)} -> {len(log2)} -> "
			  f"{len(log3)} -> {len(log4)}", flush=True)
		report_lifecycle(original, restored2)
		print(f"  {label} RESULT: {'PASS' if errors == 0 else 'FAIL'} ({errors} mismatches)",
			  flush=True)
		return int(errors > 0)

	except Exception:
		print(f"  {label} RESULT: FAIL (exception)", flush=True)
		traceback.print_exc()
		return 1


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__,
									 formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--openmc", type=Path, help="OpenMC statepoint HDF5 input")
	parser.add_argument("--mcnp", type=Path, help="MCNP meshtally .t input")
	parser.add_argument("--output-dir", type=Path, default=Path("brana_roundtrip_output"),
						help="Directory for the two exported HDF5 files per input")
	parser.add_argument("--strict-types", dest="strict_types", action="store_true", default=True,
						help="Check exact Python types and NumPy dtypes (default)")
	parser.add_argument("--values-only", dest="strict_types", action="store_false",
						help="Disable exact Python type and NumPy dtype checks")
	args = parser.parse_args()

	if args.openmc is None and args.mcnp is None:
		parser.error("provide at least one of --openmc or --mcnp")
	args.output_dir.mkdir(parents=True, exist_ok=True)
	print(f"Brana {brana.__version__}, imported from {Path(brana.__file__).resolve()}", flush=True)
	print(f"NumPy {np.__version__}", flush=True)
	fails = 0
	if args.openmc:
		fails += run_one("OpenMC", args.openmc.resolve(), args.output_dir,
						 strict_types=args.strict_types)
	if args.mcnp:
		fails += run_one("MCNP", args.mcnp.resolve(), args.output_dir,
						 strict_types=args.strict_types)
	print(f"\nOVERALL: {'PASS' if fails == 0 else 'FAIL'}", flush=True)
	return int(fails > 0)


if __name__ == "__main__":
	sys.exit(main())
