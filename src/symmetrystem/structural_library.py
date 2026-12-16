"""Training-only structural reference library and local external-data adapters.

The library stores source cells unchanged alongside symmetry-derived views. Its
projected descriptors assume fractional axes 0/1 span the image and axis 2 is
aperiodic, matching the current SymmetrySTEM label convention.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import spglib
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Element, Lattice, Structure

from symmetrystem.parsing import ParsedStructure
from symmetrystem.symmetry import determine_symmetry, to_spglib_cell

SYMMETRY_TOLERANCE_ANGSTROM = 0.01
SYMMETRY_ANGLE_TOLERANCE_DEG = -1.0
APERIODIC_AXIS = 2
TOLERANCE_SWEEP_ANGSTROM = (0.001, 0.005, 0.01, 0.02, 0.05, 0.1)
MATCHER_PARAMETERS = {
    "ltol": 0.02,
    "stol": 0.10,
    "angle_tol": 1.0,
    "primitive_cell": True,
    "scale": False,
    "attempt_supercell": False,
}


@dataclass(frozen=True)
class ExternalStructureRecord:
    """A parsed external record; constructing it does not add it to the library."""

    source: str
    source_record_id: str
    structure: Structure
    dataset_revision: str | None = None
    license_status: str = "unverified"
    source_metadata: dict[str, Any] = field(default_factory=dict)


def parsed_to_pymatgen(structure: ParsedStructure) -> Structure:
    """Convert parsed answer data to pymatgen while retaining its cell setting."""
    lattice = Lattice.from_parameters(
        *structure.lattice_lengths_angstrom, *structure.lattice_angles_deg
    )
    return Structure(lattice, structure.species, structure.fractional_coordinates)


def _reduced_composition(structure: Structure) -> tuple[tuple[str, int], ...]:
    counts = Counter(str(site.specie.symbol) for site in structure)
    divisor = gcd(*counts.values())
    return tuple(sorted((symbol, count // divisor) for symbol, count in counts.items()))


def canonical_structure_hash(structure: Structure) -> str:
    """Hash an atom-order-independent source-cell fingerprint at answer precision."""
    lattice = np.asarray(structure.lattice.matrix, dtype=float)

    def rounded(value: float) -> float:
        result = round(float(value), 3)
        return 0.0 if result == 0 else result

    sites = sorted(
        (
            str(site.specie.symbol),
            *(rounded(float(value) % 1.0) % 1.0 for value in site.frac_coords),
        )
        for site in structure
    )
    fingerprint = {
        "lattice_angstrom_rounded_0p001": [
            [rounded(value) for value in row] for row in lattice
        ],
        "sites_fractional_rounded_0p001": sites,
    }
    serialized = json.dumps(fingerprint, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _symmetry_metadata(structure: ParsedStructure) -> dict[str, Any]:
    """Calculate the classifier's labels and explicit label-stability diagnostics."""
    labels = determine_symmetry(
        structure,
        symprec_angstrom=SYMMETRY_TOLERANCE_ANGSTROM,
        angle_tolerance_deg=SYMMETRY_ANGLE_TOLERANCE_DEG,
        aperiodic_axis=APERIODIC_AXIS,
    )
    cell = to_spglib_cell(structure)
    dataset = spglib.get_symmetry_dataset(
        cell,
        symprec=SYMMETRY_TOLERANCE_ANGSTROM,
        angle_tolerance=SYMMETRY_ANGLE_TOLERANCE_DEG,
    )
    layer_dataset = spglib.get_symmetry_layerdataset(
        cell,
        aperiodic_dir=APERIODIC_AXIS,
        symprec=SYMMETRY_TOLERANCE_ANGSTROM,
    )
    sweep: list[dict[str, int | float | None]] = []
    for tolerance in TOLERANCE_SWEEP_ANGSTROM:
        tolerance_labels = determine_symmetry(
            structure,
            symprec_angstrom=tolerance,
            angle_tolerance_deg=SYMMETRY_ANGLE_TOLERANCE_DEG,
            aperiodic_axis=APERIODIC_AXIS,
        )
        sweep.append(
            {
                "symprec_angstrom": tolerance,
                "space_group_number": tolerance_labels.space_group_number,
                "layer_group_number": tolerance_labels.layer_group_number,
            }
        )
    space_values = {item["space_group_number"] for item in sweep}
    layer_values = {item["layer_group_number"] for item in sweep}
    primitive = spglib.standardize_cell(
        cell,
        to_primitive=True,
        no_idealize=True,
        symprec=SYMMETRY_TOLERANCE_ANGSTROM,
        angle_tolerance=SYMMETRY_ANGLE_TOLERANCE_DEG,
    )
    primitive_dict = None
    if primitive is not None:
        primitive_lattice, primitive_positions, primitive_numbers = primitive
        primitive_dict = {
            "meaning": "3D spglib primitive cell; original layer-oriented cell remains canonical",
            "lattice_matrix_angstrom": np.asarray(primitive_lattice).tolist(),
            "fractional_coordinates": np.asarray(primitive_positions).tolist(),
            "atomic_numbers": np.asarray(primitive_numbers, dtype=int).tolist(),
        }
    return {
        "space_group_number": labels.space_group_number,
        "layer_group_number": labels.layer_group_number,
        "symprec_angstrom": SYMMETRY_TOLERANCE_ANGSTROM,
        "angle_tolerance_degree": SYMMETRY_ANGLE_TOLERANCE_DEG,
        "aperiodic_axis_zero_based": APERIODIC_AXIS,
        "international_symbol": None if dataset is None else str(dataset.international),
        "hall_symbol": None if dataset is None else str(dataset.hall),
        "hall_number": None if dataset is None else int(dataset.hall_number),
        "wyckoff_letters_by_input_site": (
            None if dataset is None else [str(letter) for letter in dataset.wyckoffs]
        ),
        "equivalent_atom_indices": (
            None if dataset is None else np.asarray(dataset.equivalent_atoms, dtype=int).tolist()
        ),
        "mapping_to_primitive": (
            None if dataset is None else np.asarray(dataset.mapping_to_primitive, dtype=int).tolist()
        ),
        "layer_group_hall_number": (
            None if layer_dataset is None else int(layer_dataset.hall_number)
        ),
        "tolerance_sweep": sweep,
        "reliability": {
            "status": (
                "stable_over_tested_tolerances"
                if len(space_values) == len(layer_values) == 1
                and None not in space_values
                and None not in layer_values
                else "tolerance_sensitive_or_incomplete"
            ),
            "space_group_unique_labels": sorted(v for v in space_values if v is not None),
            "layer_group_unique_labels": sorted(v for v in layer_values if v is not None),
            "interpretation": "stability diagnostic, not independent proof of physical correctness",
        },
        "primitive_structure": primitive_dict,
    }


def _projected_column_data(
    structure: Structure,
) -> tuple[list[str], list[list[float]], list[float], list[dict[str, Any]]]:
    """Group sites by rounded fractional x/y and derive occupancy and Z^1.7 rows."""
    element_symbols = sorted(
        {str(specie.symbol) for site in structure for specie in site.species}
    )
    symbol_index = {symbol: index for index, symbol in enumerate(element_symbols)}
    grouped: dict[tuple[float, float], np.ndarray] = {}
    for site in structure:
        xy = tuple((round(float(value) % 1.0, 3) % 1.0) for value in site.frac_coords[:2])
        occupancy = grouped.setdefault(xy, np.zeros(len(element_symbols), dtype=float))
        for specie, occupancy_fraction in site.species.items():
            occupancy[symbol_index[str(specie.symbol)]] += float(occupancy_fraction)
    columns = []
    occupancy_matrix = []
    intensity_signature = []
    z_by_symbol = {
        str(specie.symbol): int(specie.Z)
        for site in structure
        for specie in site.species
    }
    for xy, occupancies in sorted(grouped.items()):
        weights = [
            occupancies[index] * z_by_symbol[symbol] ** 1.7
            for index, symbol in enumerate(element_symbols)
        ]
        total_weight = float(sum(weights))
        columns.append({"fractional_xy": list(xy), "relative_weight_z1p7": total_weight})
        occupancy_matrix.append(occupancies.tolist())
        intensity_signature.append(total_weight)
    return element_symbols, occupancy_matrix, intensity_signature, columns


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA foreign_keys = ON;
        CREATE TABLE IF NOT EXISTS library_metadata (
            key TEXT PRIMARY KEY,
            value_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS prototypes (
            prototype_id TEXT PRIMARY KEY,
            canonical_hash TEXT NOT NULL,
            formula TEXT NOT NULL,
            space_group_number INTEGER,
            layer_group_number INTEGER,
            species_count INTEGER NOT NULL,
            full_structure_json TEXT NOT NULL,
            primitive_structure_json TEXT,
            symmetry_metadata_json TEXT NOT NULL,
            species_counts_json TEXT NOT NULL,
            wyckoff_positions_json TEXT,
            lattice_geometry_json TEXT NOT NULL,
            projected_column_positions_json TEXT NOT NULL,
            element_symbols_json TEXT NOT NULL,
            occupancy_matrix_json TEXT NOT NULL,
            pics_intensity_signature_json TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_prototypes_space_group
            ON prototypes(space_group_number);
        CREATE INDEX IF NOT EXISTS idx_prototypes_layer_group
            ON prototypes(layer_group_number);
        CREATE INDEX IF NOT EXISTS idx_prototypes_formula
            ON prototypes(formula);
        CREATE TABLE IF NOT EXISTS source_records (
            source_record_key TEXT PRIMARY KEY,
            prototype_id TEXT NOT NULL REFERENCES prototypes(prototype_id),
            source_name TEXT NOT NULL,
            source_record_id TEXT NOT NULL,
            dataset_revision TEXT,
            source_split TEXT NOT NULL,
            license_status TEXT NOT NULL,
            source_metadata_json TEXT NOT NULL DEFAULT '{}'
        );
        CREATE INDEX IF NOT EXISTS idx_sources_prototype
            ON source_records(prototype_id);
        """
    )


def _duplicate_groups(records: list[dict[str, Any]]) -> list[list[int]]:
    """Group chemically equivalent records, comparing training records only."""
    if not records:
        return []
    parent = list(range(len(records)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[max(root_left, root_right)] = min(root_left, root_right)

    hashes: dict[str, int] = {}
    buckets: dict[tuple[tuple[str, int], ...], list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        structure = record["pymatgen_structure"]
        fingerprint = canonical_structure_hash(structure)
        if fingerprint in hashes:
            union(index, hashes[fingerprint])
        else:
            hashes[fingerprint] = index
        buckets[_reduced_composition(structure)].append(index)

    matcher = StructureMatcher(**MATCHER_PARAMETERS)
    for bucket_indices in buckets.values():
        for offset, left in enumerate(bucket_indices):
            for right in bucket_indices[offset + 1 :]:
                if find(left) == find(right):
                    continue
                if matcher.fit(
                    records[left]["pymatgen_structure"],
                    records[right]["pymatgen_structure"],
                ):
                    union(left, right)
    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(records)):
        groups[find(index)].append(index)
    return list(groups.values())


def build_internal_training_library(
    train_records: list[dict[str, Any]],
    database_path: str | Path,
    *,
    dataset_revision: str,
) -> dict[str, Any]:
    """Create a local SQLite prototype library using only supplied train rows."""
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    prepared = []
    for record in train_records:
        parsed = record["structure"]
        prepared.append(
            {
                "record": record,
                "parsed": parsed,
                "pymatgen_structure": parsed_to_pymatgen(parsed),
            }
        )
    groups = _duplicate_groups(prepared)
    connection = sqlite3.connect(path)
    try:
        _create_schema(connection)
        with connection:
            metadata = {
                "schema_version": 1,
                "source": "MicroscopyGPT official train split only",
                "dataset_revision": dataset_revision,
                "official_test_accessed": False,
                "prototype_count": len(groups),
                "source_record_count": len(prepared),
                "duplicate_matcher": MATCHER_PARAMETERS,
                "space_group_method": "symmetrystem.symmetry.determine_symmetry",
                "space_group_symprec_angstrom": SYMMETRY_TOLERANCE_ANGSTROM,
                "space_group_angle_tolerance_degree": SYMMETRY_ANGLE_TOLERANCE_DEG,
                "layer_group_aperiodic_axis_zero_based": APERIODIC_AXIS,
                "projection_convention": "fractional axes 0/1 in plane; axis 2 aperiodic",
                "intensity_signature": "relative structural sum of occupancy * Z^1.7; not absolute PICS",
            }
            connection.executemany(
                "INSERT INTO library_metadata(key, value_json) VALUES (?, ?)",
                [(key, json.dumps(value, sort_keys=True)) for key, value in metadata.items()],
            )
            for indices in groups:
                representative = prepared[indices[0]]
                record = representative["record"]
                parsed = representative["parsed"]
                structure = representative["pymatgen_structure"]
                canonical_hash = canonical_structure_hash(structure)
                prototype_id = f"internal-{canonical_hash[:20]}"
                symmetry = _symmetry_metadata(parsed)
                symbols, occupancy_matrix, pics_signature, columns = _projected_column_data(
                    structure
                )
                counts = Counter(str(site.specie.symbol) for site in structure)
                full_structure = structure.as_dict()
                primitive_structure = symmetry.pop("primitive_structure")
                lattice = {
                    "matrix_angstrom": np.asarray(structure.lattice.matrix).tolist(),
                    "lengths_angstrom": list(structure.lattice.abc),
                    "angles_degree": list(structure.lattice.angles),
                    "original_cell_setting_retained": True,
                }
                connection.execute(
                    """INSERT INTO prototypes VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )""",
                    (
                        prototype_id,
                        canonical_hash,
                        structure.composition.reduced_formula,
                        symmetry["space_group_number"],
                        symmetry["layer_group_number"],
                        len(counts),
                        json.dumps(full_structure),
                        None if primitive_structure is None else json.dumps(primitive_structure),
                        json.dumps(symmetry, sort_keys=True),
                        json.dumps(dict(sorted(counts.items())), sort_keys=True),
                        json.dumps(
                            {
                                "letters_by_input_site": symmetry["wyckoff_letters_by_input_site"],
                                "equivalent_atom_indices": symmetry["equivalent_atom_indices"],
                            }
                        ),
                        json.dumps(lattice, sort_keys=True),
                        json.dumps(columns, sort_keys=True),
                        json.dumps(symbols),
                        json.dumps(occupancy_matrix),
                        json.dumps(pics_signature),
                    ),
                )
                for source_index in indices:
                    source_record = prepared[source_index]["record"]
                    source_key = f"internal:{source_record['id']}"
                    connection.execute(
                        """INSERT INTO source_records(
                        source_record_key, prototype_id, source_name, source_record_id,
                        dataset_revision, source_split, license_status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (
                            source_key,
                            prototype_id,
                            "microscopygpt_c2db_stem",
                            str(source_record["id"]),
                            dataset_revision,
                            "train",
                            "internal dataset terms not separately assessed",
                        ),
                    )
    finally:
        connection.close()
    return {
        "database_path": str(path),
        "prototype_count": len(groups),
        "source_record_count": len(prepared),
        "duplicate_records_collapsed": len(prepared) - len(groups),
    }


def query_by_space_groups(
    database_path: str | Path,
    ranked_space_groups: list[tuple[int, float]],
    *,
    source_names: list[str] | tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Return ranked-group prototypes, optionally limited to selected sources."""
    if not ranked_space_groups:
        return []
    rank_by_group = {int(group): (rank, float(score)) for rank, (group, score) in enumerate(ranked_space_groups, 1)}
    placeholders = ",".join("?" for _ in rank_by_group)
    source_filter = ""
    query_parameters: list[Any] = list(rank_by_group)
    if source_names is not None:
        if not source_names:
            return []
        source_placeholders = ",".join("?" for _ in source_names)
        source_filter = f" AND s.source_name IN ({source_placeholders})"
        query_parameters.extend(source_names)
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            f"""SELECT p.*, s.source_name, s.source_record_id, s.source_split,
                       s.source_metadata_json
                FROM prototypes AS p
                JOIN source_records AS s USING(prototype_id)
                WHERE p.space_group_number IN ({placeholders}){source_filter}
                GROUP BY p.prototype_id
                ORDER BY p.prototype_id""",
            tuple(query_parameters),
        ).fetchall()
    finally:
        connection.close()
    results = []
    for row in rows:
        rank, score = rank_by_group[int(row["space_group_number"])]
        item = dict(row)
        item["classifier_rank"] = rank
        item["classifier_score"] = score
        item["full_structure"] = json.loads(item.pop("full_structure_json"))
        item["symmetry_metadata"] = json.loads(item.pop("symmetry_metadata_json"))
        item["source_metadata"] = json.loads(item.pop("source_metadata_json") or "{}")
        item["lattice_geometry"] = json.loads(item["lattice_geometry_json"])
        item.pop("lattice_geometry_json")
        results.append(item)
    return sorted(results, key=lambda item: (item["classifier_rank"], -item["classifier_score"], item["prototype_id"]))


def filter_candidates_by_allowed_elements(
    candidates: list[dict[str, Any]], allowed_elements: list[str] | tuple[str, ...]
) -> list[dict[str, Any]]:
    """Keep candidates whose species are a subset of the user's possible elements.

    The list is a pool of possibilities, not a formula: a candidate may contain
    any subset of the allowed elements, and need not use all of them or match the
    number of listed elements. Candidate order and classifier ranks are kept.
    """
    if isinstance(allowed_elements, str):
        raise TypeError("allowed_elements must be a list or tuple of element symbols")
    normalized: set[str] = set()
    for raw_symbol in allowed_elements:
        symbol = str(raw_symbol).strip().capitalize()
        try:
            normalized.add(Element(symbol).symbol)
        except ValueError as error:
            raise ValueError(f"unknown chemical element symbol: {raw_symbol!r}") from error
    if not normalized:
        raise ValueError("enter at least one possible element")

    compatible = []
    for candidate in candidates:
        counts = candidate.get("species_counts")
        if counts is None and candidate.get("species_counts_json"):
            counts = json.loads(candidate["species_counts_json"])
        if counts is None and candidate.get("element_symbols") is not None:
            symbols = candidate["element_symbols"]
            if isinstance(symbols, str):
                symbols = [symbol for symbol in symbols.split(";") if symbol]
            counts = {str(symbol): 1 for symbol in symbols}
        if not isinstance(counts, dict) or not counts:
            raise ValueError(
                f"candidate {candidate.get('prototype_id', '<unknown>')} has no composition"
            )
        candidate_elements = {str(symbol).capitalize() for symbol in counts}
        if candidate_elements <= normalized:
            compatible.append(candidate)
    return compatible


def count_by_space_group(database_path: str | Path) -> dict[int, int]:
    """Count searchable unique prototypes for each computed space group."""
    connection = sqlite3.connect(database_path)
    try:
        rows = connection.execute(
            "SELECT space_group_number, COUNT(*) FROM prototypes GROUP BY space_group_number"
        ).fetchall()
    finally:
        connection.close()
    return {int(group): int(count) for group, count in rows if group is not None}


def get_library_metadata(database_path: str | Path) -> dict[str, Any]:
    """Read searchable library metadata without loading any structures."""
    connection = sqlite3.connect(database_path)
    try:
        rows = connection.execute("SELECT key, value_json FROM library_metadata").fetchall()
    finally:
        connection.close()
    return {str(key): json.loads(value) for key, value in rows}


def symmetry_reliability_counts(database_path: str | Path) -> dict[str, int]:
    """Count prototype labels stable or sensitive across the stored tolerance sweep."""
    connection = sqlite3.connect(database_path)
    try:
        rows = connection.execute("SELECT symmetry_metadata_json FROM prototypes").fetchall()
    finally:
        connection.close()
    counts: Counter[str] = Counter()
    for (metadata_json,) in rows:
        reliability = json.loads(metadata_json).get("reliability", {})
        counts[str(reliability.get("status", "unknown"))] += 1
    return dict(counts)


def source_structure_match(
    target: Structure,
    candidate_data: dict[str, Any],
    *,
    ignore_species: bool,
) -> bool:
    """Compare a target to a stored prototype with split-consistent tolerances."""
    candidate = Structure.from_dict(candidate_data)
    matcher_options = dict(MATCHER_PARAMETERS)
    if ignore_species:
        from pymatgen.analysis.structure_matcher import FrameworkComparator

        matcher_options["comparator"] = FrameworkComparator()
    matcher = StructureMatcher(**matcher_options)
    return bool(matcher.fit(target, candidate))


def _json_rows(path: str | Path) -> Iterator[dict[str, Any]]:
    """Iterate a local JSON list/dict without making a network request."""
    text = Path(path).read_text(encoding="utf-8")
    # Prefer JSON Lines when every nonempty line is independently a record;
    # a one-line JSONL file is also valid JSON, so syntax alone cannot decide.
    lines = [line for line in text.splitlines() if line.strip()]
    try:
        line_payload = [json.loads(line) for line in lines]
        is_jsonl = len(line_payload) > 1 or (
            len(line_payload) == 1 and "structure" in line_payload[0]
        )
    except (json.JSONDecodeError, TypeError):
        line_payload = []
        is_jsonl = False
    if is_jsonl:
        payload = line_payload
    else:
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            try:
                payload = [json.loads(line) for line in lines]
            except json.JSONDecodeError as error:
                raise ValueError(f"could not parse {path} as JSON or JSON Lines") from error
    if isinstance(payload, dict):
        payload = payload.get("data", payload.get("entries", payload))
    if isinstance(payload, dict):
        payload = list(payload.values())
    if not isinstance(payload, list):
        raise TypeError("expected a local JSON list or an object containing data/entries")
    yield from payload


def load_jarvis_json(path: str | Path, *, dataset_revision: str | None = None) -> list[ExternalStructureRecord]:
    """Adapt a locally supplied JARVIS JSON export; does not fetch or integrate it."""
    records = []
    for index, row in enumerate(_json_rows(path)):
        atoms = row.get("atoms", row)
        lattice = atoms.get("lattice_mat")
        coordinates = atoms.get("coords")
        elements = atoms.get("elements")
        if lattice is None or coordinates is None or elements is None:
            raise ValueError(f"JARVIS record {index} lacks atoms lattice_mat/coords/elements")
        structure = Structure(
            Lattice(lattice),
            elements,
            coordinates,
            coords_are_cartesian=bool(atoms.get("cartesian", False)),
        )
        records.append(
            ExternalStructureRecord(
                source="jarvis_dft_2d",
                source_record_id=str(row.get("jid", row.get("id", index))),
                structure=structure,
                dataset_revision=dataset_revision,
                license_status="Figshare licence metadata empty; citation required; dataset licence unverified",
                source_metadata={
                    "formula": row.get("formula"),
                    "reported_space_group_number": row.get("spg_number"),
                    "reported_space_group_symbol": row.get("spg_symbol"),
                },
            )
        )
    return records


def load_2dmatpedia_json(path: str | Path, *, dataset_revision: str | None = None) -> list[ExternalStructureRecord]:
    """Adapt a locally supplied 2DMatPedia JSON export; no network access."""
    records = []
    for index, row in enumerate(_json_rows(path)):
        structure_data = row.get("structure")
        if not isinstance(structure_data, dict):
            raise TypeError(f"2DMatPedia record {index} has no structure dictionary")
        structure = Structure.from_dict(structure_data)
        records.append(
            ExternalStructureRecord(
                source="2dmatpedia",
                source_record_id=str(row.get("material_id", row.get("materialid", index))),
                structure=structure,
                dataset_revision=dataset_revision,
                license_status="Figshare licence metadata empty; paper/data citation required; dataset licence unverified",
                source_metadata={
                    "formula": row.get("formula_pretty", row.get("formula")),
                    "reported_space_group_number": row.get("sg_number"),
                    "reported_space_group_symbol": row.get("sg_symbol"),
                    "relative_id": row.get("relative_id"),
                    "source_id": row.get("source_id"),
                    "discovery_process": row.get("discovery_process"),
                },
            )
        )
    return records


def _parsed_from_external_structure(record: ExternalStructureRecord) -> ParsedStructure:
    """Convert an ordered pymatgen source cell to the shared symmetry input type."""
    if any(not site.is_ordered for site in record.structure):
        raise ValueError("partially occupied sites cannot yet be assigned one spglib species")
    species = tuple(str(site.specie.symbol) for site in record.structure)
    return ParsedStructure(
        lattice_lengths_angstrom=tuple(float(value) for value in record.structure.lattice.abc),
        lattice_angles_deg=tuple(float(value) for value in record.structure.lattice.angles),
        species=species,
        atomic_numbers=tuple(int(site.specie.Z) for site in record.structure),
        fractional_coordinates=tuple(
            tuple(float(value) for value in site.frac_coords) for site in record.structure
        ),
        raw_answer=f"external:{record.source}:{record.source_record_id}",
    )


def add_external_records(
    database_path: str | Path,
    records: list[ExternalStructureRecord],
) -> dict[str, Any]:
    """Append external source records without collapsing source-specific cells.

    Keeping each source cell as a separate candidate preserves small lattice
    differences between independent calculations. Exact duplicate fingerprints
    are linked in ``structure_matches`` instead of deleting either record.
    """
    connection = sqlite3.connect(database_path)
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        source_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(source_records)")
        }
        if "source_metadata_json" not in source_columns:
            connection.execute(
                "ALTER TABLE source_records ADD COLUMN source_metadata_json TEXT NOT NULL DEFAULT '{}'"
            )
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS structure_matches (
                left_prototype_id TEXT NOT NULL REFERENCES prototypes(prototype_id),
                right_prototype_id TEXT NOT NULL REFERENCES prototypes(prototype_id),
                match_type TEXT NOT NULL,
                match_parameters_json TEXT NOT NULL,
                PRIMARY KEY(left_prototype_id, right_prototype_id, match_type)
            );
            """
        )
        # Replace prior imports for these sources so rerunning is deterministic.
        source_names = sorted({record.source for record in records})
        if source_names:
            source_placeholders = ",".join("?" for _ in source_names)
            old_ids = [
                row[0]
                for row in connection.execute(
                    f"SELECT prototype_id FROM source_records WHERE source_name IN ({source_placeholders})",
                    source_names,
                )
            ]
            with connection:
                connection.execute(
                    "DELETE FROM structure_matches WHERE left_prototype_id IN (SELECT prototype_id FROM source_records WHERE source_name IN ("
                    + source_placeholders
                    + ")) OR right_prototype_id IN (SELECT prototype_id FROM source_records WHERE source_name IN ("
                    + source_placeholders
                    + "))",
                    [*source_names, *source_names],
                )
                connection.execute(
                    f"DELETE FROM source_records WHERE source_name IN ({source_placeholders})",
                    source_names,
                )
                connection.executemany(
                    "DELETE FROM prototypes WHERE prototype_id=? AND NOT EXISTS (SELECT 1 FROM source_records WHERE prototype_id=?)",
                    [(prototype_id, prototype_id) for prototype_id in old_ids],
                )

        hash_to_ids: dict[str, list[str]] = defaultdict(list)
        for prototype_id, canonical_hash in connection.execute(
            "SELECT prototype_id, canonical_hash FROM prototypes"
        ):
            hash_to_ids[str(canonical_hash)].append(str(prototype_id))
        errors: list[dict[str, str]] = []
        inserted_by_source: Counter[str] = Counter()
        for record in records:
            try:
                structure = record.structure
                parsed = _parsed_from_external_structure(record)
                symmetry = _symmetry_metadata(parsed)
                symbols, occupancy_matrix, pics_signature, columns = _projected_column_data(
                    structure
                )
                species_counts = Counter(str(site.specie.symbol) for site in structure)
                canonical_hash = canonical_structure_hash(structure)
                external_key = f"{record.source}:{record.source_record_id}"
                prototype_hash = hashlib.sha256(external_key.encode("utf-8")).hexdigest()[:20]
                prototype_id = f"{record.source}-{prototype_hash}"
                primitive = symmetry.pop("primitive_structure")
                lattice_geometry = {
                    "matrix_angstrom": np.asarray(structure.lattice.matrix).tolist(),
                    "lengths_angstrom": list(structure.lattice.abc),
                    "angles_degree": list(structure.lattice.angles),
                    "original_cell_setting_retained": True,
                }
                with connection:
                    connection.execute(
                        """INSERT OR REPLACE INTO prototypes VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                        )""",
                        (
                            prototype_id,
                            canonical_hash,
                            structure.composition.reduced_formula,
                            symmetry["space_group_number"],
                            symmetry["layer_group_number"],
                            len(species_counts),
                            json.dumps(structure.as_dict()),
                            None if primitive is None else json.dumps(primitive),
                            json.dumps(symmetry, sort_keys=True),
                            json.dumps(dict(sorted(species_counts.items())), sort_keys=True),
                            json.dumps(
                                {
                                    "letters_by_input_site": symmetry[
                                        "wyckoff_letters_by_input_site"
                                    ],
                                    "equivalent_atom_indices": symmetry[
                                        "equivalent_atom_indices"
                                    ],
                                }
                            ),
                            json.dumps(lattice_geometry, sort_keys=True),
                            json.dumps(columns, sort_keys=True),
                            json.dumps(symbols),
                            json.dumps(occupancy_matrix),
                            json.dumps(pics_signature),
                        ),
                    )
                    connection.execute(
                        """INSERT OR REPLACE INTO source_records(
                        source_record_key, prototype_id, source_name, source_record_id,
                        dataset_revision, source_split, license_status, source_metadata_json
                        ) VALUES (?, ?, ?, ?, ?, 'external', ?, ?)""",
                        (
                            external_key,
                            prototype_id,
                            record.source,
                            record.source_record_id,
                            record.dataset_revision,
                            record.license_status,
                            json.dumps(record.source_metadata, sort_keys=True),
                        ),
                    )
                    for other_id in hash_to_ids.get(canonical_hash, []):
                        pair = sorted((prototype_id, other_id))
                        if pair[0] != pair[1]:
                            connection.execute(
                                "INSERT OR IGNORE INTO structure_matches VALUES (?, ?, 'exact_fingerprint', ?)",
                                (
                                    pair[0],
                                    pair[1],
                                    json.dumps(
                                        {
                                            "fingerprint_precision": 0.001,
                                            "cell_setting_sensitive": True,
                                        },
                                        sort_keys=True,
                                    ),
                                ),
                            )
                hash_to_ids[canonical_hash].append(prototype_id)
                inserted_by_source[record.source] += 1
            except (KeyError, TypeError, ValueError, IndexError) as error:
                errors.append(
                    {
                        "source": record.source,
                        "source_record_id": record.source_record_id,
                        "error": f"{type(error).__name__}: {error}",
                    }
                )

        prototype_count = int(
            connection.execute("SELECT COUNT(*) FROM prototypes").fetchone()[0]
        )
        source_record_count = int(
            connection.execute("SELECT COUNT(*) FROM source_records").fetchone()[0]
        )
        internal_prototypes = int(
            connection.execute(
                "SELECT COUNT(*) FROM prototypes WHERE prototype_id LIKE 'internal-%'"
            ).fetchone()[0]
        )
        internal_sources = int(
            connection.execute(
                "SELECT COUNT(*) FROM source_records WHERE source_name='microscopygpt_c2db_stem'"
            ).fetchone()[0]
        )
        exact_match_count = int(
            connection.execute(
                "SELECT COUNT(*) FROM structure_matches WHERE match_type='exact_fingerprint'"
            ).fetchone()[0]
        )
        source_metadata = {
            "prototype_count": prototype_count,
            "source_record_count": source_record_count,
            "internal_prototype_count": internal_prototypes,
            "internal_source_record_count": internal_sources,
            "external_records_added_by_source": dict(inserted_by_source),
            "external_parse_or_symmetry_failures": errors,
            "exact_fingerprint_match_pairs": exact_match_count,
            "external_library_included": True,
            "external_test_overlap_audited": False,
        }
        with connection:
            connection.executemany(
                "INSERT OR REPLACE INTO library_metadata(key, value_json) VALUES (?, ?)",
                [(key, json.dumps(value, sort_keys=True)) for key, value in source_metadata.items()],
            )
    finally:
        connection.close()
    return source_metadata
