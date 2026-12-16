from __future__ import annotations

import json
import sqlite3

import numpy as np
from pymatgen.core import Lattice, Structure

from symmetrystem.parsing import ParsedStructure
from symmetrystem.structural_library import (
    _projected_column_data,
    add_external_records,
    build_internal_training_library,
    canonical_structure_hash,
    filter_candidates_by_allowed_elements,
    load_2dmatpedia_json,
    load_jarvis_json,
    query_by_space_groups,
)


def _parsed(structure: Structure) -> ParsedStructure:
    return ParsedStructure(
        lattice_lengths_angstrom=tuple(float(v) for v in structure.lattice.abc),
        lattice_angles_deg=tuple(float(v) for v in structure.lattice.angles),
        species=tuple(str(site.specie.symbol) for site in structure),
        atomic_numbers=tuple(int(site.specie.Z) for site in structure),
        fractional_coordinates=tuple(tuple(float(v) for v in site.frac_coords) for site in structure),
        raw_answer="synthetic test structure",
    )


def test_projected_columns_accumulate_species_occupancies_and_z_weights() -> None:
    structure = Structure(
        Lattice.cubic(4.0),
        ["Mo", "S", "S"],
        [[0, 0, 0], [0, 0, 0.2], [1, 1, 0.8]],
    )
    symbols, occupancy, signature, columns = _projected_column_data(structure)
    assert symbols == ["Mo", "S"]
    assert occupancy == [[1.0, 2.0]]
    assert np.isclose(signature[0], 42**1.7 + 2 * 16**1.7)
    assert columns[0]["fractional_xy"] == [0.0, 0.0]


def test_canonical_fingerprint_is_independent_of_atom_order() -> None:
    first = Structure(Lattice.cubic(4), ["C", "C"], [[0, 0, 0], [0.5, 0.5, 0]])
    reordered = Structure(Lattice.cubic(4), ["C", "C"], [[0.5, 0.5, 0], [0, 0, 0]])
    assert canonical_structure_hash(first) == canonical_structure_hash(reordered)


def test_internal_library_deduplicates_and_queries_by_space_group(tmp_path) -> None:
    first = Structure(
        Lattice.cubic(4),
        ["C", "C"],
        [[0, 0, 0], [0.5, 0.5, 0]],
    )
    translated = Structure(
        Lattice.cubic(4),
        ["C", "C"],
        [[0.2, 0.3, 0.4], [0.7, 0.8, 0.4]],
    )
    rows = [
        {"id": "test-1", "structure": _parsed(first)},
        {"id": "test-2", "structure": _parsed(translated)},
    ]
    path = tmp_path / "internal.sqlite"
    result = build_internal_training_library(rows, path, dataset_revision="synthetic")
    assert result["source_record_count"] == 2
    assert result["prototype_count"] == 1

    connection = sqlite3.connect(path)
    group = connection.execute("SELECT space_group_number FROM prototypes").fetchone()[0]
    connection.close()
    candidates = query_by_space_groups(path, [(int(group), 0.8)])
    assert len(candidates) == 1
    assert candidates[0]["classifier_rank"] == 1
    assert candidates[0]["source_split"] == "train"


def test_external_adapters_read_local_records_without_network_access(tmp_path) -> None:
    structure = Structure(Lattice.cubic(3), ["C"], [[0, 0, 0]])
    jarvis_path = tmp_path / "jarvis.json"
    jarvis_path.write_text(
        json.dumps(
            [
                {
                    "jid": "JVASP-test",
                    "atoms": {
                        "lattice_mat": structure.lattice.matrix.tolist(),
                        "coords": structure.frac_coords.tolist(),
                        "elements": ["C"],
                        "cartesian": False,
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    matpedia_path = tmp_path / "matpedia.json"
    matpedia_path.write_text(
        json.dumps({"material_id": "2D-test", "structure": structure.as_dict()}) + "\n",
        encoding="utf-8",
    )
    assert load_jarvis_json(jarvis_path)[0].source_record_id == "JVASP-test"
    assert load_2dmatpedia_json(matpedia_path)[0].source_record_id == "2D-test"


def test_external_records_keep_source_cells_and_exact_match_links(tmp_path) -> None:
    from symmetrystem.structural_library import ExternalStructureRecord

    structure = Structure(Lattice.cubic(4), ["C", "C"], [[0, 0, 0], [0.5, 0.5, 0]])
    path = tmp_path / "library.sqlite"
    train = [{"id": "internal-1", "structure": _parsed(structure)}]
    build_internal_training_library(train, path, dataset_revision="synthetic")
    result = add_external_records(
        path,
        [
            ExternalStructureRecord(
                source="jarvis_dft_2d",
                source_record_id="JVASP-test",
                structure=structure.copy(),
                dataset_revision="synthetic-release",
                license_status="test fixture",
            )
        ],
    )
    assert result["external_records_added_by_source"] == {"jarvis_dft_2d": 1}
    assert result["exact_fingerprint_match_pairs"] == 1
    candidates = query_by_space_groups(path, [(227, 0.9)])
    # The known label is read from the generated prototype rather than assumed.
    if not candidates:
        from symmetrystem.structural_library import count_by_space_group

        group = next(iter(count_by_space_group(path)))
        candidates = query_by_space_groups(path, [(group, 0.9)])
    assert len(candidates) == 2
    assert {candidate["source_name"] for candidate in candidates} == {
        "microscopygpt_c2db_stem",
        "jarvis_dft_2d",
    }
    internal_only = query_by_space_groups(
        path,
        [(int(candidates[0]["space_group_number"]), 0.9)],
        source_names=["microscopygpt_c2db_stem"],
    )
    assert len(internal_only) == 1
    assert internal_only[0]["source_name"] == "microscopygpt_c2db_stem"


def test_allowed_element_pool_keeps_candidates_using_any_subset() -> None:
    candidates = [
        {"prototype_id": "hbn", "species_counts_json": '{"B": 1, "N": 1}', "classifier_rank": 2},
        {"prototype_id": "graphite", "species_counts_json": '{"C": 2}', "classifier_rank": 1},
        {"prototype_id": "boron-oxide", "species_counts_json": '{"B": 2, "O": 3}'},
        {"prototype_id": "silica", "species_counts_json": '{"Si": 1, "O": 2}'},
    ]
    result = filter_candidates_by_allowed_elements(
        candidates, ["B", "N", "C", "Be", "O"]
    )
    assert [candidate["prototype_id"] for candidate in result] == [
        "hbn",
        "graphite",
        "boron-oxide",
    ]
    assert [candidate["classifier_rank"] for candidate in result[:2]] == [2, 1]


def test_allowed_element_filter_validates_input_and_composition() -> None:
    import pytest

    with pytest.raises(ValueError, match="at least one"):
        filter_candidates_by_allowed_elements([], [])
    with pytest.raises(ValueError, match="unknown chemical element"):
        filter_candidates_by_allowed_elements([], ["Xx"])
    with pytest.raises(ValueError, match="has no composition"):
        filter_candidates_by_allowed_elements([{"prototype_id": "missing"}], ["B"])

