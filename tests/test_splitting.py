"""Tests for material grouping and deterministic validation splitting."""

from symmetrystem.parsing import parse_structure_answer
from symmetrystem.splitting import (
    combine_leakage_groups,
    exact_structure_signature,
    material_group_key,
    stratified_group_split,
)


def test_material_id_view_suffix_is_removed() -> None:
    assert material_group_key("MoSSe-abcd_1x1x1_001") == "MoSSe-abcd"
    assert material_group_key("plain-id") == "plain-id"


def test_structure_signature_ignores_site_row_order() -> None:
    first = parse_structure_answer("""3 3 10
90 90 90
C 0 0 0
O 0.5 0.5 0.5""")
    reordered = parse_structure_answer("""3 3 10
90 90 90
O 0.5 0.5 0.5
C 0 0 0""")
    assert exact_structure_signature(first) == exact_structure_signature(reordered)


def test_combined_groups_and_split_are_disjoint_and_deterministic() -> None:
    ids = ["a_1x1x1_001", "a_2x2x1_001", "c_1x1x1_001", "d_1x1x1_001"]
    signatures = [("same",), ("other",), ("same",), ("last",)]
    groups = combine_leakage_groups(ids, signatures)
    assert groups[0] == groups[1]
    assert groups[1] == groups[2]
    assert groups[3] != groups[0]

    near_groups = combine_leakage_groups(
        ["p_1x1x1_001", "q_1x1x1_001"], [("p",), ("q",)], related_pairs=[(0, 1)]
    )
    assert near_groups[0] == near_groups[1]

    labels = [0] * 20 + [1] * 20
    unique_groups = [f"material-{index}" for index in range(len(labels))]
    train, validation = stratified_group_split(labels, unique_groups, seed=42)
    train_again, validation_again = stratified_group_split(labels, unique_groups, seed=42)

    assert train.tolist() == train_again.tolist()
    assert validation.tolist() == validation_again.tolist()
    assert not ({unique_groups[i] for i in train} & {unique_groups[i] for i in validation})
    assert abs(len(validation) - 8) <= 1
    assert len({labels[i] for i in validation}) == 2
