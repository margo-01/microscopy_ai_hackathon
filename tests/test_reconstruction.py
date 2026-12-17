"""Synthetic checks for matching relative column integrals."""

from types import SimpleNamespace

import numpy as np

from symmetrystem import reconstruction
from symmetrystem.pics import align_projected_sites_to_peaks, detect_and_integrate_columns
from symmetrystem.reconstruction import (
    PIXEL_SCALES_ANGSTROM_PER_PIXEL,
    _compare_matched_pics,
)


def _periodic_column_image(weights: np.ndarray, gain: float = 1.0, background: float = 0.0) -> np.ndarray:
    size = 128
    rows, columns = np.indices((size, size), dtype=np.float64)
    image = np.full((size, size), background, dtype=np.float64)
    centers = [(row, column) for row in (16, 48, 80, 112) for column in (16, 48, 80, 112)]
    for (row, column), weight in zip(centers, weights.ravel(), strict=True):
        row_delta = np.minimum(abs(rows - row), size - abs(rows - row))
        column_delta = np.minimum(abs(columns - column), size - abs(columns - column))
        image += gain * weight * np.exp(-(row_delta**2 + column_delta**2) / (2 * 2.5**2))
    return image


def test_detect_register_and_compare_integrated_column_signals() -> None:
    weights = np.arange(1, 17, dtype=np.float64).reshape(4, 4)
    target = detect_and_integrate_columns(_periodic_column_image(weights))
    simulation = detect_and_integrate_columns(_periodic_column_image(weights, gain=5, background=13))
    match = align_projected_sites_to_peaks(
        simulation.centers_pixel,
        target.centers_pixel,
        (128, 128),
        angle_step_degree=90,
    )

    score = _compare_matched_pics(
        target.integrated_signal[match.peak_indices],
        simulation.integrated_signal[match.candidate_indices],
        target_reference_median=float(np.median(target.integrated_signal)),
        simulation_reference_median=float(np.median(simulation.integrated_signal)),
    )

    assert match.f1_score == 1.0
    assert score["matched_column_count"] >= 3
    assert score["median_absolute_log_ratio_error"] < 0.03


def test_relative_pics_distinguishes_changed_column_weight_pattern() -> None:
    expected = np.asarray([1.0, 2.0, 4.0, 8.0])
    reordered = np.asarray([1.0, 4.0, 2.0, 8.0])

    same_score = _compare_matched_pics(
        expected,
        expected * 9.0,
        target_reference_median=float(np.median(expected)),
        simulation_reference_median=float(np.median(expected * 9.0)),
    )
    different_score = _compare_matched_pics(
        expected,
        reordered * 9.0,
        target_reference_median=float(np.median(expected)),
        simulation_reference_median=float(np.median(reordered * 9.0)),
    )

    assert same_score["median_absolute_log_ratio_error"] == 0.0
    assert different_score["median_absolute_log_ratio_error"] > same_score[
        "median_absolute_log_ratio_error"
    ]


def test_column_detection_lowers_threshold_only_after_failure(monkeypatch) -> None:
    thresholds = []

    def fake_detector(image, *, threshold_fraction, **kwargs):
        thresholds.append(threshold_fraction)
        if threshold_fraction > 0.1:
            raise ValueError("synthetic threshold too strict")
        return SimpleNamespace(integrated_signal=np.asarray([2.0, 3.0]))

    monkeypatch.setattr(reconstruction, "detect_and_integrate_columns", fake_detector)
    measurements, used_threshold = reconstruction._detect_columns_with_threshold_fallback(
        np.zeros((32, 32))
    )

    assert thresholds == [0.15, 0.12, 0.1]
    assert used_threshold == 0.1
    assert len(measurements.integrated_signal) == 2


def test_reconstruction_uses_known_dataset_pixel_scale() -> None:
    assert PIXEL_SCALES_ANGSTROM_PER_PIXEL == (0.05,)


def test_retrieval_searches_every_library_source_by_default(monkeypatch) -> None:
    class FakeModel:
        def __init__(self, classes: list[int]) -> None:
            self.classes_ = np.asarray(classes)

        def predict_proba(self, features: np.ndarray) -> np.ndarray:
            return np.full((1, len(self.classes_)), 1.0 / len(self.classes_))

    def fake_load(path):
        target = "space_group" if "space_group" in str(path) else "element_count"
        return {"target": target, "model": FakeModel([1, 2]), "feature_groups": ["intensity"]}

    requested_sources = []

    def fake_query(database_path, ranked_groups, *, source_names=None):
        requested_sources.append(source_names)
        return []

    monkeypatch.setattr(reconstruction.joblib, "load", fake_load)
    monkeypatch.setattr(reconstruction, "image_feature_groups", lambda image: {"intensity": np.zeros(2)})
    monkeypatch.setattr(reconstruction, "query_by_space_groups", fake_query)
    centers = np.asarray([[10.0, 10.0], [10.0, 40.0], [40.0, 10.0], [40.0, 40.0]])
    monkeypatch.setattr(
        reconstruction,
        "_detect_columns_with_threshold_fallback",
        lambda image: (
            SimpleNamespace(
                detected_centers_pixel=centers,
                centers_pixel=centers,
                integrated_signal=np.ones(4),
            ),
            0.15,
        ),
    )

    try:
        reconstruction.reconstruct_image(np.zeros((64, 64)), ["C"])
    except ValueError as error:
        assert "no library prototype" in str(error)
    else:
        raise AssertionError("an empty library query should raise")
    assert requested_sources and all(sources is None for sources in requested_sources)


def _stub_reconstruction(monkeypatch, matches_by_candidate, columns_by_candidate, prescreen_by_candidate):
    """Stub models, library and rendering so only the ranking logic runs."""

    class FakeModel:
        def __init__(self, classes: list[int], probabilities: list[float]) -> None:
            self.classes_ = np.asarray(classes)
            self._probabilities = np.asarray(probabilities)

        def predict_proba(self, features: np.ndarray) -> np.ndarray:
            return self._probabilities[None, :]

    def fake_load(path):
        if "space_group" in str(path):
            return {"target": "space_group", "model": FakeModel([1, 2], [0.9, 0.1]), "feature_groups": ["intensity"]}
        return {"target": "element_count", "model": FakeModel([1, 2], [0.8, 0.2]), "feature_groups": ["intensity"]}

    def candidate(prototype_id: str) -> dict:
        return {
            "prototype_id": prototype_id,
            "source_record_id": prototype_id,
            "source_name": "test",
            "formula": prototype_id,
            "species_counts_json": '{"C": 1}',
            "species_count": 1,
            "space_group_number": 1,
            "classifier_rank": 1,
            "classifier_score": 0.9,
            "full_structure": {},
            "lattice_geometry": {"lengths_angstrom": [1, 1, 1], "angles_degree": [90, 90, 90]},
        }

    rng = np.random.default_rng(0)

    def measurements(count: int) -> SimpleNamespace:
        centers = rng.uniform(0, 60, (count, 2))
        return SimpleNamespace(
            integrated_signal=rng.uniform(1, 3, count),
            centers_pixel=centers,
            detected_centers_pixel=centers,
        )

    target = measurements(12)
    simulations = {name: measurements(count) for name, count in columns_by_candidate.items()}
    state = {"calls": 0, "current": None}

    def fake_detect(image):
        state["calls"] += 1
        return (target, 0.15) if state["calls"] == 1 else (simulations[state["current"]], 0.15)

    def fake_render(candidate_row, scale, shape):
        state["current"] = candidate_row["prototype_id"]
        return np.zeros(shape), np.zeros((2, 2)), np.ones(2, dtype=np.int64)

    def fake_align(simulated_centers, target_centers, shape, **kwargs):
        count = matches_by_candidate[state["current"]]
        return SimpleNamespace(
            candidate_indices=np.arange(count),
            peak_indices=np.arange(count),
            match_distances_pixel=np.ones(count),
            f1_score=0.3,
            peak_recall=0.3,
            rotation_degree=0,
            reflected=False,
            translation_pixel=(0.0, 0.0),
        )

    monkeypatch.setattr(reconstruction.joblib, "load", fake_load)
    monkeypatch.setattr(reconstruction, "image_feature_groups", lambda image: {"intensity": np.zeros(2)})
    monkeypatch.setattr(
        reconstruction,
        "query_by_space_groups",
        lambda *args, **kwargs: [candidate(name) for name in sorted(matches_by_candidate)],
    )
    monkeypatch.setattr(reconstruction, "_detect_columns_with_threshold_fallback", fake_detect)
    monkeypatch.setattr(reconstruction, "_render_candidate", fake_render)
    monkeypatch.setattr(reconstruction, "align_projected_sites_to_peaks", fake_align)
    monkeypatch.setattr(reconstruction, "_projected_species_by_peak", lambda a, n, p, s: ["C"] * len(p))
    monkeypatch.setattr(
        reconstruction,
        "_prescreen_error",
        lambda row, columns, field: prescreen_by_candidate[row["prototype_id"]],
    )


def test_ranking_never_places_geometry_only_ahead_of_pics_distribution(monkeypatch) -> None:
    _stub_reconstruction(
        monkeypatch,
        matches_by_candidate={"a_two_matches": 2, "b_distribution": 4, "c_geometry_only": 4},
        columns_by_candidate={"a_two_matches": 3, "b_distribution": 12, "c_geometry_only": 4},
        prescreen_by_candidate={"a_two_matches": 0.1, "b_distribution": 0.2, "c_geometry_only": 0.3},
    )
    ranked = reconstruction.reconstruct_image(
        np.zeros((64, 64)), ["C"], allow_substitution=False
    )["ranked_candidates"]

    assert [item["prototype_id"] for item in ranked] == [
        "b_distribution",
        "a_two_matches",
        "c_geometry_only",
    ]
    # Fewer than three matched columns still yields a geometry-only fit, not no fit.
    assert ranked[1]["forward_fit"]["pics_score_mode"] == "geometry_fallback"


def test_render_budget_follows_prescreen_not_prototype_id(monkeypatch) -> None:
    names = ["a", "b", "c", "d"]
    _stub_reconstruction(
        monkeypatch,
        matches_by_candidate=dict.fromkeys(names, 6),
        columns_by_candidate=dict.fromkeys(names, 12),
        prescreen_by_candidate={"a": 0.9, "b": 0.8, "c": 0.1, "d": 0.2},
    )
    result = reconstruction.reconstruct_image(
        np.zeros((64, 64)), ["C"], forward_candidate_budget=2, allow_substitution=False
    )

    assert result["candidate_prototype_ids_after_count_tiering"][:2] == ["c", "d"]
    assert {item["prototype_id"] for item in result["ranked_candidates"]} == {"c", "d"}


def _fit(f1: float, matched_error: float | None) -> dict:
    matched = (
        None
        if matched_error is None
        else {"mean_absolute_log_ratio_error": matched_error, "median_absolute_log_ratio_error": matched_error}
    )
    return {
        "geometry_f1": f1,
        "pics_score_mode": "matched_pics",
        "pics_comparison": {"matched_columns": matched},
        "pattern_correlation": 0.999,
    }


def test_acceptance_needs_matching_positions_and_brightness() -> None:
    good = {"forward_fit": _fit(0.9, 0.03), "formula": "AuClO", "predicted_structure": {"x": 1}}
    assert reconstruction._acceptance_failures(good) == []

    poor_geometry = {"forward_fit": _fit(0.4, 0.03)}
    poor_brightness = {"forward_fit": _fit(0.9, 0.7)}
    no_brightness = {"forward_fit": _fit(0.9, None)}
    screen_brightness = {"forward_fit": _fit(0.9, None), "substitution": {"screen_brightness_error": 0.02}}
    assert reconstruction._acceptance_failures(poor_geometry)
    assert reconstruction._acceptance_failures(poor_brightness)
    assert reconstruction._acceptance_failures(no_brightness)
    assert reconstruction._acceptance_failures(screen_brightness) == []
    blurred_pattern = {"forward_fit": {**_fit(0.9, 0.03), "pattern_correlation": 0.9}}
    assert reconstruction._acceptance_failures(blurred_pattern)
    decision = reconstruction._decide([{**poor_brightness, "formula": "X", "predicted_structure": {}}])
    assert decision["status"] == "unknown" and decision["predicted_structure"] is None
    assert decision["top_guesses"] == []


def _ranked(formula: str, final: float, lattice: float) -> dict:
    from pymatgen.core import Lattice, Structure

    structure = Structure(Lattice.from_parameters(lattice, lattice, 20, 90, 90, 120), ["Mo", "S"], [[0, 0, 0.5], [1 / 3, 2 / 3, 0.55]])
    return {
        "forward_fit": _fit(0.9, 0.03),
        "formula": formula,
        "space_group": 156,
        "final_score": final,
        "passes_acceptance_rules": True,
        "predicted_structure": structure.as_dict(),
    }


def test_close_different_structures_give_top_three_guesses() -> None:
    clear = reconstruction._decide([_ranked("MoS", 0.10, 3.2), _ranked("MoS", 0.11, 3.2), _ranked("WS", 0.40, 4.4)])
    assert clear["status"] == "accepted" and len(clear["top_guesses"]) == 1
    # The second entry repeats the first structure, so the margin is to WS.
    assert abs(clear["margin_to_next_structure"] - 0.30) < 1e-9

    close = reconstruction._decide(
        [_ranked("MoS", 0.10, 3.2), _ranked("WS", 0.12, 4.4), _ranked("CrS", 0.13, 2.4), _ranked("VS", 0.24, 5.6)]
    )
    assert close["status"] == "ambiguous"
    assert [guess["formula"] for guess in close["top_guesses"]] == ["MoS", "WS", "CrS"]


def test_accepted_renders_are_ordered_by_agreement_plus_priors() -> None:
    def item(f1: float, brightness: float, prior: float) -> dict:
        return {
            "forward_fit": _fit(0.9, brightness),
            "shortlist_score": 0.0,
            "substitution": {"screen_geometry_f1": f1, "prior_penalty": prior},
        }

    plausible = item(0.95, 0.02, 0.05)
    implausible_but_sharper = item(1.0, 0.01, 0.40)
    assert reconstruction._final_score(plausible) < reconstruction._final_score(implausible_but_sharper)


def test_unknown_still_lists_low_confidence_guesses_when_no_elements_were_given() -> None:
    failing = [{**_ranked(name, 0.5, size), "passes_acceptance_rules": False, "forward_fit": _fit(0.4, 0.5)}
               for name, size in (("MoS", 3.2), ("WS", 4.4), ("CrS", 2.4), ("VS", 5.6))]
    without = reconstruction._decide(failing, always_guess=True)
    assert without["status"] == "unknown" and without["guesses_are_low_confidence"]
    assert [guess["formula"] for guess in without["top_guesses"]] == ["MoS", "WS", "CrS"]
    with_elements = reconstruction._decide(failing)
    assert with_elements["top_guesses"] == [] and not with_elements["guesses_are_low_confidence"]


def test_a_single_string_is_not_accepted_as_an_element_list() -> None:
    import pytest

    with pytest.raises(TypeError):
        reconstruction.reconstruct_image(np.zeros((64, 64)), "MoS")


def test_filter_by_pool_can_require_every_pool_element():
    from symmetrystem.reconstruction import _filter_by_pool

    rows = [
        {"formula": "MoS2", "species_counts": {"Mo": 1, "S": 2}, "species_count": 2},
        {"formula": "Mo", "species_counts": {"Mo": 1}, "species_count": 1},
    ]
    assert [r["formula"] for r in _filter_by_pool(rows, ["Mo", "S"])] == ["MoS2", "Mo"]
    assert [r["formula"] for r in _filter_by_pool(rows, ["Mo", "S"], require_all=True)] == ["MoS2"]


def test_guess_mode_never_accepts() -> None:
    passing = [_ranked("MoS", 0.10, 3.2), _ranked("WS", 0.60, 4.4)]
    for item in passing:
        item["passes_acceptance_rules"] = True
    with_elements = reconstruction._decide(passing)
    assert with_elements["status"] == "accepted"
    guess = reconstruction._decide(passing, always_guess=True)
    assert guess["status"] == "ambiguous" and guess["guesses_are_low_confidence"]
    assert [g["formula"] for g in guess["top_guesses"]] == ["MoS", "WS"]


def test_brightness_uses_the_smaller_of_render_and_screen_estimates() -> None:
    mispaired_render = {"forward_fit": _fit(0.9, 1.2), "substitution": {"screen_brightness_error": 0.05}}
    assert reconstruction._brightness_error(mispaired_render) == 0.05
    assert not any("brightness" in reason for reason in reconstruction._acceptance_failures(mispaired_render))
    both_bad = {"forward_fit": _fit(0.9, 1.2), "substitution": {"screen_brightness_error": 0.8}}
    assert any("brightness" in reason for reason in reconstruction._acceptance_failures(both_bad))
