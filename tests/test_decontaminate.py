import logging

import numpy as np
import pandas as pd
import pytest

from crococlean.conta_event import ContaminationEvent
from crococlean.decontaminate import (
    DecontaminationWorker,
    _warn_high_contamination_rates,
    _warn_multiple_contamination_sources,
    _warn_rates_not_recomputed,
    estimate_conta_rate,
    run_decontamination,
)


@pytest.fixture
def species_ab_table():
    """Return a simple species abundance table for testing."""
    return pd.DataFrame(
        {
            "source": [0.4, 0.3, 0.3],
            "target": [0.2, 0.3, 0.5],
        },
        index=["species_1", "species_2", "species_3"],
    )


@pytest.fixture
def worker(species_ab_table):
    """Return a decontamination worker."""
    return DecontaminationWorker(species_ab_table)


def test_decontaminate_subtracts_contamination(worker):
    """Test subtraction of the estimated contamination."""
    event = ContaminationEvent(
        source="source",
        target="target",
        rate=0.1,
        conta_line_species=[],
    )

    corrected = worker.decontaminate(event)

    # Contamination subtraction:
    # species_1: 0.2 - 0.1 * 0.4 = 0.16
    # species_2: 0.3 - 0.1 * 0.3 = 0.27
    # species_3: 0.5 - 0.1 * 0.3 = 0.47
    #
    # Minimum non-zero target abundance = 0.2.
    # Therefore species_1 (0.16) is removed.
    expected = pd.Series(
        [0.0, 0.27, 0.47],
        index=["species_1", "species_2", "species_3"],
        name="target_deconta_source",
    )
    expected /= expected.sum()

    pd.testing.assert_series_equal(corrected, expected)


def test_decontaminate_normalizes_profile(worker):
    """Test that the corrected profile is normalized."""
    event = ContaminationEvent(
        source="source",
        target="target",
        rate=0.01,
        conta_line_species=[],
    )

    corrected = worker.decontaminate(event)

    assert corrected.sum() == pytest.approx(1.0)


def test_decontaminate_removes_low_abundance_species():
    """Test removal of corrected abundances below the detection threshold."""
    table = pd.DataFrame(
        {
            "source": [0.0, 0.0, 1.0],
            "target": [0.01, 0.49, 0.50],
        },
        index=["species_1", "species_2", "species_3"],
    )

    worker = DecontaminationWorker(table)

    event = ContaminationEvent(
        source="source",
        target="target",
        rate=0.495,
        conta_line_species=[],
    )

    corrected = worker.decontaminate(event)

    # Minimum non-zero abundance in the original target = 0.01.
    #
    # species_3:
    # 0.50 - 0.495 * 1.0 = 0.005
    #
    # 0.005 < 0.01, so species_3 is removed.
    assert corrected["species_3"] == 0.0


def test_decontaminate_removes_contamination_specific_species(worker):
    """Test removal of contamination-specific species."""
    event = ContaminationEvent(
        source="source",
        target="target",
        rate=0.01,
        conta_line_species=["species_1"],
    )

    corrected = worker.decontaminate(event)

    assert corrected["species_1"] == 0.0
    assert corrected.sum() == pytest.approx(1.0)


def test_decontaminate_returns_zero_profile_if_everything_removed():
    """Test that an entirely removed profile remains zero."""
    table = pd.DataFrame(
        {
            "source": [0.5, 0.5],
            "target": [0.01, 0.01],
        },
        index=["species_1", "species_2"],
    )

    worker = DecontaminationWorker(table)

    event = ContaminationEvent(
        source="source",
        target="target",
        rate=1.0,
        conta_line_species=["species_1", "species_2"],
    )

    corrected = worker.decontaminate(event)

    assert (corrected == 0).all()
    assert corrected.sum() == 0


def test_decontaminate_sets_profile_name(worker):
    """Test the name assigned to the corrected profile."""
    event = ContaminationEvent(
        source="source",
        target="target",
        rate=0.01,
        conta_line_species=[],
    )

    corrected = worker.decontaminate(event)

    assert corrected.name == "target_deconta_source"


def test_warn_multiple_contamination_sources(caplog):
    """Test warning when a target has multiple contamination sources."""
    events = [
        ContaminationEvent(
            source="source_1",
            target="target",
            rate=0.05,
            conta_line_species=[],
        ),
        ContaminationEvent(
            source="source_2",
            target="target",
            rate=0.03,
            conta_line_species=[],
        ),
    ]

    with caplog.at_level(logging.WARNING):
        _warn_multiple_contamination_sources(events)

    assert (
        "Multiple contamination sources were detected for 1 target sample."
        in caplog.text
    )
    assert (
        "Each decontamination will be performed independently."
        in caplog.text
    )

def test_warn_multiple_contamination_sources_multiple_targets(caplog):
    """Test warning when multiple targets have multiple sources."""
    events = [
        ContaminationEvent(
            source="source_1",
            target="target_1",
            rate=0.05,
            conta_line_species=[],
        ),
        ContaminationEvent(
            source="source_2",
            target="target_1",
            rate=0.03,
            conta_line_species=[],
        ),
        ContaminationEvent(
            source="source_3",
            target="target_2",
            rate=0.04,
            conta_line_species=[],
        ),
        ContaminationEvent(
            source="source_4",
            target="target_2",
            rate=0.02,
            conta_line_species=[],
        ),
    ]

    with caplog.at_level(logging.WARNING):
        _warn_multiple_contamination_sources(events)

    assert (
        "Multiple contamination sources were detected for 2 target samples."
        in caplog.text
    )
    assert (
        "Each decontamination will be performed independently."
        in caplog.text
    )


def test_no_warning_for_single_contamination_source(caplog):
    """Test that no warning is emitted for a single source."""
    events = [
        ContaminationEvent(
            source="source",
            target="target",
            rate=0.05,
            conta_line_species=[],
        )
    ]

    with caplog.at_level(logging.WARNING):
        _warn_multiple_contamination_sources(events)

    assert not caplog.records


def test_warn_high_contamination_rates(caplog):
    """Test warning for contamination rates above the cutoff."""
    events = [
        ContaminationEvent(
            source="source",
            target="target",
            rate=0.10,
            conta_line_species=[],
        )
    ]

    with caplog.at_level(logging.WARNING):
        _warn_high_contamination_rates(events)

    assert "at least 10%" in caplog.text
    assert "may be less accurate" in caplog.text


def test_no_warning_below_high_contamination_cutoff(caplog):
    """Test that no warning is emitted below the cutoff."""
    events = [
        ContaminationEvent(
            source="source",
            target="target",
            rate=0.09,
            conta_line_species=[],
        )
    ]

    with caplog.at_level(logging.WARNING):
        _warn_high_contamination_rates(events)

    assert not caplog.records


def test_high_contamination_rate_custom_cutoff(caplog):
    """Test the configurable high contamination cutoff."""
    events = [
        ContaminationEvent(
            source="source",
            target="target",
            rate=0.15,
            conta_line_species=[],
        )
    ]

    with caplog.at_level(logging.WARNING):
        _warn_high_contamination_rates(
            events,
            high_rate_cutoff=0.20,
        )

    assert not caplog.records


def test_run_decontamination_keeps_original_profiles():
    """Test that original and corrected profiles are returned."""
    table = pd.DataFrame(
        {
            "source": [0.4, 0.3, 0.3],
            "target": [0.2, 0.3, 0.5],
        },
        index=["species_1", "species_2", "species_3"],
    )

    events = [
        ContaminationEvent(
            source="source",
            target="target",
            rate=0.01,
            conta_line_species=[],
        )
    ]

    result = run_decontamination(
        table,
        events,
        nproc=1,
    )

    assert "source" in result.columns
    assert "target" in result.columns
    assert "target_deconta_source" in result.columns

    pd.testing.assert_series_equal(
        result["source"],
        table["source"],
    )

    pd.testing.assert_series_equal(
        result["target"],
        table["target"],
    )


def test_run_decontamination_with_no_events():
    """Test that the original table is returned when there are no events."""
    table = pd.DataFrame(
        {
            "sample_1": [0.2, 0.8],
            "sample_2": [0.5, 0.5],
        },
        index=["species_1", "species_2"],
    )

    result = run_decontamination(
        table,
        [],
        nproc=1,
    )

    pd.testing.assert_frame_equal(result, table)


def test_decontaminate_without_normalization(species_ab_table):
    """Test that the corrected profile is not renormalized."""
    worker = DecontaminationWorker(species_ab_table, normalize_ab=False)

    event = ContaminationEvent(
        source="source",
        target="target",
        rate=0.1,
        conta_line_species=[],
    )

    corrected = worker.decontaminate(event)

    # Contamination subtraction:
    # species_1: 0.2 - 0.1 * 0.4 = 0.16
    # species_2: 0.3 - 0.1 * 0.3 = 0.27
    # species_3: 0.5 - 0.1 * 0.3 = 0.47
    #
    # Minimum non-zero target abundance = 0.2, so species_1 is removed.
    # The remaining abundances keep their original values.
    expected = pd.Series(
        [0.0, 0.27, 0.47],
        index=["species_1", "species_2", "species_3"],
        name="target_deconta_source",
    )

    pd.testing.assert_series_equal(corrected, expected)
    assert corrected.sum() == pytest.approx(0.74)


def test_decontaminate_without_normalization_keeps_coverage_units():
    """Test decontamination of profiles expressed as genome coverage."""
    table = pd.DataFrame(
        {
            "source": [8.0, 5.0, 3.0],
            "target": [1.0, 2.0, 3.0],
        },
        index=["species_1", "species_2", "species_3"],
    )

    worker = DecontaminationWorker(table, normalize_ab=False)

    event = ContaminationEvent(
        source="source",
        target="target",
        rate=0.05,
        conta_line_species=[],
    )

    corrected = worker.decontaminate(event)

    # Coverage is subtracted directly, without rescaling the source:
    # species_1: 1.0 - 0.05 * 8.0 = 0.60
    # species_2: 2.0 - 0.05 * 5.0 = 1.75
    # species_3: 3.0 - 0.05 * 3.0 = 2.85
    #
    # Minimum non-zero target coverage = 1.0, so species_1 is removed.
    expected = pd.Series(
        [0.0, 1.75, 2.85],
        index=["species_1", "species_2", "species_3"],
        name="target_deconta_source",
    )

    pd.testing.assert_series_equal(corrected, expected)


def test_run_decontamination_without_normalization():
    """Test that corrected profiles keep their units end to end."""
    table = pd.DataFrame(
        {
            "source": [8.0, 5.0, 3.0],
            "target": [1.0, 2.0, 3.0],
        },
        index=["species_1", "species_2", "species_3"],
    )

    events = [
        ContaminationEvent(
            source="source",
            target="target",
            rate=0.05,
            conta_line_species=[],
        )
    ]

    result = run_decontamination(
        table,
        events,
        nproc=1,
        normalize_ab=False,
    )

    # 0.0 + 1.75 + 2.85 = 4.60
    assert result["target_deconta_source"].sum() == pytest.approx(4.60)

    pd.testing.assert_series_equal(result["source"], table["source"])
    pd.testing.assert_series_equal(result["target"], table["target"])


@pytest.fixture
def conta_line_table():
    """Return a table whose target is pure contamination from the source.

    Ten species lie exactly on a contamination line of rate 0.05.
    """
    source = np.arange(1, 11, dtype=float)

    return pd.DataFrame(
        {
            "source": source,
            "target": 0.05 * source,
        },
        index=[f"species_{i}" for i in range(1, 11)],
    )


@pytest.fixture
def conta_line_event():
    """Return an event whose reported rate differs from the actual one."""
    return ContaminationEvent(
        source="source",
        target="target",
        rate=0.5,
        conta_line_species=[f"species_{i}" for i in range(1, 11)],
    )


def test_estimate_conta_rate(conta_line_table, conta_line_event):
    """Test that the rate is recovered from the contamination line species."""
    rate = estimate_conta_rate(conta_line_table, conta_line_event)

    assert rate == pytest.approx(0.05)


def test_estimate_conta_rate_is_a_geometric_mean():
    """Test that the ratios are averaged in log space."""
    source = np.full(8, 1.0)
    # Ratios alternate between 0.02 and 0.08. Their geometric mean is
    # sqrt(0.02 * 0.08) = 0.04, whereas their arithmetic mean is 0.05.
    target = np.tile([0.02, 0.08], 4)

    table = pd.DataFrame(
        {"source": source, "target": target},
        index=[f"species_{i}" for i in range(1, 9)],
    )

    event = ContaminationEvent(
        source="source",
        target="target",
        rate=0.5,
        conta_line_species=list(table.index),
    )

    assert estimate_conta_rate(table, event) == pytest.approx(0.04)


def test_estimate_conta_rate_follows_table_units(conta_line_table, conta_line_event):
    """Test that the estimate is expressed in the units of the table."""
    scaled = conta_line_table.copy()
    scaled["target"] *= 7.0

    rate = estimate_conta_rate(scaled, conta_line_event)

    # Scaling the target sample scales every ratio, and therefore the rate.
    assert rate == pytest.approx(0.35)


def test_estimate_conta_rate_ignores_absent_species(conta_line_table, conta_line_event):
    """Test that species absent from either sample are ignored."""
    table = conta_line_table.copy()
    table.loc["species_1", "target"] = 0.0
    table.loc["species_2", "source"] = 0.0

    # Eight species remain, which is the required minimum.
    assert estimate_conta_rate(table, conta_line_event) == pytest.approx(0.05)


def test_estimate_conta_rate_ignores_unknown_species(conta_line_table, conta_line_event):
    """Test that species missing from the abundance table are ignored."""
    conta_line_event.conta_line_species = conta_line_event.conta_line_species + [
        "unknown_species",
    ]

    assert estimate_conta_rate(conta_line_table, conta_line_event) == pytest.approx(0.05)


def test_estimate_conta_rate_falls_back_on_too_few_species(
    conta_line_table,
    conta_line_event,
    caplog,
):
    """Test that the reported rate is kept when too few species are left."""
    conta_line_event.conta_line_species = [f"species_{i}" for i in range(1, 8)]

    with caplog.at_level(logging.WARNING):
        rate = estimate_conta_rate(conta_line_table, conta_line_event)

    assert rate == pytest.approx(conta_line_event.rate)
    assert "not recomputed" in caplog.text
    assert "7 species available but 8 required" in caplog.text


def test_decontaminate_with_recomputed_rate(conta_line_table, conta_line_event):
    """Test that the recomputed rate is used instead of the reported one."""
    table = conta_line_table.copy()
    # Give the target a species of its own so the profile is not emptied.
    table.loc["species_11"] = [0.0, 1.0]

    worker = DecontaminationWorker(table, normalize_ab=False, recompute_rate=True)

    corrected = worker.decontaminate(conta_line_event)

    # The actual rate is 0.05, so the contamination line species cancel out
    # exactly. The reported rate of 0.5 would have over-subtracted instead.
    assert corrected.loc["species_11"] == pytest.approx(1.0)
    assert (corrected.drop("species_11") == 0.0).all()


def test_decontaminate_without_recomputed_rate_uses_reported_rate(species_ab_table):
    """Test that the reported rate is used by default."""
    worker = DecontaminationWorker(species_ab_table, recompute_rate=False)

    event = ContaminationEvent(
        source="source",
        target="target",
        rate=0.1,
        conta_line_species=[],
    )

    default_worker = DecontaminationWorker(species_ab_table)

    pd.testing.assert_series_equal(
        worker.decontaminate(event),
        default_worker.decontaminate(event),
    )


def test_run_decontamination_with_recomputed_rate_skips_high_rate_warning(
    conta_line_table,
    conta_line_event,
    caplog,
):
    """Test that reported rates are not checked when they are recomputed."""
    with caplog.at_level(logging.WARNING):
        run_decontamination(
            conta_line_table,
            [conta_line_event],
            nproc=1,
            recompute_rate=True,
        )

    # The reported rate of 0.5 is above the cutoff but is about to be
    # discarded, so warning about it would be misleading.
    assert "at least 10%" not in caplog.text


def test_run_decontamination_without_recomputed_rate_warns_on_high_rate(
    conta_line_table,
    conta_line_event,
    caplog,
):
    """Test that reported rates are still checked when they are used."""
    with caplog.at_level(logging.WARNING):
        run_decontamination(
            conta_line_table,
            [conta_line_event],
            nproc=1,
            recompute_rate=False,
        )

    assert "at least 10%" in caplog.text


@pytest.mark.parametrize(
    "normalize_ab, recompute_rate",
    [(True, True), (True, False), (False, True)],
)
def test_no_warning_when_rates_are_applicable(normalize_ab, recompute_rate, caplog):
    """Test that no warning is emitted when the rates can be used as they are."""
    with caplog.at_level(logging.WARNING):
        _warn_rates_not_recomputed(normalize_ab, recompute_rate)

    assert not caplog.records


def test_warn_rates_not_recomputed_without_normalization(caplog):
    """Test the warning emitted for reported rates on non-normalized data."""
    with caplog.at_level(logging.WARNING):
        _warn_rates_not_recomputed(normalize_ab=False, recompute_rate=False)

    assert "Normalization is disabled" in caplog.text
    assert "--recompute-rate" in caplog.text
