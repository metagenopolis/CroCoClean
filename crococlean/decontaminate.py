"""Functions for decontaminating species abundance profiles."""

import logging
from collections import Counter
from multiprocessing import Pool
from time import perf_counter
from typing import Final
from tqdm import tqdm
import numpy as np
import pandas as pd
from crococlean.conta_event import ContaminationEvent

# Number of species CroCoDeEL requires to define a contamination line, and
# therefore the minimum number of species needed to re-estimate its rate.
CONTA_LINE_MIN_NUM_SPECIES: Final[int] = 8


def run_decontamination(
    species_ab_table: pd.DataFrame,
    conta_events: list[ContaminationEvent],
    nproc: int,
    normalize_ab: bool = True,
    recompute_rate: bool = False,
) -> pd.DataFrame:
    """Generate decontaminated abundance profiles for contamination events."""
    if not conta_events:
        return species_ab_table.copy()

    if recompute_rate:
        logging.info(
            "Contamination rates will be recomputed from the species abundance table"
        )
    else:
        _warn_high_contamination_rates(conta_events)

    _warn_rates_not_recomputed(normalize_ab, recompute_rate)
    _warn_multiple_contamination_sources(conta_events)

    start = perf_counter()
    logging.info(
        "Performing decontamination using %d process%s...",
        nproc,
        "" if nproc == 1 else "es",
    )

    worker = DecontaminationWorker(species_ab_table, normalize_ab, recompute_rate)
    corrected_profiles = []

    with Pool(processes=nproc) as pool:
        all_tasks = pool.imap_unordered(
            worker.decontaminate,
            conta_events,
            chunksize=100,
        )
        pbar = tqdm(
            all_tasks,
            total=len(conta_events),
            leave=False,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} contamination events processed{postfix}",
        )

        for corrected in pbar:
            corrected_profiles.append(corrected)

    logging.info("Decontamination completed in %.1f seconds", perf_counter() - start)

    return pd.concat(
        [species_ab_table, pd.concat(corrected_profiles, axis=1)],
        axis=1,
    )


def _warn_multiple_contamination_sources(
    conta_events: list[ContaminationEvent],
) -> None:
    target_counts = Counter(event.target for event in conta_events)

    n_targets_multiple_sources = sum(count > 1 for count in target_counts.values())

    if n_targets_multiple_sources:
        logging.warning(
            "Multiple contamination sources were detected for %d target sample%s. "
            "Each decontamination will be performed independently.",
            n_targets_multiple_sources,
            "" if n_targets_multiple_sources == 1 else "s",
        )


def _warn_rates_not_recomputed(
    normalize_ab: bool,
    recompute_rate: bool,
) -> None:
    if normalize_ab or recompute_rate:
        return

    logging.warning(
        "Normalization is disabled but contamination rates are not recomputed.",
    )
    logging.warning(
        "CroCoDeEL estimates contamination rates on relative abundance "
        "profiles, so they are not directly applicable to abundances "
        "expressed in other units. Consider using --recompute-rate.",
    )


def _warn_high_contamination_rates(
    conta_events: list[ContaminationEvent],
    high_rate_cutoff: float = 0.10,
) -> None:
    high_rate_events = [
        event for event in conta_events if event.rate >= high_rate_cutoff
    ]

    if high_rate_events:
        logging.warning(
            "%d contamination event%s have a contamination rate of at least %.0f%%.",
            len(high_rate_events),
            "" if len(high_rate_events) == 1 else "s",
            high_rate_cutoff * 100,
        )
        logging.warning(
            "Decontamination may be less accurate at high "
            "contamination levels, and some species introduced by "
            "contamination may be missed and therefore not set to zero.",
        )


def estimate_conta_rate(
    species_ab_table: pd.DataFrame,
    conta_event: ContaminationEvent,
    min_num_species: int = CONTA_LINE_MIN_NUM_SPECIES,
) -> float:
    """Re-estimate the contamination rate of a contamination event.

    CroCoDeEL models contamination as a line of slope one in log10 abundance
    space and sets its offset to the mean of log10(source) - log10(target)
    over the species belonging to that line. The contamination rate is the
    opposite of this offset, that is the geometric mean of the target to
    source abundance ratio over these species.

    This estimate only depends on per-species abundance ratios and is
    therefore expressed in the units of the abundance table it is computed
    on. On a table that has not been normalized, it gives the contamination
    rate to subtract directly in those units.

    The rate reported by CroCoDeEL is returned when too few species are
    left to estimate it reliably.
    """
    species = species_ab_table.index.intersection(conta_event.conta_line_species)
    source = species_ab_table.loc[species, conta_event.source]
    target = species_ab_table.loc[species, conta_event.target]

    # Species absent from either sample carry no information on the ratio.
    both_present = (source > 0) & (target > 0)
    num_species = int(both_present.sum())

    if num_species < min_num_species:
        logging.warning(
            "Contamination rate of event %s -> %s not recomputed: "
            "%d species available but %d required. "
            "The rate reported by CroCoDeEL is used instead.",
            conta_event.source,
            conta_event.target,
            num_species,
            min_num_species,
        )
        return conta_event.rate

    log_ratios = np.log10(target[both_present] / source[both_present])

    return float(10 ** log_ratios.mean())


# pylint: disable=too-few-public-methods
class DecontaminationWorker:
    """Worker for decontaminating individual contamination events."""

    def __init__(
        self,
        species_ab_table: pd.DataFrame,
        normalize_ab: bool = True,
        recompute_rate: bool = False,
    ) -> None:
        self.species_ab_table = species_ab_table
        self.normalize_ab = normalize_ab
        self.recompute_rate = recompute_rate

    def decontaminate(self, conta_event: ContaminationEvent) -> pd.Series:
        """Generate a decontaminated profile for one contamination event."""
        source = self.species_ab_table[conta_event.source]
        target = self.species_ab_table[conta_event.target]

        if self.recompute_rate:
            rate = estimate_conta_rate(self.species_ab_table, conta_event)
        else:
            rate = conta_event.rate

        # Minimum non-zero abundance in the original target profile
        min_non_zero = target[target > 0].min()

        # Remove the estimated contamination
        corrected = target - rate * source

        # Remove abundances below the detection threshold
        corrected[corrected < min_non_zero] = 0.0

        # Species known to be exclusively introduced by contamination
        corrected.loc[conta_event.conta_line_species] = 0.0

        # Renormalize to sum to one
        if self.normalize_ab:
            total = corrected.sum()
            if total > 0:
                corrected /= total

        corrected.name = f"{conta_event.target}_deconta_{conta_event.source}"

        return corrected
