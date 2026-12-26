"""Group-aware splitting. The unit is always a group of recordings, never a window."""

import hashlib
from collections import defaultdict
from collections.abc import Iterable, Mapping

from skyhush.manifest import Split

DEFAULT_FRACTIONS: Mapping[Split, float] = {"train": 0.6, "val": 0.2, "test": 0.2}


def _rank(seed: int, group: str) -> str:
    return hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()


def assign_splits(
    groups: Iterable[tuple[str, str, float]],
    *,
    seed: int,
    fractions: Mapping[Split, float] = DEFAULT_FRACTIONS,
) -> dict[str, Split]:
    """Map each group to a split, balancing seconds of audio within every stratum.

    `groups` yields (group, stratum, seconds) and may repeat a group. A group that spans several
    strata is counted in the one where it has most audio. Groups are visited in a hash order that
    depends only on the seed and the group name, and each goes to the split that is furthest below
    its target, so adding a dataset does not reshuffle the others.
    """
    seconds: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for group, stratum, duration in groups:
        seconds[group][stratum] += duration

    strata: dict[str, list[str]] = defaultdict(list)
    for group, per_stratum in seconds.items():
        strata[max(sorted(per_stratum), key=lambda s: per_stratum[s])].append(group)

    result: dict[str, Split] = {}
    for members in strata.values():
        filled: dict[Split, float] = dict.fromkeys(fractions, 0.0)
        for group in sorted(members, key=lambda g: _rank(seed, g)):
            target = min(fractions, key=lambda s: filled[s] / fractions[s])
            result[group] = target
            filled[target] += sum(seconds[group].values())
    return result
