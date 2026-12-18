"""
Fixed nested ordering of MUCT XM2VTS indices (0–67) for privacy experiments.

The k-point set is always the first k entries. Sets are chosen to cover eyes,
nose, mouth, jaw, brows, and detail regions as k grows. Index 67 is the
canonical 68-point subset; indices 68–75 are extra eye points and are excluded
from the automatic sequence (max 68).
"""

from __future__ import annotations

AUTOMATIC_LANDMARK_COUNTS = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 68]

# 68 unique XM2VTS indices in documented priority order
NESTED_LANDMARK_ORDER: list[int] = [
    # 5 — bilateral eyes, nose tip, mouth corners
    31,
    36,
    67,
    48,
    54,
    # 10 — eye outer, nose base, upper lip, chin
    27,
    32,
    41,
    51,
    7,
    # 15 — face outline anchors
    0,
    14,
    8,
    3,
    11,
    # 20 — eyebrows
    21,
    24,
    15,
    18,
    16,
    # 25 — additional jaw
    1,
    6,
    13,
    4,
    10,
    # 30 — nose structure
    37,
    46,
    45,
    47,
    40,
    # 35 — periorbital detail
    28,
    35,
    33,
    30,
    34,
    # 40 — mouth interior / lip line
    49,
    55,
    52,
    57,
    60,
    # 45 — jaw mid + brow top
    2,
    5,
    9,
    12,
    22,
    # 50 — brow/nose bridge / mouth / eye inner
    17,
    23,
    50,
    53,
    29,
    # 55 — nose wings and bridge
    38,
    39,
    42,
    44,
    43,
    # 60 — remaining mouth points
    56,
    58,
    59,
    61,
    62,
    # 65 — interior forehead bridge markers + mouth
    19,
    20,
    25,
    26,
    63,
    # 68 — last XM2VTS lip points (68-point subset complete)
    64,
    65,
    66,
]


def _validate_order() -> None:
    if len(NESTED_LANDMARK_ORDER) != 68:
        raise ValueError("NESTED_LANDMARK_ORDER must have exactly 68 entries")
    if len(set(NESTED_LANDMARK_ORDER)) != 68:
        raise ValueError("NESTED_LANDMARK_ORDER must be a permutation of 0..67")
    if set(NESTED_LANDMARK_ORDER) != set(range(68)):
        raise ValueError("NESTED_LANDMARK_ORDER must include each index 0..67 once")


_validate_order()


def indices_for_count(count: int) -> list[int]:
    if count < 1 or count > 68:
        raise ValueError("Landmark count must be between 1 and 68")
    return NESTED_LANDMARK_ORDER[:count]


def prefix_counts_up_to(count: int) -> list[int]:
    """Nested subset sizes to evaluate when attacking with `count` points."""
    return [c for c in AUTOMATIC_LANDMARK_COUNTS if c <= count]


def attack_sizes_for_landmark_counts(landmark_counts: list[int]) -> list[int]:
    """Union of nested automatic subset sizes plus any custom counts (e.g. 17)."""
    sizes: set[int] = set()
    for c in landmark_counts:
        sizes.update(prefix_counts_up_to(c))
        sizes.add(c)
    return sorted(sizes)