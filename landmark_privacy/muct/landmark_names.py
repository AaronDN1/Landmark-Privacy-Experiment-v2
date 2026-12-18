"""
MUCT 76-point layout (indices 0–75).

MUCT uses the FGnet / XM2VTS 68-point scheme for indices 0–67, plus eight
additional points around the eyes at indices 68–75 (four per eye). This is
**not** the dlib / iBUG 68-point ordering. MUCT does not annotate ear landmarks.

Source: Milborrow et al., MUCT paper & STASM landmark table (land.hpp / thesis App. A).
"""

from __future__ import annotations

MUCT_NUM_POINTS = 76
MUCT_XM2VTS_COUNT = 68
EXTRA_EYE_START = 68
EXTRA_EYE_END = 75

# STASM / XM2VTS names for indices 0–67
XM2VTS_LANDMARK_NAMES: dict[int, str] = {
    0: "LTemple",
    1: "LJaw1",
    2: "LJaw2",
    3: "LJaw3_MouthLine",
    4: "LJaw4",
    5: "LJaw5",
    6: "LJaw6",
    7: "TipOfChin",
    8: "RJaw6",
    9: "RJaw5",
    10: "RJaw4",
    11: "RJaw3_MouthLine",
    12: "RJaw2",
    13: "RJaw1",
    14: "RTemple",
    15: "ROuterEyeBrow",
    16: "ROuterTopEyeBrow",
    17: "RInnerTopEyeBrow",
    18: "RInnerEyeBrow",
    19: "Landmark19",
    20: "Landmark20",
    21: "LOuterEyeBrow",
    22: "LOuterTopEyeBrow",
    23: "LInnerTopEyeBrow",
    24: "LInnerEyeBrow",
    25: "Landmark25",
    26: "Landmark26",
    27: "LEyeOuter",
    28: "LEyeTop",
    29: "LEyeInner",
    30: "LEyeBottom",
    31: "LEye",
    32: "REyeOuter",
    33: "REyeTop",
    34: "REyeInner",
    35: "REyeBottom",
    36: "REye",
    37: "LNoseTop",
    38: "LNoseMid",
    39: "LNoseBot0",
    40: "LNoseBot1",
    41: "Nosebase",
    42: "RNoseBot1",
    43: "RNoseBot0",
    44: "RNoseMid",
    45: "RNoseTop",
    46: "LNostril",
    47: "RNostril",
    48: "LMouthCorner",
    49: "Mouth49",
    50: "Mouth50",
    51: "MouthTopOfTopLip",
    52: "Mouth52",
    53: "Mouth53",
    54: "RMouthCorner",
    55: "Mouth55",
    56: "Mouth56",
    57: "MouthBotOfBotLip",
    58: "Mouth58",
    59: "Mouth59",
    60: "MouthTopOfBotLip",
    61: "Mouth62",
    62: "Mouth63",
    63: "Mouth64",
    64: "Mouth65",
    65: "Mouth65",  # duplicate label in STASM table column; distinct index 65
    66: "MouthBotOfTopLip",
    67: "NoseTip",
}

MUCT_EXTRA_EYE_NAMES: dict[int, str] = {
    68: "LEyeExtra0",
    69: "LEyeExtra1",
    70: "LEyeExtra2",
    71: "LEyeExtra3",
    72: "REyeExtra0",
    73: "REyeExtra1",
    74: "REyeExtra2",
    75: "REyeExtra3",
}


def landmark_name(index: int) -> str:
    if 0 <= index < MUCT_XM2VTS_COUNT:
        return XM2VTS_LANDMARK_NAMES[index]
    if EXTRA_EYE_START <= index <= EXTRA_EYE_END:
        return MUCT_EXTRA_EYE_NAMES[index]
    raise ValueError(f"Invalid MUCT landmark index: {index}")