"""Archive of the original eight-beat phrases. The current set lives in src/tracks.json."""

# Each song has a verse, a chorus hook and a variation for the last chorus.
MOTIFS: dict[int, tuple[str, str, str]] = {
    2: ("Lreach wing open Rreach", "Lsky Rsweep Lsweep Rsky", "Lstep Lpull Rstep Rpull"),
    3: ("Lstep Rstep Lreach Rreach", "Lwave Lreach Rreach Rwave", "Lstep Rsweep Lsweep Rstep"),
    4: ("Lsweep open star Rsweep", "Lsky Lsweep Rsweep Rsky", "Lwave open down Rwave"),
    5: ("Lcurl Lstep Rcurl Rstep", "Lkick wing down Rkick", "Lcurl Lsweep Rsweep Rcurl"),
    6: ("Lstep Lsweep Rsweep Rstep", "Ldisco Lsky Rsky Rdisco", "Lkick star flex Rkick"),
    7: ("Lpull flex open Rpull", "Lsweep Rsky Lsky Rsweep", "Lstep open wing Rstep"),
    8: ("Lstep Rreach Lreach Rstep", "Lknee Rreach Lreach Rknee", "Lkick open star Rkick"),
    9: ("Lsky open star Rsky", "Lwave Rsweep Lsweep Rwave", "Lreach Rsweep Rreach Lsweep"),
    10: ("Lstep wing open Rstep", "Lreach Rstep Lstep Rreach", "Lpull open wing Rpull"),
    11: ("Lpull Lstep Rstep Rpull", "Lcurl Rsweep Lsweep Rcurl", "Ldisco Rsweep Rdisco Lsweep"),
    12: ("Lsweep low flex Rsweep", "Lkick low star Rkick", "Lcurl Rpull Rcurl Lpull"),
    13: ("Lwave down wing Rwave", "Lstep wing down Rstep", "Lreach Lsweep Rreach Rsweep"),
    14: ("Lstep open star Rstep", "Lsky Rstep Lstep Rsky", "Lpull crown star Rpull"),
    15: ("Lpush wing down Rpush", "Lstep Lpull Rpull Rstep", "Lknee down open Rknee"),
    16: ("Ldisco open down Rdisco", "Lreach Lsky Rsky Rreach", "Lstep Lsweep Rstep Rsweep"),
    17: ("Lsky up star Rsky", "Lcurl Rsky Lsky Rcurl", "Lkick Rsweep Lsweep Rkick"),
    18: ("Lreach Rreach Lstep Rstep", "Lwave open wing Rwave", "Lcurl Rreach Lreach Rcurl"),
    19: ("Lsweep star open Rsweep", "Lsky open down Rsky", "Lpull up star Rpull"),
    20: ("Lpull Lstep Rpull Rstep", "Lkick wing open Rkick", "Lcurl open down Rcurl"),
    21: ("Lwave Rsweep Rwave Lsweep", "Lsweep Lsky Rsky Rsweep", "Lknee Lpull Rpull Rknee"),
    22: ("Lsweep wing down Rsweep", "Lpull Lsweep Rsweep Rpull", "Lstep Rsweep Rstep Lsweep"),
    23: ("Lstep Rsky Rstep Lsky", "Lkick open down Rkick", "Lstep Lcurl Rstep Rcurl"),
    24: ("Lreach Rreach Lreach Rreach", "Lsky Lreach Rreach Rsky", "Lwave down open Rwave"),
    25: ("Lstep down wing Rstep", "Lpull low flex Rpull", "Lreach down wing Rreach"),
    26: ("Lstep Lsky Rstep Rsky", "Lkick Rsky Lsky Rkick", "Lpull Lcurl Rpull Rcurl"),
    27: ("Lstep open flex Rstep", "Lknee Lstep Rstep Rknee", "Lsky Rpull Rsky Lpull"),
    28: ("Lstep Rstep Lstep Rstep", "Lreach Rsweep Lsweep Rreach", "Lwave wing open Rwave"),
    29: ("Lsweep Lsky Rsweep Rsky", "Lpull star crown Rpull", "Lkick Rsky Rkick Lsky"),
    30: ("Lcurl Lpull Rcurl Rpull", "Lkick Rpull Lpull Rkick", "Lknee wing down Rknee"),
    31: ("Lstep flex star Rstep", "Ldisco Rstep Lstep Rdisco", "Lkick flex star Rkick"),
    32: ("Lpull Lsweep Rpull Rsweep", "Lcurl open wing Rcurl", "Lkick Lstep Rstep Rkick"),
    33: ("Lreach wing down Rreach", "Lwave Rstep Lstep Rwave", "Lsweep down open Rsweep"),
    34: ("Lsky Lsweep Rsky Rsweep", "Lsweep star crown Rsweep", "Lsweep Lstep Rsweep Rstep"),
    35: ("Lpush Lreach Rreach Rpush", "Lpull wing star Rpull", "Lcurl low flex Rcurl"),
    36: ("Lreach open down Rreach", "Ldisco Lreach Rreach Rdisco", "Lstep Rpull Rstep Lpull"),
    37: ("Lsky Rstep Rsky Lstep", "Lkick star up Rkick", "Lcurl star flex Rcurl"),
    38: ("Lwave Lsweep Rwave Rsweep", "Lknee open down Rknee", "Lwave Lsky Rsky Rwave"),
    39: ("Lsweep flex star Rsweep", "Lcurl Lstep Rstep Rcurl", "Lsky Lstep Rsky Rstep"),
    40: ("Lstep wing flex Rstep", "Lcurl Lpull Rpull Rcurl", "Lkick Rstep Lstep Rkick"),
    41: ("Lpull open star Rpull", "Lstep Lsky Rsky Rstep", "Lknee Rsky Lsky Rknee"),
    42: ("Lsky Rpull Lpull Rsky", "Lkick Lsweep Rsweep Rkick", "Lcurl Rsky Rcurl Lsky"),
    43: ("Lstep star open Rstep", "Lpull crown flex Rpull", "Lcurl open star Rcurl"),
    44: ("Lreach down open Rreach", "Lsweep Rreach Lreach Rsweep", "Lstep wing star Rstep"),
    45: ("Lpull Rreach Lreach Rpull", "Lknee Lsweep Rsweep Rknee", "Lkick open flex Rkick"),
    46: ("Ldisco open wing Rdisco", "Ldisco Rsweep Lsweep Rdisco", "Lsky Rsweep Rsky Lsweep"),
    47: ("Lstep low flex Rstep", "Lcurl Rpull Lpull Rcurl", "Lkick low up Rkick"),
    48: ("Lsweep Rwave Rsweep Lwave", "Lstep Rsky Lsky Rstep", "Lknee wing open Rknee"),
    49: ("Lsweep Lstep Rstep Rsweep", "Lsky star up Rsky", "Lsweep Lreach Rsweep Rreach"),
    50: ("Lstep Rpull Lpull Rstep", "Lkick flex up Rkick", "Lcurl open flex Rcurl"),
}

# Opening, answer, build, release, half-time break, final pose.
STYLES: list[tuple[str, ...]] = [
    (
        "open flex star open",
        "wing open flex wing",
        "open star crown open",
        "open flex up open",
        "Lreach Rreach",
        "star flex up crown",
    ),
    (
        "wing open star open",
        "open low flex open",
        "open flex up open",
        "open star flex wing",
        "Lsweep Rsweep",
        "up flex star up",
    ),
    (
        "open wing down open",
        "wing cross wing open",
        "open star flex open",
        "open down wing open",
        "Lreach Rreach",
        "star crown open star",
    ),
    (
        "open star crown open",
        "open flex crown open",
        "open star up open",
        "open wing down open",
        "Lsweep Rsweep",
        "crown star open up",
    ),
    (
        "down wing cross wing",
        "wing down open wing",
        "wing open flex open",
        "wing cross wing open",
        "Lstep Rstep",
        "flex low open flex",
    ),
]

ACCENTS: dict[int, str] = {
    1: "open Lstep Rstep open",
    2: "open Lknee Lstep open",
    3: "open Lkick Lcurl open",
}


def mirror(phrase: str) -> str:
    return phrase.translate(str.maketrans("LR", "RL"))


def routines(track_id: int, level: int, n: int) -> list[str]:
    """Return n phrases, starting at beat 8 and returning to the hook at beat 96."""
    verse, hook, variation = MOTIFS[track_id]
    intro, answer, build, release, bridge, final = STYLES[(track_id - 1) % 5]
    accent = ACCENTS[level]
    bars = [
        intro, verse, answer, mirror(verse), build,
        hook, accent, mirror(hook), release,
        bridge, build,
    ]
    chorus = [
        hook, mirror(accent), mirror(hook) if n >= 17 else variation, answer,
        variation, build, mirror(variation), release,
    ]
    while len(bars) < n:
        bars.extend(chorus)
    if n <= 12:
        return bars[:n]
    # An odd-length cut ends after a side move. Recenter before the last pose.
    if n % 2:
        final = "open " + final.split(" ", 1)[1]
    return bars[:n - 1] + [final]
