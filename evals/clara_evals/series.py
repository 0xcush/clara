"""Per-series answer conventions. Indicator names come from the snapshot; units and rounding are ours."""

from dataclasses import dataclass

SOURCE = "wb"
DATASET = "wdi"


@dataclass(frozen=True)
class Series:
    unit: str
    decimals: int
    # growth for level series (relative change is meaningful), difference for rates and durations
    change: str


SERIES = {
    "NY.GDP.PCAP.CD": Series("USD", 0, "growth"),
    "SP.POP.TOTL": Series("persons", 0, "growth"),
    "SP.DYN.LE00.IN": Series("years", 2, "difference"),
    "SL.UEM.TOTL.ZS": Series("percent", 2, "difference"),
    "FP.CPI.TOTL.ZG": Series("percent", 2, "difference"),
    "SE.XPD.TOTL.GD.ZS": Series("percent", 2, "difference"),
    "SI.POV.GINI": Series("index", 1, "difference"),
}

GROWTH_DECIMALS = 2


def change_unit(s: Series) -> str:
    if s.change == "growth":
        return "percent"
    return "percentage points" if s.unit == "percent" else s.unit


def cell_id(series: str, country: str, year: int) -> str:
    return f"{SOURCE}:{DATASET}:{series}:{country}:{year}"


def parse_cell_id(cid: str) -> tuple[str, str, int]:
    """Returns (series, country, year); raises ValueError on anything else."""
    parts = cid.split(":")
    if len(parts) != 5 or parts[0] != SOURCE or parts[1] != DATASET:
        raise ValueError(f"not a {SOURCE}:{DATASET} cell id: {cid!r}")
    series, country, year = parts[2], parts[3], parts[4]
    if not (len(country) == 3 and country.isalpha() and country.isupper()) or not year.isdigit():
        raise ValueError(f"malformed cell id: {cid!r}")
    return series, country, int(year)
