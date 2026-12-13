"""Cell ids across sources: `wb:wdi:<series>:<ISO3>:<year>` (the evals namespace, every World Bank API v2 series)
and `vdem:v16:<variable>:<ISO3>:<year>`. The source follows from the series code."""

from clara_evals.series import cell_id as wb_cell_id
from clara_evals.series import parse_cell_id as wb_parse

from . import vdem

WB_PREFIX = "wb:wdi:"
VDEM_PREFIX = vdem.NAMESPACE + ":"


def cell_id(series: str, country: str, year: int) -> str:
    return vdem.cell_id(series, country, year) if vdem.is_vdem(series) else wb_cell_id(series, country, year)


def parse_cell(cid: str) -> tuple[str, str, int]:
    """(series, country, year) of a World Bank or V-Dem cell id; ValueError on anything else."""
    if cid.startswith(VDEM_PREFIX):
        parts = cid.split(":")
        if len(parts) != 5 or not parts[4].isdigit() or not (len(parts[3]) == 3 and parts[3].isupper()):
            raise ValueError(f"malformed V-Dem cell id: {cid!r}")
        return parts[2], parts[3], int(parts[4])
    return wb_parse(cid)


def is_cell(cid: str) -> bool:
    return cid.startswith((WB_PREFIX, VDEM_PREFIX))


def source_of(series: str) -> str:
    return "vdem" if vdem.is_vdem(series) else "wb"
