"""Licence records for each source, as stated on the publisher's own pages (opened 2026-10-30)."""

SOURCES = {
    "wb-wdi": {
        "publisher": "World Bank",
        "dataset": "World Development Indicators",
        "api": "https://api.worldbank.org/v2/",
        "licence_id": "CC-BY-4.0",
        "licence_name": "Creative Commons Attribution 4.0 International",
        # WDI catalogue entry: "License: Creative Commons Attribution 4.0", linking to the page below, which
        # defines CC-BY 4.0 plus the World Bank's additional mandatory terms.
        "licence_url": "https://datacatalog.worldbank.org/public-licenses?fragment=cc",
        "licence_stated_at": "https://datacatalog.worldbank.org/search/dataset/0037712/World-Development-Indicators",
        "licence_verified_on": "2026-10-30",
        "attribution": "World Bank, World Development Indicators",
    },
}

# Licences under which an item may enter the benchmark (claim C16).
OPEN_LICENCES = {"CC-BY-4.0"}

# licence_id is the SPDX identifier; every v0 licence has one.
LICENCE_FIELDS = ("licence_id", "licence_name", "licence_url", "licence_stated_at")
