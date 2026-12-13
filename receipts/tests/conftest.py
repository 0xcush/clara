import sys

from hypothesis import settings

settings.register_profile("clara", derandomize=True, database=None, deadline=None, print_blob=False)
settings.load_profile("clara")


def pytest_terminal_summary(terminalreporter):
    from helpers import MUTATION_COUNTS

    # -q hides the session header; the suite runs on CPython 3.11 and 3.12 and says which.
    terminalreporter.write_line(f"python {sys.version}")

    if MUTATION_COUNTS:
        total = sum(MUTATION_COUNTS.values())
        parts = ", ".join(f"{k}={MUTATION_COUNTS[k]}" for k in sorted(MUTATION_COUNTS))
        terminalreporter.write_line(f"tamper mutations run: {total} ({parts})")
