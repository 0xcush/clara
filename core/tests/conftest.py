import sys

from hypothesis import settings

settings.register_profile("clara", derandomize=True, database=None, deadline=None, print_blob=False)
settings.load_profile("clara")


def pytest_report_header(config):
    return f"sys.version: {sys.version}"


def pytest_terminal_summary(terminalreporter):
    from helpers import MODE_COUNTS, VIPR_SUMMARY

    # -q hides the report header; the interpreter must show in every run (3.11 and 3.12 are both supported).
    terminalreporter.write_line(f"sys.version: {sys.version}")
    if MODE_COUNTS:
        parts = ", ".join(f"{k}={MODE_COUNTS[k]}" for k in sorted(MODE_COUNTS))
        terminalreporter.write_line(f"property test counters: {parts}")
    for line in VIPR_SUMMARY:
        terminalreporter.write_line(line)
