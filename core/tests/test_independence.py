"""The checker must not share code with the solver path."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest
from helpers import load_fixture, with_sweep

from clara_core import canonical
from clara_core.lp.solve import solve_document

CORE = Path(__file__).resolve().parents[1]
PKG = CORE / "clara_core"
CERTIFY = PKG / "lp" / "certify.py"
ALLOWED = {"numpy", "fractions"}
# Checker modules: they may import each other, numpy, fractions and the standard library, nothing else.
CHECKER = {
    "clara_core.canonical": PKG / "canonical.py",
    "clara_core.lp.certify": CERTIFY,
    "clara_core.lp.basis": PKG / "lp" / "basis.py",
    "clara_core.lp.sensitivity": PKG / "lp" / "sensitivity.py",
    "clara_core.milp.certify": PKG / "milp" / "certify.py",
    "clara_core.milp.exact_bb": PKG / "milp" / "exact_bb.py",
    "clara_core.milp.vipr": PKG / "milp" / "vipr.py",
    "clara_core.milp.vipr_check": PKG / "milp" / "vipr_check.py",
    "clara_core.lp.simplex": PKG / "lp" / "simplex.py",
    "clara_core.tradeoff": PKG / "tradeoff.py",
}
# The verify path rebuilds results from reports; it may also use these, but never a solver module.
VERIFY_PATH = {
    "clara_core.cli": PKG / "cli.py",
    "clara_core.lp.schema": PKG / "lp" / "schema.py",
    "clara_core.milp.schema": PKG / "milp" / "schema.py",
}
SOLVER = {"highspy", "scipy", "clara_core.lp.solve", "clara_core.milp.solve"}


def _is_module(name: str) -> bool:
    parts = name.split(".")
    return parts[0] == "clara_core" and PKG.parent.joinpath(*parts).with_suffix(".py").exists()


def _imports(path: Path, toplevel_only: bool = False) -> set[str]:
    tree = ast.parse(path.read_text())
    nodes = tree.body if toplevel_only else ast.walk(tree)
    mods = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"relative import in {path.name}"
            # "from clara_core.milp import exact_bb" imports the submodule clara_core.milp.exact_bb.
            mods |= {f"{node.module}.{a.name}" if _is_module(f"{node.module}.{a.name}") else node.module
                     for a in node.names}
        elif isinstance(node, ast.Call) and getattr(node.func, "id", None) == "__import__":
            raise AssertionError(f"dynamic import in {path.name}")
    return mods


def test_independence_certify_imports():
    roots = {m.split(".")[0] for m in _imports(CERTIFY)}
    outside = {m for m in roots if m not in ALLOWED and m not in sys.stdlib_module_names}
    assert not outside, outside
    assert not roots & {"highspy", "scipy", "clara_core", "importlib"}


@pytest.mark.parametrize("module", sorted(CHECKER))
def test_independence_checker_modules(module):
    mods = _imports(CHECKER[module])
    internal = {m for m in mods if m.split(".")[0] == "clara_core"}
    external = {m.split(".")[0] for m in mods} - {"clara_core"}
    assert internal <= set(CHECKER), internal - set(CHECKER)
    assert not {m for m in external if m not in ALLOWED and m not in sys.stdlib_module_names}
    assert "importlib" not in external


@pytest.mark.parametrize("module", sorted(VERIFY_PATH))
def test_independence_verify_path_imports(module):
    # cli.py imports the solver lazily inside the solve command; module level must stay clean.
    mods = _imports(VERIFY_PATH[module], toplevel_only=module == "clara_core.cli")
    assert not {m for m in mods if m in SOLVER or m.split(".")[0] in SOLVER}
    internal = {m for m in mods if m.split(".")[0] == "clara_core"}
    assert internal <= set(CHECKER) | set(VERIFY_PATH)


CASES = [
    ("budget_groups", None),
    ("lp_ranging", None),
    ("milp_gap", [4, 8, 13]),
    ("milp_zero_gap", None),
    ("milp_infeasible", None),
    ("milp_bb_knapsack", [10, 12]),
    ("milp_int_infeasible", None),
]


@pytest.mark.parametrize("name, sweep", CASES)
def test_independence_verify_runs_without_solver(name, sweep, tmp_path):
    """verify works with highspy and scipy made unimportable."""
    doc = load_fixture(name)
    if sweep:
        doc = with_sweep(doc, sweep)
    inp = tmp_path / "in.json"
    inp.write_bytes(canonical.dumps(doc))
    out = tmp_path / "out.json"
    out.write_bytes(canonical.dumps(solve_document(doc)))
    code = (
        "import sys; sys.modules['highspy'] = None; sys.modules['scipy'] = None\n"
        "from clara_core.cli import main\n"
        f"sys.exit(main(['verify', {str(inp)!r}, {str(out)!r}]))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=CORE, capture_output=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert b'"verified":true' in proc.stdout
    assert b"clara_core.lp.solve" not in proc.stderr


def _names(fn: ast.FunctionDef) -> set[str]:
    return {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}


def test_independence_vipr_check_imports_nothing_from_producer():
    """vipr_check replays the VIPR rules alone; it must not import the producer or the search."""
    mods = _imports(PKG / "milp" / "vipr_check.py")
    assert "clara_core.milp.vipr" not in mods
    assert "clara_core.milp.exact_bb" not in mods
    assert "clara_core.lp.basis" not in mods
    assert "clara_core.lp.simplex" not in mods
    assert not mods & SOLVER
    # Nor the other way round: the producer cannot shape its output around the checker it is judged by.
    assert "clara_core.milp.vipr_check" not in _imports(PKG / "milp" / "vipr.py")


def test_independence_tree_verifier_never_searches():
    """verify_tree re-derives each node from lp/basis.py and the Farkas check; it never calls the simplex."""
    tree = ast.parse((PKG / "milp" / "exact_bb.py").read_text())
    funcs = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
    for name in ("verify_tree", "_verify"):
        used = _names(funcs[name])
        assert not used & {"simplex", "search", "solve"}, used & {"simplex", "search", "solve"}
    assert {"ExactBasis", "farkas_check"} <= _names(funcs["_verify"])
    simplex_mods = _imports(PKG / "lp" / "simplex.py")
    assert "clara_core.lp.basis" not in simplex_mods


def test_independence_exact_bb_runs_without_solver(tmp_path):
    """Search and tree check with highspy and scipy made unimportable."""
    code = (
        "import sys; sys.modules['highspy'] = None; sys.modules['scipy'] = None\n"
        "from pathlib import Path\n"
        "from clara_core import canonical\n"
        "from clara_core.lp.schema import parse_budget\n"
        "from clara_core.milp import exact_bb\n"
        "inp = parse_budget(canonical.loads(Path('tests/fixtures/milp_bb_knapsack.json').read_bytes()))\n"
        "p, _ = inp.lower()\n"
        "tree = exact_bb.search(p, inp.integer, None, exact_bb.DEFAULT_NODE_CAP)\n"
        "check = exact_bb.verify_tree(p, inp.integer, tree, None, exact_bb.DEFAULT_NODE_CAP)\n"
        "assert check['passed'] and check['best_objective'] == -14, check\n"
        "assert 'clara_core.lp.solve' not in sys.modules and 'clara_core.milp.solve' not in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=CORE, capture_output=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout
