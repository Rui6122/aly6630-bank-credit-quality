"""The refresh runner must run every script after the scripts whose files it reads."""
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))
import run_pipeline  # noqa: E402
import step13_pipeline_diagram as diagram  # noqa: E402


def script_of(node):
    """'step3b\\nlabel check' -> 'step3b_...py' file name in run_pipeline's lists, or None."""
    name = diagram.STEPS[node][2].split("\n")[0]
    for s in run_pipeline.DOWNLOADS + run_pipeline.ORDER:
        if s.startswith(name + "_"):
            return s
    return None


def test_runner_follows_the_graph():
    order = run_pipeline.DOWNLOADS + run_pipeline.ORDER
    for a, b in diagram.EDGES:
        sa, sb = script_of(a), script_of(b)
        if sa and sb:
            assert order.index(sa) < order.index(sb), f"{sb} runs before {sa}"


def test_every_script_is_in_the_runner_except_the_packets():
    scripts = {p.name for p in CODE.glob("step*.py")}
    listed = set(run_pipeline.DOWNLOADS + run_pipeline.ORDER)
    assert scripts - listed == {"step3c_review_packets.py"}


def test_graph_is_acyclic():
    diagram.check_acyclic()
