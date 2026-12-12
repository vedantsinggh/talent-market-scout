"""Export the compiled graph's structure to docs/graph.mmd, docs/graph.dot and docs/graph.png.

The diagram comes from the compiled graph itself (graph.get_graph()), so it cannot drift
from the wiring in scout/graph.py. No API is called: the graph is built with a client that
is never used. The PNG is rendered locally with Graphviz `dot`; LangGraph's
draw_mermaid_png() is avoided because it sends the diagram to an external web service.

Usage: python scripts/export_graph.py
"""

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scout.adzuna import AdzunaClient  # noqa: E402
from scout.graph import build_graph  # noqa: E402
from scout.nodes.deps import Deps  # noqa: E402
from scout.tools import make_search_tool  # noqa: E402

INTERRUPT_NODES = {"ask_clarification", "review_plan"}
LLM_NODES = {"assess_request", "plan_search", "call_search_model", "extract_skills_batch", "write_brief"}


def to_dot(graph) -> str:
    lines = [
        "digraph scout {",
        '  rankdir=TB; node [shape=box, style="rounded,filled", fillcolor=white, fontname=Helvetica];',
        "  edge [fontname=Helvetica, fontsize=10];",
    ]
    for node_id in graph.nodes:
        if node_id in ("__start__", "__end__"):
            label = node_id.strip("_")
            lines.append(f'  "{node_id}" [label="{label}", shape=oval, fillcolor="#eeeeee"];')
        elif node_id in INTERRUPT_NODES:
            lines.append(f'  "{node_id}" [label="{node_id}\\n(interrupt)", fillcolor="#fff2cc"];')
        elif node_id in LLM_NODES:
            lines.append(f'  "{node_id}" [label="{node_id}\\n(LLM)", fillcolor="#dae8fc"];')
        else:
            lines.append(f'  "{node_id}";')
    for edge in graph.edges:
        style = ' [style=dashed]' if edge.conditional else ""
        lines.append(f'  "{edge.source}" -> "{edge.target}"{style};')
    lines.append("}")
    return "\n".join(lines) + "\n"


def main() -> None:
    deps = Deps(llm=None, search_tool=make_search_tool(AdzunaClient("unused", "unused", cache_only=True)))
    graph = build_graph(deps).get_graph()
    docs = ROOT / "docs"
    (docs / "graph.mmd").write_text(graph.draw_mermaid())
    dot_path = docs / "graph.dot"
    dot_path.write_text(to_dot(graph))
    print(f"wrote {docs / 'graph.mmd'} and {dot_path}")
    if shutil.which("dot") is None:
        print("Graphviz 'dot' not found; skipped PNG. Install graphviz to render it.")
        return
    png = docs / "graph.png"
    subprocess.run(["dot", "-Tpng", "-Gdpi=110", str(dot_path), "-o", str(png)], check=True)
    print(f"wrote {png}")


if __name__ == "__main__":
    main()
