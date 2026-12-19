"""Prints the interactive discovery graph as mermaid text: python -m scripts.show_graph"""

from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver

from triggers.interactive_discovery.query.graph import build_graph


def main() -> None:
    """Print the graph."""
    app = build_graph(InMemorySaver())
    print(app.get_graph().draw_mermaid())


if __name__ == "__main__":
    main()
