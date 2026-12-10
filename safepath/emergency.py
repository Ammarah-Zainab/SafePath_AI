"""Active evacuation graph construction and safe exit evaluation for SafePath AI."""

from typing import Iterable, Optional
import networkx as nx

from safepath.algorithms import bfs_search
from safepath.graph import create_building_graph, get_emergency_exits


def get_smoke_spread_nodes(
    graph: nx.Graph,
    fire_nodes: Iterable[str],
) -> list[str]:
    """Return sorted 1-hop neighbors of ``fire_nodes`` affected by smoke spread."""
    fire_set = {node_id for node_id in (fire_nodes or ()) if node_id in graph}
    smoke_nodes = {
        neighbor
        for fire_node in fire_set
        for neighbor in graph.neighbors(fire_node)
        if neighbor not in fire_set
    }
    return sorted(smoke_nodes)


def create_active_evacuation_graph(
    fire_nodes: Optional[Iterable[str]] = None,
    blocked_edges: Optional[Iterable[tuple[str, str]]] = None,
    base_graph: Optional[nx.Graph] = None,
) -> tuple[nx.Graph, list[str]]:
    """Build an active graph with fire, smoke, and blocked corridors applied.

    - Fire locations are marked ``hazardous=True`` (non-traversable).
    - Smoke-spread neighbors are marked ``smoke=True`` (non-traversable).
    - Blocked corridors are removed from the active graph so no algorithm or
      reachability check can traverse them.
    """
    graph = base_graph.copy() if base_graph is not None else create_building_graph()
    fire_list = list(fire_nodes or ())
    smoke_nodes = get_smoke_spread_nodes(graph, fire_list)

    for node_id in fire_list:
        if node_id in graph:
            graph.nodes[node_id]["hazardous"] = True

    for node_id in smoke_nodes:
        if node_id in graph:
            graph.nodes[node_id]["smoke"] = True

    for u, v in blocked_edges or ():
        if graph.has_edge(u, v):
            graph.remove_edge(u, v)

    return graph, smoke_nodes


def get_available_safe_exits(
    active_graph: nx.Graph,
    start_node: str,
) -> list[str]:
    """Return all emergency exits reachable from ``start_node`` via a safe route."""
    candidate_exits = get_emergency_exits(active_graph)
    reachable_exits: list[str] = []
    for exit_node in candidate_exits:
        if bfs_search(active_graph, start_node, [exit_node])["found"]:
            reachable_exits.append(exit_node)
    return reachable_exits


def get_emergency_status(
    fire_nodes: Iterable[str],
    smoke_nodes: Iterable[str],
    blocked_edges: Iterable[tuple[str, str]],
    safe_exits: Iterable[str],
) -> tuple[str, bool]:
    """Return ``(status_label, no_safe_exit)`` for the active emergency state."""
    has_fire_or_smoke = bool(list(fire_nodes) or list(smoke_nodes))
    has_blocked = bool(list(blocked_edges))
    no_safe_exit = len(list(safe_exits)) == 0

    if has_fire_or_smoke:
        return "FIRE EMERGENCY DETECTED", no_safe_exit
    if has_blocked:
        return "ROUTE OBSTRUCTIONS DETECTED", no_safe_exit
    return "SYSTEM STANDBY", no_safe_exit
