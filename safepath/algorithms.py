"""Search algorithms for SafePath AI evacuation routing."""

from collections import deque
import heapq
import math
from typing import Any, Iterable, Optional
import networkx as nx


def _reconstruct_path(
    parent: dict[str, Optional[str]],
    target: str,
) -> list[str]:
    """Reconstruct the path from the start node to ``target`` using parent links."""
    path: list[str] = []
    current: Optional[str] = target
    while current is not None:
        path.append(current)
        current = parent.get(current)
    path.reverse()
    return path


def calculate_path_cost(graph: nx.Graph, path: list[str]) -> float:
    """Calculate the total movement cost of ``path`` from edge weights."""
    if len(path) < 2:
        return 0.0

    total_cost = 0.0
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        edge_data = graph.get_edge_data(u, v)
        if edge_data is None:
            raise ValueError(f"No edge exists between '{u}' and '{v}'.")
        total_cost += float(edge_data.get("weight", 1.0))
    return total_cost


def _is_node_unsafe(node_data: dict[str, Any]) -> bool:
    """Return True when a node is blocked, fire-hazardous, or smoke-affected."""
    return bool(
        node_data.get("blocked", False)
        or node_data.get("hazardous", False)
        or node_data.get("smoke", False)
    )


def _is_traversable(graph: nx.Graph, source: str, neighbor: str) -> bool:
    """Check whether ``neighbor`` and the connecting edge are safe to traverse."""
    node_data = graph.nodes[neighbor]
    edge_data = graph.get_edge_data(source, neighbor, default={})
    if _is_node_unsafe(node_data):
        return False
    if edge_data.get("blocked", False):
        return False
    return True


def bfs_search(
    graph: nx.Graph,
    start_node: str,
    exits: Iterable[str],
) -> dict[str, Any]:
    """Find an evacuation route using Breadth-First Search (BFS).

    Explores the building graph level by level with a FIFO queue and returns
    the path to the first reachable emergency exit along with total movement
    cost and exploration order.
    """
    if start_node not in graph:
        return {
            "found": False,
            "path": [],
            "cost": 0.0,
            "explored_order": [],
            "target_exit": None,
            "message": f"Invalid starting location: '{start_node}' is not in the building graph.",
        }

    start_data = graph.nodes[start_node]
    if _is_node_unsafe(start_data):
        return {
            "found": False,
            "path": [],
            "cost": 0.0,
            "explored_order": [],
            "target_exit": None,
            "message": f"Starting location '{start_node}' is hazardous or blocked.",
        }

    exit_set = {exit_node for exit_node in (exits or ()) if exit_node in graph}
    if not exit_set:
        return {
            "found": False,
            "path": [],
            "cost": 0.0,
            "explored_order": [],
            "target_exit": None,
            "message": "No valid emergency exits are available.",
        }

    queue: deque[str] = deque([start_node])
    visited: set[str] = {start_node}
    parent: dict[str, Optional[str]] = {start_node: None}
    explored_order: list[str] = []

    while queue:
        current = queue.popleft()
        explored_order.append(current)

        if current in exit_set:
            path = _reconstruct_path(parent, current)
            cost = calculate_path_cost(graph, path)
            return {
                "found": True,
                "path": path,
                "cost": cost,
                "explored_order": explored_order,
                "target_exit": current,
                "message": f"Path found to {current} in {len(path) - 1} steps (cost: {cost:g}).",
            }

        for neighbor in graph.neighbors(current):
            if neighbor not in visited and _is_traversable(graph, current, neighbor):
                visited.add(neighbor)
                parent[neighbor] = current
                queue.append(neighbor)

    return {
        "found": False,
        "path": [],
        "cost": 0.0,
        "explored_order": explored_order,
        "target_exit": None,
        "message": "No reachable emergency exit found from the starting location.",
    }


def dfs_search(
    graph: nx.Graph,
    start_node: str,
    exits: Iterable[str],
) -> dict[str, Any]:
    """Find an evacuation route using Depth-First Search (DFS).

    Explores the building graph depth-first with a LIFO stack and returns the
    path to the first emergency exit reached along with total movement cost
    and exploration order.
    """
    if start_node not in graph:
        return {
            "found": False,
            "path": [],
            "cost": 0.0,
            "explored_order": [],
            "target_exit": None,
            "message": f"Invalid starting location: '{start_node}' is not in the building graph.",
        }

    start_data = graph.nodes[start_node]
    if _is_node_unsafe(start_data):
        return {
            "found": False,
            "path": [],
            "cost": 0.0,
            "explored_order": [],
            "target_exit": None,
            "message": f"Starting location '{start_node}' is hazardous or blocked.",
        }

    exit_set = {exit_node for exit_node in (exits or ()) if exit_node in graph}
    if not exit_set:
        return {
            "found": False,
            "path": [],
            "cost": 0.0,
            "explored_order": [],
            "target_exit": None,
            "message": "No valid emergency exits are available.",
        }

    stack: list[tuple[str, Optional[str]]] = [(start_node, None)]
    visited: set[str] = set()
    parent: dict[str, Optional[str]] = {}
    explored_order: list[str] = []

    while stack:
        current, prev = stack.pop()
        if current in visited:
            continue

        visited.add(current)
        parent[current] = prev
        explored_order.append(current)

        if current in exit_set:
            path = _reconstruct_path(parent, current)
            cost = calculate_path_cost(graph, path)
            return {
                "found": True,
                "path": path,
                "cost": cost,
                "explored_order": explored_order,
                "target_exit": current,
                "message": f"Path found to {current} in {len(path) - 1} steps (cost: {cost:g}).",
            }

        for neighbor in reversed(list(graph.neighbors(current))):
            if neighbor not in visited and _is_traversable(graph, current, neighbor):
                stack.append((neighbor, current))

    return {
        "found": False,
        "path": [],
        "cost": 0.0,
        "explored_order": explored_order,
        "target_exit": None,
        "message": "No reachable emergency exit found from the starting location.",
    }


def ucs_search(
    graph: nx.Graph,
    start_node: str,
    exits: Iterable[str],
) -> dict[str, Any]:
    """Find the lowest-cost evacuation route using Uniform Cost Search (UCS).

    Uses a priority queue ordered by cumulative edge weight (path cost) so
    the node with the lowest total movement cost is always expanded first.
    """
    if start_node not in graph:
        return {
            "found": False,
            "path": [],
            "cost": 0.0,
            "explored_order": [],
            "target_exit": None,
            "message": f"Invalid starting location: '{start_node}' is not in the building graph.",
        }

    start_data = graph.nodes[start_node]
    if _is_node_unsafe(start_data):
        return {
            "found": False,
            "path": [],
            "cost": 0.0,
            "explored_order": [],
            "target_exit": None,
            "message": f"Starting location '{start_node}' is hazardous or blocked.",
        }

    exit_set = {exit_node for exit_node in (exits or ()) if exit_node in graph}
    if not exit_set:
        return {
            "found": False,
            "path": [],
            "cost": 0.0,
            "explored_order": [],
            "target_exit": None,
            "message": "No valid emergency exits are available.",
        }

    counter = 0
    priority_queue: list[tuple[float, int, str, Optional[str]]] = [
        (0.0, counter, start_node, None)
    ]
    best_cost: dict[str, float] = {start_node: 0.0}
    visited: set[str] = set()
    parent: dict[str, Optional[str]] = {}
    explored_order: list[str] = []

    while priority_queue:
        current_cost, _, current, prev = heapq.heappop(priority_queue)
        if current in visited:
            continue

        visited.add(current)
        parent[current] = prev
        explored_order.append(current)

        if current in exit_set:
            path = _reconstruct_path(parent, current)
            cost = calculate_path_cost(graph, path)
            return {
                "found": True,
                "path": path,
                "cost": cost,
                "explored_order": explored_order,
                "target_exit": current,
                "message": f"Path found to {current} in {len(path) - 1} steps (cost: {cost:g}).",
            }

        for neighbor in graph.neighbors(current):
            if neighbor in visited or not _is_traversable(graph, current, neighbor):
                continue

            edge_weight = float(
                graph.get_edge_data(current, neighbor, default={}).get("weight", 1.0)
            )
            if edge_weight < 0:
                raise ValueError(
                    f"Edge ({current}, {neighbor}) has negative weight {edge_weight}; "
                    "UCS requires non-negative edge weights."
                )

            new_cost = current_cost + edge_weight
            if new_cost < best_cost.get(neighbor, float("inf")):
                best_cost[neighbor] = new_cost
                counter += 1
                heapq.heappush(priority_queue, (new_cost, counter, neighbor, current))

    return {
        "found": False,
        "path": [],
        "cost": 0.0,
        "explored_order": explored_order,
        "target_exit": None,
        "message": "No reachable emergency exit found from the starting location.",
    }


def _compute_heuristic_scale(graph: nx.Graph) -> float:
    """Compute a scaling factor <= 1.0 so Euclidean distance stays admissible.

    For every edge with positive Euclidean length, compares edge weight to
    straight-line distance. Scaling by ``min(1.0, min_ratio)`` guarantees that
    ``h(n)`` never overestimates the remaining movement cost.
    """
    min_ratio = 1.0
    for u, v, data in graph.edges(data=True):
        weight = float(data.get("weight", 1.0))
        if weight < 0:
            raise ValueError(
                f"Edge ({u}, {v}) has negative weight {weight}; "
                "A* requires non-negative edge weights."
            )
        u_data, v_data = graph.nodes[u], graph.nodes[v]
        if "x" in u_data and "y" in u_data and "x" in v_data and "y" in v_data:
            dist = math.hypot(u_data["x"] - v_data["x"], u_data["y"] - v_data["y"])
            if dist > 0:
                min_ratio = min(min_ratio, weight / dist)
    return min_ratio


def euclidean_heuristic(
    graph: nx.Graph,
    node: str,
    exits: Iterable[str],
    scale: float = 1.0,
) -> float:
    """Estimate remaining cost from ``node`` to the nearest exit in ``exits``."""
    exit_list = list(exits)
    if not exit_list or node not in graph:
        return 0.0

    node_data = graph.nodes[node]
    if "x" not in node_data or "y" not in node_data:
        return 0.0

    nx_coord, ny_coord = float(node_data["x"]), float(node_data["y"])
    distances = [
        math.hypot(
            nx_coord - float(graph.nodes[exit_node]["x"]),
            ny_coord - float(graph.nodes[exit_node]["y"]),
        )
        for exit_node in exit_list
        if exit_node in graph
        and "x" in graph.nodes[exit_node]
        and "y" in graph.nodes[exit_node]
    ]
    if not distances:
        return 0.0
    return scale * min(distances)


def astar_search(
    graph: nx.Graph,
    start_node: str,
    exits: Iterable[str],
) -> dict[str, Any]:
    """Find the lowest-cost evacuation route using A* Search.

    Evaluates nodes using ``f(n) = g(n) + h(n)``, where ``g(n)`` is the
    accumulated edge cost from ``start_node`` and ``h(n)`` is an admissible
    Euclidean-distance estimate to the nearest available emergency exit.
    """
    if start_node not in graph:
        return {
            "found": False,
            "path": [],
            "cost": 0.0,
            "explored_order": [],
            "target_exit": None,
            "message": f"Invalid starting location: '{start_node}' is not in the building graph.",
        }

    start_data = graph.nodes[start_node]
    if _is_node_unsafe(start_data):
        return {
            "found": False,
            "path": [],
            "cost": 0.0,
            "explored_order": [],
            "target_exit": None,
            "message": f"Starting location '{start_node}' is hazardous or blocked.",
        }

    exit_set = {exit_node for exit_node in (exits or ()) if exit_node in graph}
    if not exit_set:
        return {
            "found": False,
            "path": [],
            "cost": 0.0,
            "explored_order": [],
            "target_exit": None,
            "message": "No valid emergency exits are available.",
        }

    scale = _compute_heuristic_scale(graph)
    start_h = euclidean_heuristic(graph, start_node, exit_set, scale)

    counter = 0
    # Heap entries: (f(n), h(n), insertion_order, node, parent)
    priority_queue: list[tuple[float, float, int, str, Optional[str]]] = [
        (start_h, start_h, counter, start_node, None)
    ]
    best_g: dict[str, float] = {start_node: 0.0}
    visited: set[str] = set()
    parent: dict[str, Optional[str]] = {}
    explored_order: list[str] = []

    while priority_queue:
        _, _, _, current, prev = heapq.heappop(priority_queue)
        if current in visited:
            continue

        current_g = best_g[current]
        visited.add(current)
        parent[current] = prev
        explored_order.append(current)

        if current in exit_set:
            path = _reconstruct_path(parent, current)
            cost = calculate_path_cost(graph, path)
            return {
                "found": True,
                "path": path,
                "cost": cost,
                "explored_order": explored_order,
                "target_exit": current,
                "message": f"Path found to {current} in {len(path) - 1} steps (cost: {cost:g}).",
            }

        for neighbor in graph.neighbors(current):
            if neighbor in visited or not _is_traversable(graph, current, neighbor):
                continue

            edge_weight = float(
                graph.get_edge_data(current, neighbor, default={}).get("weight", 1.0)
            )
            if edge_weight < 0:
                raise ValueError(
                    f"Edge ({current}, {neighbor}) has negative weight {edge_weight}; "
                    "A* requires non-negative edge weights."
                )

            tentative_g = current_g + edge_weight
            if tentative_g < best_g.get(neighbor, float("inf")):
                best_g[neighbor] = tentative_g
                h_val = euclidean_heuristic(graph, neighbor, exit_set, scale)
                f_val = tentative_g + h_val
                counter += 1
                heapq.heappush(
                    priority_queue,
                    (f_val, h_val, counter, neighbor, current),
                )

    return {
        "found": False,
        "path": [],
        "cost": 0.0,
        "explored_order": explored_order,
        "target_exit": None,
        "message": "No reachable emergency exit found from the starting location.",
    }
