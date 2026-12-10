"""Building graph definition and helper utilities for SafePath AI."""

from typing import Iterable, Optional
import networkx as nx


# Predefined building locations: (node_id, name, node_type, x, y)
BUILDING_NODES = [
    ("Main_Entrance", "Main Entrance", "entrance", 5.0, 0.0),
    ("Junction_South", "South Junction", "junction", 5.0, 2.0),
    ("Corridor_West", "West Corridor", "corridor", 2.0, 2.0),
    ("Corridor_East", "East Corridor", "corridor", 8.0, 2.0),
    ("Room_101", "Room 101 (Office)", "room", 0.0, 2.0),
    ("Room_102", "Room 102 (Lab)", "room", 3.0, 4.0),
    ("Staircase", "Central Staircase", "staircase", 5.0, 4.0),
    ("Room_103", "Room 103 (Conference)", "room", 7.0, 4.0),
    ("Room_104", "Room 104 (Server Room)", "room", 10.0, 2.0),
    ("Corridor_NW", "Northwest Corridor", "corridor", 2.0, 6.0),
    ("Junction_North", "North Junction", "junction", 5.0, 6.0),
    ("Corridor_NE", "Northeast Corridor", "corridor", 8.0, 6.0),
    ("Room_201", "Room 201 (Archive)", "room", 0.0, 6.0),
    ("Room_202", "Room 202 (Lounge)", "room", 10.0, 6.0),
    ("Exit_West", "West Emergency Exit", "exit", 0.0, 4.0),
    ("Exit_East", "East Emergency Exit", "exit", 10.0, 4.0),
    ("Exit_North", "North Emergency Exit", "exit", 5.0, 8.0),
]

# Weighted connections between locations: (source, target, movement_cost)
BUILDING_EDGES = [
    ("Main_Entrance", "Junction_South", 2.0),
    ("Junction_South", "Corridor_West", 3.0),
    ("Junction_South", "Corridor_East", 3.0),
    ("Junction_South", "Staircase", 4.0),
    ("Corridor_West", "Room_101", 2.0),
    ("Corridor_West", "Room_102", 2.5),
    ("Corridor_West", "Corridor_NW", 4.0),
    ("Room_101", "Exit_West", 2.0),
    ("Room_102", "Staircase", 2.0),
    ("Corridor_East", "Room_104", 2.0),
    ("Corridor_East", "Room_103", 2.5),
    ("Corridor_East", "Corridor_NE", 4.0),
    ("Room_104", "Exit_East", 2.0),
    ("Room_103", "Staircase", 2.0),
    ("Staircase", "Junction_North", 4.0),
    ("Corridor_NW", "Room_201", 2.0),
    ("Corridor_NW", "Junction_North", 3.0),
    ("Room_201", "Exit_West", 2.0),
    ("Corridor_NE", "Room_202", 2.0),
    ("Corridor_NE", "Junction_North", 3.0),
    ("Room_202", "Exit_East", 2.0),
    ("Junction_North", "Exit_North", 2.0),
]


def create_building_graph() -> nx.Graph:
    """Create and return the predefined building evacuation graph.

    Each node represents a building location with ``name``, ``type``, ``x``,
    and ``y`` attributes. Edges carry a non-negative ``weight`` representing
    movement cost between connected locations.
    """
    graph = nx.Graph()

    for node_id, name, node_type, x, y in BUILDING_NODES:
        graph.add_node(
            node_id,
            name=name,
            type=node_type,
            x=float(x),
            y=float(y),
        )

    for source, target, weight in BUILDING_EDGES:
        if weight < 0:
            raise ValueError(
                f"Edge ({source}, {target}) has negative movement cost: {weight}"
            )
        graph.add_edge(source, target, weight=float(weight))

    return graph


def get_node_positions(graph: nx.Graph) -> dict[str, tuple[float, float]]:
    """Return a mapping of node IDs to their (x, y) coordinates for plotting."""
    return {
        node_id: (data["x"], data["y"])
        for node_id, data in graph.nodes(data=True)
    }


def get_emergency_exits(
    graph: nx.Graph,
    blocked_nodes: Optional[Iterable[str]] = None,
) -> list[str]:
    """Return a list of safe, unblocked emergency exit node IDs in the graph."""
    blocked = set(blocked_nodes) if blocked_nodes is not None else set()
    return [
        node_id
        for node_id, data in graph.nodes(data=True)
        if data.get("type") == "exit"
        and not data.get("blocked", False)
        and not data.get("hazardous", False)
        and not data.get("smoke", False)
        and node_id not in blocked
    ]
