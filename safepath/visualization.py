"""Interactive Plotly graph visualization for SafePath AI."""

from typing import Iterable, Optional, Sequence
import networkx as nx
import plotly.graph_objects as go

from safepath.graph import get_node_positions


# Consistent color palette for building locations and search states
NODE_COLORS = {
    "start": "#2563EB",      # Blue
    "exit": "#16A34A",       # Green
    "room": "#7DD3FC",       # Light blue
    "corridor": "#94A3B8",   # Grey
    "junction": "#9333EA",   # Purple
    "staircase": "#F97316",  # Orange
    "entrance": "#0D9488",   # Teal
    "hazard": "#DC2626",     # Red
    "other": "#64748B",      # Fallback slate
}

CATEGORY_LABELS = {
    "start": "Starting Location",
    "exit": "Emergency Exit",
    "entrance": "Entrance",
    "room": "Room",
    "corridor": "Corridor",
    "junction": "Junction",
    "staircase": "Staircase",
    "hazard": "Hazardous / Blocked",
    "other": "Other Location",
}

CATEGORY_ORDER = [
    "start",
    "exit",
    "hazard",
    "entrance",
    "staircase",
    "junction",
    "corridor",
    "room",
    "other",
]

STATE_COLORS = {
    "current": "#F59E0B",       # Amber highlight ring
    "frontier": "#EC4899",      # Pink highlight ring
    "explored": "#FACC15",      # Yellow highlight ring
    "path": "#10B981",          # Emerald evacuation path
    "blocked_edge": "#DC2626",  # Red dashed blocked edge
    "smoke": "#64748B",         # Slate smoke spread ring
    "agent": "#0284C7",         # Bright sky-blue evacuation agent
}


def _normalize_edge(u: str, v: str) -> frozenset[str]:
    """Return an order-independent key for an undirected graph edge."""
    return frozenset((u, v))


def _get_label_position(
    graph: nx.Graph,
    node_id: str,
    positions: dict[str, tuple[float, float]],
) -> str:
    """Choose a label placement that minimizes overlap with vertical edges."""
    x, y = positions[node_id]
    has_neighbor_above = any(
        abs(positions[nbr][0] - x) < 0.5 and positions[nbr][1] > y
        for nbr in graph.neighbors(node_id)
    )
    has_neighbor_below = any(
        abs(positions[nbr][0] - x) < 0.5 and positions[nbr][1] < y
        for nbr in graph.neighbors(node_id)
    )
    if has_neighbor_below and not has_neighbor_above:
        return "top center"
    return "bottom center"


def _build_edge_traces_and_annotations(
    graph: nx.Graph,
    positions: dict[str, tuple[float, float]],
    path_edge_keys: set[frozenset[str]],
    blocked_edge_keys: set[frozenset[str]],
    danger_nodes: set[str],
) -> tuple[list[go.Scatter], list[dict]]:
    """Create Plotly edge traces, midpoint hover traces, and cost annotations."""
    traces: list[go.Scatter] = []
    annotations: list[dict] = []

    normal_x, normal_y = [], []
    blocked_x, blocked_y = [], []
    path_x, path_y = [], []
    mid_x, mid_y, mid_hover = [], [], []

    for u, v, data in graph.edges(data=True):
        x0, y0 = positions[u]
        x1, y1 = positions[v]
        edge_key = _normalize_edge(u, v)
        weight = data.get("weight", 1.0)

        is_blocked = (
            edge_key in blocked_edge_keys
            or data.get("blocked", False)
            or u in danger_nodes
            or v in danger_nodes
        )
        is_path = edge_key in path_edge_keys and not is_blocked

        if is_blocked:
            blocked_x.extend([x0, x1, None])
            blocked_y.extend([y0, y1, None])
        elif is_path:
            path_x.extend([x0, x1, None])
            path_y.extend([y0, y1, None])
        else:
            normal_x.extend([x0, x1, None])
            normal_y.extend([y0, y1, None])

        mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        u_name = graph.nodes[u].get("name", u)
        v_name = graph.nodes[v].get("name", v)
        cost_text = f"{weight:g}"
        status_label = "Blocked" if is_blocked else ("Evacuation Path" if is_path else "Open")

        mid_x.append(mx)
        mid_y.append(my)
        mid_hover.append(
            f"<b>{u_name} ↔ {v_name}</b><br>"
            f"Movement Cost: {cost_text}<br>"
            f"Status: {status_label}"
        )

        annotations.append(
            dict(
                x=mx,
                y=my,
                text="⛔" if is_blocked else cost_text,
                showarrow=False,
                font=dict(
                    size=11 if is_blocked else 10,
                    color="#B91C1C" if is_blocked else ("#065F46" if is_path else "#334155"),
                ),
                bgcolor=(
                    "rgba(254, 226, 226, 0.95)"
                    if is_blocked
                    else ("rgba(209, 250, 229, 0.95)" if is_path else "rgba(255, 255, 255, 0.90)")
                ),
                bordercolor=(
                    "#DC2626" if is_blocked else ("#10B981" if is_path else "#CBD5E1")
                ),
                borderwidth=1.5 if is_blocked else 1,
                borderpad=2,
            )
        )

    if normal_x:
        traces.append(
            go.Scatter(
                x=normal_x,
                y=normal_y,
                mode="lines",
                name="Pathway / Connection",
                line=dict(width=2.5, color="#94A3B8"),
                hoverinfo="skip",
                showlegend=True,
            )
        )

    if blocked_x:
        traces.append(
            go.Scatter(
                x=blocked_x,
                y=blocked_y,
                mode="lines",
                name="Blocked Corridor",
                line=dict(width=4, color=STATE_COLORS["blocked_edge"], dash="dash"),
                hoverinfo="skip",
                showlegend=True,
            )
        )

    if path_x:
        traces.append(
            go.Scatter(
                x=path_x,
                y=path_y,
                mode="lines",
                name="Evacuation Path",
                line=dict(width=6, color=STATE_COLORS["path"]),
                hoverinfo="skip",
                showlegend=True,
            )
        )

    if mid_x:
        traces.append(
            go.Scatter(
                x=mid_x,
                y=mid_y,
                mode="markers",
                marker=dict(size=14, opacity=0),
                text=mid_hover,
                hovertemplate="%{text}<extra></extra>",
                showlegend=False,
            )
        )

    return traces, annotations


def _build_highlight_ring_traces(
    graph: nx.Graph,
    positions: dict[str, tuple[float, float]],
    exit_nodes: set[str],
    explored_nodes: set[str],
    frontier_nodes: set[str],
    path_nodes: set[str],
    current_node: Optional[str],
    smoke_nodes: Optional[set[str]] = None,
    danger_nodes: Optional[set[str]] = None,
) -> list[go.Scatter]:
    """Create circular halo/ring traces to distinguish exits, hazards, and search states."""
    traces: list[go.Scatter] = []

    if exit_nodes:
        traces.append(
            go.Scatter(
                x=[positions[n][0] for n in exit_nodes if n in graph],
                y=[positions[n][1] for n in exit_nodes if n in graph],
                mode="markers",
                marker=dict(
                    size=40,
                    color="rgba(22, 163, 74, 0.18)",
                    line=dict(width=2.5, color="#15803D"),
                ),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    if danger_nodes:
        valid_danger = [n for n in danger_nodes if n in graph]
        if valid_danger:
            traces.append(
                go.Scatter(
                    x=[positions[n][0] for n in valid_danger],
                    y=[positions[n][1] for n in valid_danger],
                    mode="markers",
                    marker=dict(
                        size=42,
                        color="rgba(239, 68, 68, 0.24)",
                        line=dict(width=2.5, color="#F97316"),
                    ),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    state_layers = [
        ("Smoke / Spread Zone", smoke_nodes or set(), STATE_COLORS["smoke"], 38, "rgba(100, 116, 139, 0.22)"),
        ("Explored Node", explored_nodes, STATE_COLORS["explored"], 34, "rgba(250, 204, 21, 0.25)"),
        ("Frontier Node", frontier_nodes, STATE_COLORS["frontier"], 36, "rgba(236, 72, 153, 0.22)"),
        ("Path Node", path_nodes, STATE_COLORS["path"], 38, "rgba(16, 185, 129, 0.25)"),
        (
            "Current Node",
            {current_node} if current_node and current_node in graph else set(),
            STATE_COLORS["current"],
            44,
            "rgba(245, 158, 11, 0.30)",
        ),
    ]

    for label, nodes, border_color, ring_size, fill_color in state_layers:
        valid_nodes = [n for n in nodes if n in graph]
        if not valid_nodes:
            continue
        traces.append(
            go.Scatter(
                x=[positions[n][0] for n in valid_nodes],
                y=[positions[n][1] for n in valid_nodes],
                mode="markers",
                name=label,
                marker=dict(
                    size=ring_size,
                    color=fill_color,
                    line=dict(width=3, color=border_color),
                ),
                hoverinfo="skip",
                showlegend=True,
            )
        )

    return traces


def _resolve_node_category(
    node_id: str,
    node_type: str,
    start_node: Optional[str],
    danger_nodes: set[str],
) -> str:
    """Determine which visual color category applies to a building node."""
    if node_id in danger_nodes:
        return "hazard"
    if start_node is not None and node_id == start_node:
        return "start"
    if node_type in NODE_COLORS:
        return node_type
    return "other"


def _build_node_traces(
    graph: nx.Graph,
    positions: dict[str, tuple[float, float]],
    start_node: Optional[str],
    current_node: Optional[str],
    explored_nodes: set[str],
    frontier_nodes: set[str],
    path_nodes: set[str],
    danger_nodes: set[str],
    smoke_nodes: Optional[set[str]] = None,
    agent_node: Optional[str] = None,
) -> list[go.Scatter]:
    """Create circular node traces grouped by location category for the legend."""
    grouped: dict[str, list[tuple[str, dict]]] = {cat: [] for cat in CATEGORY_ORDER}

    for node_id, data in graph.nodes(data=True):
        node_type = str(data.get("type", "other")).lower()
        category = _resolve_node_category(node_id, node_type, start_node, danger_nodes)
        grouped.setdefault(category, []).append((node_id, data))

    traces: list[go.Scatter] = []
    for category in CATEGORY_ORDER:
        items = grouped.get(category, [])
        if not items:
            continue

        xs, ys, labels, hovers, text_positions, sizes = [], [], [], [], [], []
        for node_id, data in items:
            x, y = positions[node_id]
            name = data.get("name", node_id)
            raw_type = str(data.get("type", "other"))
            is_exit = raw_type.lower() == "exit"

            statuses = []
            if node_id in danger_nodes:
                statuses.append("Hazardous (Fire / Blocked)")
            if smoke_nodes and node_id in smoke_nodes:
                statuses.append("Nearby Smoke / Risk Zone")
            if node_id == agent_node:
                statuses.append("Evacuation Agent Present")
            if node_id == start_node:
                statuses.append("Starting Location")
            if node_id == current_node:
                statuses.append("Current Node")
            if node_id in path_nodes:
                statuses.append("On Evacuation Path")
            if node_id in frontier_nodes:
                statuses.append("Frontier")
            if node_id in explored_nodes:
                statuses.append("Explored")
            status_text = ", ".join(statuses) if statuses else "Safe / Normal"

            if node_id in danger_nodes:
                display_label = f"🔥 {name}"
            elif is_exit:
                display_label = f"EXIT: {name}"
            else:
                display_label = name
            xs.append(x)
            ys.append(y)
            labels.append(display_label)
            text_positions.append(_get_label_position(graph, node_id, positions))
            sizes.append(30 if is_exit else 24)
            hovers.append(
                f"<b>{name}</b><br>"
                f"ID: {node_id}<br>"
                f"Type: {raw_type.title()}<br>"
                f"Coordinates: ({x:g}, {y:g})<br>"
                f"Status: {status_text}"
            )

        is_dark_node = category in {"start", "exit", "hazard", "junction", "entrance", "staircase"}
        traces.append(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers+text",
                name=CATEGORY_LABELS[category],
                text=labels,
                textposition=text_positions,
                textfont=dict(
                    size=11,
                    color="#064E3B" if category == "exit" else "#0F172A",
                    family="Arial, sans-serif",
                ),
                marker=dict(
                    symbol="circle",
                    size=sizes,
                    color=NODE_COLORS[category],
                    line=dict(
                        width=2.5 if category == "exit" else 2,
                        color="#FFFFFF" if is_dark_node else "#1E293B",
                    ),
                ),
                customdata=hovers,
                hovertemplate="%{customdata}<extra></extra>",
                showlegend=True,
            )
        )

    return traces


def _build_agent_trace(
    graph: nx.Graph,
    positions: dict[str, tuple[float, float]],
    agent_node: Optional[str],
) -> list[go.Scatter]:
    """Create a visible evacuation agent marker trace at ``agent_node``."""
    if not agent_node or agent_node not in graph:
        return []

    x, y = positions[agent_node]
    name = graph.nodes[agent_node].get("name", agent_node)
    return [
        go.Scatter(
            x=[x],
            y=[y],
            mode="markers+text",
            name="Evacuation Agent",
            text=["🚶 AGENT"],
            textposition="top center",
            textfont=dict(size=12, color="#0369A1", family="Arial, sans-serif"),
            marker=dict(
                symbol="diamond",
                size=18,
                color=STATE_COLORS["agent"],
                line=dict(width=2.5, color="#FFFFFF"),
            ),
            customdata=[f"<b>🚶 Evacuation Agent</b><br>Current Location: {name} ({agent_node})"],
            hovertemplate="%{customdata}<extra></extra>",
            showlegend=True,
        )
    ]


def plot_building_graph(
    graph: nx.Graph,
    start_node: Optional[str] = None,
    current_node: Optional[str] = None,
    explored_nodes: Optional[Iterable[str]] = None,
    frontier_nodes: Optional[Iterable[str]] = None,
    path: Optional[Sequence[str]] = None,
    hazardous_nodes: Optional[Iterable[str]] = None,
    blocked_nodes: Optional[Iterable[str]] = None,
    blocked_edges: Optional[Iterable[tuple[str, str]]] = None,
    agent_node: Optional[str] = None,
    smoke_nodes: Optional[Iterable[str]] = None,
    title: str = "SafePath AI — Building Evacuation Map",
) -> go.Figure:
    """Build and return an interactive Plotly figure of the building graph.

    Optional search and hazard parameters allow highlighting the starting
    location, current search node, explored/frontier sets, final evacuation
    path, hazardous/blocked nodes, and blocked connections.
    """
    positions = get_node_positions(graph)

    explored_set = set(explored_nodes) if explored_nodes is not None else set()
    frontier_set = set(frontier_nodes) if frontier_nodes is not None else set()
    path_list = list(path) if path is not None else []
    path_node_set = set(path_list)
    path_edge_keys = {
        _normalize_edge(path_list[i], path_list[i + 1])
        for i in range(len(path_list) - 1)
    }

    danger_nodes = set()
    if hazardous_nodes is not None:
        danger_nodes.update(hazardous_nodes)
    if blocked_nodes is not None:
        danger_nodes.update(blocked_nodes)
    for node_id, data in graph.nodes(data=True):
        if data.get("hazardous", False) or data.get("blocked", False):
            danger_nodes.add(node_id)

    blocked_edge_keys = (
        {_normalize_edge(u, v) for u, v in blocked_edges}
        if blocked_edges is not None
        else set()
    )

    exit_nodes = {
        node_id
        for node_id, data in graph.nodes(data=True)
        if str(data.get("type", "")).lower() == "exit" and node_id not in danger_nodes
    }

    smoke_set = (
        {n for n in smoke_nodes if n in graph and n not in danger_nodes}
        if smoke_nodes is not None
        else set()
    )

    edge_traces, edge_annotations = _build_edge_traces_and_annotations(
        graph=graph,
        positions=positions,
        path_edge_keys=path_edge_keys,
        blocked_edge_keys=blocked_edge_keys,
        danger_nodes=danger_nodes,
    )
    ring_traces = _build_highlight_ring_traces(
        graph=graph,
        positions=positions,
        exit_nodes=exit_nodes,
        explored_nodes=explored_set,
        frontier_nodes=frontier_set,
        path_nodes=path_node_set,
        current_node=current_node,
        smoke_nodes=smoke_set,
        danger_nodes=danger_nodes,
    )
    node_traces = _build_node_traces(
        graph=graph,
        positions=positions,
        start_node=start_node,
        current_node=current_node,
        explored_nodes=explored_set,
        frontier_nodes=frontier_set,
        path_nodes=path_node_set,
        danger_nodes=danger_nodes,
        smoke_nodes=smoke_set,
        agent_node=agent_node,
    )
    agent_traces = _build_agent_trace(
        graph=graph,
        positions=positions,
        agent_node=agent_node,
    )

    all_x = [pos[0] for pos in positions.values()] or [0.0]
    all_y = [pos[1] for pos in positions.values()] or [0.0]
    x_pad = 1.6
    y_pad = 1.3

    fig = go.Figure(data=[*edge_traces, *ring_traces, *node_traces, *agent_traces])
    fig.update_layout(
        title=dict(
            text=title,
            x=0.02,
            xanchor="left",
            font=dict(size=20, color="#0F172A"),
        ),
        autosize=True,
        height=620,
        margin=dict(l=20, r=20, t=60, b=20),
        plot_bgcolor="#F8FAFC",
        paper_bgcolor="#FFFFFF",
        hovermode="closest",
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor="#CBD5E1",
            font=dict(size=12, color="#0F172A"),
        ),
        legend=dict(
            title=dict(text="Map Legend", font=dict(size=13, color="#0F172A")),
            bgcolor="rgba(255, 255, 255, 0.95)",
            bordercolor="#CBD5E1",
            borderwidth=1,
            font=dict(size=12, color="#1E293B"),
            itemsizing="constant",
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=1.02,
        ),
        xaxis=dict(
            range=[min(all_x) - x_pad, max(all_x) + x_pad],
            showgrid=True,
            gridcolor="#E2E8F0",
            zeroline=False,
            showticklabels=False,
            title="",
        ),
        yaxis=dict(
            range=[min(all_y) - y_pad, max(all_y) + y_pad],
            showgrid=True,
            gridcolor="#E2E8F0",
            zeroline=False,
            showticklabels=False,
            title="",
        ),
        annotations=edge_annotations,
    )

    return fig
