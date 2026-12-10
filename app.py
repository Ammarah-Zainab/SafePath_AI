import io
import math
import struct
import time
import wave
import streamlit as st

from safepath.algorithms import astar_search, bfs_search, dfs_search, ucs_search
from safepath.emergency import (
    create_active_evacuation_graph,
    get_available_safe_exits,
    get_emergency_status,
    get_smoke_spread_nodes,
)
from safepath.graph import create_building_graph, get_emergency_exits
from safepath.visualization import plot_building_graph

st.set_page_config(
    page_title="SafePath AI",
    page_icon="🚨",
    layout="wide",
)

ALGORITHMS = {
    "BFS": bfs_search,
    "DFS": dfs_search,
    "UCS": ucs_search,
    "A*": astar_search,
}

ANIMATION_SPEED_LABELS = {
    0.5: "Fast (0.5s)",
    1.0: "Normal (1.0s)",
    2.0: "Slow (2.0s)",
}

# Initialize session state so selections, animations, and alerts persist across reruns
st.session_state.setdefault("selected_algorithm", None)
st.session_state.setdefault("search_result", None)
st.session_state.setdefault("search_context", None)
st.session_state.setdefault("anim_playing", False)
st.session_state.setdefault("anim_step", 0)
st.session_state.setdefault("anim_speed", 1.0)
st.session_state.setdefault("agent_playing", False)
st.session_state.setdefault("agent_step", 0)
st.session_state.setdefault("comparison_results", None)
st.session_state.setdefault("comparison_start_node", None)
st.session_state.setdefault("applied_hazardous_nodes", [])
st.session_state.setdefault("applied_blocked_edges", [])
st.session_state.setdefault("hazard_nodes_select", [])
st.session_state.setdefault("blocked_edges_select", [])
st.session_state.setdefault("sound_enabled", True)
st.session_state.setdefault("trigger_alert_sound", False)
st.session_state.setdefault("fire_incident_active", False)
st.session_state.setdefault("fire_alarm_played", False)
st.session_state.setdefault("incident_counter", 0)
st.session_state.setdefault("active_incident_id", None)
st.session_state.setdefault("open_emergency_dialog", False)
st.session_state.setdefault("brigade_dispatch_pending", False)
st.session_state.setdefault("brigade_notified", False)
st.session_state.setdefault("brigade_call_status", "Standby (Not Dialed)")

if st.session_state["anim_speed"] not in ANIMATION_SPEED_LABELS:
    st.session_state["anim_speed"] = 1.0

base_graph = create_building_graph()
node_options = list(base_graph.nodes())
edge_options = list(base_graph.edges())
default_start_index = (
    node_options.index("Main_Entrance") if "Main_Entrance" in node_options else 0
)


@st.cache_data
def generate_emergency_alert_wav() -> bytes:
    """Generate a short two-tone emergency alert chime as in-memory WAV bytes."""
    sample_rate = 22050
    duration_sec = 0.65
    num_samples = int(sample_rate * duration_sec)
    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)

        frames = bytearray()
        for i in range(num_samples):
            t = i / sample_rate
            freq = 880.0 if (int(t / 0.16) % 2 == 0) else 660.0
            envelope = 0.35 * min(1.0, i / 400.0) * min(1.0, (num_samples - i) / 400.0)
            sample = int(32767 * envelope * math.sin(2.0 * math.pi * freq * t))
            frames.extend(struct.pack("<h", sample))
        wav_file.writeframes(bytes(frames))

    return buffer.getvalue()


def build_active_graph(chosen_start: str | None = None):
    """Return active evacuation graph (fire, smoke, blocked edges applied) and safe exits."""
    hazards = st.session_state["applied_hazardous_nodes"]
    blocked_edges = st.session_state["applied_blocked_edges"]
    active_graph, _ = create_active_evacuation_graph(
        fire_nodes=hazards,
        blocked_edges=blocked_edges,
        base_graph=base_graph,
    )
    start_loc = chosen_start or st.session_state.get("start_node", "Main_Entrance")
    safe_exits = get_available_safe_exits(active_graph, start_loc)
    return active_graph, safe_exits


def clear_search_result() -> None:
    """Clear search and animation state when the starting location changes."""
    st.session_state["selected_algorithm"] = None
    st.session_state["search_result"] = None
    st.session_state["search_context"] = None
    st.session_state["anim_playing"] = False
    st.session_state["anim_step"] = 0
    st.session_state["agent_playing"] = False
    st.session_state["agent_step"] = 0


def run_selected_algorithm(algorithm_name: str) -> None:
    """Execute the selected search algorithm on the active graph and save results."""
    chosen_start = st.session_state.get("start_node", "Main_Entrance")
    active_graph, active_exits = build_active_graph(chosen_start)
    search_fn = ALGORITHMS[algorithm_name]
    result = search_fn(active_graph, chosen_start, active_exits)

    st.session_state["selected_algorithm"] = algorithm_name
    st.session_state["search_result"] = result
    st.session_state["search_context"] = (
        chosen_start,
        tuple(st.session_state["applied_hazardous_nodes"]),
        tuple(st.session_state["applied_blocked_edges"]),
    )
    st.session_state["anim_playing"] = False
    st.session_state["anim_step"] = len(result["explored_order"])
    st.session_state["agent_playing"] = False
    st.session_state["agent_step"] = 0


def _reset_fire_incident_state() -> None:
    """Reset active fire incident, alarm, popup, and simulated call flags."""
    st.session_state["fire_incident_active"] = False
    st.session_state["fire_alarm_played"] = False
    st.session_state["active_incident_id"] = None
    st.session_state["trigger_alert_sound"] = False
    st.session_state["open_emergency_dialog"] = False
    st.session_state["brigade_dispatch_pending"] = False
    st.session_state["brigade_notified"] = False
    st.session_state["brigade_call_status"] = "Standby (Not Dialed)"


def apply_hazards() -> None:
    """Apply selected hazardous nodes and blocked corridors to session state."""
    hazards = list(st.session_state.get("hazard_nodes_select", []))
    blocked_edges = [
        tuple(edge) for edge in st.session_state.get("blocked_edges_select", [])
    ]
    prev_hazards = list(st.session_state.get("applied_hazardous_nodes", []))
    was_fire_active = st.session_state.get("fire_incident_active", False)

    st.session_state["applied_hazardous_nodes"] = hazards
    st.session_state["applied_blocked_edges"] = blocked_edges

    if st.session_state.get("selected_algorithm") is not None:
        run_selected_algorithm(st.session_state["selected_algorithm"])
    else:
        st.session_state["anim_playing"] = False
        st.session_state["anim_step"] = 0
        st.session_state["agent_playing"] = False
        st.session_state["agent_step"] = 0

    if hazards:
        st.session_state["fire_incident_active"] = True
        if not was_fire_active:
            # First detection of a new fire incident: assign ID, open popup, dispatch & beep once
            st.session_state["incident_counter"] += 1
            st.session_state["active_incident_id"] = (
                f"INC-{st.session_state['incident_counter']:03d}"
            )
            st.session_state["open_emergency_dialog"] = True
            st.session_state["trigger_alert_sound"] = True
            st.session_state["fire_alarm_played"] = True
            st.session_state["brigade_dispatch_pending"] = True
            st.session_state["brigade_notified"] = False
            st.session_state["brigade_call_status"] = "Dispatching (Simulation)..."
            st.toast(
                f"FIRE EMERGENCY DETECTED ({st.session_state['active_incident_id']}) — "
                "Simulating Fire Brigade dispatch.",
                icon="🔥",
            )
        else:
            # Additional fire added during active incident: update popup if fire list changed, no new alarm
            if set(hazards) != set(prev_hazards):
                st.session_state["open_emergency_dialog"] = True
            st.toast(
                f"Fire incident {st.session_state.get('active_incident_id', '')} updated: "
                f"{len(hazards)} location(s) affected.",
                icon="🔥",
            )
    else:
        # Clearing all fire hazards (even if blocked corridors remain) resets fire incident
        _reset_fire_incident_state()
        if blocked_edges:
            st.toast("ROUTE OBSTRUCTIONS DETECTED: Blocked corridor(s) updated.", icon="⛔")


def clear_hazards() -> None:
    """Clear all active hazards and restore the normal building environment."""
    st.session_state["applied_hazardous_nodes"] = []
    st.session_state["applied_blocked_edges"] = []
    st.session_state["hazard_nodes_select"] = []
    st.session_state["blocked_edges_select"] = []
    _reset_fire_incident_state()

    if st.session_state.get("selected_algorithm") is not None:
        run_selected_algorithm(st.session_state["selected_algorithm"])
    else:
        st.session_state["anim_playing"] = False
        st.session_state["anim_step"] = 0
        st.session_state["agent_playing"] = False
        st.session_state["agent_step"] = 0


def play_animation(total_steps: int) -> None:
    """Start or resume AI node exploration animation."""
    st.session_state["agent_playing"] = False
    if total_steps <= 0:
        st.session_state["anim_playing"] = False
        st.session_state["anim_step"] = 0
        return
    if st.session_state["anim_step"] <= 0 or st.session_state["anim_step"] >= total_steps:
        st.session_state["anim_step"] = 1
    st.session_state["anim_playing"] = total_steps > 1


def pause_animation() -> None:
    """Pause AI node exploration while preserving the current step."""
    st.session_state["anim_playing"] = False


def reset_animation() -> None:
    """Stop AI exploration animation and return to step 0."""
    st.session_state["anim_playing"] = False
    st.session_state["anim_step"] = 0


def play_agent(path_length: int) -> None:
    """Start or resume evacuation agent movement along the calculated safe route."""
    st.session_state["anim_playing"] = False
    if path_length <= 1:
        st.session_state["agent_playing"] = False
        st.session_state["agent_step"] = 0
        return
    if st.session_state["agent_step"] >= path_length - 1:
        st.session_state["agent_step"] = 0
    st.session_state["agent_playing"] = True


def pause_agent() -> None:
    """Pause evacuation agent movement at its current node."""
    st.session_state["agent_playing"] = False


def reset_agent() -> None:
    """Return the evacuation agent to the starting location."""
    st.session_state["agent_playing"] = False
    st.session_state["agent_step"] = 0


def compare_all_algorithms() -> None:
    """Run all four search algorithms under identical conditions and record metrics."""
    chosen_start = st.session_state.get("start_node", "Main_Entrance")
    active_graph, active_exits = build_active_graph(chosen_start)
    rows = []

    for algo_name, search_fn in ALGORITHMS.items():
        start_time = time.perf_counter()
        result = search_fn(active_graph, chosen_start, active_exits)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        found = result["found"]
        rows.append(
            {
                "Algorithm": algo_name,
                "Route Status": "Route Found" if found else "No Route Found",
                "Destination Exit": result["target_exit"] if found else "No Route Found",
                "Total Path Cost": f"{result['cost']:g}" if found else "No Route Found",
                "Explored Nodes": len(result["explored_order"]),
                "Execution Time (ms)": round(elapsed_ms, 4),
            }
        )

    st.session_state["comparison_results"] = rows
    st.session_state["comparison_start_node"] = chosen_start


@st.dialog("🚨 FIRE EMERGENCY – DISPATCH INITIATED")
def show_emergency_dialog(
    incident_id: str,
    severity_label: str,
    summary_text: str,
    start_label: str,
    fire_count: int,
    hazards_text: str,
    smoke_text: str,
    safe_exits: list[str],
    all_exits: list[str],
    corridors_text: str,
) -> None:
    """Display centered dispatch popup with per-exit status and simulated Fire Brigade call."""
    st.error("## 🔥 FIRE EMERGENCY – DISPATCH INITIATED")
    st.info(
        "**UNIVERSITY PROJECT SIMULATION:** No actual telephone call is placed and "
        "no real emergency service is contacted."
    )
    if len(safe_exits) == 0:
        st.error(f"**NO SAFE EVACUATION EXIT AVAILABLE** — {summary_text}")
    else:
        st.warning(f"**{severity_label}:** {summary_text}")

    st.subheader("📋 Incident Details")
    st.markdown(
        f"- **Incident Reference:** `{incident_id}`\n"
        f"- **Active Fire Location(s) ({fire_count}):** {hazards_text}\n"
        f"- **Smoke-Affected Areas:** {smoke_text}\n"
        f"- **Starting Location:** {start_label}\n"
        f"- **Active Blocked Corridors:** {corridors_text}"
    )

    st.subheader(f"🚪 Emergency Exit Status ({len(safe_exits)} of {len(all_exits)} Available)")
    exit_lines = []
    for exit_id in all_exits:
        exit_name = base_graph.nodes[exit_id]["name"]
        status_badge = "Available" if exit_id in safe_exits else "Unavailable"
        exit_lines.append(f"- **{exit_name}** – {status_badge}")
    st.markdown("\n".join(exit_lines))

    st.divider()
    st.subheader("🚒 Fire Brigade Dispatch Panel (Simulation)")

    dispatch_pending = st.session_state.pop("brigade_dispatch_pending", False)
    if dispatch_pending and not st.session_state.get("brigade_notified", False):
        dial_progress = st.progress(0, text="Incident registered (Simulation)...")
        for pct, msg in [
            (35, f"Incident {incident_id} registered — initiating simulated dispatch..."),
            (70, "Dispatch initiated — transmitting hazard and exit status (Simulation)..."),
            (100, "FIRE BRIGADE DISPATCH COMPLETED – SIMULATION."),
        ]:
            time.sleep(0.35)
            dial_progress.progress(pct, text=msg)
        st.session_state["brigade_notified"] = True
        st.session_state["brigade_call_status"] = (
            "FIRE BRIGADE DISPATCH COMPLETED – SIMULATION"
        )

    st.markdown(
        "- Incident registered.\n"
        "- Dispatch initiated.\n"
        "- Dispatch process completed."
        if st.session_state.get("brigade_notified", False)
        else f"- Status: {st.session_state['brigade_call_status']}"
    )

    if st.session_state.get("brigade_notified", False):
        available_names = (
            ", ".join(f"{base_graph.nodes[e]['name']} ({e})" for e in safe_exits)
            if safe_exits
            else "None (NO SAFE EVACUATION EXIT AVAILABLE)"
        )
        st.success(f"**{st.session_state['brigade_call_status']}**")
        st.markdown(
            f"**Simulated Dispatch Report (`{incident_id}`):**\n"
            f"- **Fire Location(s):** {hazards_text}\n"
            f"- **Smoke-Affected Areas:** {smoke_text}\n"
            f"- **Starting Location:** {start_label}\n"
            f"- **Available Safe Exits ({len(safe_exits)} of {len(all_exits)}):** {available_names}\n"
            f"- **Blocked Corridors:** {corridors_text}"
        )


# Current start node & active safety calculations
start_node = st.session_state.get("start_node", "Main_Entrance")
if start_node not in base_graph:
    start_node = "Main_Entrance"
start_name = base_graph.nodes[start_node]["name"]

building_graph, available_exits = build_active_graph(start_node)
applied_hazards = st.session_state["applied_hazardous_nodes"]
applied_blocked_edges = st.session_state["applied_blocked_edges"]
smoke_spread_nodes = get_smoke_spread_nodes(base_graph, applied_hazards)
all_building_exits = get_emergency_exits(base_graph)
total_exits = len(all_building_exits)
open_exits_count = len(available_exits)
has_fire_or_smoke = bool(applied_hazards or smoke_spread_nodes)
has_blocked_corridors = bool(applied_blocked_edges)
has_active_hazards = has_fire_or_smoke or has_blocked_corridors
start_is_fire = start_node in applied_hazards
start_is_smoke = start_node in smoke_spread_nodes

current_context = (
    start_node,
    tuple(applied_hazards),
    tuple(applied_blocked_edges),
)
is_search_current = (
    st.session_state["search_result"] is not None
    and st.session_state.get("search_context") == current_context
)
current_result = st.session_state["search_result"] if is_search_current else None

system_status_label, is_critical_emergency = get_emergency_status(
    applied_hazards,
    smoke_spread_nodes,
    applied_blocked_edges,
    available_exits,
)
route_available = not is_critical_emergency

if is_critical_emergency:
    kpi_status_display = f"{system_status_label} • NO SAFE EXIT"
else:
    kpi_status_display = system_status_label

# Top KPI summary bar
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    st.metric("System Status", kpi_status_display)
with kpi2:
    st.metric("Starting Location", start_name)
with kpi3:
    st.metric("Available Exits", f"{open_exits_count} / {total_exits}")
with kpi4:
    st.metric(
        "Active Hazards",
        f"{len(applied_hazards)} Fire • {len(smoke_spread_nodes)} Smoke • {len(applied_blocked_edges)} Blocked",
    )

st.divider()

# Main Building Environment & Animations Card
with st.container(border=True):
    st.header("🏢 Building Environment & Live Map")

    top_ctrl1, top_ctrl2 = st.columns([2, 3], vertical_alignment="bottom")
    with top_ctrl1:
        start_node = st.selectbox(
            "Starting Location",
            options=node_options,
            index=default_start_index,
            format_func=lambda node_id: f"{base_graph.nodes[node_id]['name']} ({node_id})",
            key="start_node",
            on_change=clear_search_result,
        )
    with top_ctrl2:
        st.caption(
            "Color key: Blue = Start • Green = Exit • Yellow = Explored • Amber = Current • "
            "Emerald = Safe Route • Cyan Diamond = Evacuation Agent • Red/Orange = Fire Hazard • "
            "Slate Ring = Smoke Spread • Dashed Red = Blocked Corridor"
        )

    # Re-evaluate context after selectbox renders
    current_context = (
        start_node,
        tuple(applied_hazards),
        tuple(applied_blocked_edges),
    )
    is_search_current = (
        st.session_state["search_result"] is not None
        and st.session_state.get("search_context") == current_context
    )
    current_result = st.session_state["search_result"] if is_search_current else None
    explored_order = current_result["explored_order"] if current_result else []
    total_steps = len(explored_order)
    safe_path = current_result["path"] if current_result and current_result["found"] else []
    path_length = len(safe_path)

    if current_result is None or total_steps == 0:
        st.session_state["anim_playing"] = False
        st.session_state["anim_step"] = 0
    else:
        st.session_state["anim_step"] = max(0, min(st.session_state["anim_step"], total_steps))

    if path_length == 0:
        st.session_state["agent_playing"] = False
        st.session_state["agent_step"] = 0
    else:
        st.session_state["agent_step"] = max(
            0, min(st.session_state["agent_step"], path_length - 1)
        )

    if current_result is not None:
        if total_steps > 0:
            st.markdown("**AI Node Exploration Controls**")
            ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns(
                [1, 1, 1, 1.5], vertical_alignment="bottom"
            )
            with ctrl_col1:
                st.button(
                    "Play",
                    key="btn_anim_play",
                    width="stretch",
                    type="primary",
                    disabled=st.session_state["anim_playing"],
                    on_click=play_animation,
                    args=(total_steps,),
                )
            with ctrl_col2:
                st.button(
                    "Pause",
                    key="btn_anim_pause",
                    width="stretch",
                    disabled=not st.session_state["anim_playing"],
                    on_click=pause_animation,
                )
            with ctrl_col3:
                st.button(
                    "Reset",
                    key="btn_anim_reset",
                    width="stretch",
                    on_click=reset_animation,
                )
            with ctrl_col4:
                st.selectbox(
                    "Animation speed",
                    options=list(ANIMATION_SPEED_LABELS.keys()),
                    format_func=lambda sec: ANIMATION_SPEED_LABELS[sec],
                    key="anim_speed",
                )
        else:
            st.caption("No exploration steps to animate (0 nodes explored).")

        if path_length > 0:
            st.markdown("**Evacuation Agent Movement Controls**")
            ag_col1, ag_col2, ag_col3, ag_col4 = st.columns(
                [1, 1, 1, 1.5], vertical_alignment="bottom"
            )
            with ag_col1:
                st.button(
                    "Play Agent",
                    key="btn_agent_play",
                    width="stretch",
                    type="primary",
                    disabled=st.session_state["agent_playing"] or path_length <= 1,
                    on_click=play_agent,
                    args=(path_length,),
                )
            with ag_col2:
                st.button(
                    "Pause Agent",
                    key="btn_agent_pause",
                    width="stretch",
                    disabled=not st.session_state["agent_playing"],
                    on_click=pause_agent,
                )
            with ag_col3:
                st.button(
                    "Reset Agent",
                    key="btn_agent_reset",
                    width="stretch",
                    on_click=reset_agent,
                )
            with ag_col4:
                st.caption(
                    f"Route: {path_length} locations from {safe_path[0]} to {safe_path[-1]}"
                )

    is_any_playback = (
        (st.session_state["anim_playing"] and total_steps > 0)
        or (st.session_state["agent_playing"] and path_length > 1)
    )
    run_interval = st.session_state["anim_speed"] if is_any_playback else None
    st.session_state["_full_app_pass"] = True

    @st.fragment(run_every=run_interval, key="exploration_map")
    def render_exploration_map() -> None:
        """Render the building graph and advance exploration or agent frames cleanly."""
        is_full_app = st.session_state.pop("_full_app_pass", False)
        exploring = st.session_state["anim_playing"]
        moving_agent = st.session_state["agent_playing"]

        # Advance state at the top of timer ticks, and stop cleanly BEFORE emitting Plotly
        if not is_full_app:
            if exploring and total_steps > 0:
                if st.session_state["anim_step"] < total_steps:
                    st.session_state["anim_step"] += 1
                if st.session_state["anim_step"] >= total_steps:
                    st.session_state["anim_playing"] = False
                    st.rerun()
            elif moving_agent and path_length > 1:
                if st.session_state["agent_step"] < path_length - 1:
                    st.session_state["agent_step"] += 1
                if st.session_state["agent_step"] >= path_length - 1:
                    st.session_state["agent_playing"] = False
                    st.rerun()

        display_step = (
            max(0, min(st.session_state["anim_step"], total_steps))
            if total_steps > 0
            else 0
        )
        display_agent_step = (
            max(0, min(st.session_state["agent_step"], path_length - 1))
            if path_length > 0
            else 0
        )

        if current_result is not None and total_steps > 0:
            explored_so_far = explored_order[:display_step]
            current_anim_node = explored_so_far[-1] if display_step > 0 else None
            exploration_complete = display_step >= total_steps
            anim_path = (
                safe_path
                if exploration_complete and current_result["found"]
                else None
            )
        else:
            explored_so_far = None
            current_anim_node = None
            anim_path = None
            exploration_complete = False

        # Show the evacuation agent on the safe path when not mid-exploration
        if path_length > 0 and exploration_complete and not exploring:
            active_agent_node = safe_path[display_agent_step]
        else:
            active_agent_node = None

        building_fig = plot_building_graph(
            base_graph,
            start_node=start_node,
            current_node=current_anim_node,
            explored_nodes=explored_so_far,
            path=anim_path,
            hazardous_nodes=applied_hazards,
            blocked_edges=applied_blocked_edges,
            agent_node=active_agent_node,
            smoke_nodes=smoke_spread_nodes,
        )
        # Fixed uirevision, margin, and axis bounds prevent legend/layout jumping
        building_fig.update_layout(
            uirevision="safepath_building_map",
            transition=dict(duration=0),
            margin=dict(l=20, r=215, t=60, b=20),
            xaxis=dict(autorange=False),
            yaxis=dict(autorange=False),
        )
        st.plotly_chart(
            building_fig,
            key="building_map",
            width="stretch",
            config={"displayModeBar": False},
            alt="Interactive building evacuation map highlighting the starting location, hazards, smoke spread, blocked corridors, explored nodes, current node, evacuation route, and evacuation agent",
        )

        if current_result is not None and total_steps > 0:
            selected_algo = st.session_state["selected_algorithm"]
            if current_anim_node is not None:
                curr_name = base_graph.nodes[current_anim_node]["name"]
                curr_label = f"{curr_name} ({current_anim_node})"
            else:
                start_label_name = base_graph.nodes[start_node]["name"]
                curr_label = f"Not started (Start: {start_label_name})"

            if exploration_complete:
                status_suffix = (
                    f"Complete — Route found to {current_result['target_exit']}"
                    if current_result["found"]
                    else "Complete — No safe route found"
                )
            elif exploring:
                status_suffix = "Playing"
            else:
                status_suffix = "Paused" if display_step > 0 else "Ready"

            with st.container(height=120, border=False):
                st.progress(
                    display_step / total_steps,
                    text=(
                        f"{selected_algo} Exploration: Step {display_step} of {total_steps} "
                        f"| Current Node: {curr_label} | {status_suffix}"
                    ),
                )
                if explored_so_far:
                    explored_names = " → ".join(
                        f"{base_graph.nodes[n]['name']} ({n})" for n in explored_so_far
                    )
                    st.caption(f"Actual exploration order: {explored_names}")
                else:
                    st.caption(
                        "Actual exploration order: Ready at step 0 (click Play to start)."
                    )

        if active_agent_node is not None and path_length > 0:
            agent_loc_name = base_graph.nodes[active_agent_node]["name"]
            if display_agent_step >= path_length - 1 and path_length > 1:
                agent_status = f"Evacuation Complete — Agent reached {agent_loc_name}!"
            elif moving_agent:
                agent_status = "Moving along safe route"
            else:
                agent_status = "Paused" if display_agent_step > 0 else "Ready at Start"

            denom = max(1, path_length - 1)
            st.progress(
                display_agent_step / denom if path_length > 1 else 1.0,
                text=(
                    f"Evacuation Agent: Node {display_agent_step + 1} of {path_length} "
                    f"| Current Agent Position: {agent_loc_name} ({active_agent_node}) | {agent_status}"
                ),
            )
            st.caption(
                f"Current Agent Position: **{agent_loc_name} ({active_agent_node})** — {agent_status}"
            )

    render_exploration_map()

# Two-column section for AI Search Algorithms & Hazard Simulation
panel_left, panel_right = st.columns(2, gap="large")

with panel_left:
    with st.container(border=True):
        st.header("🤖 AI Search Algorithms")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.button(
                "BFS",
                key="btn_bfs",
                width="stretch",
                on_click=run_selected_algorithm,
                args=("BFS",),
            )
        with col2:
            st.button(
                "DFS",
                key="btn_dfs",
                width="stretch",
                on_click=run_selected_algorithm,
                args=("DFS",),
            )
        with col3:
            st.button(
                "UCS",
                key="btn_ucs",
                width="stretch",
                on_click=run_selected_algorithm,
                args=("UCS",),
            )
        with col4:
            st.button(
                "A*",
                key="btn_astar",
                width="stretch",
                on_click=run_selected_algorithm,
                args=("A*",),
            )

        if current_result is not None:
            selected_algo = st.session_state["selected_algorithm"]
            st.subheader(f"Search Result — {selected_algo}")
            if current_result["found"]:
                st.success(f"Route found: {current_result['message']}")
            else:
                st.error(f"Route not found: {current_result['message']}")

            metric_col1, metric_col2, metric_col3 = st.columns(3)
            with metric_col1:
                st.metric(
                    "Destination Exit",
                    current_result["target_exit"] or "None",
                )
            with metric_col2:
                st.metric(
                    "Total Path Cost",
                    f"{current_result['cost']:g}",
                )
            with metric_col3:
                st.metric(
                    "Explored Nodes",
                    len(current_result["explored_order"]),
                )

            if current_result["path"]:
                st.markdown(f"**Complete Path:** `{' → '.join(current_result['path'])}`")
            else:
                st.markdown("**Complete Path:** None")
        else:
            st.info(
                "Select an algorithm (BFS, DFS, UCS, or A*) to compute an evacuation route."
            )

with panel_right:
    with st.container(border=True):
        st.header("🔥 Hazard Simulation")

        st.multiselect(
            "Select hazardous locations (fire / smoke)",
            options=node_options,
            format_func=lambda node_id: f"{base_graph.nodes[node_id]['name']} ({node_id})",
            key="hazard_nodes_select",
        )
        st.multiselect(
            "Select blocked corridors / connections",
            options=edge_options,
            format_func=lambda edge: (
                f"{base_graph.nodes[edge[0]]['name']} ↔ "
                f"{base_graph.nodes[edge[1]]['name']} "
                f"(cost {base_graph[edge[0]][edge[1]]['weight']:g})"
            ),
            key="blocked_edges_select",
        )

        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            st.button(
                "Apply Hazards",
                key="btn_apply_hazards",
                width="stretch",
                type="primary",
                on_click=apply_hazards,
            )
        with btn_col2:
            st.button(
                "Clear Hazards",
                key="btn_clear_hazards",
                width="stretch",
                on_click=clear_hazards,
            )

        if applied_hazards or applied_blocked_edges:
            if applied_hazards:
                hazard_names = ", ".join(
                    f"{base_graph.nodes[n]['name']} (`{n}`)" for n in applied_hazards
                )
                st.markdown(f"**🔥 Active Hazardous Locations:** {hazard_names}")
                if smoke_spread_nodes:
                    smoke_names = ", ".join(
                        f"{base_graph.nodes[n]['name']} (`{n}`)" for n in smoke_spread_nodes
                    )
                    st.markdown(f"**💨 Nearby Smoke Spread Zone (Visual):** {smoke_names}")
            else:
                st.markdown("**🔥 Active Hazardous Locations:** None")

            if applied_blocked_edges:
                edge_names = ", ".join(
                    f"{base_graph.nodes[u]['name']} ↔ {base_graph.nodes[v]['name']}"
                    for u, v in applied_blocked_edges
                )
                st.markdown(f"**⛔ Active Blocked Corridors:** {edge_names}")
            else:
                st.markdown("**⛔ Active Blocked Corridors:** None")
        else:
            st.info("No active hazards applied. All building locations and corridors are open.")

# Algorithm Comparison Card
with st.container(border=True):
    st.header("📊 Algorithm Comparison")

    st.button(
        "Compare All Algorithms",
        key="btn_compare_all",
        width="stretch",
        on_click=compare_all_algorithms,
    )

    comparison_results = st.session_state["comparison_results"]
    if comparison_results is not None:
        comp_start = st.session_state["comparison_start_node"]
        comp_start_name = (
            base_graph.nodes[comp_start]["name"] if comp_start in base_graph else comp_start
        )
        st.caption(
            f"Comparison run from starting location: {comp_start_name} ({comp_start})"
        )
        st.dataframe(
            comparison_results,
            hide_index=True,
            width="stretch",
            column_config={
                "Explored Nodes": st.column_config.NumberColumn("Explored Nodes", format="%d"),
                "Execution Time (ms)": st.column_config.NumberColumn(
                    "Execution Time (ms)", format="%.4f ms"
                ),
            },
            alt="Comparison table of BFS, DFS, UCS, and A* route status, exit, path cost, explored nodes, and execution time",
        )

# Emergency Alert & Notification System Card
with st.container(border=True):
    st.header("🚨 Emergency Alert & Notification System")

    affected_hazards_text = (
        ", ".join(f"{base_graph.nodes[n]['name']} ({n})" for n in applied_hazards)
        if applied_hazards
        else "None"
    )
    smoke_spread_text = (
        ", ".join(f"{base_graph.nodes[n]['name']} ({n})" for n in smoke_spread_nodes)
        if smoke_spread_nodes
        else "None"
    )
    affected_corridors_text = (
        ", ".join(
            f"{base_graph.nodes[u]['name']} ↔ {base_graph.nodes[v]['name']}"
            for u, v in applied_blocked_edges
        )
        if applied_blocked_edges
        else "None"
    )
    available_exits_text = (
        ", ".join(f"{base_graph.nodes[e]['name']} ({e})" for e in available_exits)
        if available_exits
        else "None"
    )
    exit_status_summary = ", ".join(
        f"{base_graph.nodes[e]['name']}: {'Available' if e in available_exits else 'Unavailable'}"
        for e in all_building_exits
    )
    incident_id = st.session_state.get("active_incident_id") or "INC-000"

    if has_fire_or_smoke:
        severity_title = "FIRE EMERGENCY DETECTED"
        if is_critical_emergency:
            critical_reasons = []
            if start_is_fire:
                critical_reasons.append(
                    f"Starting Location **{start_name} (`{start_node}`)** is on fire."
                )
            elif start_is_smoke:
                critical_reasons.append(
                    f"Starting Location **{start_name} (`{start_node}`)** is smoke-affected."
                )
            critical_reasons.append(
                "NO SAFE EVACUATION EXIT AVAILABLE from the selected Starting Location."
            )
            summary_msg = " ".join(critical_reasons)
            st.error(
                f"**{severity_title} — NO SAFE EVACUATION EXIT AVAILABLE**\n\n"
                f"{summary_msg}\n\n"
                f"- **Fire locations ({len(applied_hazards)}):** {affected_hazards_text}\n"
                f"- **Smoke-affected areas ({len(smoke_spread_nodes)}):** {smoke_spread_text}\n"
                f"- **Blocked corridors ({len(applied_blocked_edges)}):** {affected_corridors_text}\n"
                f"- **Available emergency exits:** {open_exits_count} of {total_exits} ({exit_status_summary})"
            )
        else:
            summary_msg = (
                f"{len(applied_hazards)} fire location(s), {len(smoke_spread_nodes)} smoke-affected "
                f"area(s), and {len(applied_blocked_edges)} blocked corridor(s); "
                f"{open_exits_count} of {total_exits} safe exit(s) reachable."
            )
            st.error(
                f"**{severity_title}**\n\n"
                f"- **Fire locations ({len(applied_hazards)}):** {affected_hazards_text}\n"
                f"- **Smoke-affected areas ({len(smoke_spread_nodes)}):** {smoke_spread_text}\n"
                f"- **Blocked corridors ({len(applied_blocked_edges)}):** {affected_corridors_text}\n"
                f"- **Available emergency exits ({open_exits_count} of {total_exits}):** {available_exits_text}"
            )
            if current_result is not None and current_result["found"]:
                selected_algo = st.session_state["selected_algorithm"]
                st.info(
                    f"A safe evacuation route is available. Current **{selected_algo}** route: "
                    f"destination **{current_result['target_exit']}** "
                    f"(total path cost: **{current_result['cost']:g}**)."
                )
            else:
                st.info(
                    f"Safe exit(s) reachable from **{start_name} (`{start_node}`)**: "
                    f"{available_exits_text}. Run BFS, DFS, UCS, or A* to view a specific route."
                )
    elif has_blocked_corridors:
        severity_title = "ROUTE OBSTRUCTIONS DETECTED"
        if is_critical_emergency:
            summary_msg = (
                f"NO SAFE EVACUATION EXIT AVAILABLE from {start_name} ({start_node}) "
                "due to blocked corridors."
            )
            st.error(
                f"**{severity_title} — NO SAFE EVACUATION EXIT AVAILABLE**\n\n"
                f"{summary_msg}\n\n"
                f"- **Blocked corridors ({len(applied_blocked_edges)}):** {affected_corridors_text}\n"
                f"- **Available emergency exits:** {open_exits_count} of {total_exits} ({exit_status_summary})"
            )
        else:
            summary_msg = (
                f"{len(applied_blocked_edges)} blocked corridor(s) active; "
                f"{open_exits_count} of {total_exits} safe exit(s) reachable."
            )
            st.warning(
                f"**{severity_title}**\n\n"
                f"- **Blocked corridors ({len(applied_blocked_edges)}):** {affected_corridors_text}\n"
                f"- **Available emergency exits ({open_exits_count} of {total_exits}):** {available_exits_text}"
            )
            if current_result is not None and current_result["found"]:
                selected_algo = st.session_state["selected_algorithm"]
                st.info(
                    f"Alternative safe route available. Current **{selected_algo}** route: "
                    f"destination **{current_result['target_exit']}** "
                    f"(total path cost: **{current_result['cost']:g}**)."
                )
            else:
                st.info(
                    f"Reachable safe exit(s) from **{start_name} (`{start_node}`)**: "
                    f"{available_exits_text}."
                )
    else:
        severity_title = "SYSTEM STANDBY"
        summary_msg = f"All {total_exits} emergency exits are reachable."
        st.success(
            f"**{severity_title}** — No active hazards or route obstructions. "
            f"{open_exits_count} of {total_exits} emergency exits are available ({available_exits_text})."
        )
        if current_result is not None and current_result["found"]:
            selected_algo = st.session_state["selected_algorithm"]
            st.info(
                f"Safe evacuation route ready. Current **{selected_algo}** route: "
                f"destination **{current_result['target_exit']}** "
                f"(total path cost: **{current_result['cost']:g}**)."
            )
        else:
            st.info(
                f"Safe evacuation routes are available from **{start_name} (`{start_node}`)** "
                "in the building network."
            )

    if has_fire_or_smoke:
        notif_col1, notif_col2, notif_col3 = st.columns(
            [2, 1.5, 1.5], vertical_alignment="center"
        )
        with notif_col1:
            if st.button(
                "🚒 Open Fire Emergency Popup",
                key="btn_open_dispatch",
                type="primary",
                width="stretch",
            ):
                show_emergency_dialog(
                    incident_id,
                    severity_title,
                    summary_msg,
                    f"{start_name} ({start_node})",
                    len(applied_hazards),
                    affected_hazards_text,
                    smoke_spread_text,
                    available_exits,
                    all_building_exits,
                    affected_corridors_text,
                )
        with notif_col2:
            st.toggle("Enable fire alarm sound", key="sound_enabled")
        with notif_col3:
            st.caption(f"Fire Brigade: {st.session_state['brigade_call_status']}")

        play_sound_now = st.session_state.pop("trigger_alert_sound", False)
        if st.session_state["sound_enabled"]:
            st.audio(
                generate_emergency_alert_wav(),
                format="audio/wav",
                autoplay=play_sound_now,
            )

        if st.session_state.pop("open_emergency_dialog", False):
            show_emergency_dialog(
                incident_id,
                severity_title,
                summary_msg,
                f"{start_name} ({start_node})",
                len(applied_hazards),
                affected_hazards_text,
                smoke_spread_text,
                available_exits,
                all_building_exits,
                affected_corridors_text,
            )
    else:
        st.toggle("Enable fire alarm sound", key="sound_enabled")
        st.session_state["trigger_alert_sound"] = False
        st.session_state["open_emergency_dialog"] = False
