"""Heat-aware routing on a weighted, undirected pedestrian graph."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Iterable

import networkx as nx
import pandas as pd

from .length_budget import fits_budget, floor_scaled_length


@dataclass(frozen=True)
class MeanThermalEdge:
    u: int
    v: int
    edge_id: int
    length_m: float
    utci_c: float


@dataclass(frozen=True)
class MeanRoute:
    length_m: float
    mean_utci_c: float
    edge_indices: tuple[int, ...]
    iterations: int
    solve_seconds: float
    optimality_gap_c: float = math.nan


@dataclass(frozen=True)
class RoutingContext:
    edges: tuple[MeanThermalEdge, ...]
    length_graph: nx.Graph
    incident_edges: dict[int, tuple[int, ...]]
    length_scale: int
    walking_speed_m_per_min: float
    maximum_length_m: float
    dinkelbach_tolerance_c: float
    dinkelbach_max_iterations: int
    subproblem_time_limit_s: float


@dataclass(frozen=True)
class DirectedArc:
    u: int
    v: int
    edge_index: int


@dataclass(frozen=True)
class Neighborhood:
    arcs: tuple[DirectedArc, ...]
    nodes: tuple[int, ...]


class OptimizationNotProven(RuntimeError):
    """Raised when the solver cannot certify the requested route precision."""


def thermal_edges_for_mean_objective(
    edges: pd.DataFrame,
    *,
    hour: str | None,
    minimum_coverage: float,
) -> list[MeanThermalEdge]:
    """Build valid thermal edges without pruning cooler parallel choices."""
    utci_names = (f"utci_mean_{hour}", f"utci_{hour}") if hour else ("utci_c",)
    utci_column = next(
        (
            name
            for name in utci_names
            if name in edges.columns
        ),
        None,
    )
    if utci_column is None:
        names = ", ".join(utci_names)
        raise ValueError(f"No UTCI column found. Expected one of: {names}.")
    coverage_names = (f"utci_cov_{hour}", f"utci_coverage_{hour}") if hour else ("coverage",)
    coverage_column = next(
        (
            name
            for name in coverage_names
            if name in edges.columns
        ),
        None,
    )
    length_column = "length_m" if "length_m" in edges.columns else "length"

    selected: list[MeanThermalEdge] = []
    for index, row in enumerate(edges.itertuples(index=False)):
        length = float(getattr(row, length_column))
        utci = float(getattr(row, utci_column))
        coverage = (
            float(getattr(row, coverage_column)) if coverage_column else 1.0
        )
        if not all(math.isfinite(value) for value in (length, utci, coverage)):
            continue
        if length <= 0 or coverage < float(minimum_coverage):
            continue
        selected.append(
            MeanThermalEdge(
                u=int(row.u),
                v=int(row.v),
                edge_id=int(getattr(row, "edge_id", index)),
                length_m=length,
                utci_c=utci,
            )
        )
    return selected


def make_routing_context(
    edge_frame: pd.DataFrame,
    *,
    hour: str | None,
    walking_speed_m_per_min: float,
    minimum_coverage: float,
    maximum_time_min: float,
    dinkelbach_tolerance_c: float,
    dinkelbach_max_iterations: int,
    subproblem_time_limit_s: float,
) -> RoutingContext:
    thermal_edges = tuple(
        thermal_edges_for_mean_objective(
            edge_frame,
            hour=hour,
            minimum_coverage=minimum_coverage,
        )
    )
    # Float denominators are powers of two, so one scale represents every
    # original edge length exactly for Dijkstra and neighborhood pruning.
    length_scale = max(
        (edge.length_m.as_integer_ratio()[1] for edge in thermal_edges), default=1
    )
    length_graph = nx.Graph()
    incident: dict[int, list[int]] = {}
    for index, edge in enumerate(thermal_edges):
        weight = floor_scaled_length(edge.length_m, length_scale)
        existing = length_graph.get_edge_data(edge.u, edge.v)
        if existing is None or (
            weight,
            edge.utci_c,
            edge.edge_id,
        ) < (
            existing["weight"],
            float(existing["utci_c"]),
            int(existing["edge_id"]),
        ):
            length_graph.add_edge(
                edge.u,
                edge.v,
                weight=weight,
                thermal_index=index,
                utci_c=float(edge.utci_c),
                edge_id=int(edge.edge_id),
            )
        incident.setdefault(edge.u, []).append(index)
        incident.setdefault(edge.v, []).append(index)
    return RoutingContext(
        edges=thermal_edges,
        length_graph=length_graph,
        length_scale=length_scale,
        incident_edges={
            node: tuple(indices) for node, indices in incident.items()
        },
        walking_speed_m_per_min=float(walking_speed_m_per_min),
        maximum_length_m=float(maximum_time_min) * float(walking_speed_m_per_min),
        dinkelbach_tolerance_c=float(dinkelbach_tolerance_c),
        dinkelbach_max_iterations=int(dinkelbach_max_iterations),
        subproblem_time_limit_s=float(subproblem_time_limit_s),
    )


def route_from_edge_indices(
    context: RoutingContext,
    edge_indices: Iterable[int],
    *,
    iterations: int,
    solve_seconds: float,
) -> MeanRoute:
    selected = tuple(int(index) for index in edge_indices)
    if not selected:
        raise ValueError("A route must contain at least one edge.")
    edges = [context.edges[index] for index in selected]
    length = math.fsum(edge.length_m for edge in edges)
    thermal_load = math.fsum(edge.length_m * edge.utci_c for edge in edges)
    return MeanRoute(
        length_m=length,
        mean_utci_c=thermal_load / length,
        edge_indices=selected,
        iterations=int(iterations),
        solve_seconds=float(solve_seconds),
    )


def shortest_route(
    context: RoutingContext, origin: int, target: int
) -> MeanRoute | None:
    try:
        nodes = nx.shortest_path(
            context.length_graph, origin, target, weight="weight"
        )
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None
    edge_indices = [
        int(context.length_graph[first][second]["thermal_index"])
        for first, second in zip(nodes[:-1], nodes[1:])
    ]
    return route_from_edge_indices(
        context, edge_indices, iterations=0, solve_seconds=0.0
    )


def retain_st_path_arcs(
    arcs: list[DirectedArc],
    *,
    origin: int,
    target: int,
) -> list[DirectedArc]:
    """Retain exactly the undirected blocks that can contain a simple s-t path."""
    graph = nx.Graph()
    graph.add_edges_from((arc.u, arc.v) for arc in arcs)
    if origin not in graph or target not in graph or not nx.has_path(graph, origin, target):
        return []

    components = [set(edges) for edges in nx.biconnected_component_edges(graph)]
    node_components: dict[int, set[int]] = {}
    component_pairs: list[set[tuple[int, int]]] = []
    for component_index, edges in enumerate(components):
        pairs: set[tuple[int, int]] = set()
        for first, second in edges:
            node_components.setdefault(int(first), set()).add(component_index)
            node_components.setdefault(int(second), set()).add(component_index)
            pairs.add(tuple(sorted((int(first), int(second)))))
        component_pairs.append(pairs)

    block_tree = nx.Graph()
    for component_index in range(len(components)):
        block_tree.add_node(("block", component_index))
    for node, memberships in node_components.items():
        if len(memberships) <= 1:
            continue
        articulation = ("articulation", int(node))
        for component_index in memberships:
            block_tree.add_edge(articulation, ("block", component_index))

    def terminal(node: int) -> tuple[str, int]:
        memberships = node_components[int(node)]
        if len(memberships) > 1:
            return ("articulation", int(node))
        return ("block", next(iter(memberships)))

    block_path = nx.shortest_path(block_tree, terminal(origin), terminal(target))
    retained_components = {
        int(identifier)
        for kind, identifier in block_path
        if kind == "block"
    }
    retained_pairs: set[tuple[int, int]] = set()
    for component_index in retained_components:
        retained_pairs.update(component_pairs[component_index])
    return [
        arc
        for arc in arcs
        if tuple(sorted((arc.u, arc.v))) in retained_pairs
    ]


def local_route_neighborhood(
    context: RoutingContext,
    *,
    origin: int,
    target: int,
) -> Neighborhood:
    """Prune arcs that cannot lie on a feasible simple origin–destination path."""
    cutoff = floor_scaled_length(context.maximum_length_m, context.length_scale)
    from_origin = nx.single_source_dijkstra_path_length(
        context.length_graph,
        origin,
        cutoff=cutoff,
        weight="weight",
    )
    to_target = nx.single_source_dijkstra_path_length(
        context.length_graph,
        target,
        cutoff=cutoff,
        weight="weight",
    )
    candidate_indices = {
        index
        for node in from_origin
        for index in context.incident_edges.get(int(node), ())
    }
    arcs: list[DirectedArc] = []

    for index in candidate_indices:
        edge = context.edges[index]
        weight = floor_scaled_length(edge.length_m, context.length_scale)
        for first, second in ((edge.u, edge.v), (edge.v, edge.u)):
            if first == second or first == target or second == origin:
                continue
            first_distance = from_origin.get(first)
            second_distance = to_target.get(second)
            if first_distance is None or second_distance is None:
                continue
            if first_distance + weight + second_distance > cutoff:
                continue
            arcs.append(
                DirectedArc(
                    u=int(first),
                    v=int(second),
                    edge_index=int(index),
                )
            )

    arcs = retain_st_path_arcs(arcs, origin=origin, target=target)
    nodes = tuple(
        sorted(
            {int(origin), int(target)}
            | {arc.u for arc in arcs}
            | {arc.v for arc in arcs}
        )
    )
    return Neighborhood(arcs=tuple(arcs), nodes=nodes)


def heuristic_initial_route(
    context: RoutingContext,
    *,
    neighborhood: Neighborhood,
    origin: int,
    target: int,
    shortest: MeanRoute,
) -> MeanRoute:
    """Find a strong feasible start without changing the exact optimizer."""
    best = shortest
    if not neighborhood.arcs:
        return best
    local_minimum = min(
        context.edges[arc.edge_index].utci_c for arc in neighborhood.arcs
    )
    weight_specs = [
        ("linear", value) for value in (0.1, 1.0, 5.0, 20.0)
    ] + [("exponential", value) for value in (0.05, 0.1, 0.2, 0.5)]
    for weight_type, parameter in weight_specs:
        graph = nx.DiGraph()
        for arc in neighborhood.arcs:
            edge = context.edges[arc.edge_index]
            if weight_type == "linear":
                weight = edge.length_m * (
                    edge.utci_c - local_minimum + parameter
                )
            else:
                weight = edge.length_m * math.exp(
                    parameter * min(edge.utci_c - local_minimum, 50.0)
                )
            existing = graph.get_edge_data(arc.u, arc.v)
            if existing is None or (
                weight,
                edge.length_m,
                edge.edge_id,
            ) < (
                float(existing["weight"]),
                float(existing["length_m"]),
                int(existing["edge_id"]),
            ):
                graph.add_edge(
                    arc.u,
                    arc.v,
                    weight=float(weight),
                    length_m=float(edge.length_m),
                    edge_id=int(edge.edge_id),
                    edge_index=int(arc.edge_index),
                )
        try:
            nodes = nx.shortest_path(graph, origin, target, weight="weight")
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            continue
        candidate = route_from_edge_indices(
            context,
            (
                int(graph[first][second]["edge_index"])
                for first, second in zip(nodes[:-1], nodes[1:])
            ),
            iterations=0,
            solve_seconds=0.0,
        )
        if (
            candidate.mean_utci_c < best.mean_utci_c - 1e-10
            and fits_budget(
                [context.edges[index].length_m for index in candidate.edge_indices],
                context.maximum_length_m,
            )
        ):
            best = candidate
    return best


def solve_minimum_mean_utci(
    context: RoutingContext,
    *,
    neighborhood: Neighborhood,
    origin: int,
    target: int,
    minimum_length_m: float,
    maximum_length_m: float,
    initial_route: MeanRoute,
) -> MeanRoute:
    payload = {
        "nodes": [int(node) for node in neighborhood.nodes],
        "arcs": [
            [
                int(arc.u),
                int(arc.v),
                int(arc.edge_index),
                float(context.edges[arc.edge_index].length_m),
                float(context.edges[arc.edge_index].utci_c),
            ]
            for arc in neighborhood.arcs
        ],
        "origin": int(origin),
        "target": int(target),
        "minimum_length_m": float(minimum_length_m),
        "maximum_length_m": float(maximum_length_m),
        "initial_mean_c": float(initial_route.mean_utci_c),
        "initial_edge_indices": [int(value) for value in initial_route.edge_indices],
        "tolerance_c": float(context.dinkelbach_tolerance_c),
        "maximum_iterations": int(context.dinkelbach_max_iterations),
        "time_limit_s": float(context.subproblem_time_limit_s),
    }
    # Load the solver in a fresh interpreter before importing dataframe libraries.
    solver_path = Path(__file__).with_name("cp_sat.py")
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            [sys.executable, str(solver_path)],
            input=json.dumps(payload, separators=(",", ":")),
            text=True,
            capture_output=True,
            timeout=context.subproblem_time_limit_s + 30.0,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise OptimizationNotProven(
            "CP-SAT subprocess exceeded the OD-level time limit."
        ) from exc
    if completed.returncode != 0:
        raise RuntimeError(
            "CP-SAT subprocess failed: " + completed.stderr.strip()[:500]
        )
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "CP-SAT subprocess returned invalid JSON: "
            + completed.stdout[:500]
        ) from exc
    if result.get("status") != "optimal_within_tolerance":
        detail = result.get("error") or result.get("status")
        raise OptimizationNotProven(
            f"CP-SAT did not certify the route-mean tolerance: {detail}."
        )
    selected = route_from_edge_indices(
        context,
        result["edge_indices"],
        iterations=int(result["iterations"]),
        solve_seconds=time.perf_counter() - started,
    )
    if not fits_budget(
        [context.edges[index].length_m for index in selected.edge_indices],
        maximum_length_m,
    ):
        raise RuntimeError("CP-SAT route exceeded the maximum route length.")
    if selected.length_m + 1e-3 < minimum_length_m:
        raise RuntimeError("CP-SAT route was shorter than the baseline route.")
    return MeanRoute(
        **{
            **selected.__dict__,
            "optimality_gap_c": float(result["optimality_gap_c"]),
        }
    )


@dataclass(frozen=True)
class Route:
    """A path and its length-weighted thermal exposure."""

    edge_ids: tuple[int, ...]
    length_m: float
    time_min: float
    mean_utci_c: float


@dataclass(frozen=True)
class RouteComparison:
    """Shortest baseline and coolest feasible route for one journey."""

    shortest: Route
    coolest: Route
    reduction_c: float
    added_time_min: float
    optimality_gap_c: float
    iterations: int


def describe_route(context: RoutingContext, route: MeanRoute) -> Route:
    return Route(
        edge_ids=tuple(context.edges[i].edge_id for i in route.edge_indices),
        length_m=route.length_m,
        time_min=route.length_m / context.walking_speed_m_per_min,
        mean_utci_c=route.mean_utci_c,
    )


def solve_route(
    edges: pd.DataFrame,
    origin: int,
    destination: int,
    *,
    budget_min: float,
    hour: str | None = None,
    walking_speed_kmh: float = 4.0,
    minimum_coverage: float = 0.5,
    tolerance_c: float = 0.01,
    max_iterations: int = 8,
    time_limit_s: float = 600,
) -> RouteComparison:
    """Compare routes for one OD and one thermal field.

    Input rows describe undirected street edges. Parallel edges are allowed.
    Set hour when the input contains columns such as utci_mean_1400.
    Otherwise, use utci_c for UTCI and coverage for the optional coverage fraction.
    """
    if origin == destination:
        raise ValueError("Origin and destination must differ.")
    for name, value in (
        ("budget_min", budget_min),
        ("walking_speed_kmh", walking_speed_kmh),
        ("tolerance_c", tolerance_c),
        ("time_limit_s", time_limit_s),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite.")
    if not 0.0 <= minimum_coverage <= 1.0:
        raise ValueError("minimum_coverage must be between 0 and 1.")
    if not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer.")
    missing = {"edge_id", "u", "v", "length_m"} - set(edges.columns)
    if missing:
        raise ValueError(f"Missing edge columns: {', '.join(sorted(missing))}.")
    for name in ("edge_id", "u", "v"):
        column = edges[name]
        if column.isna().any() or not pd.api.types.is_integer_dtype(column.dtype):
            raise ValueError(f"{name} must contain integer identifiers.")
    if not edges["edge_id"].is_unique:
        raise ValueError("edge_id must be unique.")

    context = make_routing_context(
        edges,
        hour=hour,
        walking_speed_m_per_min=walking_speed_kmh * 1000 / 60,
        minimum_coverage=minimum_coverage,
        maximum_time_min=budget_min,
        dinkelbach_tolerance_c=tolerance_c,
        dinkelbach_max_iterations=max_iterations,
        subproblem_time_limit_s=time_limit_s,
    )
    shortest = shortest_route(context, origin, destination)
    if shortest is None:
        raise ValueError("No route connects the origin and destination on the valid thermal network.")
    if not fits_budget(
        [context.edges[index].length_m for index in shortest.edge_indices],
        context.maximum_length_m,
    ):
        required = shortest.length_m / context.walking_speed_m_per_min
        raise ValueError(f"The shortest route requires {required:.2f} minutes, exceeding the budget.")

    neighborhood = local_route_neighborhood(context, origin=origin, target=destination)
    if not neighborhood.arcs:
        raise OptimizationNotProven("No candidate edges remained within the walking budget.")
    initial = heuristic_initial_route(
        context, neighborhood=neighborhood, origin=origin, target=destination, shortest=shortest
    )
    selected = solve_minimum_mean_utci(
        context,
        neighborhood=neighborhood,
        origin=origin,
        target=destination,
        minimum_length_m=shortest.length_m,
        maximum_length_m=context.maximum_length_m,
        initial_route=initial,
    )
    baseline = describe_route(context, shortest)
    coolest = describe_route(context, selected)
    return RouteComparison(
        shortest=baseline,
        coolest=coolest,
        reduction_c=baseline.mean_utci_c - coolest.mean_utci_c,
        added_time_min=coolest.time_min - baseline.time_min,
        optimality_gap_c=selected.optimality_gap_c,
        iterations=selected.iterations,
    )
