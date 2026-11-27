#!/usr/bin/env python
"""Solve one elementary minimum-mean-UTCI route from a JSON payload."""

from __future__ import annotations

import json
import math
import sys
import time

from ortools.sat.python import cp_model

if __package__:
    from .length_budget import fits_budget, floor_scaled_length
else:
    from length_budget import fits_budget, floor_scaled_length


LENGTH_SCALE = 1_000_000
OBJECTIVE_SCALE = 1_000_000
MAX_MEMORY_MB = 1_024


def ratio_lower_bound(
    current_mean_c: float,
    transformed_bound: float,
    minimum_length_m: float,
    maximum_length_m: float,
) -> float:
    denominator = minimum_length_m if transformed_bound < 0 else maximum_length_m
    return current_mean_c + transformed_bound / denominator


def certified_ratio_gap(
    *,
    best_mean_c: float,
    current_mean_c: float,
    transformed_bound: float,
    minimum_length_m: float,
    maximum_length_m: float,
) -> tuple[float, float]:
    """Return a rigorous lower bound and the resulting ratio gap."""
    lower_mean_c = ratio_lower_bound(
        current_mean_c,
        transformed_bound,
        minimum_length_m,
        maximum_length_m,
    )
    return lower_mean_c, best_mean_c - lower_mean_c


def solve(payload: dict[str, object]) -> dict[str, object]:
    nodes = [int(value) for value in payload["nodes"]]
    arcs = [tuple(value) for value in payload["arcs"]]
    origin = int(payload["origin"])
    target = int(payload["target"])
    minimum_length_m = float(payload["minimum_length_m"])
    # The lower denominator must stay conservative after summing float lengths.
    minimum_length_m = math.nextafter(minimum_length_m, 0.0) or minimum_length_m
    maximum_length_m = float(payload["maximum_length_m"])
    tolerance_c = float(payload["tolerance_c"])
    time_limit_s = float(payload["time_limit_s"])
    maximum_iterations = int(payload["maximum_iterations"])
    current_mean_c = float(payload["initial_mean_c"])
    best_mean_c = current_mean_c
    best_edge_indices = tuple(int(value) for value in payload["initial_edge_indices"])
    node_index = {node: index for index, node in enumerate(nodes)}
    lengths_by_edge = {int(arc[2]): float(arc[3]) for arc in arcs}
    if not fits_budget(
        [lengths_by_edge[index] for index in best_edge_indices], maximum_length_m
    ):
        raise ValueError("Initial route exceeds the maximum route length.")

    model = cp_model.CpModel()
    selected = [model.NewBoolVar(f"x_{index}") for index in range(len(arcs))]
    circuit = [
        (node_index[int(arc[0])], node_index[int(arc[1])], selected[index])
        for index, arc in enumerate(arcs)
    ]
    for node in nodes:
        if node in (origin, target):
            continue
        circuit.append(
            (
                node_index[node],
                node_index[node],
                model.NewBoolVar(f"skip_{node}"),
            )
        )
    circuit.append(
        (node_index[target], node_index[origin], model.NewConstant(1))
    )
    model.AddCircuit(circuit)

    # Downward rounding keeps each originally feasible path in the integer model.
    integer_lengths = [floor_scaled_length(float(arc[3]), LENGTH_SCALE) for arc in arcs]
    route_length = sum(
        integer_lengths[index] * selected[index]
        for index in range(len(arcs))
    )
    model.Add(route_length <= floor_scaled_length(maximum_length_m, LENGTH_SCALE))
    started = time.perf_counter()
    steps: list[dict[str, object]] = []
    for iteration in range(1, maximum_iterations + 1):
        coefficients = [
            int(
                round(
                    float(arc[3])
                    * (float(arc[4]) - current_mean_c)
                    * OBJECTIVE_SCALE
                )
            )
            for arc in arcs
        ]
        model.Minimize(
            sum(
                coefficients[index] * selected[index]
                for index in range(len(arcs))
            )
        )
        model.ClearHints()
        hinted_arcs: set[int] = set()
        hint_node = origin
        for edge_index in best_edge_indices:
            match = next(
                (
                    arc_index
                    for arc_index, arc in enumerate(arcs)
                    if int(arc[0]) == hint_node and int(arc[2]) == edge_index
                ),
                None,
            )
            if match is None:
                hinted_arcs.clear()
                break
            hinted_arcs.add(match)
            hint_node = int(arcs[match][1])
        for index, arc in enumerate(arcs):
            model.AddHint(selected[index], int(index in hinted_arcs))

        solver = cp_model.CpSolver()
        solver.parameters.max_memory_in_mb = MAX_MEMORY_MB
        solver.parameters.num_search_workers = 1
        solver.parameters.relative_gap_limit = 0.0
        # Match the integer subproblem gap to the requested route-mean
        # certificate. The final floating-point bound below remains decisive.
        rounding_margin = 0.5 * (len(nodes) - 1) / OBJECTIVE_SCALE
        transformed_gap_c_m = max(
            1.0 / OBJECTIVE_SCALE,
            0.9 * tolerance_c * minimum_length_m - rounding_margin,
        )
        solver.parameters.absolute_gap_limit = (
            transformed_gap_c_m * OBJECTIVE_SCALE
        )
        while True:
            remaining = time_limit_s - (time.perf_counter() - started)
            if remaining <= 0:
                break
            solver.parameters.max_time_in_seconds = remaining
            status = solver.Solve(model)
            has_solution = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
            step = {
                "iteration": iteration,
                "status": int(status),
                "objective": float(solver.ObjectiveValue()) if has_solution else None,
                "bound": float(solver.BestObjectiveBound()),
                "branches": int(solver.NumBranches()),
            }
            steps.append(step)
            if not has_solution:
                break

            chosen = [index for index, flag in enumerate(selected) if solver.Value(flag)]
            lengths = [float(arcs[index][3]) for index in chosen]
            feasible = fits_budget(lengths, maximum_length_m)
            step["budget_feasible"] = feasible
            if feasible:
                thermal_load = math.fsum(
                    float(arcs[index][3]) * float(arcs[index][4]) for index in chosen
                )
                candidate_mean_c = thermal_load / math.fsum(lengths)
                if candidate_mean_c < best_mean_c:
                    best_mean_c = candidate_mean_c
                    best_edge_indices = order_route(arcs, chosen, origin, target)

            transformed_bound = (
                float(solver.BestObjectiveBound()) / OBJECTIVE_SCALE - rounding_margin
            )
            lower_mean_c, certified_gap_c = certified_ratio_gap(
                best_mean_c=best_mean_c,
                current_mean_c=current_mean_c,
                transformed_bound=transformed_bound,
                minimum_length_m=minimum_length_m,
                maximum_length_m=maximum_length_m,
            )
            if certified_gap_c <= tolerance_c + 1e-8:
                return {
                    "status": "optimal_within_tolerance",
                    "edge_indices": list(best_edge_indices),
                    "mean_utci_c": best_mean_c,
                    "optimality_lower_bound_c": lower_mean_c,
                    "optimality_gap_c": certified_gap_c,
                    "iterations": iteration,
                    "solve_seconds": time.perf_counter() - started,
                    "subproblem_status": (
                        "optimal" if status == cp_model.OPTIMAL else "feasible_with_bound"
                    ),
                    "steps": steps,
                }
            if status != cp_model.OPTIMAL:
                break
            if feasible:
                current_mean_c = best_mean_c
                break

            # An elementary OD path containing all these arcs is the same path.
            model.Add(sum(selected[index] for index in chosen) <= len(chosen) - 1)

        if remaining <= 0 or status != cp_model.OPTIMAL:
            return {
                "status": "optimization_not_proven",
                "iterations": iteration,
                "solve_seconds": time.perf_counter() - started,
                "steps": steps,
            }

    return {
        "status": "optimization_not_proven",
        "iterations": maximum_iterations,
        "solve_seconds": time.perf_counter() - started,
        "steps": steps,
    }


def order_route(
    arcs: list[tuple], chosen: list[int], origin: int, target: int
) -> tuple[int, ...]:
    next_arc = {int(arcs[index][0]): arcs[index] for index in chosen}
    ordered: list[int] = []
    visited = {origin}
    current = origin
    while current != target:
        arc = next_arc.get(current)
        if arc is None:
            raise RuntimeError("CP-SAT route does not connect origin to target.")
        current = int(arc[1])
        if current in visited:
            raise RuntimeError("CP-SAT route repeats a node.")
        ordered.append(int(arc[2]))
        visited.add(current)
    if len(ordered) != len(chosen):
        raise RuntimeError("CP-SAT selected edges outside the OD route.")
    return tuple(ordered)


def main() -> None:
    try:
        payload = json.load(sys.stdin)
        result = solve(payload)
    except Exception as exc:
        result = {
            "status": "solver_error",
            "error": f"{type(exc).__name__}: {exc}",
        }
    json.dump(result, sys.stdout, separators=(",", ":"))


if __name__ == "__main__":
    main()
