# A routing algorithm to reduce pedestrian heat exposure through detours

This Python package compares the shortest walking route with the route of lowest length-weighted Universal Thermal Climate Index (UTCI) within a total walking-time budget. The route solver uses Dinkelbach iteration and OR-Tools CP-SAT on the set of street edges reachable within the budget. Each returned route has no repeated nodes.

## Data availability

The route data and thermal-edge inputs used in the study will be made publicly available upon acceptance of the manuscript. The included example uses a synthetic street network.

## Run the synthetic example

Requires Python 3.11 or newer.

```sh
python -m pip install .
heat-route --edges examples/toy_edges.csv --origin 1 --destination 4 --budget 8
```

The shortest route is 400 m with a mean UTCI of 35.5 °C. The coolest route within 8 minutes is 500 m with a mean UTCI of 30.5 °C at the default walking speed of 4 km/h.

## Inputs and outputs

Use a CSV file with one row per undirected street edge. Install with `python -m pip install ".[parquet]"` to read Parquet as well.

| Column | Meaning |
| --- | --- |
| `edge_id` | Unique integer edge identifier |
| `u`, `v` | Integer identifiers of the two end nodes |
| `length_m` | Edge length in metres |
| `utci_c` | Edge UTCI in °C |
| `coverage` | Fraction of the edge covered by the thermal field, from 0 to 1. If absent, coverage defaults to 1. |

Use `--hour 1400` for input with hourly columns such as `utci_mean_1400` and `utci_cov_1400`. Edges with missing UTCI, nonpositive lengths, or coverage below the chosen threshold are excluded. The default coverage threshold is 0.5. The budget is the total walking time in minutes.

The command returns the ordered edge identifiers, length, walking time and mean UTCI for both routes, plus the UTCI difference and the certified objective gap. The default gap tolerance is 0.01 °C.

## Python API

```python
import pandas as pd
from heat_aware_routing import solve_route

edges = pd.read_csv("examples/toy_edges.csv")
result = solve_route(edges, origin=1, destination=4, budget_min=8)
print(result.coolest.edge_ids, result.reduction_c)
```
