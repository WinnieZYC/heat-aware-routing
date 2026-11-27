import math
import unittest

import pandas as pd

from heat_aware_routing import solve_route


def edge_frame(rows):
    return pd.DataFrame(rows, columns=["edge_id", "u", "v", "length_m", "utci_c"])


class LengthBudgetTests(unittest.TestCase):
    def test_originally_feasible_route_excluded_by_nearest_rounding(self):
        short = 403.33333351
        long = 463.33333251
        edges = edge_frame([
            (1, 1, 2, short, 32),
            (2, 2, 4, short, 32),
            (3, 1, 2, long, 20),
            (4, 2, 4, long, 20),
        ])
        limit = 13 * (4000 / 60)
        self.assertLess(short + long, limit)
        self.assertGreater(round(short * 1e6) + round(long * 1e6), math.floor(limit * 1e6))

        result = solve_route(edges, 1, 4, budget_min=13)

        self.assertIn(result.coolest.edge_ids, [(1, 4), (3, 2)])
        self.assertAlmostEqual(
            result.coolest.mean_utci_c, (short * 32 + long * 20) / (short + long)
        )
        self.assertLessEqual(result.optimality_gap_c, 0.01)

    def test_relaxed_route_over_budget_is_removed_and_search_continues(self):
        short = 399.5
        long = 400.0000002
        edges = edge_frame([
            (1, 1, 2, short, 34),
            (2, 2, 4, short, 34),
            (3, 1, 2, long, 20),
            (4, 2, 4, long, 20),
        ])
        self.assertGreater(2 * long, 800.0)
        self.assertEqual(2 * math.floor(long * 1e6), 800_000_000)

        result = solve_route(edges, 1, 4, budget_min=12)

        self.assertIn(result.coolest.edge_ids, [(1, 4), (3, 2)])
        self.assertLessEqual(result.coolest.length_m, 800.0)
        self.assertAlmostEqual(
            result.coolest.mean_utci_c, (short * 34 + long * 20) / (short + long)
        )

    def test_original_length_sum_just_over_budget_is_rejected(self):
        edges = edge_frame([
            (1, 1, 2, math.nextafter(400.0, math.inf), 20),
            (2, 2, 4, 400.0, 20),
            (3, 1, 4, 795.0, 30),
        ])
        self.assertEqual(math.fsum(edges.length_m.iloc[:2]), 800.0)

        result = solve_route(edges, 1, 4, budget_min=12)

        self.assertEqual(result.coolest.edge_ids, (3,))


if __name__ == "__main__":
    unittest.main()
