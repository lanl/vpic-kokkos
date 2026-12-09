#!/usr/bin/env python3
"""Test the oracle, not just a successful writer export."""
import unittest
import contextlib
import io
from itertools import product

from verify_utils import TestSuite, rank_grid, verify_particle_records


class ParticleAssociationTests(unittest.TestCase):
    def setUp(self):
        self.records = []
        for x, y, z in product(range(1, 5), repeat=3):
            position = ((x - 0.5) / 4, (y - 0.5) / 4, (z - 0.5) / 4)
            base = (z * 16 + y * 4 + x) * 1e-9
            self.records.append((position, (base, 2 * base, 3 * base), 1.0))

    def verify(self, records):
        verify_particle_records(records, 1, multipliers=(1, 2, 3))

    def test_whole_record_permutation_passes(self):
        self.verify(reversed(self.records))

    def test_component_swap_between_adjacent_cells_fails(self):
        a, b = 0, 16  # Same y/z; one-cell difference in x.
        p, (ux, uy, uz), w = self.records[a]
        q, (vx, vy, vz), v = self.records[b]
        self.records[a] = p, (ux, vy, uz), w
        self.records[b] = q, (vx, uy, vz), v
        with self.assertRaisesRegex(ValueError, "uy expected"):
            self.verify(self.records)

    def test_duplicate_cell_fails(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.verify([self.records[0], *self.records])

    def test_missing_cell_fails(self):
        with self.assertRaisesRegex(ValueError, "Missing 1"):
            self.verify(self.records[1:])

    def test_truncated_momentum_fails(self):
        p, u, w = self.records[0]
        self.records[0] = p, u[:2], w
        with self.assertRaisesRegex(ValueError, "three components"):
            self.verify(self.records)

    def test_wrong_weight_fails(self):
        p, u, _ = self.records[0]
        self.records[0] = p, u, 2.0
        with self.assertRaisesRegex(ValueError, "unit weight"):
            self.verify(self.records)

    def test_four_rank_local_and_global_records(self):
        all_records = []
        for rank in range(4):
            dims, origin, spacing = rank_grid(rank, 4)
            records = []
            for x, y, z in product(range(1, 5), repeat=3):
                gx, gy = x + 4 * (rank % 2), y + 4 * (rank // 2)
                p = tuple(o + (i - 0.5) * h
                          for o, i, h in zip(origin, (x, y, z), spacing))
                base = (z * 64 + gy * 8 + gx) * 1e-9
                records.append((p, (base, 2 * base, 3 * base), 1.0))
            verify_particle_records(reversed(records), 4, rank=rank,
                                    multipliers=(1, 2, 3))
            all_records.extend(records)
        verify_particle_records(reversed(all_records), 4, multipliers=(1, 2, 3))

    def test_suite_records_failure_without_exiting(self):
        suite = TestSuite("deliberate failure")
        def fail():
            raise ValueError("corrupted output")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(suite.run_test("corruption", fail))
            self.assertEqual(suite.summary(), 1)
        self.assertEqual(suite.failed, 1)


if __name__ == "__main__":
    unittest.main()
