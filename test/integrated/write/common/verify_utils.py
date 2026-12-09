#!/usr/bin/env python3
"""
Shared Utilities for VPIC I/O Test Verification
Provides common readers, comparison functions, and logging
"""

import math
from itertools import product
import struct
import os
import sys

# =============================================================================
# LOGGING UTILITIES
# =============================================================================

def log_pass(msg):
    """Print green PASS message"""
    print(f"[\033[92mPASS\033[0m] {msg}")

def log_fail(msg):
    """Print a failure; the suite records it and returns a nonzero status."""
    print(f"[\033[91mFAIL\033[0m] {msg}")

def log_warn(msg):
    """Print yellow WARN message"""
    print(f"[\033[93mWARN\033[0m] {msg}")

def log_info(msg):
    """Print blue INFO message"""
    print(f"[\033[94mINFO\033[0m] {msg}")

# =============================================================================
# BINARY FORMAT READERS
# =============================================================================

def read_binary_header(fname):
    """
    Read VPIC binary header (64 bytes)
    
    Returns dict with keys:
        magic, version, step, nx, ny, nz, dt, dx, dy, dz,
        x0, y0, z0, q_m, num_vars, var_mask
    """
    if not os.path.exists(fname):
        return None
        
    with open(fname, 'rb') as f:
        magic = struct.unpack('I', f.read(4))[0]
        version = struct.unpack('I', f.read(4))[0]
        step = struct.unpack('I', f.read(4))[0]
        nx, ny, nz = struct.unpack('III', f.read(12))
        dt = struct.unpack('f', f.read(4))[0]
        dx, dy, dz = struct.unpack('fff', f.read(12))
        x0, y0, z0 = struct.unpack('fff', f.read(12))
        q_m = struct.unpack('f', f.read(4))[0]
        num_vars = struct.unpack('I', f.read(4))[0]
        var_mask = struct.unpack('I', f.read(4))[0]
    
    return {
        'magic': magic,
        'version': version,
        'step': step,
        'nx': nx, 'ny': ny, 'nz': nz,
        'dt': dt,
        'dx': dx, 'dy': dy, 'dz': dz,
        'x0': x0, 'y0': y0, 'z0': z0,
        'q_m': q_m,
        'num_vars': num_vars,
        'var_mask': var_mask
    }

def read_binary_fields(fname, expected_vars=6):
    """Return component-major flat arrays (x fastest, then y and z)."""
    hdr = read_binary_header(fname)
    if hdr is None:
        raise FileNotFoundError(fname)
    vol = hdr['nx'] * hdr['ny'] * hdr['nz']
    num_vars = hdr['num_vars']
    if num_vars != expected_vars or vol <= 0:
        raise ValueError(f"{fname}: invalid grid or number of fields")
    with open(fname, 'rb') as f:
        f.seek(64)
        raw = f.read()
    values = struct.unpack(f"={num_vars * vol}f", raw)
    return [values[i * vol:(i + 1) * vol] for i in range(num_vars)]


def read_binary_particles(fname, *, logical):
    """Yield (position-or-offset, voxel, momentum, weight) records."""
    hdr = read_binary_header(fname)
    if hdr is None:
        raise FileNotFoundError(fname)
    if hdr['magic'] != 0xBEEF0002 or hdr['num_vars'] != (8 if logical else 7):
        raise ValueError(f"{fname}: wrong particle header or coordinate mode")
    record = struct.Struct("=fffi4f" if logical else "=7f")
    with open(fname, 'rb') as f:
        f.seek(64)
        raw = f.read()
    if len(raw) != hdr['var_mask'] * record.size:
        raise ValueError(f"{fname}: particle count does not match payload")
    for row in record.iter_unpack(raw):
        yield row[:3], row[3] if logical else None, row[-4:-1], row[-1]


def rank_grid(rank, ranks):
    """The fixed 4x4x4 local fixture; rank order is x fastest."""
    if ranks not in (1, 4) or not 0 <= rank < ranks:
        raise ValueError(f"Unknown writer fixture rank: {rank}/{ranks}")
    origin = (0.0, 0.0, 0.0) if ranks == 1 else (rank % 2, rank // 2, 0.0)
    spacing = (0.25, 0.25, 0.25 if ranks == 1 else 0.5)
    return (4, 4, 4), origin, spacing


def logical_position(offsets, voxel, grid):
    dims, origin, spacing = grid
    nx, ny, nz = dims
    stride_x, stride_xy = nx + 2, (nx + 2) * (ny + 2)
    iz, rem = divmod(int(voxel), stride_xy)
    iy, ix = divmod(rem, stride_x)
    cell = ix, iy, iz
    if any(not 1 <= i <= n for i, n in zip(cell, dims)):
        raise ValueError(f"Particle voxel {voxel} is not an interior cell: {cell}")
    if any(not -1 <= d <= 1 for d in offsets):
        raise ValueError(f"Invalid particle cell offset {offsets}")
    return tuple(o + (i - 0.5 + 0.5 * d) * h
                 for o, i, d, h in zip(origin, cell, offsets, spacing))


def verify_particle_records(records, ranks, *, multipliers, rank=None):
    """Compare complete records against independent, cell-keyed deck values."""
    if len(multipliers) != 3:
        raise ValueError("Expected three momentum multipliers")
    _, _, spacing = rank_grid(0, ranks)
    nx, ny, nz = (4, 4, 4) if ranks == 1 else (8, 8, 4)
    start = (0, 0, 0) if rank is None else tuple(
        round(o / h) for o, h in zip(rank_grid(rank, ranks)[1], spacing))
    shape = (nx, ny, nz) if rank is None else rank_grid(rank, ranks)[0]
    expected_cells = set(product(*(range(lo + 1, lo + count + 1)
                                   for lo, count in zip(start, shape))))
    seen = set()
    for position, momentum, weight in records:
        if len(position) != 3 or len(momentum) != 3:
            raise ValueError("Particle position and momentum must have three components")
        if not all(math.isfinite(x) for x in position):
            raise ValueError(f"Nonfinite particle position {position}")
        cell = tuple(round(x / h + 0.5) for x, h in zip(position, spacing))
        if cell not in expected_cells or cell in seen or any(
            not math.isclose(x, (i - 0.5) * h, rel_tol=0, abs_tol=1e-6)
            for x, i, h in zip(position, cell, spacing)
        ):
            raise ValueError(f"Unexpected or duplicate particle at {position}, cell {cell}")
        seen.add(cell)
        x, y, z = cell
        u = (z * ny * nx + y * nx + x) * 1e-9
        for component, actual, factor in zip(('ux', 'uy', 'uz'), momentum, multipliers):
            expected = u * factor
            # Allow float32 storage rounding, but not the smallest 1e-9 gap between cells.
            if not math.isclose(actual, expected, rel_tol=5e-7, abs_tol=1e-15):
                raise ValueError(f"Cell {cell}: {component} expected {expected:.9g}, got {actual:.9g}")
        if weight != 1.0:
            raise ValueError(f"Cell {cell}: expected unit weight, got {weight}")
    if seen != expected_cells:
        raise ValueError(f"Missing {len(expected_cells - seen)} particles; first cell {min(expected_cells - seen)}")


# =============================================================================
# TEST FRAMEWORK HELPERS
# =============================================================================

class TestSuite:
    """Simple test suite manager"""
    def __init__(self, name):
        self.name = name
        self.passed = 0
        self.failed = 0
        
    def run_test(self, test_name, test_func):
        """Run a test function and track result"""
        try:
            print(f"\n  [TEST] {test_name}...")
            test_func()
            log_pass(test_name)
            self.passed += 1
            return True
        except Exception as e:
            log_fail(f"{test_name}: {str(e)}")
            self.failed += 1
            return False
            
    def summary(self):
        """Print test summary"""
        total = self.passed + self.failed
        print(f"\n{'='*70}")
        print(f"Test Suite: {self.name}")
        print(f"  Passed: {self.passed}/{total}")
        print(f"  Failed: {self.failed}/{total}")
        
        if self.failed == 0:
            print(f"\n\033[92m✓ ALL {self.passed} TESTS PASSED\033[0m")
            return 0
        else:
            print(f"\n\033[91m✗ {self.failed} TEST(S) FAILED\033[0m")
            return 1
