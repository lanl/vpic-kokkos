#!/usr/bin/env python3
"""
Binary I/O Verification with Automatic Cleanup
"""

import sys
import math
import os
import argparse
import shutil

# Add common utilities to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'common'))
from verify_utils import (
    TestSuite, logical_position, rank_grid, read_binary_fields,
    read_binary_header, read_binary_particles, verify_particle_records,
)

# =============================================================================
# CONFIGURATION
# =============================================================================
NX, NY, NZ = 4, 4, 4

# =============================================================================
# CLEANUP
# =============================================================================
def cleanup_test_output():
    """Remove test output directories"""
    dirs_to_remove = ["field", "ehydro", "particle", "rundata"]
    for dirname in dirs_to_remove:
        if os.path.exists(dirname):
            try:
                shutil.rmtree(dirname)
                print(f"  [CLEANUP] Removed {dirname}/")
            except Exception as e:
                print(f"  [WARN] Could not remove {dirname}: {e}")

def verify_particle_file(rank, ranks, logical):
    mode = 'logical' if logical else 'physical'
    fname = f"particle/particles_{mode}.electron.0.{rank}"
    expected_grid = rank_grid(rank, ranks)
    hdr = read_binary_header(fname)
    if hdr is None:
        raise FileNotFoundError(fname)
    actual_grid = tuple(tuple(hdr[k] for k in keys) for keys in (
        ('nx', 'ny', 'nz'), ('x0', 'y0', 'z0'), ('dx', 'dy', 'dz')))
    if actual_grid != expected_grid:
        raise ValueError(f"{fname}: expected grid {expected_grid}, got {actual_grid}")
    records = ((logical_position(p, i, actual_grid) if logical else p, u, w)
               for p, i, u, w in read_binary_particles(fname, logical=logical))
    verify_particle_records(records, ranks, rank=rank,
                            multipliers=(1, 1, 1) if ranks == 1 else (1, 2, 3))


# =============================================================================
# SINGLE-RANK TESTS
# =============================================================================
def verify_single():
    """Verify single-rank binary output"""
    suite = TestSuite("Binary Single-Rank")
    
    # Test 1: Field Headers
    def test_field_headers():
        hdr = read_binary_header("field/T.0/fields_bin.0.0")
        if hdr is None:
            raise Exception("Field file not found")
        
        assert hdr['magic'] == 0xBEEF0002, "Invalid magic number"
        assert hdr['nx'] == NX and hdr['ny'] == NY and hdr['nz'] == NZ, "Wrong grid size"
        assert hdr['num_vars'] == 6, "Expected 6 field variables"
    
    suite.run_test("Field Headers", test_field_headers)
    
    # Test 2: Field Data Pattern
    def test_field_data():
        fields = read_binary_fields("field/T.0/fields_bin.0.0", 6)
        
        # Verify first interior cell (1,1,1) has index 43
        base = 1000.0 + (43 * 1.0e-8)
        expected_offsets = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        
        for i, offset in enumerate(expected_offsets):
            expected = base + offset
            actual = fields[i][0]
            diff = abs(actual - expected)
            if diff > 1e-4:
                raise Exception(f"Field component {i} mismatch: expected {expected}, got {actual}")
    
    suite.run_test("Field Data Pattern", test_field_data)
    
    for logical in (True, False):
        mode = 'logical' if logical else 'physical'
        suite.run_test(f"Particle associations ({mode})",
                       lambda: verify_particle_file(0, 1, logical))

    # Test 4: Hydro Headers
    def test_hydro_headers():
        hdr = read_binary_header("ehydro/T.0/hydro_bin.0.0")
        if hdr is None:
            raise Exception("Hydro file not found")
        # DIAGNOSTIC: Print actual vs expected
        print(f"  [DEBUG] Hydro num_vars: {hdr['num_vars']} (expected 4)")
        print(f"  [DEBUG] Hydro var_mask: {hdr['var_mask']}")
        print(f"  [DEBUG] Magic: {hex(hdr['magic'])} (expected 0xBEEF0002)")
        assert hdr['magic'] == 0xBEEF0002, "Invalid magic number"
        assert hdr['num_vars'] == 4, "Expected 4 hydro variables"
    
    suite.run_test("Hydro Headers", test_hydro_headers)
    
    # Test 5: Hydro Physics Recovery
    def test_hydro_physics():
        jx, _, _, rho = read_binary_fields("ehydro/T.0/hydro_bin.0.0", 4)
        if abs(rho[0]) <= 1e-15:
            raise ValueError("No charge density at the first interior cell")
        expected_ux = 43 * 1.0e-9
        actual_ux = jx[0] / rho[0]
        if abs(actual_ux - expected_ux) > 1e-6:
            raise ValueError(f"Hydro physics mismatch: expected {expected_ux}, got {actual_ux}")

    suite.run_test("Hydro Physics Recovery", test_hydro_physics)
    
    return suite.summary()

# =============================================================================
# 4-RANK TESTS
# =============================================================================
def verify_4rank():
    """Verify 4-rank binary output"""
    suite = TestSuite("Binary 4-Rank")
    
    NX_L, NY_L, NZ_L = 4, 4, 4
    NX_G, NY_G = 8, 8
    NUM_RANKS = 4
    
    # Test 1: All Files Exist
    def test_files_exist():
        for rank in range(NUM_RANKS):
            files = [
                f"field/T.0/fields_bin.0.{rank}",
                f"ehydro/T.0/hydro_bin.0.{rank}",
                f"particle/particles_logical.electron.0.{rank}",
                f"particle/particles_physical.electron.0.{rank}"
            ]
            for fname in files:
                if not os.path.exists(fname):
                    raise Exception(f"Missing file: {fname}")
    
    suite.run_test("All Rank Files Present", test_files_exist)
    
    # Test 2: Global Field Stitching
    def test_field_stitching():
        for rank in range(NUM_RANKS):
            fields = read_binary_fields(f"field/T.0/fields_bin.0.{rank}")
            ox, oy = (rank % 2) * NX_L, (rank // 2) * NY_L
            for iz in range(1, NZ_L + 1):
                for iy in range(1, NY_L + 1):
                    for ix in range(1, NX_L + 1):
                        index = ((iz - 1) * NY_L + iy - 1) * NX_L + ix - 1
                        expected = iz * NY_G * NX_G + (oy + iy) * NX_G + ox + ix + 0.1
                        actual = fields[0][index]
                        if not math.isclose(actual, expected, rel_tol=5e-8, abs_tol=1e-6):
                            raise ValueError(f"Rank {rank}, cell {(ix, iy, iz)}: Ex {actual} != {expected}")

    suite.run_test("Field layout across ranks", test_field_stitching)

    for logical in (True, False):
        mode = 'logical' if logical else 'physical'

        def test_particles():
            for rank in range(NUM_RANKS):
                verify_particle_file(rank, NUM_RANKS, logical)

        suite.run_test(f"Particle associations ({mode})", test_particles)

    return suite.summary()

# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify VPIC Binary I/O")
    parser.add_argument("--mode", choices=["single", "4rank"], required=True)
    parser.add_argument("--preserve-output", action="store_true",
                       help="Keep output files after successful verification")
    args = parser.parse_args()
    
    exit_code = 0
    try:
        if args.mode == "single":
            exit_code = verify_single()
        elif args.mode == "4rank":
            exit_code = verify_4rank()
    
    except Exception as e:
        print(f"\n\033[91m✗ VERIFICATION ERROR: {e}\033[0m")
        exit_code = 1
    
    finally:
        if exit_code == 0 and not args.preserve_output:
            print("\nCleaning up test output...")
            cleanup_test_output()
        elif exit_code != 0:
            print("\n[PRESERVED] Output files kept for debugging")
        elif args.preserve_output:
            print("\n[PRESERVED] Output kept (--preserve-output flag)")
    
    sys.exit(exit_code)