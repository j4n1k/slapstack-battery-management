"""Regression tests for layout loading and charging-station generation.

Verifies that get_layout() is independent of UTF-8 BOM presence and that
gen_charging_stations_left() produces the correct layout shape and CS count.
"""
import os
import tempfile
from unittest import TestCase

import numpy as np
import pandas as pd

from slapstack.interface_templates import UseCasePartition


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_UC_DIR = os.path.join(
    _REPO_ROOT, "1_environment", "slapstack", "slapstack", "use_cases")


class TestLayoutLoading(TestCase):
    """Tests that get_layout() produces correct shapes regardless of BOM."""

    def test_crossstacks_shape(self):
        layout = UseCasePartition.get_layout(
            os.path.join(_UC_DIR, "crossstacks", "1_layout.csv"))
        self.assertEqual(layout.shape, (89, 62))

    def test_crossstacks_bm_shape(self):
        layout = UseCasePartition.get_layout(
            os.path.join(_UC_DIR, "crossstacks_bm", "1_layout.csv"))
        self.assertEqual(layout.shape, (90, 62))

    def test_crossstacks_bm_has_four_cs(self):
        layout = UseCasePartition.get_layout(
            os.path.join(_UC_DIR, "crossstacks_bm", "1_layout.csv"))
        n_cs = len(np.argwhere(layout == -6))
        self.assertEqual(n_cs, 4)

    def test_crossstacks_cs_count(self):
        layout = UseCasePartition.get_layout(
            os.path.join(_UC_DIR, "crossstacks", "1_layout.csv"))
        n_cs = len(np.argwhere(layout == -6))
        self.assertEqual(n_cs, 1)

    def test_wepastacks_shape(self):
        layout = UseCasePartition.get_layout(
            os.path.join(_UC_DIR, "wepastacks", "1_layout.csv"))
        self.assertEqual(layout.shape, (74, 125))

    def test_wepastacks_bm_shape(self):
        layout = UseCasePartition.get_layout(
            os.path.join(_UC_DIR, "wepastacks_bm", "1_layout.csv"))
        self.assertEqual(layout.shape, (78, 125))

    def test_wepastacks_bm_has_three_cs(self):
        layout = UseCasePartition.get_layout(
            os.path.join(_UC_DIR, "wepastacks_bm", "1_layout.csv"))
        n_cs = len(np.argwhere(layout == -6))
        self.assertEqual(n_cs, 3)

    def test_minislap_shape(self):
        layout = UseCasePartition.get_layout(
            os.path.join(_UC_DIR, "minislap", "1_layout.csv"))
        self.assertEqual(layout.shape, (19, 18))

    def test_bom_independence(self):
        """Layout with and without BOM must produce the same result."""
        import shutil
        cs_path = os.path.join(_UC_DIR, "crossstacks", "1_layout.csv")
        with open(cs_path, "rb") as f:
            original = f.read()
        has_bom = original[:3] == b"\xef\xbb\xbf"
        if has_bom:
            no_bom = original[3:]
        else:
            no_bom = b"\xef\xbb\xbf" + original
        with tempfile.NamedTemporaryFile(
                suffix=".csv", delete=False, mode="wb") as tmp:
            tmp.write(no_bom)
            tmp_path = tmp.name
        try:
            layout_a = UseCasePartition.get_layout(cs_path)
            layout_b = UseCasePartition.get_layout(tmp_path)
            np.testing.assert_array_equal(layout_a, layout_b)
        finally:
            os.unlink(tmp_path)


class TestLayoutDataIntegrity(TestCase):
    """Tests that crossstacks_bm preserves crossstacks orders and fill data."""

    def test_orders_identical(self):
        import hashlib
        for fname in ['2_orders.json', '3_initial_fill_lvl.json']:
            cs_path = os.path.join(_UC_DIR, "crossstacks", fname)
            bm_path = os.path.join(_UC_DIR, "crossstacks_bm", fname)
            with open(cs_path, 'rb') as f:
                cs_hash = hashlib.md5(f.read()).hexdigest()
            with open(bm_path, 'rb') as f:
                bm_hash = hashlib.md5(f.read()).hexdigest()
            self.assertEqual(cs_hash, bm_hash,
                             f"{fname} differs between crossstacks and crossstacks_bm")

    def test_crossstacks_layout_values_stable(self):
        """Verify specific cell values that must be stable across the fix."""
        layout = UseCasePartition.get_layout(
            os.path.join(_UC_DIR, "crossstacks", "1_layout.csv"))
        self.assertEqual(layout[0, 0], -1)
        self.assertEqual(layout[0, 31], -6)
        self.assertEqual(layout[1, 0], -1)
        self.assertEqual(layout[-1, -1], -1)

    def test_crossstacks_bm_cs_coordinates(self):
        """Verify CS at intended left-side positions."""
        layout = UseCasePartition.get_layout(
            os.path.join(_UC_DIR, "crossstacks_bm", "1_layout.csv"))
        cs = sorted(np.argwhere(layout == -6).tolist())
        expected = [[0, 31], [1, 15], [1, 31], [1, 46]]
        self.assertEqual(cs, expected)

    def test_wepastacks_bm_cs_coordinates(self):
        layout = UseCasePartition.get_layout(
            os.path.join(_UC_DIR, "wepastacks_bm", "1_layout.csv"))
        cs = sorted(np.argwhere(layout == -6).tolist())
        expected = [[1, 31], [1, 63], [1, 94]]
        self.assertEqual(cs, expected)


class TestChargingStationGeneration(TestCase):
    """Tests that gen_charging_stations_left produces correct layout."""

    def test_crossstacks_bm_generation(self):
        from experiments.slap_comparison.experiment_commons import (
            gen_charging_stations_left, count_charging_stations)
        cs_path = os.path.join(_UC_DIR, "crossstacks", "1_layout.csv")
        layout_base = pd.read_csv(cs_path, header=None, delimiter=",")
        n_cs_existing = count_charging_stations(layout_base)
        n_cs_to_add = 4 - n_cs_existing
        layout_new = gen_charging_stations_left(layout_base, n_cs_to_add)
        self.assertEqual(layout_new.shape, (62, 90))
        self.assertEqual(count_charging_stations(layout_new), 4)

    def test_crossstacks_bm_generation_idempotent(self):
        """Saving and reloading crossstacks_bm produces the same layout."""
        from experiments.slap_comparison.experiment_commons import (
            gen_charging_stations_left, count_charging_stations)
        import tempfile
        cs_path = os.path.join(_UC_DIR, "crossstacks", "1_layout.csv")
        layout_base = pd.read_csv(cs_path, header=None, delimiter=",")
        n_cs_existing = count_charging_stations(layout_base)
        n_cs_to_add = 4 - n_cs_existing
        layout_first = gen_charging_stations_left(layout_base, n_cs_to_add)
        with tempfile.NamedTemporaryFile(
                suffix=".csv", delete=False, mode="w") as tmp:
            layout_first.to_csv(tmp.name, header=None, index=False)
            tmp_path = tmp.name
        try:
            layout_reloaded = pd.read_csv(tmp_path, header=None, delimiter=",")
            np.testing.assert_array_equal(
                layout_first.to_numpy(), layout_reloaded.to_numpy())
            self.assertEqual(count_charging_stations(layout_reloaded), 4)
        finally:
            os.unlink(tmp_path)


class TestRoutingCacheInvalidation(TestCase):
    """Tests that delete_prec_dima removes caches recursively and selectively."""

    def test_delete_prec_dima_recursive(self):
        from experiments.slap_comparison.experiment_commons import delete_prec_dima
        dummy_name = "distance_matrix__test_dummy_.npy"
        sub = os.path.join(_REPO_ROOT, "tests")
        path = os.path.join(sub, dummy_name)
        np.save(path, np.zeros((2, 2)))
        self.assertTrue(os.path.exists(path))
        delete_prec_dima(_REPO_ROOT, "_test_dummy_")
        self.assertFalse(os.path.exists(path))

    def test_delete_prec_dima_selective(self):
        """Invalidating crossstacks_bm caches does not touch crossstacks caches."""
        from experiments.slap_comparison.experiment_commons import delete_prec_dima
        cs_cache = os.path.join(_REPO_ROOT, "distance_matrix__test_cs_keep_.npy")
        bm_cache = os.path.join(_REPO_ROOT, "distance_matrix__test_bm_del_.npy")
        np.save(cs_cache, np.zeros((2, 2)))
        np.save(bm_cache, np.zeros((2, 2)))
        try:
            delete_prec_dima(_REPO_ROOT, "_test_bm_del_")
            self.assertFalse(os.path.exists(bm_cache))
            self.assertTrue(os.path.exists(cs_cache))
        finally:
            for p in [cs_cache, bm_cache]:
                if os.path.exists(p):
                    os.remove(p)
