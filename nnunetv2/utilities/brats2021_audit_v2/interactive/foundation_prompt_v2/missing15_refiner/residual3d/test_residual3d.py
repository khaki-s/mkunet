"""Regressions for the 3D residual refiner: prior projection, model wiring, policy, selection."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import data3d as D
from .model3d import build_model, regions_from_softmax_t
from .policy3d import Policy, Rule, Window, head_candidates
from .select3d import nested
from .sam_branch import Adapter2D, assemble_context, select_planes
from .writeback import mask_acceptance, refined_volume


class PriorTests(unittest.TestCase):
    def test_nested_projection_is_legal_and_matches_regions(self):
        prob = np.array([0.8, 0.9, 0.2]).reshape(3, 1, 1, 1).astype(np.float32)
        q4 = D.nested_projection(prob)
        np.testing.assert_allclose(q4.sum(0), 1.0, atol=1e-6)
        region = D.regions_from_softmax(q4)
        # ET<=TC<=WT and r equals the clamped nested prior.
        self.assertLessEqual(region[2, 0, 0, 0], region[1, 0, 0, 0] + 1e-6)
        self.assertLessEqual(region[1, 0, 0, 0], region[0, 0, 0, 0] + 1e-6)
        np.testing.assert_allclose(region[0, 0, 0, 0], 0.8, atol=1e-6)

    def test_zero_residual_reproduces_baseline(self):
        prob = np.random.default_rng(0).uniform(0, 1, (3, 32, 32, 32)).astype(np.float32)
        prior = torch.from_numpy(D.prior_logits(prob))[None]
        model = build_model().eval()
        features = torch.zeros((1, D.assemble_input(
            np.zeros((4, 32, 32, 32), np.float32), prob, np.zeros((32, 32, 32), np.int64), [1, 1, 1, 1]
        ).shape[0], 32, 32, 32))
        with torch.no_grad():
            logits = model(features, prior)
        region = regions_from_softmax_t(torch.softmax(logits, 1))[0].numpy()
        # Zero residual reproduces the baseline up to the documented 1e-3 prior clamp.
        np.testing.assert_allclose(region, D.nested_projection_region(prob), atol=5e-3)


class PolicyTests(unittest.TestCase):
    def test_delete_and_add_preserve_inactive_regions(self):
        base = np.array([[[0, 1, 2, 3]]], dtype=np.uint8)
        roi = np.array([[[False, True, True, True]]])
        prior = np.full((3, *base.shape), 0.5, np.float32)
        scores = np.zeros((3, *base.shape), np.float32)
        window = Window.from_window(base, roi, prior, {"R": scores})
        tc = Rule(1, "delete", 0.5, arm="R")
        et = Rule(2, "delete", 0.5, arm="R", joint=True)
        cases = [((tc,), [[[0, 1, 1, 3]]]), ((tc, et), [[[0, 1, 1, 1]]]), ((), base)]
        for rules, expected in cases:
            with self.subTest(rules=rules):
                edited = window.apply(Policy.compose(rules))
                np.testing.assert_array_equal(window.scatter(base, roi, edited), expected)

    def test_candidate_arms_are_restricted(self):
        options = head_candidates(2, ("P", "R"))
        self.assertIsNone(options[0])
        self.assertEqual({rule.arm for rule in options[1:]}, {"P", "R"})


class SelectionTests(unittest.TestCase):
    def test_only_positive_region_activates(self):
        options = {0: [None], 1: [None], 2: head_candidates(2, ("P", "R"))}
        values = {h: np.zeros((80, len(rules))) for h, rules in options.items()}

        def evaluate(index, policy):
            return np.array([values[h][index, options[h].index(next(r for r in policy.rules if r.head == h))]
                             if h in policy.heads else 0.0 for h in range(3)])

        self.assertEqual(nested(values, options, ("P", "R"), evaluate)[1], Policy())
        values[2][:, 1] = 0.3
        stats, final, gains, choices = nested(values, options, ("P", "R"), evaluate)
        self.assertEqual(final, Policy.compose([options[2][1]]))
        self.assertTrue(stats[2]["pass"])
        self.assertFalse(stats[0]["pass"])
        np.testing.assert_allclose(gains[:, 2], 0.3)
        self.assertEqual(sorted(i for f in choices for i in f["heldout_indices"]), list(range(80)))


class WritebackTests(unittest.TestCase):
    def test_edits_preserve_official_disagreements_and_voxels_outside_roi(self):
        official = np.array([[[2, 3, 2, 2, 0]]], dtype=np.uint8)
        exported = np.array([[[2, 2, 2, 2, 0]]], dtype=np.uint8)
        prior = np.zeros((3, 1, 1, 3), dtype=np.float32)
        prior[0] = 1.0
        scores = np.zeros_like(prior)
        entry = {"box": ((0, 1), (0, 1), (0, 3))}
        policy = Policy.compose([Rule(1, "delete", 0.5, arm="R")])
        roi = np.array([[[True, True, False]]])
        with patch(refined_volume.__module__ + ".load_arms", return_value=(prior, {"R": scores})):
            final, changed = refined_volume(official, exported, entry, None, policy, roi)
        np.testing.assert_array_equal(final, [[[1, 3, 2, 2, 0]]])
        self.assertEqual(changed, 1)

    def test_each_combination_has_its_own_wt_tc_et_average_and_target(self):
        patients = ["case1", "case2"]
        rows = []
        for patient in patients:
            for code in range(1, 16):
                for region in ("WT", "TC", "ET", "ED", "NCR"):
                    gain = 5.0 if region in ("ED", "NCR") else 0.05
                    if code == 15 and region == "ET":
                        gain = -0.005
                    rows.append({"case_id": patient, "mask_code": code, "region": region, "gain_pp": gain})
        result = mask_acceptance(rows, patients)
        self.assertEqual(result["target_mean_gain_pp"], 0.05)
        self.assertEqual(result["passed_count"], 14)
        self.assertFalse(result["all_passed"])
        self.assertTrue(result["per_mask"][0]["passes_target"])
        self.assertAlmostEqual(result["per_mask"][-1]["mean_gain_pp"], (0.05 + 0.05 - 0.005) / 3)


class SamBranchTests(unittest.TestCase):
    def test_context_has_25_channels(self):
        shape = (8, 8, 5)
        region = np.random.default_rng(1).uniform(0, 1, (3, *shape)).astype(np.float32)
        prior = region.copy()
        prob = region.copy()
        base = np.zeros(shape, np.int64)
        mri = np.zeros((4, *shape), np.float32)
        context = assemble_context(np.zeros((8, 8), np.float32), 0, 2, region, prior, prob,
                                   base, mri, [1, 1, 0, 0], enable_sam=True)
        self.assertEqual(context.shape, (25, 8, 8))

    def test_adapter_is_zero_initialised(self):
        adapter = Adapter2D().eval()
        with torch.no_grad():
            out = adapter(torch.randn(1, 25, 16, 16))
        np.testing.assert_allclose(out.numpy(), 0.0, atol=1e-6)

    def test_select_planes_respects_gap(self):
        region = np.zeros((3, 4, 4, 10), np.float32)
        prior = np.zeros_like(region)
        region[0, :, :, 3] = 0.5
        region[0, :, :, 4] = 0.5
        region[0, :, :, 8] = 0.5
        roi = np.ones((4, 4, 10), bool)
        planes = select_planes(region, prior, roi, k=2, min_gap=2)
        self.assertTrue(all(abs(a - b) >= 2 for a in planes for b in planes if a != b))


if __name__ == "__main__":
    unittest.main()
