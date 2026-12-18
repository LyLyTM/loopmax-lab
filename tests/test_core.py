import math
import unittest

from loopmax_lab.core import (
    Config, adaptive_speedup, alpha_depth, best_config, draft_cost,
    expected_accepted, expected_tokens, invert_alpha, invert_round_cost,
    kv_bytes, mixture_speedup, position_alphas, round_cost,
    separate_draft_speedup, simulate_rounds, speedup, verify_cost,
)


class TestAlphaDepth(unittest.TestCase):
    def test_monotonic_and_saturating(self):
        vals = [alpha_depth(d) for d in range(0, 13)]
        self.assertTrue(all(b >= a for a, b in zip(vals, vals[1:])))
        self.assertLess(vals[-1] - vals[-2], vals[1] - vals[0])

    def test_full_depth_near_alpha_max(self):
        self.assertAlmostEqual(alpha_depth(50), 0.98, places=6)

    def test_slower_saturation_lower_alpha(self):
        self.assertLess(alpha_depth(3, tau=6.0), alpha_depth(3, tau=0.5))


class TestExpectedTokens(unittest.TestCase):
    def test_geometric_closed_form(self):
        a, n = 0.9, 16
        self.assertAlmostEqual(expected_tokens([a] * n),
                               (1 - a ** (n + 1)) / (1 - a), places=9)

    def test_accepted_is_tokens_minus_one(self):
        alphas = position_alphas(Config())
        self.assertAlmostEqual(expected_accepted(alphas),
                               expected_tokens(alphas) - 1)

    def test_monte_carlo_matches_analytic(self):
        alphas = position_alphas(Config())
        self.assertAlmostEqual(simulate_rounds(alphas, 20000, seed=1),
                               expected_tokens(alphas), delta=0.15)

    def test_perfect_alpha_accepts_all_plus_bonus(self):
        self.assertEqual(expected_tokens([1.0] * 10), 11.0)

    def test_zero_alpha_only_bonus(self):
        self.assertEqual(expected_tokens([0.0] * 10), 1.0)


class TestSegmentation(unittest.TestCase):
    def test_reset_helps_under_decay(self):
        single = expected_accepted(position_alphas(Config(block=32, blocks=1)))
        segmented = expected_accepted(position_alphas(Config(block=8, blocks=4)))
        self.assertGreater(segmented, single)

    def test_no_decay_no_segmentation_gain(self):
        a = expected_accepted(position_alphas(
            Config(block=32, blocks=1, decay=1.0)))
        b = expected_accepted(position_alphas(
            Config(block=8, blocks=4, decay=1.0)))
        self.assertAlmostEqual(a, b, places=9)

    def test_multiblock_only_pays_at_very_high_alpha(self):
        for a0, k2_wins in [(0.90, False), (0.95, False), (0.99, True)]:
            sp = [expected_tokens(position_alphas(Config(blocks=k), a0))
                  * 8 / round_cost(Config(blocks=k)) for k in (1, 2)]
            self.assertEqual(sp[1] > sp[0], k2_wins, f"alpha0={a0}")


class TestCostsAndSpeedup(unittest.TestCase):
    def test_parallel_draft_cheaper_than_ar(self):
        cfg = Config(block=16, blocks=1)
        self.assertLess(draft_cost(cfg, "parallel"), draft_cost(cfg, "ar"))

    def test_verify_grows_with_proposals_and_context(self):
        self.assertGreater(verify_cost(Config(block=32)),
                           verify_cost(Config(block=8)))
        self.assertGreater(verify_cost(Config(), context=65536,
                                       attn_per_token=1e-5),
                           verify_cost(Config()))

    def test_interior_optimal_depth(self):
        cfg, _ = best_config(Config())
        self.assertGreater(cfg.depth, 1)
        self.assertLess(cfg.depth, cfg.loops)

    def test_more_loops_more_headroom(self):
        _, sp8 = best_config(Config(loops=8))
        _, sp16 = best_config(Config(loops=16), depths=range(1, 17))
        self.assertGreater(sp16, sp8)

    def test_slow_saturation_kills_shallow_draft(self):
        _, fast = best_config(Config(tau=0.5))
        cfg_slow, slow = best_config(Config(tau=6.0))
        self.assertGreater(fast, slow)
        self.assertGreaterEqual(cfg_slow.depth, 6)

    def test_long_context_shrinks_optimal_block(self):
        sp = {b: speedup(Config(block=b), context=262144,
                         attn_per_token=1e-5) for b in (8, 16, 32)}
        self.assertEqual(max(sp, key=sp.get), 8)

    def test_separate_draft_baseline_below_loopmax_default(self):
        self.assertLess(separate_draft_speedup(), speedup(Config()))


class TestMixtureAdaptive(unittest.TestCase):
    def test_hard_segments_drag_speedup(self):
        self.assertLess(mixture_speedup(Config(), hard_frac=0.5),
                        mixture_speedup(Config(), hard_frac=0.0))

    def test_oracle_adaptive_beats_fixed_and_noisy(self):
        fixed = mixture_speedup(Config())
        oracle = adaptive_speedup(Config(), signal_acc=1.0)
        noisy = adaptive_speedup(Config(), signal_acc=0.6)
        self.assertGreater(oracle, fixed)
        self.assertGreater(oracle, noisy)


class TestKvAndInversion(unittest.TestCase):
    def test_final_loop_only_saves_loops_factor(self):
        all_loops = kv_bytes(131072, loops=8, store_all_loops=True)
        final = kv_bytes(131072, loops=8, store_all_loops=False)
        self.assertEqual(all_loops, 8 * final)

    def test_invert_alpha_roundtrip(self):
        a = invert_alpha(9.45, block=16)
        self.assertAlmostEqual(expected_accepted([a] * 16), 9.45, places=6)

    def test_invert_alpha_infeasible_beyond_block(self):
        self.assertIsNone(invert_alpha(16.5, block=16))
        self.assertAlmostEqual(invert_alpha(16.0, block=16), 1.0, places=6)

    def test_paper_numbers_imply_alpha_and_round_cost(self):
        # Acceptance >16 cần block >16 và alpha ~0,95; speedup 9,9x với
        # 17 token/vòng hàm ý vòng tốn ~1,72 token AR.
        self.assertGreater(invert_alpha(16, block=32), 0.95)
        self.assertAlmostEqual(invert_round_cost(9.9, 17), 1.717, places=3)
        self.assertTrue(math.isfinite(invert_round_cost(9.9 / 1.9, 16 / 2.8 + 1)))


if __name__ == "__main__":
    unittest.main()
