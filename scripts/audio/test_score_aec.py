import importlib.util
from pathlib import Path
import unittest
import numpy as np
spec = importlib.util.spec_from_file_location("score_aec", Path(__file__).with_name("score-aec.py"))
score_aec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score_aec)

class ScorerTests(unittest.TestCase):
    def test_delay_recovers_known_60ms_echo(self):
        reference = np.random.default_rng(4).normal(0, 0.1, 48000)
        raw = np.concatenate((np.zeros(2880), reference[:-2880])) * 0.6
        result = score_aec.correlation_delay(raw, reference)
        self.assertAlmostEqual(result["delayMs"], 60, places=1)
        self.assertGreater(result["correlation"], 0.99)

    def test_scores_echo_and_refuses_to_infer_voice_from_mixture(self):
        raw = np.random.default_rng(6).normal(0, 0.1, 96000)
        labels = {"segments": [{"start":0,"end":1,"kind":"echo_only"}, {"start":1,"end":2,"kind":"double_talk"}]}
        result = score_aec.score(raw, raw * 0.1, labels)
        self.assertAlmostEqual(result["segments"][0]["echoReductionDb"], 20)
        self.assertIsNone(result["segments"][1]["nearEnd"])

    def test_separates_near_end_gain_from_echo_reduction(self):
        rng = np.random.default_rng(7)
        near = rng.normal(0, 0.1, 48000)
        echo = rng.normal(0, 0.05, 48000)
        metrics = score_aec.near_metrics(near + echo, near * 0.5 + echo * 0.01, near)
        self.assertAlmostEqual(metrics["voiceLossDb"], 6.02, delta=0.1)
        self.assertGreater(metrics["snrChangeDb"], 30)

    def test_mismatched_clocks_fail(self):
        with self.assertRaises(ValueError):
            score_aec.score(np.ones(48000), np.ones(48001), {"segments":[]})

if __name__ == "__main__": unittest.main()
