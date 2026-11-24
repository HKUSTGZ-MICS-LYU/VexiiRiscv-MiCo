import tempfile
import unittest
from pathlib import Path
import sys

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import validate_llama_decode_int8on_sweep as validator


class PackedInt8SweepReportTests(unittest.TestCase):
    def test_paper_chart_is_the_six_expected_points(self):
        _, _, values = validator.paper_curve()
        self.assertEqual(values, (47.5776, 40.6454, 42.0337, 36.5297, 37.6519, 33.1733))

    def test_run_contract_explicitly_enables_packed_fixture_verification(self):
        args = validator.expected_args(Path('/tmp/unique-packed-run'))
        self.assertEqual(args['bncfu_int8_matmul'], 1)
        self.assertTrue(args['verify_q8_fixtures'])
        self.assertEqual(args['bncfu_packed_vlen'], 256)
        self.assertEqual(args['bncfu_packed_qtype'], '1.5b')
        self.assertEqual(args['kv_group_size'], 32)
        self.assertEqual(args['decode_steps'], 1)

    def test_flag_pair_comparison_preserves_position_and_signed_delta(self):
        off = [dict(attention_position=x, length=n, case=c,
                    decode_group32_tokens_per_second=50.0,
                    profile_sink=-80.1)
               for x, n, c in zip(validator.POSITIONS, (64,64,128,128,192,192),
                                  ('best','worst','best','worst','best','worst'))]
        on = [dict(attention_position=x, length=n, case=c,
                   paper_decode_group32_tokens_per_second=40.0,
                   decode_group32_tokens_per_second=45.0,
                   delta_vs_paper_percent=12.5, profile_sink=-80.0,
                   raw_decode_cycles=1, kv_quant_cycles_per_token=1, group32_cycles=1,
                   log_sha256='a'*64, elf_sha256='b'*64)
              for x, n, c in zip(validator.POSITIONS, (64,64,128,128,192,192),
                                 ('best','worst','best','worst','best','worst'))]
        rows = validator.compare_rows(off, on)
        self.assertEqual([row['position'] for row in rows], list(validator.POSITIONS))
        self.assertAlmostEqual(rows[0]['on_vs_off_delta_percent'], -10.0)
        self.assertEqual(rows[0]['on_vs_paper_delta_percent'], 12.5)

    def test_missing_run_fails_without_creating_report(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / 'report.md'
            rc = validator.main([str(Path(temp) / 'missing-on'), str(Path(temp) / 'missing-off'),
                                 '--report-out', str(out)])
            self.assertEqual(rc, 1)
            self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
