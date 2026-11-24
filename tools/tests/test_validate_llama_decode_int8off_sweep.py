import argparse
from pathlib import Path
import sys
import unittest

TOOLS=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(TOOLS))
import validate_llama_decode_int8off_sweep as audit

class RawSweepAuditTests(unittest.TestCase):
    def test_chart_values_are_read_from_decode_panel_in_position_order(self):
        path,text,values=audit.paper_curve()
        self.assertTrue(path.is_file())
        self.assertEqual(audit.POSITIONS,(32,63,96,127,160,191))
        self.assertEqual(values,(47.5776,40.6454,42.0337,36.5297,37.6519,33.1733))

    def test_run_contract_is_single_model_and_explicitly_int8_off(self):
        args=audit.expected_args(Path('/tmp/new-six-point-run'))
        self.assertEqual(args['models'], 'llama3m_w2a8')
        self.assertEqual(args['bncfu_int8_matmul'], 0)
        self.assertTrue(args['verify_q8_fixtures'])
        self.assertEqual(args['only_hardware'], ['bncfu_256_quant64'])
        self.assertEqual(args['variants'], 'kivi_bncfu')
        self.assertEqual(args['kv_group_size'],32)
        self.assertTrue(args['force_build'] and args['force_sim'] and args['keep_going'])

    def test_incomplete_sweep_does_not_create_report(self):
        import tempfile
        with tempfile.TemporaryDirectory(prefix='raw-q8-audit-') as tmp:
            root=Path(tmp)/'missing-run';report=Path(tmp)/'should-not-exist.md'
            self.assertEqual(audit.main([str(root),'--report-out',str(report)]),1)
            self.assertFalse(report.exists())

if __name__=='__main__':
    unittest.main()
