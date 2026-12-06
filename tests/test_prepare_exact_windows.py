import csv
import tempfile
import unittest
from pathlib import Path
from prepare_exact_windows import build_rows

class ExactWindowsTests(unittest.TestCase):
    def test_exact_duration_and_short_flag(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'sample_regions.csv'
            with path.open('w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['start', 'end', 'state'])
                w.writerows([(2,3,1),(3,3.5,0),(3.5,4.2,1),(4.2,4.4,2),(4.4,4.6,1)])
            rows = build_rows(path, 0.5)
            self.assertEqual([x['duration_sec'] for x in rows], ['1.000000','0.700000','0.200000','0.200000'])
            self.assertEqual([x['state'] for x in rows], ['1','1','2','1'])
            self.assertEqual(rows[-1]['review_flag'], 'short_single')
            self.assertEqual(rows[-1]['embedding_eligible'], 'false')
    def test_reject_overlapping_states(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'bad.csv'
            path.write_text('start,end,state\n0,1,1\n0.9,2,2\n')
            with self.assertRaises(ValueError):
                build_rows(path,0.5)
if __name__ == '__main__':
    unittest.main()
