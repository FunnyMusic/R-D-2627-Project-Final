import csv
import tempfile
import unittest
from pathlib import Path
from extract_window_embeddings import read_windows, wav_path


class TestWindowParsing(unittest.TestCase):
    def test_class1_threshold_and_bounds(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'windows.csv'
            with p.open('w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['recording', 'start_sec', 'end_sec', 'state'])
                w.writerow(['20260908-1_D1', 0, 0.49, 1])
                w.writerow(['20260908-1_D1', 1, 1.7, 1])
                w.writerow(['20260908-1_D1', 2, 4, 2])
            self.assertEqual(read_windows(p, 0.5), [('20260908-1_D1', 1.0, 1.7)])

    def test_invalid_interval_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'windows.csv'
            p.write_text('recording,start_sec,end_sec,state\n20260908-1_D1,2,1,1\n')
            with self.assertRaises(ValueError):
                read_windows(p, 0.5)

    def test_wav_resolver(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 'Train&Dev_v4-small' / '20260908-1' / 'D1.WAV'
            f.parent.mkdir(parents=True)
            f.touch()
            self.assertEqual(wav_path(Path(d), '20260908-1_D1'), f)


if __name__ == '__main__':
    unittest.main()
