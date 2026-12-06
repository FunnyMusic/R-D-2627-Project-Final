import unittest
from prepare_hybrid_windows import make_hybrid_rows


def row(start, end, state=1):
    return dict(recording='test_D1', source_csv='test.csv', start_sec=f'{start:.6f}',
                end_sec=f'{end:.6f}', state=str(state), duration_sec=f'{end-start:.6f}')


class HybridTests(unittest.TestCase):
    def test_exact_short(self):
        got = make_hybrid_rows([row(3.5, 4.2)])
        self.assertEqual([(x['start_sec'], x['end_sec']) for x in got],
                         [('3.500000', '4.200000')])
        self.assertEqual(got[0]['embedding_eligible'], 'true')

    def test_long_region_and_remainder(self):
        got = make_hybrid_rows([row(10, 15.4)])
        self.assertEqual([(x['start_sec'], x['end_sec']) for x in got],
                         [('10.000000', '12.000000'), ('12.000000', '14.000000'),
                          ('14.000000', '15.400000')])
        self.assertEqual(len({x['parent_region_id'] for x in got}), 1)

    def test_short_remainder_retained(self):
        got = make_hybrid_rows([row(0, 4.1)])
        self.assertEqual(got[-1]['duration_sec'], '0.100000')
        self.assertEqual(got[-1]['embedding_eligible'], 'false')
        self.assertEqual(got[-1]['review_flag'], 'short_single')

    def test_overlap_deferred(self):
        got = make_hybrid_rows([row(2, 5, 2)])
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0]['window_strategy'], 'defer_overlap')
        self.assertEqual(got[0]['embedding_eligible'], 'false')

    def test_no_gap_or_overlap(self):
        got = make_hybrid_rows([row(0.43, 8.16)])
        self.assertEqual(got[0]['start_sec'], '0.430000')
        self.assertEqual(got[-1]['end_sec'], '8.160000')
        for left, right in zip(got, got[1:]):
            self.assertEqual(left['end_sec'], right['start_sec'])
        self.assertTrue(all(float(r['duration_sec']) <= 2 for r in got))


if __name__ == '__main__':
    unittest.main()
