import unittest
from attribute_overlap_speakers import choose_neighbors

class TestOverlapNeighbors(unittest.TestCase):
    def test_two_distinct(self):
        p=[('s',0,2,'SPK01'),('s',4,6,'SPK02')]
        d=choose_neighbors(p,[(2,4)],3)[0]
        self.assertEqual(d['speakers'],['SPK01','SPK02'])
    def test_same_speaker(self):
        p=[('s',0,2,'SPK01'),('s',4,6,'SPK01')]
        self.assertEqual(choose_neighbors(p,[(2,4)],3)[0]['count'],1)
    def test_no_neighbors(self):
        p=[('s',0,1,'SPK01')]
        self.assertEqual(choose_neighbors(p,[(10,12)],3)[0]['count'],0)
    def test_one_neighbor(self):
        p=[('s',0,1,'SPK01')]
        self.assertEqual(choose_neighbors(p,[(1,2)],3)[0]['speakers'],['SPK01'])
    def test_refuse_overlap(self):
        p=[('s',0,3,'SPK01')]
        with self.assertRaises(ValueError):
            choose_neighbors(p,[(2,4)],3)
    def test_max_gap(self):
        p=[('s',0,1,'SPK01')]
        self.assertEqual(choose_neighbors(p,[(4.1,5)],3)[0]['count'],0)

if __name__=='__main__':
    unittest.main()
