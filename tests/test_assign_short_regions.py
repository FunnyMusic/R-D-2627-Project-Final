import csv
import tempfile
import unittest
from pathlib import Path
import numpy as np
from assign_short_speech_windows import reconstruct

class AssignmentTests(unittest.TestCase):
    def case(self, hybrid, embedded, labels):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        p=Path(self.tmp.name)
        def save(path,rows,cols):
            with path.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
        def h(a,b,parent,eligible=False,state=1):
            return dict(recording='s_D1',start_sec=a,end_sec=b,state=state,parent_region_id=parent,embedding_eligible=str(eligible).lower())
        save(p/'hybrid.csv',[h(*r) for r in hybrid],['recording','start_sec','end_sec','state','parent_region_id','embedding_eligible'])
        save(p/'windows.csv',[dict(embedding_index=i,recording='s_D1',start_sec=a,end_sec=b,state=1) for i,(a,b) in enumerate(embedded)],['embedding_index','recording','start_sec','end_sec','state'])
        np.save(p/'labels.npy',np.array(labels,dtype=int))
        return reconstruct(p/'hybrid.csv',p/'windows.csv',p/'labels.npy')
    def test_trailing_remainder(self):
        _,rows,segments=self.case([(0,2,'p',True),(2,2.3,'p',False)],[(0,2)],[2])
        self.assertEqual(segments,[(0.,2.3,2)])
        self.assertEqual(rows[1]['origin'],'same_parent_neighbor')
    def test_isolated_short_not_assigned(self):
        _,rows,segments=self.case([(0,.3,'p',False),(1,2,'q',True)],[(1,2)],[1])
        self.assertEqual(len(segments),1)
        self.assertEqual(rows[0]['origin'],'short_unassigned')
    def test_overlap_not_assigned(self):
        _,rows,segments=self.case([(0,1,'p',True),(1,2,'overlap',False,2),(2,2.2,'q',False)],[(0,1)],[0])
        self.assertEqual(len(segments),1)
        self.assertIsNone(rows[1]['label'])
        self.assertIsNone(rows[2]['label'])
    def test_no_cross_parent_assignment(self):
        _,rows,_=self.case([(0,1,'p',True),(1,1.2,'q',False)],[(0,1)],[0])
        self.assertEqual(rows[1]['origin'],'short_unassigned')
    def test_two_anchors_chooses_longer(self):
        _,rows,segments=self.case([(0,1,'p',True),(1,1.2,'p',False),(1.2,3.2,'p',True)],[(0,1),(1.2,3.2)],[0,1])
        self.assertEqual(rows[1]['label'],1)
    def test_missing_embedding_rejected(self):
        with self.assertRaisesRegex(ValueError,'Eligible window'):
            self.case([(0,1,'p',True),(1,2,'p',True)],[(0,1)],[0])
if __name__=='__main__': unittest.main()
