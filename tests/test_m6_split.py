import unittest
from scripts.m6_split import held_out,audit_split

class SplitTests(unittest.TestCase):
    def setUp(self):
        keys=[f'V00_{i:04d}' for i in range(200)]
        h=next(k for k in keys if held_out(k))
        a,b=[k for k in keys if not held_out(k)][:2]
        self.rows=[dict(speaker_pkey=x,listener_pkey=y,group=s) for x,y,s in
                   [(a,b,'train'),(h,b,'val'),(b,h,'val')]]
    def test_allowed_overlap(self):
        r=audit_split(self.rows,dict(train=1,val=2))
        self.assertEqual(r['listener_overlap'],1)
        self.assertEqual(r['held_out_listener_rows'],1)
    def test_forbidden_train(self):
        self.rows[1]['group']='train'
        with self.assertRaises(ValueError): audit_split(self.rows)
    def test_wrong_counts(self):
        with self.assertRaises(ValueError): audit_split(self.rows,dict(train=2,val=1))
