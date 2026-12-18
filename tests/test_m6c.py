from utils.track_a import TrackA,target
import unittest
from unittest.mock import Mock

class TestFinal(unittest.TestCase):
    def setUp(self):
        self.row=dict(listener_file='a.npz',speaker_file='b.npz',t0=4,group='val')
        self.x=dict(row=0,listener='a',speaker='b',t0=4,split='val',source='masked',card=None,confidence=0,reason='missing')
    def test_mask(self):
        self.assertFalse(target(self.row,self.x,0).category_mask)
    def test_misaligned(self):
        with self.assertRaises(ValueError):target(self.row,self.x,1)
    def test_no_leak(self):
        obj=TrackA.__new__(TrackA)
        obj.items=[(4,None)]
        obj.motion=Mock()
        obj.inputs(0)
        obj.motion.inputs.assert_called_once_with(4)
    def test_weak(self):
        self.x.update(card=dict(category='happy',intensity=.6),confidence=.7,source='weak_va',
                      events=[],intensity_basis='arousal_proxy')
        self.assertTrue(target(self.row,self.x,0).intensity_mask)
        self.x['card']['category']='empathy'
        with self.assertRaises(ValueError):target(self.row,self.x,0)
