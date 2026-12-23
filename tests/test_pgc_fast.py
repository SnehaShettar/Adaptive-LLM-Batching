import os
import unittest
from unittest.mock import patch
from adaptbatch.kv_cache import BlockManager
from adaptbatch.request import Request
from adaptbatch.schedulers.harp import HARPBatchScheduler


class FastHarpTest(unittest.TestCase):
    def build(self, flag):
        with patch.dict(os.environ, ADAPTBATCH_FAST_CPU=flag):
            return HARPBatchScheduler(BlockManager(512))

    def test_analytical_feedback(self):
        self.assertFalse(self.build('0').fast_cpu)
        s = self.build('1')
        self.assertTrue(s.fast_cpu)
        s.residual.online_correction = 1.25
        for items in ([], [(1, 12)], [(1, i) for i in range(128)] + [(87, 0)]):
            self.assertEqual(s._predict_batch(items), s.residual.predict_step(items))

    def test_learned_path(self):
        s = self.build('1')
        s.residual.is_learned = True
        s.residual.bias = 0.3
        items = [(7, 12)]
        self.assertEqual(s._predict_batch(items), s.residual.predict_step(items))

    def test_queue_reentry(self):
        queue = self.build('1').running
        req = Request(1, 0, 3, 5)
        queue.append(req)
        with self.assertRaises(ValueError):
            queue.append(req)
        queue.remove(req)
        self.assertNotIn(req, queue)
        queue.append(req)
        self.assertIn(req, queue)
