"""Calibration boundaries and history-safe kappa interpolation."""
import unittest
from pd_serving.scheduler import CostModel, Request, RequestKind
from pd_serving.runtime.layer_planner import group_task_layers


class CalibrationBoundaryTests(unittest.TestCase):
    def test_long_starts_at_512_with_inclusive_short_max_511(self):
        model = CostModel(2,4,0,1,0,0,calibration_regimes=(
            (511,((500,1.),)), (None,((512,2.),(800,3.)))))
        self.assertEqual(model.estimate_layer(Request('short',RequestKind.PREFILL,511)),1.)
        self.assertEqual(model.estimate_layer(Request('long',RequestKind.PREFILL,512)),2.)
        self.assertTrue(2 < model.estimate_layer(Request('middle',RequestKind.PREFILL,600)) < 3)

    def plan(self,l,h=0,**kw):
        return group_task_layers('test',new_tokens=l,history_tokens=h,d_model=2,d_ff=4,
            num_layers=2,projection_coeff=0,linear_coeff=1,attention_coeff=0,history_coeff=0,
            num_kv_heads=1,head_dim=2,bytes_per_element=2,tensor_parallel_size=1,
            bandwidth_bytes_per_second=1000,launch_seconds=.01,defer_grouping=True,
            kv_ready_calibration_points=((512,0,.2),(800,0,.4)),**kw)

    def test_kappa_interpolates_unseen_length_and_preserves_exact_points(self):
        self.assertAlmostEqual(self.plan(656).kv_ready_seconds,.3)
        self.assertEqual(self.plan(512).kv_ready_seconds,.2)
        self.assertEqual(self.plan(800).kv_ready_seconds,.4)

    def test_unmeasured_history_or_length_does_not_borrow_h0_point(self):
        self.assertIsNone(self.plan(656,128).kv_ready_seconds)
        self.assertIsNone(self.plan(1000).kv_ready_seconds)
        self.assertAlmostEqual(self.plan(656,128,kv_ready_intercept_seconds=.1,
                                       kv_ready_seconds_per_token=.001).kv_ready_seconds,.756)

    def test_duplicate_coordinates_fail(self):
        # Call the public entry with duplicate calibration points.
        with self.assertRaisesRegex(ValueError,'重复'):
            group_task_layers('test',new_tokens=600,history_tokens=0,d_model=2,d_ff=4,
                num_layers=2,projection_coeff=0,linear_coeff=1,attention_coeff=0,history_coeff=0,
                num_kv_heads=1,head_dim=2,bytes_per_element=2,tensor_parallel_size=1,
                bandwidth_bytes_per_second=1000,launch_seconds=.01,
                kv_ready_calibration_points=((512,0,.2),(512,0,.4)))
