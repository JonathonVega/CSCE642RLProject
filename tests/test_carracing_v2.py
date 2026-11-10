import unittest
import numpy as np
from environments import carracing as v1, carracing_v2 as v2


class RecoveryChecks(unittest.TestCase):
    def test_disconnected_road_retains_direction(self):
        left = np.full((96,96,3), [0,200,0], dtype=np.uint8)
        right = left.copy()
        left[:84,:12] = 100
        right[:84,84:] = 100
        # Both v1 observations lose the road despite it being visible on screen.
        np.testing.assert_array_equal(v1.features(left,20),v1.features(right,20))
        a,b = v2.features(left,20),v2.features(right,20)
        self.assertEqual(a.shape,(66,))
        self.assertEqual(a[64],1)
        self.assertLess(a[61],0.5)
        self.assertGreater(b[61],0.5)
        self.assertFalse(np.array_equal(a[13:61],b[13:61]))
        self.assertTrue(np.all((a>=0)&(a<=1)))

    def test_hud_is_not_recovery_road(self):
        image=np.full((96,96,3),[0,200,0],dtype=np.uint8)
        image[84:]=100
        image[67:84,43:54]=100  # gray car pixels must not become nearest road
        result=v2.features(image,50)
        np.testing.assert_array_equal(result[13:65],np.zeros(52))
        self.assertEqual(result[-1],0.5)

    def test_same_physics_rewards_and_original_features(self):
        a,b=v1.make_environment(),v2.make_environment()
        try:
            old,_=a.reset(seed=10000); new,_=b.reset(seed=10000)
            np.testing.assert_array_equal(old[:13],new[:13])
            for action in [4]*15+[7]*10+[0]*5:
                oa,ra,ta,xa,ia=a.step(action)
                ob,rb,tb,xb,ib=b.step(action)
                np.testing.assert_array_equal(oa[:13],ob[:13])
                self.assertEqual(oa[-1],ob[-1])
                self.assertEqual((ra,ta,xa,ia),(rb,tb,xb,ib))
                self.assertTrue(b.observation_space.contains(ob))
        finally:
            a.close(); b.close()

    def test_version_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            v2.check_protocol({'protocol':v1.SPEC.to_dict()})
        with self.assertRaises(ValueError):
            v1.check_protocol({'protocol':v2.SPEC.to_dict()})
