import numpy as np
from scripts.m5_fk import check, forward, matrices


def test_motion():
    rng = np.random.default_rng(2)
    model = (rng.normal(size=(52,3)), np.arange(52)-1, rng.normal(size=(10,3)),
             rng.dirichlet(np.ones(52),10), rng.normal(size=(10,3,459)))
    check(model)


def test_rotation():
    r = matrices(np.random.default_rng(1).normal(size=(100,3)))
    np.testing.assert_allclose(np.linalg.det(r),1,atol=1e-12)
    np.testing.assert_allclose(r @ r.transpose(0,2,1),np.tile(np.eye(3),(100,1,1)),atol=1e-12)


def test_tip_follows_child():
    w = np.zeros((10,52))
    w[:,1] = 1
    model = (np.zeros((52,3)), np.arange(52)-1, np.tile([1,0,0],(10,1)),
             w, np.zeros((10,3,459)))
    pose = np.zeros((1,52,3))
    pose[0,1,2] = np.pi/2
    np.testing.assert_allclose(forward(model,pose,np.zeros((1,3)))[0,52],[0,1,0],atol=1e-12)
