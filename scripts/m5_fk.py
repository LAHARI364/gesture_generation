"""Neutral zero-shape SMPL-H pilot. Inputs are absolute local axis angles in radians."""
import argparse
import numpy as np

# SMPL-H mesh indices from smplx/vertex_ids.py, thumb through little, left then right.
TIPS = [2746,2319,2445,2556,2673,6191,5782,5905,6016,6133]


def matrices(angles):
    a = np.asarray(angles, dtype=np.float64)
    x, y, z = np.moveaxis(a, -1, 0)
    zero = np.zeros_like(x)
    k = np.stack([zero,-z,y,z,zero,-x,-y,x,zero], -1).reshape(a.shape + (3,))
    t = np.linalg.norm(a, axis=-1)[..., None, None]
    return np.eye(3) + np.sinc(t/np.pi)*k + .5*np.sinc(t/(2*np.pi))**2*(k@k)


def load(path):
    with np.load(path, allow_pickle=False) as d:
        v = d['v_template']
        j = d['J_regressor'] @ v
        parents, ids = d['kintree_table']
        if j.shape != (52,3) or not np.array_equal(ids, np.arange(52)):
            raise ValueError('Unexpected SMPL-H topology')
        if any(not 0 <= parents[i] < i for i in range(1,52)):
            raise ValueError('Unexpected parent order')
        return j, parents, v[TIPS], d['weights'][TIPS], d['posedirs'][TIPS]


def forward(model, pose, translation):
    """Return 52 FK joints then 10 skinned tips. No ConvoFusion ordering yet."""
    j, parents, tips, weights, dirs = model
    n = len(pose)
    if pose.shape != (n,52,3) or translation.shape != (n,3):
        raise ValueError('Expected (T,52,3) rotations and (T,3) translation')
    if not np.isfinite(pose).all() or not np.isfinite(translation).all():
        raise ValueError('Nonfinite motion')
    r = matrices(pose)
    g = np.empty_like(r)
    p = np.empty((n,52,3))
    g[:,0] = r[:,0]
    p[:,0] = j[0]
    for i in range(1,52):
        parent = parents[i]
        g[:,i] = g[:,parent] @ r[:,i]
        p[:,i] = p[:,parent] + g[:,parent] @ (j[i]-j[parent])
    delta = (r[:,1:]-np.eye(3)).reshape(n,459)
    mesh = tips + np.einsum('tf,kdf->tkd',delta,dirs)
    offset = p - np.einsum('tjab,jb->tja',g,j)
    blended = np.einsum('kj,tjab->tkab',weights,g)
    xyz = np.einsum('tkab,tkb->tka', blended, mesh) + weights @ offset
    return np.concatenate([p,xyz],axis=1) + translation[:,None,:]


def check(model):
    pose = np.zeros((3,52,3))
    pose[1,0,2] = np.pi/2
    pose[2,1:,0] = .15
    tr = np.array([[0,0,0],[1,2,3],[0,0,0]])
    out = forward(model,pose,tr)
    rest = np.vstack([model[0],model[2]])
    np.testing.assert_allclose(out[0],rest,atol=1e-6)
    expected = (rest-rest[0]) @ np.array([[0,1,0],[-1,0,0],[0,0,1]]) + rest[0]+tr[1]
    np.testing.assert_allclose(out[1],expected,atol=1e-6)
    parents = model[1][1:]
    bones = np.linalg.norm(out[:,1:52]-out[:,parents],axis=-1)
    np.testing.assert_allclose(bones[2],bones[0],atol=1e-7)
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite output')
    print('PASS rest pose, root rotation, translation, bone lengths',out.shape)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model')
    check(load(parser.parse_args().model))
