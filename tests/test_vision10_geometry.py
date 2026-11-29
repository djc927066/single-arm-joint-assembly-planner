"""Physical consistency of the new model, independent of GPU availability."""
import itertools

import numpy as np
import pytest
import trimesh

from scenes.benchmarks.common import Model, PART_TOL, aabb_hits, explore
from scenes.benchmarks.vision10 import spec


@pytest.fixture(scope='module')
def model():
    return Model(spec())


def test_ten_connected_watertight_parts_and_fixed_base(model):
    assert len(model.ids) == 10
    for p in model.all:
        md = model.mesh(p.pid)
        mesh = trimesh.Trimesh(md.vertices, md.faces, process=False)
        assert mesh.is_watertight and mesh.is_winding_consistent, p.pid
        assert mesh.volume > 0 and len(mesh.split()) == 1, p.pid
        assert np.isclose(mesh.volume, model.volume[p.pid]), p.pid


def test_no_final_interpenetration(model):
    for a, b in itertools.combinations(model.by, 2):
        assert not aabb_hits(model.world_cells[a], model.world_cells[b], PART_TOL).any(), (a, b)


def test_declared_supports_are_physical_contacts(model):
    for p in model.spec.parts:
        for q in p.supports or ('base',):
            a, b = model.world_cells[p.pid], model.world_cells[q]
            xy = ((np.minimum(a[:, None, 1], b[None, :, 1]) - np.maximum(a[:, None, 0], b[None, :, 0]) > 1e-6)
                  & (np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 2], b[None, :, 2]) > 1e-6))
            contact = np.abs(a[:, None, 4] - b[None, :, 5]) < 1e-8
            assert np.any(xy & contact), (p.pid, q)


def test_two_interleavable_branches_have_complete_insertion_orders(model):
    graph = explore(model, 'insertion')
    assert graph['orders'] == 504
    assert graph['n_states'] > 10
