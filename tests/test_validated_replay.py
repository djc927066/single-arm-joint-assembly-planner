"""An animation must preserve the accepted detour, never invent a straight fallback."""
from types import SimpleNamespace

import numpy as np
import pytest

from lattice_joint.validated_replay import accepted_free_path


def test_replay_uses_accepted_detour_without_replanning():
    a,b=np.zeros(6),np.ones(6)
    detour=np.stack([a,[0,1,0,1,0,1],b])
    val=SimpleNamespace(paths={'accepted':detour},_key=lambda s:'accepted')
    path=accepted_free_path(val,{'a':a,'b':b},{'how':'planned','value':2.5})
    np.testing.assert_array_equal(path,detour)


def test_missing_planned_path_is_not_replaced_by_a_straight_line():
    val=SimpleNamespace(paths={},_key=lambda s:'missing')
    with pytest.raises(KeyError):
        accepted_free_path(val,{'a':np.zeros(6),'b':np.ones(6)}, {'how':'planned','value':2})


def test_straight_path_is_selected_from_the_validation_record():
    a,b=np.zeros(6),np.ones(6)
    np.testing.assert_array_equal(accepted_free_path(None,{'a':a,'b':b},
                                  {'how':'straight','value':2}),np.stack([a,b]))


def test_wrong_recorded_endpoints_are_rejected():
    val=SimpleNamespace(paths={'bad':np.zeros((3,6))},_key=lambda s:'bad')
    with pytest.raises(ValueError,match='endpoints'):
        accepted_free_path(val,{'a':np.zeros(6),'b':np.ones(6)},{'how':'planned','value':2})
