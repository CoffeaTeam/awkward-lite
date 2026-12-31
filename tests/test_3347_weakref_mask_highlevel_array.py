import gc
import weakref

import awkward as ak


def test_Array_mask_keeps_the_array():
    arr = ak.Array([1, 2])
    m = arr.mask
    assert m[[True, False]].to_list() == [1, None]
    del arr
    assert m[[True, False]].to_list() == [1, None]

    # an array without a name, as in events.Jet.mask[events.Jet.pt > 30]
    events = ak.Array([{"x": [1, 2]}, {"x": [3]}])
    assert events.x.mask[events.x > 1].to_list() == [[None, 2], [3]]
    assert ak.Array([1, 2]).mask[[True, False]].to_list() == [1, None]


def test_Array_mask_does_not_keep_the_array_longer():
    arr = ak.Array([1, 2])
    ref = weakref.ref(arr)
    gc.disable()
    try:
        arr.mask[[True, False]]
        del arr
        assert ref() is None
    finally:
        gc.enable()
