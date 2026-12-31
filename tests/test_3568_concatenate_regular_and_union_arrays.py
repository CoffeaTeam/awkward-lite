# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE
#

import awkward as ak


def test():
    ak.concatenate([ak.to_regular([[i, i], [i, i]]) for i in range(64)], axis=1)
    ak.concatenate([ak.to_regular([[i, i], [i, i]]) for i in range(127)], axis=1)
    ak.concatenate([ak.to_regular([[i, i], [i, i]]) for i in range(128)], axis=1)
    ak.concatenate([ak.to_regular([[i, i], [i, i]]) for i in range(129)], axis=1)
    ak.concatenate([ak.to_regular([[i, i], [i, i]]) for i in range(256)], axis=1)

    ak.concatenate(
        [ak.to_regular([[i, str(i)], [str(i), i]]) for i in range(64)], axis=1
    )
    ak.concatenate(
        [ak.to_regular([[i, str(i)], [str(i), i]]) for i in range(127)], axis=1
    )
    ak.concatenate(
        [ak.to_regular([[i, str(i)], [str(i), i]]) for i in range(128)], axis=1
    )
    ak.concatenate(
        [ak.to_regular([[i, str(i)], [str(i), i]]) for i in range(129)], axis=1
    )

    ak.concatenate(
        [ak.to_regular([[i, str(i)], [str(i), i]]) for i in range(64)], axis=0
    )
    result = ak.concatenate(
        [ak.to_regular([[i, str(i)], [str(i), i]]) for i in range(65)], axis=0
    )
    assert result.to_list() == [
        x for i in range(65) for x in ([i, str(i)], [str(i), i])
    ]
