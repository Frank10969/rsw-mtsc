from __future__ import annotations

import pandas as pd

from lib.splits.sample_identity import assign_sample_ids


def raw_batch(n_rows: int) -> pd.DataFrame:
    return pd.DataFrame({"keep": [i % 3 != 0 for i in range(n_rows)]})


def test_sample_ids_are_unique_across_batches_and_factories():
    ids: list[str] = []
    for factory in ("B", "A"):
        row_offset = 0
        for batch_size in (4, 3):
            ids += list(assign_sample_ids(raw_batch(batch_size), factory, row_offset))
            row_offset += batch_size

    assert len(ids) == 14
    assert len(set(ids)) == len(ids)
    assert ids[:7] == [f"b:{i}" for i in range(7)]
    assert ids[7:] == [f"a:{i}" for i in range(7)]
