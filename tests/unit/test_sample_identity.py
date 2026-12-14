from __future__ import annotations

import pandas as pd
import pytest

from lib.splits.sample_identity import assign_sample_ids, factory_from_sample_ids


def test_sample_ids_are_unique_across_batches_and_factories():
    ids: list[str] = []
    for factory in ("B", "A"):
        row_offset = 0
        for batch_size in (4, 3):
            ids += list(assign_sample_ids(pd.DataFrame(index=range(batch_size)), factory, row_offset))
            row_offset += batch_size

    assert len(ids) == 14
    assert len(set(ids)) == len(ids)
    assert ids[:7] == [f"b:{i}" for i in range(7)]
    assert ids[7:] == [f"a:{i}" for i in range(7)]


@pytest.mark.parametrize("sample_id", ["a", "B"])
def test_factory_letter_without_separator_is_rejected(sample_id: str) -> None:
    with pytest.raises(ValueError, match="factory prefix"):
        factory_from_sample_ids(pd.Series(["a:0", sample_id]))
