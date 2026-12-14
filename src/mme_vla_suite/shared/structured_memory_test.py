import numpy as np

from mme_vla_suite.symbolic_memory.interface import FIELDS
from mme_vla_suite.symbolic_memory.interface import MAX_RECORDS as RECORDS
from mme_vla_suite.symbolic_memory.runtime import pack, unpack
from mme_vla_suite.shared.structured_memory import STRUCTURED_FIELDS, empty_memory


def test_empty_memory_declares_every_field_with_fixed_shapes():
    memory = empty_memory()
    assert tuple(memory) == STRUCTURED_FIELDS
    assert memory["fact_token_ids"].shape == (128, 4, 16) and memory["fact_numeric"].shape == (128, 10)
    assert not memory["fact_mask"].any()


def test_records_roundtrip_through_the_input_arrays():
    ids = np.arange(RECORDS * len(FIELDS), dtype=np.int32).reshape(RECORDS, len(FIELDS)) % 7
    mask = np.arange(RECORDS) < 5
    packed = pack(ids, mask)
    out_ids, out_mask = unpack(packed["fact_token_ids"], packed["fact_mask"])
    np.testing.assert_array_equal(out_ids[:5], ids[:5])
    np.testing.assert_array_equal(out_mask, mask)
