"""Array layout of the symbolic-memory inputs of the policy.

The symbolic records are defined in `mme_vla_suite.symbolic_memory.interface`;
`mme_vla_suite.symbolic_memory.runtime.pack` stores them in the arrays declared here, which are the model's input fields.
The array shapes are fixed: the released checkpoints and feature caches were made with them.
"""

from dataclasses import asdict
import hashlib
import json

import numpy as np

from mme_vla_suite.shared.causal_memory import EvidenceRef


MAX_RECORDS = 128
TEXT_FIELDS = ("predicate", "subject", "object", "value")
FIELD_LENGTH = 16
MAX_CROPS = 8
CROP_TOKENS = 16
VISION_WIDTH = 2048
NUMERIC_WIDTH = 10

STRUCTURED_FIELDS = (
    "fact_token_ids", "fact_token_mask", "fact_numeric", "fact_mask",
    "fact_evidence", "fact_evidence_mask", "fact_evidence_record",
)


def evidence_key(evidence: EvidenceRef) -> str:
    return hashlib.sha256(json.dumps(asdict(evidence), sort_keys=True).encode()).hexdigest()


def empty_memory() -> dict[str, np.ndarray]:
    return {
        "fact_token_ids": np.zeros((MAX_RECORDS, len(TEXT_FIELDS), FIELD_LENGTH), np.int32),
        "fact_token_mask": np.zeros((MAX_RECORDS, len(TEXT_FIELDS), FIELD_LENGTH), bool),
        "fact_numeric": np.zeros((MAX_RECORDS, NUMERIC_WIDTH), np.float32),
        "fact_mask": np.zeros(MAX_RECORDS, bool),
        "fact_evidence": np.zeros((MAX_CROPS, CROP_TOKENS, VISION_WIDTH), np.float32),
        "fact_evidence_mask": np.zeros(MAX_CROPS, bool),
        "fact_evidence_record": np.zeros(MAX_CROPS, np.int32),
    }
