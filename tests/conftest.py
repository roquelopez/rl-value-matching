import numpy as np  # noqa: F401  (imported before torch on purpose)
import pytest

from selector.data import OutcomeTable
from selector.features import FEATURE_DIM

P = 5  # identity, lexical, structural, semantic, llm


def make_table(rows):
    """Build an OutcomeTable from `(in_vocabulary, conf[P], correct[P])` rows.

    A confidence of -1 means the primitive abstains (no candidate).
    """
    n = len(rows)
    features = np.zeros((n, FEATURE_DIM), dtype=np.float32)
    conf = np.zeros((n, P), dtype=np.float32)
    correct = np.zeros((n, P), dtype=bool)
    for i, (in_vocabulary, confidences, corrects) in enumerate(rows):
        features[i, 0] = float(in_vocabulary)
        conf[i] = confidences
        correct[i] = corrects
    has_cand = conf >= 0
    has_cand[:, 0] = features[:, 0] == 1.0  # identity only answers exact copies
    return OutcomeTable(
        name="toy",
        features=features,
        conf=conf,
        has_cand=has_cand,
        correct=correct & has_cand,
        # every primitive proposes a different string, except that all the
        # correct ones agree (there is one gold)
        cand_id=np.where(has_cand, np.where(correct & has_cand, 0, np.arange(1, P + 1)), -1).astype(np.int32),
        column=np.zeros(n, dtype=np.int32),
        group=np.arange(n, dtype=np.int32) % 5,
        benchmark=np.zeros(n, dtype=np.int32),
        benchmark_names=("toy",),
    )


@pytest.fixture
def toy_table():
    """Four hand-made values: an exact copy, one that lexical solves, one that
    only the LLM solves and one that nothing solves.
    """
    return make_table(
        [
            # 0: exact copy of a vocabulary term, identity is right
            (1, [1.0, 1.0, 1.0, 1.0, 1.0], [1, 1, 1, 1, 1]),
            # 1: lexical is confidently right
            (0, [0.0, 0.95, 0.6, 0.7, 0.9], [0, 1, 0, 1, 1]),
            # 2: only the LLM is right
            (0, [0.0, 0.55, 0.3, 0.4, 0.9], [0, 0, 0, 0, 1]),
            # 3: nothing is right, and structural abstains
            (0, [0.0, 0.50, -1.0, 0.4, 0.3], [0, 0, 0, 0, 0]),
        ]
    )
