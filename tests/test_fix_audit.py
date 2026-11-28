import numpy as np

from scripts.audit_fix_comparisons import overlap_audit


def test_exhaustive_overlap_finds_pairs_missing_from_groups_at_exact_boundary():
    texts = ["One two three four.", "one two three four five", "different subject entirely"]
    audit = overlap_audit(texts, np.array([0, 1, 1]), np.array([0, 1, 2]), ["a", "b", "c"])
    assert audit["pairs_at_jaccard_0_80"] == 1
    assert audit["pairs_not_in_same_existing_group"] == 1
    assert audit["cross_outer_fold_pairs"] == 1
    assert audit["affected_rows"] == [0, 1]
    assert audit["cross_outer_fold_examples"][0]["jaccard"] == 0.8


def test_normalized_duplicate_inside_a_group_does_not_count_as_cross_fold_overlap():
    audit = overlap_audit(["En kvinna!", "en kvinna"], np.array([0, 0]), np.array([7, 7]), ["a", "b"])
    assert audit["pairs_at_jaccard_0_80"] == 1
    assert audit["pairs_not_in_same_existing_group"] == 0
    assert audit["cross_outer_fold_pairs"] == 0
