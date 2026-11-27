import numpy as np
import pytest

from crackseg.config import REPO_ROOT
from crackseg.data import load_material_map, resize_mask, subset_from_name


@pytest.mark.parametrize("name, subset", [
    ("CRACK500_20160222_080933.png", "CRACK500"),
    ("AEL_Im_GT_AIGLE_RN_C18aor.png", "AEL"),
    ("Khanh11k_Rissbilder_for_Florian_9S6A2875.png", "Khanh11k"),
    ("BCL_s1000.png", "BCL_s"),
    ("BCL_c1000.png", "BCL_c"),
    ("BCL_f526.png", "BCL_f"),
])
def test_subset_from_name(name, subset):
    assert subset_from_name(name) == subset


def test_material_map_covers_all_known_subsets():
    mapping = load_material_map(REPO_ROOT / "configs" / "materials.yaml")
    known = {"AEL", "BCL_s", "BCL_c", "BCL_f", "Ceramic", "CFD", "CRACK500",
             "CrackLS315", "CrackTree260", "CRKWH100", "CrSpEE", "CSSC",
             "DeepCrack", "DIC", "GAPS384", "Khanh11k", "LCW", "Masonry",
             "S2DS", "Stone331", "TopoDS", "UAV75"}
    assert known <= set(mapping)
    assert mapping["S2DS"] == "concrete"
    assert mapping["BCL_s"] == "steel"


def test_resize_mask_keeps_binary_values():
    mask = np.zeros((4, 4), bool)
    mask[1:3, 1:3] = True
    out = resize_mask(mask, (8, 8))
    assert out.shape == (8, 8) and out.dtype == bool
    assert out.sum() == 16
