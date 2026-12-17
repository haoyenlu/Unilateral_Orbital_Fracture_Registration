import numpy as np

def orbital_mask_array(mask_image, case_id):
    """Accept separate labels 1/2 or a binary mask with exactly two components."""
    mask = np.asarray(mask_image.dataobj)
    ids = np.unique(mask)
    if np.array_equal(ids, [0, 1]):
        from scipy.ndimage import label
        mask, count = label(mask > 0)  # 6-connectivity, matching the volume CSV.
        if count != 2:
            raise ValueError(f"{case_id}: binary orbital mask needs exactly two components; got {count}")
    elif not np.array_equal(ids, [0, 1, 2]):
        raise ValueError(f"{case_id}: expected orbit labels 1/2 or two binary components; got {ids}")
    return mask
