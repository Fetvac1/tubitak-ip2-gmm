import numpy as np
import pandas as pd


def _extract_patient_ids(ids_obj) -> np.ndarray:
    if isinstance(ids_obj, pd.DataFrame):
        return ids_obj["hasta"].astype(str).values
    if isinstance(ids_obj, (list, tuple)) and len(ids_obj) > 0:
        first = ids_obj[0]
        if isinstance(first, dict):
            return np.array([str(row["hasta"]) for row in ids_obj])
    return np.asarray(ids_obj, dtype=str)


def _extract_tumor_var(ids_obj) -> np.ndarray:
    return np.array([])


def evaluate_patient_level(X: np.ndarray, y: np.ndarray, ids_obj, pred_masks: np.ndarray):
    patient_ids = _extract_patient_ids(ids_obj)
    unique_patients = list(dict.fromkeys(patient_ids))

    pos_dices = []
    pos_ious = []
    pos_sens = []

    empty_ref_patients = 0
    empty_ref_with_fp = 0
    empty_ref_fp_pixels = 0

    pos_slices_total = 0
    missed_pos_slices = 0

    for pid in unique_patients:
        idx = np.where(patient_ids == pid)[0]
        tp_i, fp_i, fn_i = 0, 0, 0

        for i in idx:
            ref = (y[i] > 0)
            pred = (pred_masks[i] > 0)

            tp_i += int(np.sum(ref & pred))
            fp_i += int(np.sum((~ref) & pred))
            fn_i += int(np.sum(ref & (~pred)))

            if np.any(ref):
                pos_slices_total += 1
                if not np.any(pred):
                    missed_pos_slices += 1

        if (tp_i + fn_i) > 0:
            dice_i = (2.0 * tp_i) / (2.0 * tp_i + fp_i + fn_i)
            iou_i = tp_i / (tp_i + fp_i + fn_i)
            sens_i = tp_i / (tp_i + fn_i)
            pos_dices.append(dice_i)
            pos_ious.append(iou_i)
            pos_sens.append(sens_i)
        else:
            empty_ref_patients += 1
            if fp_i > 0:
                empty_ref_with_fp += 1
                empty_ref_fp_pixels += fp_i

    return {
        "primary_mean_patient_dice": float(np.mean(pos_dices)) if pos_dices else 0.0,
        "median_patient_dice": float(np.median(pos_dices)) if pos_dices else 0.0,
        "mean_patient_iou": float(np.mean(pos_ious)) if pos_ious else 0.0,
        "mean_patient_sensitivity": float(np.mean(pos_sens)) if pos_sens else 0.0,
        "n_positive_patients": int(len(pos_dices)),
        "empty_ref_patients": int(empty_ref_patients),
        "empty_ref_with_fp": int(empty_ref_with_fp),
        "empty_ref_fp_pixels": int(empty_ref_fp_pixels),
        "missed_tumor_slice_rate": float(missed_pos_slices / pos_slices_total) if pos_slices_total > 0 else 0.0,
    }
