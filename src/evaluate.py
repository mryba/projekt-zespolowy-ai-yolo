"""Ewaluacja: decyzja na poziomie obrazu oraz lokalizacja obiektu.

Poziom obrazu: TP, FP, TN, FN, precision, recall, F1.
Lokalizacja: IoU ramki przewidzianej i prawdziwej.
Priorytet: wysoki recall (nie przeoczyć obiektu), nawet kosztem fałszywych alarmów.
"""
from __future__ import annotations

Box = tuple[float, float, float, float]


def iou(box_a: Box, box_b: Box) -> float:
    """Intersection over Union dwóch ramek (x1, y1, x2, y2)."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def image_level_metrics(predictions, ground_truth) -> dict:
    """TODO: TP/FP/TN/FN, precision, recall, F1 dla decyzji „jest obiekt / nie ma”."""
    raise NotImplementedError("TODO: metryki na poziomie obrazu")


def match_boxes(predicted: list[Box], ground_truth: list[Box], iou_threshold: float) -> dict:
    """Dopasowuje ramki po IoU: każdej prawdziwej ramce najlepsze jeszcze wolne wykrycie.

    TP: obiekt znaleziony z IoU >= progu. FN: obiekt przeoczony (lub ramka za mało dokładna).
    FP: wykrycie, które nie pasuje do żadnego obiektu.
    """
    used, best_ious = set(), []
    for gt in ground_truth:
        candidates = [(iou(p, gt), i) for i, p in enumerate(predicted) if i not in used]
        best_iou, best_i = max(candidates, default=(0.0, None))
        if best_i is not None and best_iou >= iou_threshold:
            used.add(best_i)
        best_ious.append(round(best_iou, 3))
    tp = len(used)
    return {"iou": best_ious, "TP": tp, "FP": len(predicted) - tp, "FN": len(ground_truth) - tp}


def scores(tp: int, fp: int, fn: int) -> dict:
    """Precision, recall i F1 z liczby trafień, fałszywych alarmów i przeoczeń."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 3), "recall": round(recall, 3), "F1": round(f1, 3)}


def localization_metrics(predictions: list[Box], ground_truth: list[Box], iou_threshold: float) -> dict:
    """Dopasowanie ramek po IoU oraz precision, recall i F1 lokalizacji."""
    m = match_boxes(predictions, ground_truth, iou_threshold)
    return {**m, **scores(m["TP"], m["FP"], m["FN"])}
