"""Multi-object tracking metrics: CLEAR MOT, identity (IDF1) and HOTA.

Inputs are per-frame lists of ``(track_id, (x1, y1, x2, y2))`` for ground truth
and predictions. Implementations follow the published definitions:

- CLEAR MOT (Bernardin & Stiefelhagen 2008) with IoU >= 0.5 and match
  continuity: previous-frame pairs that still overlap are kept before the
  remaining pairs are assigned by maximum IoU.
- IDF1 (Ristani et al. 2016): one global one-to-one identity assignment that
  maximizes identity true positives over all frames.
- HOTA (Luiten et al. 2021): averaged over alpha in 0.05..0.95, matching each
  frame on IoU weighted by global alignment, as in the TrackEval reference.
"""
from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

Box = tuple[float, float, float, float]
Frame = Sequence[tuple[int, Box]]
ALPHAS = np.arange(0.05, 0.99, 0.05)


def iou_matrix(left: Sequence[Box], right: Sequence[Box]) -> np.ndarray:
    if not len(left) or not len(right):
        return np.zeros((len(left), len(right)))
    a, b = np.asarray(left, float), np.asarray(right, float)
    overlap = np.clip(np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]),
                      0, None).prod(axis=2)
    area_a = (a[:, 2:]-a[:, :2]).clip(0).prod(axis=1)
    area_b = (b[:, 2:]-b[:, :2]).clip(0).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - overlap
    return np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)


def clear_mot(truth: Mapping[int, Frame], predicted: Mapping[int, Frame], threshold: float = .5) -> dict:
    tp = fn = fp = switches = fragments = 0
    previous: dict[int, int] = {}      # gt id -> pred id matched in the last frame it was matched
    last_seen: dict[int, int] = {}     # gt id -> last frame it was tracked
    gt_frames = 0
    for frame in sorted(set(truth) | set(predicted)):
        gt, pr = list(truth.get(frame, ())), list(predicted.get(frame, ()))
        gt_frames += len(gt)
        sim = iou_matrix([b for _, b in gt], [b for _, b in pr])
        matched: dict[int, int] = {}
        used_g, used_p = set(), set()
        for gi, (gid, _) in enumerate(gt):  # continuity first
            pid = previous.get(gid)
            for pj, (qid, _) in enumerate(pr):
                if qid == pid and pj not in used_p and sim[gi, pj] >= threshold:
                    matched[gi] = pj
                    used_g.add(gi)
                    used_p.add(pj)
                    break
        rest_g = [i for i in range(len(gt)) if i not in used_g]
        rest_p = [j for j in range(len(pr)) if j not in used_p]
        if rest_g and rest_p:
            sub = sim[np.ix_(rest_g, rest_p)]
            rows, cols = linear_sum_assignment(np.where(sub >= threshold, sub, 0), maximize=True)
            for r, c in zip(rows, cols):
                if sub[r, c] >= threshold:
                    matched[rest_g[r]] = rest_p[c]
        for gi, pj in matched.items():
            gid, pid = gt[gi][0], pr[pj][0]
            if gid in previous and previous[gid] != pid:
                switches += 1
            if gid in last_seen and last_seen[gid] != frame-1:
                fragments += 1
            previous[gid] = pid
            last_seen[gid] = frame
        tp += len(matched)
        fn += len(gt)-len(matched)
        fp += len(pr)-len(matched)
    return dict(MOTA=1-(fn+fp+switches)/gt_frames if gt_frames else float("nan"),
                TP=tp, FN=fn, FP=fp, IDSW=switches, Frag=fragments,
                recall=tp/gt_frames if gt_frames else float("nan"),
                precision=tp/(tp+fp) if tp+fp else float("nan"))


def identity(truth: Mapping[int, Frame], predicted: Mapping[int, Frame], threshold: float = .5) -> dict:
    gt_ids = sorted({i for f in truth.values() for i, _ in f})
    pr_ids = sorted({i for f in predicted.values() for i, _ in f})
    gi = {v: k for k, v in enumerate(gt_ids)}
    pi = {v: k for k, v in enumerate(pr_ids)}
    overlap = np.zeros((len(gt_ids), len(pr_ids)))
    gt_count = np.zeros(len(gt_ids))
    pr_count = np.zeros(len(pr_ids))
    for frame in set(truth) | set(predicted):
        gt, pr = truth.get(frame, ()), predicted.get(frame, ())
        for i, _ in gt:
            gt_count[gi[i]] += 1
        for j, _ in pr:
            pr_count[pi[j]] += 1
        sim = iou_matrix([b for _, b in gt], [b for _, b in pr])
        for a, b in zip(*np.nonzero(sim >= threshold)):
            overlap[gi[gt[a][0]], pi[pr[b][0]]] += 1
    if overlap.size:
        rows, cols = linear_sum_assignment(overlap, maximize=True)
        idtp = float(overlap[rows, cols].sum())
    else:
        idtp = 0.
    total_gt, total_pr = gt_count.sum(), pr_count.sum()
    return dict(IDF1=2*idtp/(total_gt+total_pr) if total_gt+total_pr else float("nan"),
                IDR=idtp/total_gt if total_gt else float("nan"),
                IDP=idtp/total_pr if total_pr else float("nan"), IDTP=idtp)


def hota(truth: Mapping[int, Frame], predicted: Mapping[int, Frame]) -> dict:
    gt_ids = sorted({i for f in truth.values() for i, _ in f})
    pr_ids = sorted({i for f in predicted.values() for i, _ in f})
    gi = {v: k for k, v in enumerate(gt_ids)}
    pi = {v: k for k, v in enumerate(pr_ids)}
    frames = sorted(set(truth) | set(predicted))
    potential = np.zeros((len(gt_ids), len(pr_ids)))
    gt_count = np.zeros((len(gt_ids), 1))
    pr_count = np.zeros((1, len(pr_ids)))
    cache = {}
    for frame in frames:
        gt, pr = truth.get(frame, ()), predicted.get(frame, ())
        g = np.array([gi[i] for i, _ in gt], int)
        p = np.array([pi[j] for j, _ in pr], int)
        sim = iou_matrix([b for _, b in gt], [b for _, b in pr])
        cache[frame] = g, p, sim
        gt_count[g, 0] += 1
        pr_count[0, p] += 1
        if sim.size:
            denom = sim.sum(0, keepdims=True) + sim.sum(1, keepdims=True) - sim
            potential[np.ix_(g, p)] += np.divide(sim, denom, out=np.zeros_like(sim), where=denom > 1e-12)
    alignment = potential / np.maximum(gt_count + pr_count - potential, 1e-12)
    tp = np.zeros(len(ALPHAS))
    fn = np.zeros(len(ALPHAS))
    fp = np.zeros(len(ALPHAS))
    matches = np.zeros((len(ALPHAS), len(gt_ids), len(pr_ids)))
    for frame in frames:
        g, p, sim = cache[frame]
        if not len(g) or not len(p):
            fn += len(g)
            fp += len(p)
            continue
        score = alignment[np.ix_(g, p)] * sim
        rows, cols = linear_sum_assignment(-score)
        for a, alpha in enumerate(ALPHAS):
            ok = sim[rows, cols] >= alpha - np.finfo(float).eps
            mr, mc = rows[ok], cols[ok]
            tp[a] += len(mr)
            fn[a] += len(g) - len(mr)
            fp[a] += len(p) - len(mr)
            matches[a, g[mr], p[mc]] += 1
    det_a = tp / np.maximum(tp + fn + fp, 1)
    ass_a = np.zeros(len(ALPHAS))
    for a in range(len(ALPHAS)):
        m = matches[a]
        ass = m / np.maximum(gt_count + pr_count - m, 1)
        ass_a[a] = (m * ass).sum() / max(tp[a], 1)
    det_re = tp / np.maximum(tp + fn, 1)
    det_pr = tp / np.maximum(tp + fp, 1)
    values = np.sqrt(det_a * ass_a)
    return dict(HOTA=float(values.mean()), DetA=float(det_a.mean()), AssA=float(ass_a.mean()),
                DetRe=float(det_re.mean()), DetPr=float(det_pr.mean()), HOTA_alpha50=float(values[9]))


def evaluate(truth: Mapping[int, Frame], predicted: Mapping[int, Frame]) -> dict:
    return clear_mot(truth, predicted) | identity(truth, predicted) | hota(truth, predicted)


def group_by_frame(rows) -> dict[int, list[tuple[int, Box]]]:
    frames = defaultdict(list)
    for frame, identifier, box in rows:
        frames[frame].append((identifier, box))
    return frames
