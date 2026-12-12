"""Shot-cut detector for one H3 video latent, used by 'auto split'.

WHY THIS EXISTS
---------------
The temporal split is blind: it cuts the timeline every `chunk_length` frames
wherever that lands, and every seam pays an overlap cross-fade plus (in the
anchored standard path) a frame-0 keyframe pin. That is the right answer between
two takes of the SAME shot and the wrong one across a CUT: across a cut there is
nothing to reconcile, and pinning the new shot's first frame to the old shot's
last one drags the old picture into the new one. So 'auto split' asks this
module where the clip actually changes shot and puts the seams there.

The detector is a port of the one developed for the
Comfyui-MMH3-UltimateExtend plugin's `mmh3_shot_probe` module (same author, same
VAE, same latent layout), reduced to what a chunker needs: no report text, no
file loading, no node. The algorithm and every constant are kept as they were
measured there - see that module's docstring for the numbers behind them.

WHY IT COMPARES EVERY 5th TOKEN
-------------------------------
The H3 video latent's rows cover 1-4-4-4-4 pixel frames, so comparing ADJACENT
tokens is dominated by the grid: on a clip whose content never changes, the
median adjacent-token distance reads 0.65 at a group head against 0.10 at the
group's last row. Comparing each token with the one FIVE tokens back puts both
sides at the same phase, which cancels the grid; a real cut then reads 8.5x the
clip's own median while a quiet clip's strongest step reads 1.28x. Five tokens
is also the finest lattice a chunk seam may sit on (a chunk must start on a
group head), so nothing finer could be acted on anyway.

THE SHAPE OF A CUT. A step at token c makes exactly `stride` consecutive scores
hot (c compares c-5 against c, c+4 compares c-1 against c+4), so a cut is a
PLATEAU whose first token is the cut. `hot_runs` finds the plateaus,
`widen_runs` walks one boundary back over the single boundary a mid-token cut
dilutes, and `pick_cuts` keeps the ones long enough and far enough apart to be
shots.
"""

import math
import statistics

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
GROUP_TOKENS = 5

# a relative distance below this is numerical noise between two tokens of the
# same picture; ratios are measured against at least this value
SCORE_FLOOR = 1e-4

# consecutive hot boundaries that make a step rather than a blip (a real cut
# heats exactly GROUP_TOKENS of them)
MIN_RUN = 3

# how far a run may be widened back over a DIMMED boundary, and how dim still
# counts (a cut that lands inside a token dilutes the boundary that straddles it)
SHOULDER_OF_PEAK = 0.40
SHOULDER_MIN_RATIO = 2.0
SHOULDER_REACH = 1

# the second gate: a cut destroys the pooled LAYOUT, which shows up as a drop in
# the per-channel correlation across the boundary. Absolute, not relative -
# 0.85 means 'this is not the same picture'
CUT_CORR_GATE = 0.85
# ... but the layout gate only LOWERS the bar: a dip counts when it arrives
# with a step (ratio >= this), or when the pictures share no layout at all
# (r < CUT_CORR_HARD)
CUT_CORR_MIN_RATIO = 1.5
CUT_CORR_HARD = 0.55

# spatial pooling grid of the signature (cells per axis)
CUT_POOL = 4

CUT_THRESHOLD_DEFAULT = 4.0
CUT_MIN_SHOT_FRAMES_DEFAULT = 34


# ---------------------------------------------------------------------------
# the grid (pure)
# ---------------------------------------------------------------------------
def frames_for_tokens(n):
    """Pixel frames covered by the first `n` video latent tokens."""
    return sum(FRAME_PER_TOKEN[i % 5] for i in range(int(n)))


def tokens_for_frames(f):
    """Smallest token count whose cumulative frames reach at least `f`."""
    n, acc = 0, 0
    while acc < int(f):
        acc += FRAME_PER_TOKEN[n % 5]
        n += 1
    return n


def snap_to_grid(tok):
    """The group head nearest `tok` (half-way rounds up).

    A chunk may only start on a group head: a chunk that opened anywhere else
    would lay its own 1-4-4-4-4 pattern over an absolute grid that does not
    care, and every row inside it would sit a few frames off."""
    return GROUP_TOKENS * int((int(tok) + GROUP_TOKENS // 2) // GROUP_TOKENS)


# ---------------------------------------------------------------------------
# the detector (pure)
# ---------------------------------------------------------------------------
def token_signatures(video, pool=CUT_POOL):
    """One spatially pooled vector per video token, as nested float lists.

    Pooling, not averaging to a point: a cut between two shots of the same room
    barely moves the average colour but moves the layout, and a pool x pool grid
    of cell means keeps enough of the layout to see it."""
    import torch
    import torch.nn.functional as F

    v = video.detach().float()
    if v.dim() == 5:
        v = v[0]
    if v.dim() != 4:
        raise ValueError("expected [C, T, H, W] or [1, C, T, H, W] video latent, "
                         "got %r" % (tuple(video.shape),))
    ch, t, h, w = (int(s) for s in v.shape)
    p = max(1, min(int(pool or 1), h, w))
    with torch.no_grad():
        pooled = F.adaptive_avg_pool3d(v.unsqueeze(0), (t, p, p))[0]
        flat = pooled.permute(1, 0, 2, 3).reshape(t, ch * p * p)
    return flat.cpu().tolist()


def step_scores(signatures, stride=GROUP_TOKENS):
    """Distance between each token and the one `stride` tokens before it.

    Entry i is the step at token `i + stride`. Relative rather than absolute or
    cosine: ||a-b|| / mean(||a||,||b||) is 0 for the same picture, ~1.41 for two
    orthogonal ones and >1 when the magnitudes differ a lot."""
    stride = max(1, int(stride))
    out = []
    for i in range(stride, len(signatures)):
        a, b = signatures[i - stride], signatures[i]
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(x * x for x in b))
        diff = math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))
        out.append(diff / (0.5 * (na + nb) + 1e-12))
    return out


def corr_scores(signatures, channels, stride=GROUP_TOKENS):
    """Median per-channel correlation across a boundary, indexed like
    `step_scores`. 1.0 means 'the same picture', never a cut - which is what any
    boundary that cannot be scored returns."""
    stride = max(1, int(stride))
    channels = max(1, int(channels))
    if not signatures or len(signatures) <= stride:
        return []
    per = len(signatures[0]) // channels
    if per < 4:
        return [1.0] * (len(signatures) - stride)
    out = []
    for i in range(stride, len(signatures)):
        a, b = signatures[i - stride], signatures[i]
        rs = []
        for c in range(channels):
            sa = a[c * per:(c + 1) * per]
            sb = b[c * per:(c + 1) * per]
            ma = sum(sa) / per
            mb = sum(sb) / per
            da = [x - ma for x in sa]
            db = [x - mb for x in sb]
            na = math.sqrt(sum(x * x for x in da))
            nb = math.sqrt(sum(x * x for x in db))
            if na < 1e-9 or nb < 1e-9:
                continue
            rs.append(sum(x * y for x, y in zip(da, db)) / (na * nb))
        out.append(statistics.median(rs) if rs else 1.0)
    return out


def robust_ratios(scores, floor=SCORE_FLOOR):
    """Each score as a multiple of the clip's own MEDIAN step (its motion
    baseline), so one threshold means the same thing on a locked-off shot and on
    a handheld chase."""
    if not scores:
        return [], 0.0
    med = statistics.median(scores)
    base = max(float(med), float(floor))
    return [float(s) / base for s in scores], base


def layout_cut(corr_r, ratio):
    """Does this boundary's layout dip count as a cut? Only when the pictures
    stop correlating AND something moved enough to be a step, or when they share
    no layout at all."""
    r = float(corr_r)
    return bool(r < CUT_CORR_GATE
                and (float(ratio) >= CUT_CORR_MIN_RATIO or r < CUT_CORR_HARD))


def hot_runs(ratios, threshold, stride=GROUP_TOKENS, force=None):
    """Uninterrupted runs of hot boundaries as (start_token, end_token, peak)."""
    stride = max(1, int(stride))
    runs = []
    cur = None
    for i, r in enumerate(ratios):
        tok = i + stride
        above = float(r) >= float(threshold)
        if force is not None and i < len(force) and force[i]:
            above = True
        if above:
            if cur is None:
                cur = [tok, tok, float(r)]
            else:
                cur[1] = tok
                cur[2] = max(cur[2], float(r))
        elif cur is not None:
            runs.append(tuple(cur))
            cur = None
    if cur is not None:
        runs.append(tuple(cur))
    return runs


def widen_runs(runs, ratios, stride=GROUP_TOKENS, of_peak=SHOULDER_OF_PEAK,
               min_ratio=SHOULDER_MIN_RATIO, reach=SHOULDER_REACH, skip=()):
    """Grow each run by up to `reach` boundaries that are dim but not clean.

    A cut between two frames INSIDE a token dilutes exactly the boundary that
    straddles it, so the run starts one token late; absorbing that boundary back
    recovers up to four frames of placement. `reach` is 1 on purpose - the
    dilution can only ever touch the single straddling token."""
    stride = max(1, int(stride))
    reach = max(0, int(reach))
    skip = set(int(s) for s in (skip or ()))
    out = []
    for start, end, peak in runs:
        s, e = int(start), int(end)
        if s in skip:
            out.append((s, e, float(peak)))
            continue
        need = max(float(of_peak) * float(peak), float(min_ratio))
        for _ in range(reach):
            i = s - 1 - stride
            if i < 0 or float(ratios[i]) < need:
                break
            s -= 1
        for _ in range(reach):
            i = e + 1 - stride
            if i >= len(ratios) or float(ratios[i]) < need:
                break
            e += 1
        out.append((s, e, float(peak)))
    return out


def pick_cuts(runs, min_gap, n_tokens, min_run=MIN_RUN):
    """The runs that look like cuts: [(token, ratio, run_length)].

    `min_run` drops a lone hot boundary (noise); `min_gap` drops a 'shot' too
    short to be one, measured on both sides and resolved greedily by strength."""
    cands = []
    for start, end, peak in runs:
        if (end - start + 1) < int(min_run):
            continue
        if int(start) < int(min_gap) or (int(n_tokens) - int(start)) < int(min_gap):
            continue
        cands.append((int(start), float(peak), int(end) - int(start) + 1))
    cuts = []
    for tok, peak, length in sorted(cands, key=lambda p: -p[1]):
        if any(abs(tok - c[0]) < int(min_gap) for c in cuts):
            continue
        cuts.append((tok, peak, length))
    cuts.sort()
    return cuts


# ---------------------------------------------------------------------------
# what a chunker asks for
# ---------------------------------------------------------------------------
def find_cuts(video, threshold=CUT_THRESHOLD_DEFAULT,
              min_shot_frames=CUT_MIN_SHOT_FRAMES_DEFAULT, pool=CUT_POOL,
              tag=""):
    """Cut positions in one video latent, in time order.

    `video` is the [1, C, T, H, W] (or [C, T, H, W]) video latent - the one the
    caller is about to split, read BEFORE any chunk is sampled, so the detector
    sees the clip exactly as it arrived.

    Returns [{"token", "head", "exact", "ratio", "span", "corr"}]:
    `token` is the first token of the NEW shot, `head` the group head it snaps
    to (`exact` is True when the two are the same, i.e. the cut already sits on
    the grid and a seam there shares nothing).

    Empty on a clip with no cut, on one too short to score, and on any failure:
    a detector that can take a render down is worse than no detector, so the
    exception is printed and the caller falls back to an even split.
    """
    try:
        min_gap = max(1, tokens_for_frames(int(min_shot_frames)))
        sigs = token_signatures(video, pool=pool)
        n_tokens = len(sigs)
        scores = step_scores(sigs, GROUP_TOKENS)
        if len(scores) < 2:
            print("%s auto split: %d token(s) is too short to score - the "
                  "seams stay where an even split puts them"
                  % (tag, n_tokens))
            return []
        ratios, _base = robust_ratios(scores)
        # [1, C, T, H, W] and [C, T, H, W] alike
        channels = int(video.shape[-4])
        corr = corr_scores(sigs, channels, GROUP_TOKENS)
        if len(corr) != len(ratios):
            corr = [1.0] * len(ratios)
        force = [layout_cut(r, ratios[i] if i < len(ratios) else 0.0)
                 for i, r in enumerate(corr)]
        runs = hot_runs(ratios, threshold, GROUP_TOKENS, force=force)
        layout_starts = {int(s) for s, _e, _p in runs
                         if 0 <= int(s) - GROUP_TOKENS < len(force)
                         and force[int(s) - GROUP_TOKENS]}
        wide = widen_runs(runs, ratios, GROUP_TOKENS, skip=layout_starts)
        cuts = pick_cuts(wide, min_gap, n_tokens)
    except Exception as exc:                        # never take a render down
        print("%s shot-cut detection failed (%s: %s) - the seams stay where an "
              "even split puts them" % (tag, type(exc).__name__, exc))
        return []

    if not cuts:
        print("%s auto split: no shot cut - neither %gx the clip's median "
              "step nor a layout dip under r %g (min shot %d frames); the seams "
              "stay where an even split puts them"
              % (tag, float(threshold), CUT_CORR_GATE, int(min_shot_frames)))
        return []

    out = []
    for tok, ratio, span in cuts:
        head = snap_to_grid(tok)
        r = corr[int(tok) - GROUP_TOKENS] if 0 <= int(tok) - GROUP_TOKENS < len(corr) else None
        out.append({"token": int(tok), "head": int(head),
                    "exact": int(head) == int(tok),
                    "ratio": float(ratio), "span": int(span), "corr": r})
    parts = []
    for c in out:
        how = "on grid: the pieces butt there" if c["exact"] \
            else "off grid: the pieces bracket it, seam snapped to %d" % c["head"]
        seen = "" if c["corr"] is None else ", layout r %.2f" % float(c["corr"])
        parts.append("token %d (frame %d, %s) at %.1fx%s"
                     % (c["token"], frames_for_tokens(c["token"]), how,
                        c["ratio"], seen))
    print("%s auto split: %d shot cut(s) - %s"
          % (tag, len(out), "; ".join(parts)))
    return out
