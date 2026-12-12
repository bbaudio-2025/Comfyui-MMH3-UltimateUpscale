"""Per-step TEMPORAL tiled diffusion for 'MMH3 Ultimate Upscale'.

The second mechanism of the temporal axis, next to the chunked path the node has
always had:

  * 'standard'    - the chunks are SAMPLED one at a time to completion and the
                    neighbours are cross-faded afterwards. Two separate sampling
                    runs meet in the band, and those runs do not see the same
                    thing (the H3 packed sequence is bidirectionally attended, so
                    chunk i-1's tail sees only its own chunk's end while chunk
                    i's head sees further ahead). Nothing about the seam - mask,
                    band width, keyframe anchor - can close that gap, because the
                    gap is a difference of information sets, not a parameter.
  * 'tiled diff'  - ONE sampling run over the whole clip. Every denoising step
                    slices the packed AV latent into temporal WINDOWS, runs the
                    DiT once per window, and combines the window predictions into
                    a shared full-length buffer with the selected overlap rule.
                    Tiling removes the two-run gap by construction: every window
                    is handed the same x_t at every step, so the windows can only
                    disagree about what they predict, never about what they were
                    given.

                    One of the overlap rules, 'chained', is not a weight kernel:
                    a window's band with the ones before it is not averaged at
                    all - those rows belong to the EARLIEST window that covers
                    them and every later window writes only what lies past it. It
                    shares the run, the windows and the layout with the blending
                    rules, so it is a mode of the OVERLAP, not a temporal
                    mechanism of its own.

The windows are exactly the spans 'standard' would have sampled
(`compute_segments` in nodes.py): the same `chunk_length` / `temporal_overlap`
numbers, resolved once and handed here as (video token start, end) pairs.

Geometry
--------
Span lengths are VIDEO LATENT TOKEN ranges. Pixel-frame counts come from
FRAME_PER_TOKEN (1-4-4-4-4, 17 frames per 5 tokens). The audio stream is sliced
to the same pixel span (round(f * FRAME_RESCALE)), and both streams keep their
GLOBAL coordinates: each window's rows are cut straight out of the full packed
layout's position_ids, so the RoPE grid is the real one and the model's uneven
5-token period falls where it actually falls. Rebuilding the grid from the window
origin instead would restart that period and hand every window a different
geometry.

Overlap kernels (same names as ComfyUI's native context-window fuse_method)
--------------------------------------------------------------------------
  overlap-linear (default) - 1 everywhere except the band, where it ramps 0->1
                             (on every window but the first) and 1->0 (on every
                             window but the last). Only the shared rows are
                             blended, which is what the band is for.
  flat                     - 1 everywhere: the band is a plain average, so two
                             renditions sit at 50/50 in it.
  gaussian                 - a smooth falloff over the whole window (sigma n/4,
                             deliberately flatter than the spatial module's n/8
                             because a temporal window is short and 1-D).
  pyramid                  - the integer distance from the nearest window edge,
                             i.e. a triangle peaking at the middle.
  relative                 - the native 'relative' bias, i.e. the same triangle
                             normalized per row and accumulated as a running
                             weighted average. With static windows this is the
                             same average 'pyramid' produces (the native method
                             differs only for windows that change shape between
                             steps); it is offered because the menu mirrors the
                             native fuse_method list.
  chained                  - NOT a kernel: nothing is averaged. The band is split
                             between its two owners at its midpoint - the left
                             window keeps half of it as future context, the right
                             takes the other half as past context - and each row
                             keeps the prediction of the earliest window covering
                             it. Time order IS the mechanism here. Audio, which
                             every window sees whole, is still blended with the
                             'overlap-linear' profile.
"""

import torch

import comfy.utils
from comfy.ldm.minimax.model import FRAME_PER_TOKEN, FRAME_RESCALE, PackedLayout

LOG_PREFIX = "[MMH3-UltimateUpscale]"

# one full group: any 5 consecutive tokens cover the same 17 pixel frames
GROUP_TOKENS = 5
FRAMES_PER_GROUP = 17

# the two temporal mechanisms, in menu order. The chained handoff is NOT a third
# one: it runs the very same windows in the very same single run and differs only
# in how the shared rows are decided, so it lives in the overlap-mode menu.
MODE_STANDARD = "standard"
MODE_TILED = "tiled diff"
TEMPORAL_MODES = (MODE_STANDARD, MODE_TILED)
# the default is the mechanism the node has always had, so a workflow saved
# before this widget existed (or one whose value got lost) keeps its behaviour
MODE_DEFAULT = MODE_STANDARD

# The per-step method a window uses when the overlap is CHAINED: a window that
# hands rows forward instead of contributing to an average. It is one of the
# overlap modes rather than a third temporal mode, because the windows, the one
# run, the layout and the sampler are all identical to 'tiled diff' - only the
# combination of the shared rows changes.
CHAIN_METHOD = "chain"
OVERLAP_CHAINED = "chained"

# overlap rules; 'overlap-linear' is the default because it only touches the rows
# two windows actually share
OVERLAP_MODES = ("overlap-linear", "flat", "gaussian", "pyramid", "relative",
                 OVERLAP_CHAINED)
OVERLAP_MODE_DEFAULT = "overlap-linear"

_MODE_ALIASES = {
    "standard": MODE_STANDARD,
    "chunked": MODE_STANDARD,
    "chunks": MODE_STANDARD,
    "tiled diff": MODE_TILED,
    "tiled-diff": MODE_TILED,
    "tiled diffusion": MODE_TILED,
    "tiled": MODE_TILED,
    "tiled diff gaussian": MODE_TILED,
    "tiled diff uniform": MODE_TILED,
    # the spelling this widget carried while the chained rule was its own mode:
    # a saved workflow (or a hand-edited value) still lands on the mechanism it
    # meant, and `normalize_overlap_mode` reads the once-a-mode value below as
    # the 'chained' rule, so the pair still means what it said
    "chained diff": MODE_TILED,
    "chained-diff": MODE_TILED,
    "chained diffusion": MODE_TILED,
    "chained": MODE_TILED,
    "chain": MODE_TILED,
}

_OVERLAP_ALIASES = {
    "linear": OVERLAP_MODE_DEFAULT,
    "overlap linear": OVERLAP_MODE_DEFAULT,
    "uniform": "flat",
    "mean": "flat",
    "triangular": "pyramid",
    "triangle": "pyramid",
    # 'chained diff' used to be a temporal mode; its fusion rule is this one
    "chained diff": OVERLAP_CHAINED,
    "chained-diff": OVERLAP_CHAINED,
    "chained diffusion": OVERLAP_CHAINED,
    "chained-diffusion": OVERLAP_CHAINED,
    "chain diff": OVERLAP_CHAINED,
    "chain": OVERLAP_CHAINED,
}


def normalize_mode(raw):
    """The `temporal_tile_mode` widget -> one of TEMPORAL_MODES.

    An unrecognised value (or a None from a bundle written before the widget
    existed) reads as MODE_DEFAULT, which is the mode the combo shows for a
    missing value - the visible state is the one thing that must always be
    true."""
    txt = " ".join(str(raw if raw is not None else "").strip().lower().split())
    txt = txt.replace("_", " ")
    return _MODE_ALIASES.get(txt, MODE_DEFAULT)


def normalize_overlap_mode(raw):
    """The `tiled_overlap_mode` widget -> one of OVERLAP_MODES."""
    txt = " ".join(str(raw if raw is not None else "").strip().lower().split())
    txt = txt.replace("_", "-")
    txt = _OVERLAP_ALIASES.get(txt, txt)
    return txt if txt in OVERLAP_MODES else OVERLAP_MODE_DEFAULT


def is_tiled_mode(mode):
    """Does this mode run per-step windows (one sampling run) instead of chunks?"""
    return str(mode) == MODE_TILED


def method_of(overlap_mode):
    """The per-step method the wrapper branches on, read off the overlap rule."""
    return CHAIN_METHOD if normalize_overlap_mode(overlap_mode) == OVERLAP_CHAINED \
        else "tiled"



def overlap_tokens(frames):
    """Pixel frames of overlap -> video tokens, snapped to whole 17-frame groups."""
    return GROUP_TOKENS * max(0, int(round(int(frames) / float(FRAMES_PER_GROUP))))


def audio_overlap(frames):
    """The same band measured on the audio axis (40 Hz against 24 Hz)."""
    return max(0, int(round(int(frames) * FRAME_RESCALE)))


def _ceil2(x):
    """Round up to the next even number (the H3 2x2 spatial patch grid)."""
    return (x + 1) // 2 * 2


def _unwrap(value):
    """`c[...]` usually arrives already unwrapped, but a CONDRegular /
    CONDConstant wrapper must never reach the tiling code."""
    return value.cond if hasattr(value, "cond") else value


def token_frames(k):
    """Pixel frames covered by the first `k` video latent tokens."""
    return sum(FRAME_PER_TOKEN[i % 5] for i in range(int(k)))


def window_frames(k0, k1):
    """Pixel frames a token span covers."""
    return sum(FRAME_PER_TOKEN[i % 5] for i in range(int(k0), int(k1)))


def audio_span(k0, k1):
    """Audio latent frame range [a0, a1) for a video token span [k0, k1)."""
    return (round(token_frames(k0) * FRAME_RESCALE),
            round(token_frames(k1) * FRAME_RESCALE))


# ---------------------------------------------------------------------------
# overlap kernels
# ---------------------------------------------------------------------------
def window_weight(n, overlap, method, first, last):
    """1-D blending weight over one window's `n` rows.

    `overlap` is only read by 'overlap-linear' (the band width); the other
    kernels are profiles over the whole window. Normalization happens in the
    caller, so only the SHAPE matters here."""
    n = max(int(n), 1)
    method = str(method).strip().lower()
    if method == "flat":
        return torch.ones(n, dtype=torch.float32)
    if method == "pyramid":
        if n % 2 == 0:
            m = n // 2
            seq = list(range(1, m + 1)) + list(range(m, 0, -1))
        else:
            m = (n + 1) // 2
            seq = list(range(1, m)) + [m] + list(range(m - 1, 0, -1))
        return torch.tensor(seq, dtype=torch.float32)
    if method == "relative":
        # the native 'relative' bias: 1 at the middle, 0 at the edges, floored so
        # a row can never be excluded outright
        half = max((n - 1) / 2.0, 1e-2)
        x = torch.arange(n, dtype=torch.float32)
        return (1.0 - (x - (n - 1) / 2.0).abs() / half).clamp(min=1e-2)
    if method == "gaussian":
        sigma = max(n / 4.0, 1e-6)
        x = torch.arange(n, dtype=torch.float32) - (n - 1) / 2.0
        return torch.exp(-(x * x) / (2.0 * sigma * sigma))
    # overlap-linear
    w = torch.ones(n, dtype=torch.float32)
    ov = max(0, min(int(overlap), n))
    if ov > 0:
        if not first:
            w[:ov] = torch.linspace(1e-37, 1.0, ov)
        if not last:
            w[-ov:] = torch.linspace(1.0, 1e-37, ov)
    return w


# ---------------------------------------------------------------------------
# the window layout
# ---------------------------------------------------------------------------
class _TimeWindowLayout:
    """PackedLayout-compatible layout for ONE temporal window.

    The `video` segment carries only the window's tokens and the `audio` segment
    only the window's audio frames, and BOTH keep their global coordinates: their
    rows are cut straight out of the full layout's position_ids. Every OTHER
    segment (text / cond / cond_audio / ref_img / ref_audio) rides through whole -
    those are anchors rather than the target stream, and giving every window the
    same ones is what keeps the windows agreeing about what the clip is at all."""

    def __init__(self, full, T, k0, k1, audio_t, a0, a1, text_len):
        v = next(s for s in full.segments if s[2] == "video")
        frame_rows = (v[1] - v[0]) // int(T)
        Hp, Wp = full.signature[2], full.signature[3]
        assert Hp * Wp // 4 == frame_rows, (
            "the full layout's video span is %d rows for %d tokens, which is not "
            "the %dx%d patch grid" % (v[1] - v[0], T, Hp, Wp))

        pos, img_pos, img_upd, aud_pos, aud_upd, segments = [], [], [], [], [], []
        row = 0
        for a, b, kind in full.segments:
            p = full.position_ids[a:b]
            if kind == "video":
                p = p.reshape(T, frame_rows, 3)[k0:k1].reshape(-1, 3)
            elif kind == "audio":
                p = p.reshape(audio_t, 2, 3)[a0:a1].reshape(-1, 3)
            n = p.shape[0]
            pos.append(p)
            segments.append((row, row + n, kind))
            if kind in ("cond", "ref_img", "video"):
                img_pos.append(torch.arange(row, row + n))
                img_upd.append(torch.full((n,), kind == "video", dtype=torch.bool))
            elif kind in ("cond_audio", "ref_audio", "audio"):
                aud_pos.append(torch.arange(row, row + n))
                aud_upd.append(torch.full((n,), kind == "audio", dtype=torch.bool))
            row += n

        self.position_ids = torch.cat(pos)
        self.img_pos = torch.cat(img_pos)
        self.img_update = torch.cat(img_upd)
        self.audio_pos = torch.cat(aud_pos)
        self.audio_update = torch.cat(aud_upd)
        self.segments = segments
        self.seq_len = row
        # the model compares this against (text_len, latent_t, lat_h, lat_w,
        # audio_t) of the tensor it is handed - i.e. the WINDOW's lengths
        self.signature = (text_len, k1 - k0, Hp, Wp, a1 - a0)


# ---------------------------------------------------------------------------
# the model wrapper
# ---------------------------------------------------------------------------
class _StepCounter:
    """Advances once per sampling STEP, keyed on the timestep value.

    A sampler may call the model more than once per timestep (cond/uncond), and
    every call of one step has to see the SAME window layout - otherwise the
    windows move between the cond and uncond half of a CFG step."""

    def __init__(self):
        self._last = None
        self._n = 0

    def __call__(self, t):
        try:
            v = float(t.reshape(-1)[0]) if hasattr(t, "reshape") else float(t)
        except (TypeError, ValueError):
            v = None
        if v != self._last:
            self._last = v
            self._n += 1
        return self._n


class TemporalTiledDiffusion:
    """`model_function_wrapper` for a stage sampled as ONE latent.

    `bounds` are the `(k0, k1)` video-token spans to run, in order, as the
    chunker returns them: on the 5-token grid, overlapping by `overlap` tokens,
    and covering `[0, T)`. `inner` (optional) is a spatial per-step tiler: it then
    runs INSIDE each window, so space is tiled within the time window.
    `shift` (video tokens) makes the interior boundaries move from step to step so
    the boundary bias is averaged over the trajectory instead of accumulating on
    the same frames."""

    def __init__(self, cfg, bounds, inner=None, shift=0):
        self.cfg = dict(cfg)
        self.method = self.cfg.get("method") or "tiled"
        self.overlap_mode = normalize_overlap_mode(self.cfg.get("overlap_mode"))
        self.overlap = max(0, int(self.cfg.get("overlap") or 0))
        self.bounds = [(int(k0), int(k1)) for k0, k1 in bounds]
        self.inner = inner
        self.chained = str(self.method) == CHAIN_METHOD
        self.shift = max(0, int(shift))
        self._steps = _StepCounter()
        # (offset, stream shape) -> built windows; a dict because the offsets
        # repeat over the schedule, so each cut of the time axis is built once
        self._cache = {}
        self._logged = False

    # ── per (payload, shape) precomputation ─────────────────────────────────
    def _build(self, payload, c, T, H, W, audio_t, spans):
        text = _unwrap(c.get("c_crossattn"))
        text_len = text.shape[1] if text is not None and hasattr(text, "shape") else 0
        Hp, Wp = _ceil2(H), _ceil2(W)
        full = payload.get("layout")
        if full is None or full.signature != (text_len, T, Hp, Wp, audio_t):
            full = PackedLayout(text_len, T, Hp, Wp, audio_t,
                                keyframes=payload.get("keyframes"),
                                refs=payload.get("refs"))

        last = len(spans) - 1
        windows, weights, payloads = [], [], []
        a_ov = audio_overlap(self.overlap * FRAMES_PER_GROUP // GROUP_TOKENS)
        for i, (raw_k0, raw_k1) in enumerate(spans):
            k0 = max(0, min(int(raw_k0), T))
            k1 = max(k0, min(int(raw_k1), T))
            if k1 <= k0:
                continue
            a0, a1 = audio_span(k0, k1)
            # the first/last window are stretched to the stream ends so the audio
            # axis is covered exactly even if the latent's audio count is a frame
            # off round(frames * FRAME_RESCALE) (a VAE round trip can hand back
            # one more); without this a trailing frame belongs to no window and
            # would keep its noisy input
            if i == 0:
                a0 = 0
            if i == last:
                a1 = audio_t
            a0, a1 = max(0, min(int(a0), audio_t)), max(0, min(int(a1), audio_t))
            if a1 <= a0:
                a0, a1 = min(a0, max(audio_t - 1, 0)), audio_t
            windows.append((k0, k1, a0, a1))
            p = dict(payload)
            p["layout"] = _TimeWindowLayout(full, T, k0, k1, audio_t, a0, a1,
                                            text_len)
            payloads.append(p)
            weights.append((window_weight(k1 - k0, self.overlap, self.overlap_mode,
                                          i == 0, i == last),
                            window_weight(a1 - a0, a_ov, self.overlap_mode,
                                          i == 0, i == last)))

        if not self._logged:
            self._logged = True
            px = window_frames(0, T)
            lens = [window_frames(k0, k1) for k0, k1, _a0, _a1 in windows] or [0]
            how = ("each row keeps the earliest window's prediction, the shared "
                   "band is split between its two owners, nothing blended"
                   if self.chained else "overlap kernel '%s'" % self.overlap_mode)
            print("%s temporal tiling '%s': %d window(s) of %d-%d pixel frames "
                  "over %d token(s) / %d pixel frames, band %d token(s) / %d "
                  "frames, %s; audio %d frame(s)"
                  % (LOG_PREFIX, self.cfg.get("mode"), len(windows), min(lens),
                     max(lens), T, px, self.overlap,
                     self.overlap * FRAMES_PER_GROUP // GROUP_TOKENS, how,
                     audio_t))
        return windows, weights, payloads

    # ── the wrapper itself ─────────────────────────────────────────────────
    def __call__(self, model_function, args):
        x = args["input"]
        t = args["timestep"]
        c = args["c"]
        branches = args.get("cond_or_uncond") or [0] * x.shape[0]

        payload = _unwrap(c.get("minimax_payload"))
        if payload is None:
            raise ValueError("temporal tiling only works with the MiniMax H3 model.")
        if _unwrap(c.get("control")) is not None:
            raise ValueError(
                "temporal tiling does not support controlnet conditioning - the "
                "control patch is a whole-canvas hint with no windowed form. "
                "Disconnect the Fun Controlnet params, or set temporal tile mode "
                "back to 'standard'.")

        streams = comfy.utils.unpack_latents(x, c["latent_shapes"])
        video = streams[0]
        audio = streams[1] if len(streams) > 1 else None
        _, _, T, H, W = video.shape
        audio_t = audio.shape[-1] if audio is not None else 0

        # the offset only changes the window LAYOUT, never `x_t`: every window is
        # still cut out of the same `x` inside one forward, so the one-run
        # property of this mode is untouched
        off = _shift_offset(self._steps(t), self.shift, GROUP_TOKENS) if self.shift else 0
        spans = self.bounds if off == 0 else shift_bounds(self.bounds, off)
        key = (off, T, H, W, audio_t)
        entry = self._cache.get(key)
        if entry is None or entry[0] is not payload:
            entry = (payload,) + self._build(payload, c, T, H, W, audio_t, spans)
            self._cache[key] = entry
        _, windows, weights, payloads = entry

        dm = _unwrap(c.get("denoise_mask"))
        adm = _unwrap(c.get("audio_denoise_mask"))
        to_base = dict(c.get("transformer_options") or {})
        uuids = to_base.get("uuids")

        tiny = torch.finfo(video.dtype).tiny
        last_w = len(windows) - 1
        outs_v, outs_a = [], []
        for j in range(video.shape[0]):
            to = dict(to_base)
            to["cond_or_uncond"] = [branches[j]]
            if uuids is not None:
                to["uuids"] = [uuids[j]]
            buf = torch.zeros_like(video[j:j + 1])
            # the video weight lives on the TIME axis of the latent (dim 2), so
            # `wsum` broadcasts against (B, C, T, H, W) rather than against the
            # flat (B, C, 2, audio_t) audio buffer
            wsum = torch.zeros((1, 1, T, 1, 1), device=video.device, dtype=video.dtype)
            abuf = torch.zeros_like(audio[j:j + 1]) if audio is not None else None
            asum = (torch.zeros((1, 1, 1, audio_t), device=video.device,
                                dtype=video.dtype) if audio is not None else None)
            # the 'chained' rule: how far the windows BEFORE this one already
            # write, in video tokens
            reach = 0
            for i, (k0, k1, a0, a1) in enumerate(windows):
                wv, wa = weights[i]
                wv = wv.to(device=video.device, dtype=video.dtype)
                v_t = video[j:j + 1, :, k0:k1]
                xt_parts = [v_t]
                if audio is not None:
                    xt_parts.append(audio[j:j + 1, :, :, a0:a1])
                # the shapes come back from pack_latents itself, so the window's
                # packed layout and the slices below can never disagree
                x_t, shapes_t = comfy.utils.pack_latents(xt_parts)
                c_t = dict(c)
                c_t["minimax_payload"] = payloads[i]
                c_t["latent_shapes"] = shapes_t
                c_t["transformer_options"] = to
                if dm is not None:
                    # the H3 model consumes the mask itself (velocity scale +
                    # per-row timestep), so a window must get its own slice
                    c_t["denoise_mask"] = dm[j:j + 1, :, k0:k1]
                if adm is not None:
                    c_t["audio_denoise_mask"] = adm[j:j + 1, :, :, a0:a1]
                # `inner` (the spatial per-step tiler) reads exactly this dict, so
                # it nests here rather than wrapping the whole thing
                inner_args = {"input": x_t, "timestep": t[j:j + 1], "c": c_t,
                              "cond_or_uncond": [branches[j]]}
                if self.inner is not None:
                    res = comfy.utils.unpack_latents(
                        self.inner(model_function, inner_args), shapes_t)
                else:
                    res = comfy.utils.unpack_latents(
                        model_function(x_t, t[j:j + 1], **c_t), shapes_t)
                v_out = res[0]
                a_out = res[1] if len(res) > 1 else None
                if self.chained:
                    # the rows an earlier window writes keep ITS prediction for
                    # this step - this window's opinion about them is dropped, not
                    # averaged in, so the band cannot hold two renditions. The
                    # ownership boundary sits INSIDE the band: each side keeps half
                    # of it, so neither owner writes a row it has no context for.
                    # The widths are read from the SPANS rather than from
                    # `self.overlap`, so rows can never be left to no window (and
                    # would keep their noise).
                    ov_l = 0 if i == 0 else max(0, windows[i - 1][1] - k0)
                    ov_r = 0 if i == last_w else max(0, k1 - windows[i + 1][0])
                    cut = k0 if i == 0 else max(k0 + (ov_l - ov_l // 2), reach)
                    end = k1 if i == last_w else k1 - ov_r // 2
                    if end > cut:
                        buf[:, :, cut:end] = v_out[:, :, cut - k0:end - k0]
                        wsum[:, :, cut:end] = 1
                        reach = end
                else:
                    buf[:, :, k0:k1] += v_out * wv[None, None, :, None, None]
                    wsum[:, :, k0:k1] += wv.reshape(1, 1, -1, 1, 1)
                if a_out is not None:
                    wa = wa.to(device=a_out.device, dtype=a_out.dtype)
                    abuf[..., a0:a1] += a_out * wa[None, None, None, :]
                    asum[..., a0:a1] += wa
            got_v = buf / wsum.clamp(min=tiny)
            miss_v = (wsum <= 0).expand_as(got_v)
            outs_v.append(torch.where(miss_v, video[j:j + 1], got_v))
            if audio is not None:
                got_a = abuf / asum.clamp(min=tiny)
                miss_a = (asum <= 0).expand_as(got_a)
                outs_a.append(torch.where(miss_a, audio[j:j + 1], got_a))
        parts = [torch.cat(outs_v)]
        if audio is not None:
            parts.append(torch.cat(outs_a))
        out, _ = comfy.utils.pack_latents(parts)
        return out


# ---------------------------------------------------------------------------
# per-step window shift
# ---------------------------------------------------------------------------
# A tiled run cuts the time axis at the SAME token positions on every step, so a
# row near a boundary is predicted, for the whole schedule, from a window missing
# one of its two sides. That bias is aligned to the boundary, which is why it
# reads as a visible step in detail every N frames. Moving the boundaries step by
# step means a different row lands near the boundary each time.
#
# The BAND IS NOT RESIZED: every interior boundary moves by the same offset, so
# each interior overlap keeps the width it had; only the first and last window
# change length, and neither has a seam at its outer end.
SHIFT_MAX_GROUPS = 2


def shift_room(bounds, overlap):
    """How far the interior boundaries may move, in video tokens (a multiple of
    GROUP_TOKENS; 0 means 'cannot shift at all')."""
    spans = [(int(a), int(b)) for a, b in bounds]
    if len(spans) < 3:
        return 0
    ov = max(0, int(overlap))
    slack = min(spans[0][1] - spans[0][0],
                spans[-1][1] - spans[-1][0]) - (ov + GROUP_TOKENS)
    if slack < GROUP_TOKENS:
        return 0
    return GROUP_TOKENS * min(SHIFT_MAX_GROUPS, slack // GROUP_TOKENS)


def shift_bounds(bounds, offset):
    """`bounds` with every INTERIOR boundary moved by `offset` tokens.

    Both ends of the covered range stay put, so the windows cover [0, T) exactly
    and every interior overlap keeps the width it had."""
    spans = [(int(a), int(b)) for a, b in bounds]
    off = int(offset)
    if len(spans) < 3 or off == 0:
        return spans
    end = spans[-1][1]
    out = [(0, spans[0][1] + off)]
    for k0, k1 in spans[1:-1]:
        out.append((k0 + off, k1 + off))
    out.append((spans[-1][0] + off, end))
    return out


def _van_der_corput(n):
    """Fraction in [0, 1) whose successive values land on a fresh phase of the
    grid (0, 1/2, 1/4, 3/4, ...) - the order the shifts are applied in."""
    x, denom = 0.0, 1.0
    n = int(max(0, n))
    while n:
        denom *= 2.0
        n, rem = divmod(n, 2)
        x += rem / denom
    return x


def _shift_offset(step, room, group):
    """The offset (video tokens) a step uses, given the room it may move."""
    levels = int(room) // max(1, int(group))
    if levels <= 0:
        return 0
    return int(group) * min(levels, int(_van_der_corput(int(step)) * (levels + 1)))


# ---------------------------------------------------------------------------
# install
# ---------------------------------------------------------------------------
def describe(cfg, bounds):
    """One line for the node log."""
    lens = [window_frames(int(k0), int(k1)) for k0, k1 in bounds] or [0]
    band = int(cfg.get("overlap") or 0)
    return ("temporal tiling '%s': %d window(s) of %d-%d pixel frames (%s), "
            "overlap rule '%s', band %d token(s) / %d pixel frames"
            % (cfg.get("mode"), len(lens), min(lens), max(lens),
               "even" if min(lens) == max(lens) else "balanced",
               cfg.get("overlap_mode"), band,
               window_frames(0, band)))


def install_temporal_tiling(model, cfg, bounds, inner=None, shift=False,
                            tag=LOG_PREFIX):
    """Clone `model` with the per-step temporal tiling wrapper installed.

    Cloned so the caller's model stays free of the wrapper (it may be shared with
    other nodes). `inner` is a spatial per-step tiler, which then runs inside each
    time window."""
    spans = [(int(k0), int(k1)) for k0, k1 in bounds]
    if str(cfg.get("method")) == CHAIN_METHOD:
        # the 'chained' rule hands a row to the EARLIEST window that covers it, so
        # time order IS the mechanism
        ordered = sorted(spans)
        if ordered != spans:
            print("%s temporal tiling: the 'chained' overlap rule runs the windows "
                  "in time order" % tag)
        spans = ordered
    if len(spans) < 2:
        raise ValueError("temporal tiling needs at least two windows, got %d"
                         % len(spans))
    too_short = [s for s in spans if s[1] - s[0] <= int(cfg["overlap"])]
    if too_short:
        raise ValueError(
            "temporal tiling: window(s) %r are no longer than the %d-token "
            "overlap, so they could not advance" % (too_short, int(cfg["overlap"])))
    room = 0
    if shift:
        room = shift_room(spans, cfg["overlap"])
        if room <= 0:
            print("%s temporal tiling: the boundary shift is ON, but the first "
                  "and last window have no room above the shortest legal window - "
                  "the boundaries stay where they are" % tag)
        else:
            print("%s temporal tiling: the window boundaries move by up to %d "
                  "token(s) (%d pixel frames) per step; the band stays %d "
                  "token(s) wide"
                  % (tag, room, window_frames(0, room), int(cfg["overlap"])))
    impl = TemporalTiledDiffusion(cfg, spans, inner=inner, shift=room)
    patched = model.clone()
    patched.set_model_unet_function_wrapper(impl)
    print("%s %s" % (tag, describe(cfg, spans)))
    print("%s temporal tiling replaces the chunked stage: ONE sampling run, every "
          "window sees the same x_t at every step%s"
          % (tag, ", with the spatial tiling nested inside each window"
             if inner is not None else ""))
    if str(cfg.get("method")) == CHAIN_METHOD:
        h = int(cfg["overlap"]) // 2
        print("%s overlap rule 'chained': each row keeps the prediction of the "
              "earliest window covering it (time order, nothing averaged); the "
              "%d-token band is split %d/%d - the right window takes %d token(s) "
              "as past context, the left keeps %d as future - so neither side of "
              "the seam writes a row it has no context for"
              % (tag, int(cfg["overlap"]), int(cfg["overlap"]) - h, h,
                 int(cfg["overlap"]) - h, h))
    return patched
