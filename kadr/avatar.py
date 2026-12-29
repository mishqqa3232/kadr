"""2D character & AI-avatar animation extensions for `type: puppet`:
  1. Rigid Euclidean regions (`rigid`) — Procrustes best-fit rotation + translation (scale = 1) so faces, collars and
     hands never deform like rubber/jelly while joints around them bend smoothly.
  2. Hinged cutout limbs (`limbs`) — splits an arm/limb out of a single flat PNG with a circular joint cap and
     multi-scale harmonic `(RGB, A)` clean-plate inpainting of the hole left on the torso (no manual cloth patch layers).
  3. Multi-pose takes (`takes`) — energy-preserving directional cross-swap between generated poses.
  4. Deterministic secondary motion chains (`chains`) — fixed-step PBD with exact segment length preservation, angular
     bend limits, moving body disc/capsule collisions, and checkpoint caching for random-access & parallel rendering.
  5. 2D live face (`face` + `pose`) — auto-sampled skin eyelids & natural blink, target `look_at` gaze with clamping and
     eye-leads-head anticipation, `film.poses` channels driving pins/sprites/masks, and speech visemes from `film.words`.
"""
import functools, math, os
import numpy as np
from PIL import Image


def _wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _smooth01(u):
    u = min(1.0, max(0.0, float(u)))
    return u * u * (3.0 - 2.0 * u)


def _seg_dist_vec(pts, a, b):
    """Point-to-segment distance from (N, 2) `pts` to segment `a -> b`."""
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    abx, aby = bx - ax, by - ay
    l2 = abx * abx + aby * aby
    if l2 <= 1e-9:
        return np.hypot(pts[:, 0] - ax, pts[:, 1] - ay)
    t = np.clip(((pts[:, 0] - ax) * abx + (pts[:, 1] - ay) * aby) / l2, 0.0, 1.0)
    px, py = ax + t * abx, ay + t * aby
    return np.hypot(pts[:, 0] - px, pts[:, 1] - py)


# ==============================================================================
# 1. Rigid Euclidean zones (`rigid`)
# ==============================================================================

RIGID_KEYS = {'id', 'pin', 'pins', 'at', 'radius', 'box', 'feather'}


def parse_rigid(F, L, lid, out, pin_idx):
    raw = L.get('rigid')
    out['rigid'] = []
    if not raw:
        return
    entries = []
    if isinstance(raw, dict):
        entries = [(str(k), v) for k, v in raw.items()]
    elif isinstance(raw, (list, tuple)):
        for i, item in enumerate(raw):
            if isinstance(item, str):
                entries.append((item, {'pin': item}))
            else:
                nm = str(item.get('id', f'r{i}')) if isinstance(item, dict) else f'r{i}'
                entries.append((nm, item))
    else:
        F.issue('error', 'rigid: нужен список или словарь жёстких зон ({pin, radius} или {box: [x0, y0, x1, y1]})', f'{lid}.rigid')
        return

    for rname, spec in entries:
        where = f'{lid}.rigid.{rname}'
        if isinstance(spec, str):
            spec = {'pin': spec}
        if not isinstance(spec, dict):
            F.issue('error', 'жёсткая зона должна быть словарём {pin, radius} или {box: [x0, y0, x1, y1]}', where)
            continue
        for k in spec:
            if k not in RIGID_KEYS:
                F.issue('error', f'неизвестное поле «{k}» в rigid; есть pin, pins, at, radius, box, feather', where, k, RIGID_KEYS)
        feather = max(1.0, float(spec.get('feather', 20.0)))
        radius = float(spec.get('radius', 72.0))
        p_indices = []
        if 'pin' in spec:
            pn = str(spec['pin'])
            if pn not in pin_idx:
                F.issue('error', f'в pins слоя нет булавки «{pn}»', where, pn, set(pin_idx))
                continue
            p_indices = [pin_idx[pn]]
        elif 'pins' in spec:
            if not isinstance(spec['pins'], (list, tuple)) or not spec['pins']:
                F.issue('error', 'pins в rigid: список имён булавок', where)
                continue
            bad = False
            for pn in spec['pins']:
                if str(pn) not in pin_idx:
                    F.issue('error', f'в pins слоя нет булавки «{pn}»', where, str(pn), set(pin_idx))
                    bad = True
                else:
                    p_indices.append(pin_idx[str(pn)])
            if bad:
                continue
        box = None
        at_pt = None
        if 'box' in spec:
            bx = spec['box']
            if not (isinstance(bx, (list, tuple)) and len(bx) == 4):
                F.issue('error', 'box в rigid: нужно [x0, y0, x1, y1] в px картинки', where)
                continue
            box = tuple(float(c) for c in bx)
        elif 'at' in spec:
            ap = spec['at']
            if not (isinstance(ap, (list, tuple)) and len(ap) == 2):
                F.issue('error', 'at в rigid: нужно [x, y] в px картинки', where)
                continue
            at_pt = (float(ap[0]), float(ap[1]))
        elif not p_indices:
            F.issue('error', 'жёсткой зоне нужно указать pin, pins, at: [x, y] или box: [x0, y0, x1, y1]', where)
            continue
        out['rigid'].append({
            'name': rname, 'pins': tuple(p_indices), 'at': at_pt,
            'radius': max(1.0, radius), 'box': box, 'feather': feather,
        })


def _rigid_weights_for_puppet(pup, L):
    """Precompute per-vertex rigid blend weights and core indices once per (Puppet, rigid specs)."""
    specs = L.get('rigid')
    if not specs or not len(pup.V):
        return ()
    key = tuple((z['pins'], z['at'], z['radius'], z['box'], z['feather']) for z in specs)
    cached = getattr(pup, '_rigid_cache', None)
    if cached is not None and cached[0] == key:
        return cached[1]
    V = pup.V
    built = []
    for z in specs:
        r, fth = z['radius'], max(1e-4, z['feather'])
        if z['box'] is not None:
            x0, y0, x1, y1 = z['box']
            dx = np.maximum(0.0, np.maximum(x0 - V[:, 0], V[:, 0] - x1))
            dy = np.maximum(0.0, np.maximum(y0 - V[:, 1], V[:, 1] - y1))
            dist = np.hypot(dx, dy)
        elif z['at'] is not None:
            dist = np.hypot(V[:, 0] - z['at'][0], V[:, 1] - z['at'][1]) - r
        elif len(z['pins']) == 1:
            p0 = pup.at[z['pins'][0]]
            dist = np.hypot(V[:, 0] - p0[0], V[:, 1] - p0[1]) - r
        else:
            pts_p = [pup.at[i] for i in z['pins']]
            dist = np.full(len(V), 1e9, float)
            for a, b in zip(pts_p, pts_p[1:]):
                dist = np.minimum(dist, _seg_dist_vec(V, a, b) - r)
        u = np.clip(1.0 - np.maximum(0.0, dist) / fth, 0.0, 1.0)
        w = u * u * (3.0 - 2.0 * u)
        core = np.nonzero(w >= 0.5)[0]
        if len(core) < 3:
            core = np.nonzero(w > 0.02)[0]
        if len(core) >= 2:
            built.append((w, core, z['pins']))
    pup._rigid_cache = (key, tuple(built))
    return built


def solve_puppet(pup, L, to):
    """Solve ARAP mesh and enforce exact 2D Euclidean rigidity (rotation + translation, scale = 1.0) on `rigid` zones."""
    P = pup.solve(to)
    zones = _rigid_weights_for_puppet(pup, L) if L is not None else ()
    if not zones:
        return P
    V = pup.V
    to_arr = np.asarray(to, float).reshape(-1, 2)
    P = P.copy()
    for w, core, p_ids in zones:
        wc = w[core]
        wsum = float(wc.sum())
        if wsum <= 1e-9:
            continue
        A = V[core]
        B = P[core]
        if len(p_ids) >= 2:
            p0, p1 = p_ids[0], p_ids[-1]
            da = pup.at[p1] - pup.at[p0]
            db = to_arr[p1] - to_arr[p0]
            if math.hypot(da[0], da[1]) > 1e-5 and math.hypot(db[0], db[1]) > 1e-5:
                th = math.atan2(db[1], db[0]) - math.atan2(da[1], da[0])
            else:
                th = 0.0
            co, si = math.cos(th), math.sin(th)
            R = np.array([[co, -si], [si, co]])
            anc_a, anc_b = pup.at[p0], to_arr[p0]
            Prig = (V - anc_a) @ R.T + anc_b
        else:
            cA = (A * wc[:, None]).sum(0) / wsum
            cB = (B * wc[:, None]).sum(0) / wsum
            dA, dB = A - cA, B - cB
            cross = float((wc * (dA[:, 0] * dB[:, 1] - dA[:, 1] * dB[:, 0])).sum())
            dot = float((wc * (dA[:, 0] * dB[:, 0] + dA[:, 1] * dB[:, 1])).sum())
            th = math.atan2(cross, dot) if (abs(cross) + abs(dot)) > 1e-9 else 0.0
            co, si = math.cos(th), math.sin(th)
            R = np.array([[co, -si], [si, co]])
            if len(p_ids) == 1:
                p0 = p_ids[0]
                Prig = (V - pup.at[p0]) @ R.T + to_arr[p0]
            else:
                Prig = (V - cA) @ R.T + cB
        mask = w > 1e-5
        wm = w[mask, None]
        P[mask] = P[mask] * (1.0 - wm) + Prig[mask] * wm
    return P


# ==============================================================================
# 2. Hinged cutout limbs with automatic clean-plate harmonic inpainting (`limbs`)
# ==============================================================================

LIMB_KEYS = {'id', 'pins', 'pivot', 'poly', 'd', 'box', 'width', 'overlap', 'inpaint', 'under', 'rigid'}


def parse_limbs(F, L, lid, out, pin_idx):
    raw = L.get('limbs')
    out['limbs'] = []
    if not raw:
        return
    entries = []
    if isinstance(raw, dict):
        entries = [(str(k), v) for k, v in raw.items()]
    elif isinstance(raw, (list, tuple)):
        for i, item in enumerate(raw):
            nm = str(item.get('id', f'limb{i}')) if isinstance(item, dict) else f'limb{i}'
            entries.append((nm, item))
    else:
        F.issue('error', 'limbs: нужен словарь или список конечностей {arm_r: {pins: [shoulder, elbow, wrist], width: 44}}', f'{lid}.limbs')
        return

    for lname, spec in entries:
        where = f'{lid}.limbs.{lname}'
        if not isinstance(spec, dict):
            F.issue('error', 'конечность в limbs должна быть словарём', where)
            continue
        for k in spec:
            if k not in LIMB_KEYS:
                F.issue('error', f'неизвестное поле «{k}» в limbs; есть pins, pivot, poly, d, box, width, overlap, inpaint, under, rigid', where, k, LIMB_KEYS)
        pnames = spec.get('pins')
        if not (isinstance(pnames, (list, tuple)) and len(pnames) >= 2):
            F.issue('error', 'pins в limbs — список хотя бы из двух булавок конечности (например [shoulder, elbow, wrist])', where)
            continue
        p_ids = []
        bad = False
        for pn in pnames:
            if str(pn) not in pin_idx:
                F.issue('error', f'в pins слоя нет булавки «{pn}»', where, str(pn), set(pin_idx))
                bad = True
            else:
                p_ids.append(pin_idx[str(pn)])
        if bad:
            continue
        # Also include any auxiliary IK tip attached to a chain whose root/end matches these pins
        for ch in out.get('ik') or ():
            if ch['tip_aux'] and ch['end'] in p_ids and ch['tip'] not in p_ids:
                p_ids.append(ch['tip'])
        piv_raw = spec.get('pivot', pnames[0])
        if isinstance(piv_raw, str):
            if piv_raw not in pin_idx:
                F.issue('error', f'pivot: в pins слоя нет булавки «{piv_raw}»', where, piv_raw, set(pin_idx))
                continue
            piv_pt = out['pin_at'][pin_idx[piv_raw]]
            piv_idx = pin_idx[piv_raw]
        elif isinstance(piv_raw, (list, tuple)) and len(piv_raw) == 2:
            piv_pt = (float(piv_raw[0]), float(piv_raw[1]))
            piv_idx = p_ids[0]
        else:
            F.issue('error', 'pivot в limbs: имя корневой булавки или [x, y]', where)
            continue
        poly = None
        if 'poly' in spec:
            if not (isinstance(spec['poly'], (list, tuple)) and len(spec['poly']) >= 3):
                F.issue('error', 'poly в limbs: список из ≥ 3 точек [[x, y], …]', where)
                continue
            poly = tuple((float(pt[0]), float(pt[1])) for pt in spec['poly'])
        svg_d = str(spec['d']) if 'd' in spec else None
        box = tuple(float(c) for c in spec['box']) if ('box' in spec and isinstance(spec['box'], (list, tuple)) and len(spec['box']) == 4) else None
        width = max(4.0, float(spec.get('width', 46.0)))
        overlap = max(2.0, float(spec.get('overlap', width * 0.48)))
        out['limbs'].append({
            'name': lname, 'pins': tuple(p_ids), 'pivot': piv_pt, 'pivot_idx': piv_idx,
            'poly': poly, 'd': svg_d, 'box': box, 'width': width, 'overlap': overlap,
            'inpaint': bool(spec.get('inpaint', True)), 'under': bool(spec.get('under', False)),
            'rigid': bool(spec.get('rigid', False)),
        })


def _rasterize_limb_mask(w, h, limb, pin_at):
    """Build float32 0..1 mask of the cut-out limb in picture coordinates."""
    import skia
    buf = np.zeros((h, w, 4), np.uint8)
    surf = skia.Surface(buf, colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType)
    c = surf.getCanvas()
    paint = skia.Paint(AntiAlias=True, Color=skia.ColorWHITE, Style=skia.Paint.kFill_Style)
    if limb['d']:
        path = skia.Path.MakeFromSVGString(limb['d'])
        if path is not None:
            c.drawPath(path, paint)
    elif limb['poly']:
        path = skia.Path()
        pts = limb['poly']
        path.moveTo(pts[0][0], pts[0][1])
        for px, py in pts[1:]:
            path.lineTo(px, py)
        path.close()
        c.drawPath(path, paint)
    elif limb['box']:
        x0, y0, x1, y1 = limb['box']
        c.drawRect(skia.Rect.MakeLTRB(x0, y0, x1, y1), paint)
    else:
        # Automatic capsule chain along the limb's rest-pose pins
        sp = skia.Paint(AntiAlias=True, Color=skia.ColorWHITE, Style=skia.Paint.kStroke_Style,
                        StrokeWidth=float(limb['width']), StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join)
        path = skia.Path()
        pts = [pin_at[i] for i in limb['pins']]
        path.moveTo(float(pts[0][0]), float(pts[0][1]))
        for px, py in pts[1:]:
            path.lineTo(float(px), float(py))
        c.drawPath(path, sp)
    surf.flushAndSubmit()
    return buf[..., 3].astype(np.float32) / 255.0


def _harmonic_inpaint_rgba(rgba_u8, hole_mask):
    """Multi-scale pyramid harmonic boundary diffusion over `(R*A, G*A, B*A, A)`.
    Fills torso regions crossed by the limb with matching surrounding cloth/skin while turning portions of the limb
    that extended into transparent air back into clean empty alpha, preserving the torso silhouette edge."""
    if not hole_mask.any():
        return rgba_u8
    f = rgba_u8.astype(np.float32) / 255.0
    pm = np.empty_like(f)
    pm[..., :3] = f[..., :3] * f[..., 3:]
    pm[..., 3] = f[..., 3]

    def solve_level(arr, msk, iters):
        H, W = msk.shape
        if not msk.any():
            return arr
        cur = arr.copy()
        # Seed interior with mean of valid boundary neighbours if available
        ys, xs = np.nonzero(msk)
        y0, y1 = max(0, int(ys.min()) - 2), min(H, int(ys.max()) + 3)
        x0, x1 = max(0, int(xs.min()) - 2), min(W, int(xs.max()) + 3)
        sub = cur[y0:y1, x0:x1].copy()
        sm = msk[y0:y1, x0:x1]
        # Pad 1 px around sub-box by edge replication for fast vectorised 4/8-neighbour relaxation
        for _ in range(iters):
            p = np.pad(sub, ((1, 1), (1, 1), (0, 0)), mode='edge')
            avg = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) * 0.2
            avg += (p[:-2, :-2] + p[:-2, 2:] + p[2:, :-2] + p[2:, 2:]) * 0.05
            sub[sm] = avg[sm]
        cur[y0:y1, x0:x1] = sub
        return cur

    # Build 4-level pyramid (1, 1/2, 1/4, 1/8)
    levels = [(pm, hole_mask)]
    for _ in range(3):
        prev_arr, prev_m = levels[-1]
        ph, pw = prev_arr.shape[:2]
        if min(ph, pw) < 16:
            break
        nh, nw = max(2, ph // 2), max(2, pw // 2)
        im_m = Image.fromarray((prev_m.astype(np.float32) * 255.0).astype(np.uint8), 'L').resize((nw, nh), Image.BILINEAR)
        nm = np.asarray(im_m) > 96
        # Downsample known pixels weighted by known mask so removed limb colour never bleeds into the clean plate!
        known = (~prev_m).astype(np.float32)
        w_down = np.asarray(Image.fromarray(known, 'F').resize((nw, nh), Image.BILINEAR), np.float32)
        chs = []
        for c in range(4):
            num = np.asarray(Image.fromarray(prev_arr[..., c] * known, 'F').resize((nw, nh), Image.BILINEAR), np.float32)
            chs.append(np.where(w_down > 1e-4, num / np.maximum(w_down, 1e-4), 0.0))
        narr = np.stack(chs, -1)
        nm = nm | (w_down <= 1e-4)
        levels.append((narr, nm))

    # Solve from coarsest to finest
    coarse_arr, coarse_m = levels[-1]
    known_c = ~coarse_m
    if known_c.any():
        coarse_arr = coarse_arr.copy()
        coarse_arr[coarse_m] = coarse_arr[known_c].mean(0)
    cur = solve_level(coarse_arr, coarse_m, 48)
    for lvl in range(len(levels) - 2, -1, -1):
        orig_arr, orig_m = levels[lvl]
        th, tw = orig_arr.shape[:2]
        up = np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(cur[..., c]), 'F').resize((tw, th), Image.BILINEAR), np.float32) for c in range(4)], -1)
        merged = orig_arr.copy()
        merged[orig_m] = up[orig_m]
        cur = solve_level(merged, orig_m, 20)

    out = rgba_u8.copy()
    a_fill = cur[..., 3]
    # Crisp silhouette reconstruction where torso meets transparent background
    a_sharp = np.clip((a_fill - 0.42) / 0.16, 0.0, 1.0)
    rgb_fill = cur[..., :3] / np.maximum(a_fill[..., None], 1e-4)
    out_f = f.copy()
    hm = hole_mask
    out_f[hm, :3] = np.clip(rgb_fill[hm], 0.0, 1.0)
    out_f[hm, 3] = a_sharp[hm]
    return np.clip(np.round(out_f * 255.0), 0, 255).astype(np.uint8)


def _premul_skia_pair(rgba_u8):
    import skia
    pm = rgba_u8.astype(np.float32)
    pm[..., :3] *= pm[..., 3:] / 255.0
    pm = np.ascontiguousarray(np.round(pm).astype(np.uint8))
    img = skia.Image.fromarray(pm, colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType, copy=True)
    return img, img.withDefaultMipmaps()


_LIMB_RIG_CACHE = {}


def limb_rig_of(L, src_override=None):
    """Build and cache separated torso clean-plate Puppet + per-limb Puppets once per character asset."""
    from .puppet import Puppet, _alpha
    src = src_override or L['src']
    limbs = L['limbs']
    pin_at = tuple(map(tuple, L['pin_at']))
    lkey = (src, os.path.getmtime(src), L['cutout'], L['mesh'], pin_at,
            tuple((lb['name'], lb['pins'], lb['pivot'], lb['poly'], lb['d'], lb['box'], lb['width'], lb['overlap'], lb['inpaint'], lb['under'], lb['rigid']) for lb in limbs))
    hit = _LIMB_RIG_CACHE.get(lkey)
    if hit is not None:
        return hit
    if len(_LIMB_RIG_CACHE) > 16:
        _LIMB_RIG_CACHE.clear()

    rgba = np.asarray(Image.open(src).convert('RGBA')).copy()
    if L['cutout']:
        rgba[..., 3] = np.round(_alpha(src, True) * 255.0).astype(np.uint8)
    h, w = rgba.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    base_rgba = rgba.copy()
    limb_entries = []
    limb_only_pins = set()

    for lb in limbs:
        m_raw = _rasterize_limb_mask(w, h, lb, pin_at)
        px, py = lb['pivot']
        ov = lb['overlap']
        d_piv = np.hypot(xx - px, yy - py)
        joint_disc = np.clip((ov + 1.5 - d_piv) / 3.0, 0.0, 1.0)
        m_limb = np.clip(np.maximum(m_raw, joint_disc * (m_raw > 0.01)), 0.0, 1.0)
        # Expand joint cap inside the opaque character near the pivot so rotation never reveals a notch
        m_cap = np.clip((ov - d_piv) / 2.5, 0.0, 1.0)
        m_extract = np.maximum(m_raw, m_cap)

        limb_rgba = rgba.copy()
        limb_rgba[..., 3] = np.round(rgba[..., 3].astype(np.float32) * m_extract).astype(np.uint8)
        limb_alpha = limb_rgba[..., 3].astype(np.float32) / 255.0
        lp_indices = list(lb['pins'])
        if lb['pivot_idx'] not in lp_indices:
            lp_indices.insert(0, lb['pivot_idx'])
        # Automatically attach any secondary `chains` (cuff, sleeve, strap) rooted on this limb so they move with the limb!
        for ch_s in L.get('chains') or ():
            if ch_s['pins'] and ch_s['pins'][0] in lp_indices:
                for cpi in ch_s['pins'][1:]:
                    if cpi not in lp_indices:
                        lp_indices.append(cpi)
        l_pins = [pin_at[i] for i in lp_indices]
        l_pup = Puppet(limb_alpha, L['mesh'], l_pins)
        limb_entries.append({
            'spec': lb, 'pup': l_pup, 'pin_indices': tuple(lp_indices),
            'tex': _premul_skia_pair(limb_rgba),
        })

        for pi in lp_indices:
            if pi != lb['pivot_idx']:
                limb_only_pins.add(pi)
        # Clean-plate / erase the moved limb from the torso outside the pivot socket
        hole = (m_raw > 0.25) & (d_piv > ov * 0.42)
        if lb['inpaint']:
            # Dilate hole by 2 px so anti-aliased limb outline doesn't ghost on the clean plate
            hole_img = Image.fromarray((hole.astype(np.uint8) * 255), 'L')
            from PIL import ImageFilter
            hole_dil = np.asarray(hole_img.filter(ImageFilter.MaxFilter(5))) > 128
            base_rgba = _harmonic_inpaint_rgba(base_rgba, hole_dil)
        else:
            base_rgba[hole, 3] = 0

    torso_pin_indices = [i for i in range(len(pin_at)) if i not in limb_only_pins]
    if not torso_pin_indices:
        torso_pin_indices = [0]
    t_pins = [pin_at[i] for i in torso_pin_indices]
    torso_alpha = base_rgba[..., 3].astype(np.float32) / 255.0
    torso_pup = Puppet(torso_alpha, L['mesh'], t_pins)
    # Remap rigid zones onto torso_pup
    torso_map = {old_i: new_i for new_i, old_i in enumerate(torso_pin_indices)}
    torso_rigid = []
    for rz in L.get('rigid') or ():
        mapped_pins = tuple(torso_map[p] for p in rz['pins'] if p in torso_map)
        if rz['box'] is not None or rz['at'] is not None or mapped_pins:
            torso_rigid.append({**rz, 'pins': mapped_pins})

    hit = {
        'torso_pup': torso_pup,
        'torso_pins': tuple(torso_pin_indices),
        'torso_tex': _premul_skia_pair(base_rgba),
        'torso_L': {'rigid': torso_rigid},
        'limbs': tuple(limb_entries),
        'clean_rgba': base_rgba,
    }
    _LIMB_RIG_CACHE[lkey] = hit
    return hit


# ==============================================================================
# 3. Deterministic secondary motion chains (`chains`)
# ==============================================================================

CHAIN_KEYS = {'id', 'pins', 'parent_pin', 'stiffness', 'damping', 'gravity', 'bend_limit', 'collide'}
COLLIDE_KEYS = {'pin', 'at', 'from', 'to', 'radius'}
SIM_DT = 1.0 / 120.0
SNAP_STRIDE = 8


def parse_chains(F, L, lid, out, pin_idx):
    raw = L.get('chains')
    out['chains'] = []
    if not raw:
        return
    entries = []
    if isinstance(raw, dict):
        entries = [(str(k), v) for k, v in raw.items()]
    elif isinstance(raw, (list, tuple)):
        for i, item in enumerate(raw):
            nm = str(item.get('id', f'ch{i}')) if isinstance(item, dict) else f'ch{i}'
            entries.append((nm, item))
    else:
        F.issue('error', 'chains: нужен словарь или список цепочек {cuff: {pins: [wrist, cuff1, cuff2]}}', f'{lid}.chains')
        return

    ik_parent_of = {}
    for ikc in out.get('ik') or ():
        ik_parent_of[ikc['end']] = ikc['mid']
        ik_parent_of[ikc['tip']] = ikc['mid']
        ik_parent_of[ikc['mid']] = ikc['root']

    for cname, spec in entries:
        where = f'{lid}.chains.{cname}'
        if not isinstance(spec, dict):
            F.issue('error', 'цепочка вторичного движения должна быть словарём {pins: [...]}', where)
            continue
        for k in spec:
            if k not in CHAIN_KEYS:
                F.issue('error', f'неизвестное поле «{k}» в chains; есть pins, parent_pin, stiffness, damping, gravity, bend_limit, collide', where, k, CHAIN_KEYS)
        pnames = spec.get('pins')
        if not (isinstance(pnames, (list, tuple)) and len(pnames) >= 2):
            F.issue('error', 'pins в chains: список минимум из двух булавок [корень, свободный_конец, …]', where)
            continue
        p_ids = []
        bad = False
        for pn in pnames:
            if str(pn) not in pin_idx:
                F.issue('error', f'в pins слоя нет булавки «{pn}»', where, str(pn), set(pin_idx))
                bad = True
            else:
                p_ids.append(pin_idx[str(pn)])
        if bad:
            continue
        par_idx = None
        if 'parent_pin' in spec and spec['parent_pin'] is not None:
            ppn = str(spec['parent_pin'])
            if ppn not in pin_idx:
                F.issue('error', f'parent_pin: в pins слоя нет булавки «{ppn}»', where, ppn, set(pin_idx))
                continue
            par_idx = pin_idx[ppn]
        elif p_ids[0] in ik_parent_of:
            par_idx = ik_parent_of[p_ids[0]]

        pts0 = [out['pin_at'][i] for i in p_ids]
        seg_lens = []
        rest_angles = []
        prev_th = None
        if par_idx is not None:
            pp0 = out['pin_at'][par_idx]
            if math.hypot(pts0[0][0] - pp0[0], pts0[0][1] - pp0[1]) > 1e-4:
                prev_th = math.atan2(pts0[0][1] - pp0[1], pts0[0][0] - pp0[0])
        for a, b in zip(pts0, pts0[1:]):
            ln = math.hypot(b[0] - a[0], b[1] - a[1])
            if ln < 1e-3:
                F.issue('error', 'точки цепочки chains совпадают в исходной позе: длины звеньев должны быть > 0', where)
                bad = True
                break
            th = math.atan2(b[1] - a[1], b[0] - a[0])
            seg_lens.append(ln)
            rest_angles.append(th if prev_th is None else _wrap_pi(th - prev_th))
            prev_th = th
        if bad:
            continue

        bl = spec.get('bend_limit')
        bend_lim = None
        if bl is not None:
            if isinstance(bl, (list, tuple)) and len(bl) == 2:
                lo_d, hi_d = float(bl[0]), float(bl[1])
                if lo_d > hi_d:
                    lo_d, hi_d = hi_d, lo_d
                bend_lim = (math.radians(lo_d), math.radians(hi_d))
            else:
                md = abs(float(bl))
                bend_lim = (-math.radians(md), math.radians(md))

        grav = spec.get('gravity', [0.0, 0.0])
        if isinstance(grav, (int, float)):
            grav = (0.0, float(grav))
        else:
            grav = (float(grav[0]), float(grav[1]))

        colliders = []
        for ci, col in enumerate(spec.get('collide') or ()):
            cw = f'{where}.collide[{ci}]'
            if not isinstance(col, dict) or 'radius' not in col:
                F.issue('error', 'элемент collide: словарь с radius и pin | at | (from, to)', cw)
                continue
            for ck in col:
                if ck not in COLLIDE_KEYS:
                    F.issue('error', f'неизвестное поле «{ck}» в collide; есть pin, at, from, to, radius', cw, ck, COLLIDE_KEYS)
            rad = max(0.5, float(col['radius']))
            if 'from' in col and 'to' in col:
                fa, fb = str(col['from']), str(col['to'])
                if fa not in pin_idx or fb not in pin_idx:
                    F.issue('error', f'в collide capsule нет булавок «{fa}»/«{fb}» в pins', cw)
                    continue
                colliders.append(('capsule', pin_idx[fa], pin_idx[fb], rad))
            elif 'pin' in col:
                cpn = str(col['pin'])
                if cpn not in pin_idx:
                    F.issue('error', f'в collide нет булавки «{cpn}» в pins', cw, cpn, set(pin_idx))
                    continue
                colliders.append(('pin_disc', pin_idx[cpn], rad))
            elif 'at' in col and isinstance(col['at'], (list, tuple)) and len(col['at']) == 2:
                colliders.append(('static_disc', (float(col['at'][0]), float(col['at'][1])), rad))
            else:
                F.issue('error', 'в collide укажите pin, at: [x, y] или пару from/to для капсулы тела', cw)

        out['chains'].append({
            'name': cname, 'pins': tuple(p_ids), 'parent_pin': par_idx,
            'has_parent_angle': (par_idx is not None and math.hypot(pts0[0][0] - out['pin_at'][par_idx][0], pts0[0][1] - out['pin_at'][par_idx][1]) > 1e-4),
            'lens': tuple(seg_lens), 'rest_dth': tuple(rest_angles),
            'stiffness': max(0.0, float(spec.get('stiffness', 22.0))),
            'damping': max(0.0, float(spec.get('damping', 6.5))),
            'gravity': grav, 'bend_lim': bend_lim, 'collide': tuple(colliders),
        })


def _push_out_colliders(px, py, colliders, primary):
    """Push `(px, py)` outside all body disc & capsule colliders; returns `(nx, ny, hit_bool)`."""
    hit = False
    for col in colliders:
        kind = col[0]
        if kind == 'pin_disc':
            cx, cy = primary[col[1]]
            r = col[2]
        elif kind == 'static_disc':
            (cx, cy), r = col[1], col[2]
        else:
            ax, ay = primary[col[1]]
            bx, by = primary[col[2]]
            r = col[3]
            abx, aby = bx - ax, by - ay
            l2 = abx * abx + aby * aby
            u = 0.0 if l2 <= 1e-9 else min(1.0, max(0.0, ((px - ax) * abx + (py - ay) * aby) / l2))
            cx, cy = ax + u * abx, ay + u * aby
        dx, dy = px - cx, py - cy
        d = math.hypot(dx, dy)
        if d < r:
            hit = True
            if d > 1e-6:
                px, py = cx + dx / d * r, cy + dy / d * r
            else:
                px, py = cx + r, cy
    return px, py, hit


def _point_clear(px, py, colliders, primary, eps=1e-3):
    for col in colliders:
        kind = col[0]
        if kind == 'pin_disc':
            cx, cy = primary[col[1]]
            r = col[2]
        elif kind == 'static_disc':
            (cx, cy), r = col[1], col[2]
        else:
            ax, ay = primary[col[1]]
            bx, by = primary[col[2]]
            r = col[3]
            abx, aby = bx - ax, by - ay
            l2 = abx * abx + aby * aby
            u = 0.0 if l2 <= 1e-9 else min(1.0, max(0.0, ((px - ax) * abx + (py - ay) * aby) / l2))
            cx, cy = ax + u * abx, ay + u * aby
        if math.hypot(px - cx, py - cy) < r - eps:
            return False
    return True


def _step_one_chain(ch, state_p, state_v, primary, dt):
    """Advance one PBD secondary chain by `dt`: root pin `pins[0]` stays locked to `primary[pins[0]]` while child links
    preserve exact segment lengths, obey angular `bend_lim` and slide outside body `collide` shapes."""
    p_ids = ch['pins']
    m = len(p_ids)
    new_p = [None] * m
    new_v = [None] * m
    # Root is 100% locked to primary/IK target (hand/wrist never drifts off button!)
    root_xy = primary[p_ids[0]]
    new_p[0] = (float(root_xy[0]), float(root_xy[1]))
    new_v[0] = (0.0, 0.0)

    prev_th = None
    if ch['has_parent_angle']:
        pp = primary[ch['parent_pin']]
        if math.hypot(new_p[0][0] - pp[0], new_p[0][1] - pp[1]) > 1e-5:
            prev_th = math.atan2(new_p[0][1] - pp[1], new_p[0][0] - pp[0])

    dmp = math.exp(-ch['damping'] * dt)
    k_ang = 1.0 - math.exp(-ch['stiffness'] * dt)
    gx, gy = ch['gravity']
    blim = ch['bend_lim']
    cols = ch['collide']

    for j in range(1, m):
        L_seg = ch['lens'][j - 1]
        dth0 = ch['rest_dth'][j - 1]
        th_goal = dth0 if prev_th is None else (prev_th + dth0)
        anc = new_p[j - 1]

        px0, py0 = state_p[j]
        vx0, vy0 = state_v[j]
        # Second-order angular/positional spring force + gravity so cuff/hair carries true momentum & overshoots on stop
        rx = anc[0] + L_seg * math.cos(th_goal)
        ry = anc[1] + L_seg * math.sin(th_goal)
        ax_f = gx + ch['stiffness'] * (rx - px0)
        ay_f = gy + ch['stiffness'] * (ry - py0)
        vx = (vx0 + ax_f * dt) * dmp
        vy = (vy0 + ay_f * dt) * dmp
        cx = px0 + vx * dt
        cy = py0 + vy * dt

        if cols:
            cx, cy, _ = _push_out_colliders(cx, cy, cols, primary)

        th = math.atan2(cy - anc[1], cx - anc[0]) if math.hypot(cx - anc[0], cy - anc[1]) > 1e-6 else th_goal
        if blim is not None:
            dth = _wrap_pi(th - th_goal)
            dth = max(blim[0], min(blim[1], dth))
            th = th_goal + dth

        fx = anc[0] + L_seg * math.cos(th)
        fy = anc[1] + L_seg * math.sin(th)

        # If projecting back onto the exact circle of radius `L_seg` re-entered a body collider, sweep along the circle
        # within `bend_lim` to the nearest collision-free angle so length == L_seg AND collider clearance both hold!
        if cols and not _point_clear(fx, fy, cols, primary):
            best_th = None
            for step_deg in range(4, 176, 4):
                dr = math.radians(step_deg)
                for sgn in (1.0, -1.0):
                    cand_th = th + sgn * dr
                    if blim is not None:
                        cd = _wrap_pi(cand_th - th_goal)
                        if cd < blim[0] - 1e-6 or cd > blim[1] + 1e-6:
                            continue
                    tx = anc[0] + L_seg * math.cos(cand_th)
                    ty = anc[1] + L_seg * math.sin(cand_th)
                    if _point_clear(tx, ty, cols, primary):
                        best_th = cand_th
                        break
                if best_th is not None:
                    break
            if best_th is not None:
                th = best_th
                fx = anc[0] + L_seg * math.cos(th)
                fy = anc[1] + L_seg * math.sin(th)

        new_p[j] = (fx, fy)
        new_v[j] = ((fx - px0) / dt, (fy - py0) / dt)
        prev_th = th

    return tuple(new_p), tuple(new_v)


def eval_chains(F, L, t, primary_fn, cur_primary):
    """Deterministically evaluate all secondary `chains` at film time `t` using fixed-step `SIM_DT` simulation from
    `L['in']` and snapshot checkpoints every `SNAP_STRIDE` steps (identical across sequential, random-access & parallel runs)."""
    chains = L.get('chains')
    if not chains:
        return cur_primary
    t0 = float(L.get('in', 0.0))
    out = list(cur_primary)
    if t <= t0 + 1e-7:
        return out

    cache = L.setdefault('_chain_snaps', {})
    if len(cache) > 512:
        # Keep checkpoint 0 and recent checkpoints bounded
        keep = {k: cache[k] for k in sorted(cache)[:64]}
        cache.clear()
        cache.update(keep)

    if 0 not in cache:
        init_p = primary_fn(t0)
        snap0 = tuple(
            (tuple((float(init_p[idx][0]), float(init_p[idx][1])) for idx in ch['pins']),
             tuple((0.0, 0.0) for _ in ch['pins']))
            for ch in chains
        )
        cache[0] = snap0

    step_f = max(0.0, (float(t) - t0) / SIM_DT)
    k_lo = int(math.floor(step_f))
    frac = step_f - k_lo
    k_need = k_lo + (1 if frac > 1e-6 else 0)

    cp = (k_lo // SNAP_STRIDE) * SNAP_STRIDE
    while cp > 0 and cp not in cache:
        cp -= SNAP_STRIDE
    state = cache[cp]
    # Fast-forward from exact last evaluated step when frames/sub-samples advance monotonically
    last_pair = L.get('_chain_last')
    if last_pair is not None and cp < last_pair[0] <= k_lo:
        cp, state = last_pair

    state_at_lo = state if cp == k_lo else None
    for s in range(cp + 1, k_need + 1):
        tau = t0 + s * SIM_DT
        prim_s = cur_primary if abs(tau - t) <= 1e-7 else primary_fn(tau)
        nxt = []
        for ci, ch in enumerate(chains):
            sp, sv = state[ci]
            np_, nv_ = _step_one_chain(ch, sp, sv, prim_s, SIM_DT)
            nxt.append((np_, nv_))
        state = tuple(nxt)
        if s % SNAP_STRIDE == 0:
            cache[s] = state
        if s == k_lo:
            state_at_lo = state

    if state_at_lo is None:
        state_at_lo = state
    L['_chain_last'] = (k_lo, state_at_lo)

    for ci, ch in enumerate(chains):
        p_lo = state_at_lo[ci][0]
        p_hi = state[ci][0]
        # Root stays strictly at `cur_primary` at exact time `t`; free nodes blend smoothly across `frac` and re-project length
        prev_xy = cur_primary[ch['pins'][0]]
        for j in range(1, len(ch['pins'])):
            idx = ch['pins'][j]
            if frac <= 1e-6:
                bx, by = p_lo[j]
            else:
                # Slerp angle around `prev_xy` so sub-frame interpolation also preserves exact segment length `lens[j-1]`!
                a0 = math.atan2(p_lo[j][1] - p_lo[j - 1][1], p_lo[j][0] - p_lo[j - 1][0])
                a1 = math.atan2(p_hi[j][1] - p_hi[j - 1][1], p_hi[j][0] - p_hi[j - 1][0])
                ang = a0 + frac * _wrap_pi(a1 - a0)
                L_seg = ch['lens'][j - 1]
                bx = prev_xy[0] + L_seg * math.cos(ang)
                by = prev_xy[1] + L_seg * math.sin(ang)
            out[idx] = (bx, by)
            prev_xy = (bx, by)
    return out


# ==============================================================================
# 4. 2D Live Face (`face` + `pose`) & Speech Visemes & Multi-Pose `takes`
# ==============================================================================

FACE_KEYS = {'pose', 'blink', 'breath', 'voice', 'look_at', 'eyes', 'brows', 'mouth', 'head', 'sprites'}
EYE_KEYS = {'at', 'r', 'radius', 'pupil', 'pupil_r', 'pupil_color', 'skin', 'lash', 'max_gaze'}
LOOK_KEYS = {'layer', 'at', 'anchor', 'offset', 'to', 'space', 'max_eye', 'max_head', 'eye_lag', 'head_lag'}
MOUTH_KEYS = {'at', 'size', 'color', 'lip_color', 'style', 'sprites', 'mask', 'gain'}
HEAD_KEYS = {'pin', 'at', 'radius', 'turn_px'}
TAKE_KEYS = {'at', 'src', 'transition', 'push'}

VISEME_ORDER = ('rest', 'A', 'O', 'E', 'M', 'F', 'C')


def _char_viseme(ch):
    c = ch.lower()
    if c in 'аяa':
        return 'A', 1.65
    if c in 'оёуюouqw':
        return 'O', 1.60
    if c in 'эеиыeiy':
        return 'E', 1.55
    if c in 'мбпmbp':
        return 'M', 0.90
    if c in 'вфvf':
        return 'F', 0.95
    if c in 'ьъh':
        return None
    if c.isalpha():
        return 'C', 1.00
    return None


def viseme_at(F, t, voice_src=None):
    """Determine `(viseme_code, openness_0_to_1)` at film time `t` from `film.words` timing alignment and optional
    `voice` audio envelope (`amp`). Closed-lip labials (`M`) keep openness 0 even while voice energy rings."""
    vis = 'rest'
    base_open = 0.0
    words = getattr(F, 'words', None) or ()
    for _, ws, we, raw_w in words:
        if ws - 0.015 <= t <= we + 0.02:
            dur = max(0.02, we - ws)
            u = min(0.9999, max(0.0, (t - ws) / dur))
            clusters = []
            for ch in raw_w:
                got = _char_viseme(ch)
                if got is not None:
                    if clusters and clusters[-1][0] == got[0]:
                        clusters[-1] = (got[0], clusters[-1][1] + got[1] * 0.45)
                    else:
                        clusters.append(got)
            if not clusters:
                vis, base_open = 'A', 0.65
            else:
                tot_w = sum(w for _, w in clusters)
                target = u * tot_w
                acc = 0.0
                for vcode, vw in clusters:
                    if target <= acc + vw + 1e-9:
                        vis = vcode
                        local_u = (target - acc) / max(vw, 1e-6)
                        env_w = math.sin(math.pi * min(1.0, max(0.0, local_u))) ** 0.35
                        base_open = {'A': 0.95, 'O': 0.82, 'E': 0.68, 'C': 0.38, 'F': 0.22, 'M': 0.0}[vcode] * (0.55 + 0.45 * env_w)
                        break
                    acc += vw
            break

    if F is not None and voice_src:
        try:
            from . import sound
            a_val = float(sound.amp(F, t, voice_src, fall=0.06))
            if vis == 'rest':
                if a_val > 0.10:
                    vis = 'A' if a_val > 0.45 else 'C'
                    base_open = min(1.0, a_val * 1.15)
            elif vis == 'M':
                base_open = 0.0
            else:
                base_open = base_open * (0.45 + 0.75 * min(1.0, a_val * 1.4)) if a_val > 0.02 else base_open * 0.65
        except Exception:
            pass
    return vis, min(1.0, max(0.0, base_open))


def parse_takes(F, L, lid, out):
    raw = L.get('takes')
    out['takes'] = []
    if not raw:
        return
    if not isinstance(raw, (list, tuple)):
        F.issue('error', 'takes: список смен поз [{at: 0, src: pose1.png}, {at: "event:hit", src: pose2.png, transition: 0.08}]', f'{lid}.takes')
        return
    parsed = []
    for i, item in enumerate(raw):
        tw = f'{lid}.takes[{i}]'
        if not isinstance(item, dict) or 'src' not in item:
            F.issue('error', 'элемент takes: словарь {at: время, src: файл.png}', tw)
            continue
        for k in item:
            if k not in TAKE_KEYS:
                F.issue('error', f'неизвестное поле «{k}» в takes; есть at, src, transition, push', tw, k, TAKE_KEYS)
        ts = F.time(item.get('at', 0.0), tw)
        sp = F.resolve(str(item['src']))
        if not os.path.isfile(sp):
            F.issue('error', f'нет файла {item["src"]}', tw)
            continue
        tr = max(0.0, float(item.get('transition', 0.08)))
        push = item.get('push', [14.0, -4.0])
        if not (isinstance(push, (list, tuple)) and len(push) == 2):
            F.issue('error', 'push в takes: сдвиг импульса [dx, dy] в px', tw)
            push = (14.0, -4.0)
        parsed.append({'at': float(ts), 'src': sp, 'transition': tr, 'push': (float(push[0]), float(push[1]))})
    parsed.sort(key=lambda x: x['at'])
    out['takes'] = parsed


def parse_face(F, L, lid, out, pin_idx):
    from .doc import color
    from .puppet import _parse_ik_target
    raw = L.get('face')
    pose_name = str(L.get('pose', '')).strip() or None
    out['pose_name'] = pose_name
    out['face'] = None
    if not raw and not pose_name:
        return
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        F.issue('error', 'face: нужен словарь настроек лица {look_at, eyes, mouth, voice, …}', f'{lid}.face')
        return
    where = f'{lid}.face'
    for k in raw:
        if k not in FACE_KEYS:
            F.issue('error', f'неизвестное поле «{k}» в face; есть {", ".join(sorted(FACE_KEYS))}', where, k, FACE_KEYS)

    pname = str(raw.get('pose', pose_name or lid)).strip()
    out['pose_name'] = pname

    look_cfg = None
    if 'look_at' in raw and raw['look_at'] is not None:
        lk = raw['look_at']
        lw = f'{where}.look_at'
        if isinstance(lk, dict) and any(k in lk for k in ('max_eye', 'max_head', 'eye_lag', 'head_lag')):
            for k in lk:
                if k not in LOOK_KEYS:
                    F.issue('error', f'неизвестное поле «{k}» в face.look_at', lw, k, LOOK_KEYS)
            sub = {k: lk[k] for k in ('layer', 'at', 'anchor', 'offset', 'to', 'space') if k in lk}
            tg = _parse_ik_target(F, lid, sub if sub else lk.get('layer'), str(lk.get('space', 'world')), lw)
            look_cfg = {
                'target': tg,
                'max_eye': max(0.5, float(lk.get('max_eye', 7.0))),
                'max_head': max(0.0, float(lk.get('max_head', 14.0))),
                'eye_lag': max(0.0, float(lk.get('eye_lag', 0.03))),
                'head_lag': max(0.0, float(lk.get('head_lag', 0.16))),
            }
        else:
            tg = _parse_ik_target(F, lid, lk, 'world', lw)
            look_cfg = {'target': tg, 'max_eye': 7.0, 'max_head': 14.0, 'eye_lag': 0.03, 'head_lag': 0.16}

    eyes = []
    for ei, ey in enumerate(raw.get('eyes') or ()):
        ew = f'{where}.eyes[{ei}]'
        if not isinstance(ey, dict) or not (isinstance(ey.get('at'), (list, tuple)) and len(ey['at']) == 2):
            F.issue('error', 'глазу в face.eyes нужно поле at: [x, y] в px картинки', ew)
            continue
        for k in ey:
            if k not in EYE_KEYS:
                F.issue('error', f'неизвестное поле «{k}» в face.eyes', ew, k, EYE_KEYS)
        at_xy = (float(ey['at'][0]), float(ey['at'][1]))
        rr = ey.get('r', ey.get('radius', [16.0, 11.0]))
        rx, ry = (float(rr[0]), float(rr[1])) if isinstance(rr, (list, tuple)) else (float(rr), float(rr) * 0.72)
        pup_xy = tuple(float(c) for c in ey['pupil']) if isinstance(ey.get('pupil'), (list, tuple)) else at_xy
        pup_r = float(ey.get('pupil_r', min(rx, ry) * 0.48))
        pcol = color(ey.get('pupil_color', '#151a22')) if ey.get('pupil_color') is not None else None
        skin_raw = ey.get('skin', 'auto')
        skin_col = None if skin_raw == 'auto' else color(skin_raw)
        lash_col = color(ey.get('lash', '#1c1614'))
        mg = float(ey['max_gaze']) if 'max_gaze' in ey else None
        eyes.append({
            'at': at_xy, 'r': (max(2.0, rx), max(2.0, ry)), 'pupil': pup_xy,
            'pupil_r': max(1.0, pup_r), 'pupil_color': pcol, 'skin': skin_col,
            'lash': lash_col, 'max_gaze': mg,
        })

    head_cfg = None
    hraw = raw.get('head')
    if isinstance(hraw, dict):
        for k in hraw:
            if k not in HEAD_KEYS:
                F.issue('error', f'неизвестное поле «{k}» в face.head; есть pin, at, radius, turn_px', f'{where}.head', k, HEAD_KEYS)
        hpin = pin_idx.get(str(hraw['pin'])) if 'pin' in hraw else pin_idx.get('head')
        hat = tuple(float(c) for c in hraw['at']) if isinstance(hraw.get('at'), (list, tuple)) else (out['pin_at'][hpin] if hpin is not None else None)
        head_cfg = {'pin': hpin, 'at': hat, 'radius': float(hraw.get('radius', 95.0)), 'turn_px': float(hraw.get('turn_px', 14.0))}
    elif 'head' in pin_idx:
        head_cfg = {'pin': pin_idx['head'], 'at': out['pin_at'][pin_idx['head']], 'radius': 95.0, 'turn_px': 14.0}

    mouth_cfg = None
    mraw = raw.get('mouth')
    if isinstance(mraw, dict):
        mw = f'{where}.mouth'
        for k in mraw:
            if k not in MOUTH_KEYS:
                F.issue('error', f'неизвестное поле «{k}» в face.mouth', mw, k, MOUTH_KEYS)
        mat = tuple(float(c) for c in mraw['at']) if isinstance(mraw.get('at'), (list, tuple)) else (out['pin_at'][pin_idx['mouth']] if 'mouth' in pin_idx else None)
        msz = tuple(float(c) for c in mraw.get('size', [36.0, 22.0]))
        mspr = {}
        for vk, vp in (mraw.get('sprites') or {}).items():
            rp = F.resolve(str(vp))
            if not os.path.isfile(rp):
                F.issue('error', f'нет файла спрайта рта {vp}', f'{mw}.sprites.{vk}')
            else:
                mspr[str(vk)] = rp
        mmask = None
        if mraw.get('mask'):
            mp = F.resolve(str(mraw['mask']))
            if not os.path.isfile(mp):
                F.issue('error', f'нет файла маски рта {mraw["mask"]}', f'{mw}.mask')
            else:
                mmask = mp
        mouth_cfg = {
            'at': mat, 'size': msz,
            'color': color(mraw.get('color', '#3a181c')),
            'lip_color': color(mraw.get('lip_color', '#b8645c')),
            'style': str(mraw.get('style', 'painted')),
            'sprites': mspr, 'mask': mmask,
            'gain': float(mraw.get('gain', 1.0)),
        }

    # Optional extra swappable sprite groups driven by pose channels or visemes: `sprites: {brows: {at: [x, y], map: {rest: ..., up: ...}}}`
    extra_sprites = []
    for sname, sbody in (raw.get('sprites') or {}).items():
        sw = f'{where}.sprites.{sname}'
        if not isinstance(sbody, dict) or 'at' not in sbody or 'map' not in sbody:
            F.issue('error', 'элемент face.sprites: {at: [x, y], channel: имя, map: {ключ: файл.png}}', sw)
            continue
        smap = {}
        for mk, mp_raw in (sbody.get('map') or {}).items():
            rp = F.resolve(str(mp_raw))
            if not os.path.isfile(rp):
                F.issue('error', f'нет файла спрайта {mp_raw}', f'{sw}.{mk}')
            else:
                smap[str(mk)] = rp
        smask = F.resolve(str(sbody['mask'])) if sbody.get('mask') else None
        extra_sprites.append({
            'name': str(sname), 'at': (float(sbody['at'][0]), float(sbody['at'][1])),
            'channel': str(sbody.get('channel', sname)), 'map': smap, 'mask': smask,
        })

    out['face'] = {
        'pose': pname,
        'blink': raw.get('blink', True),
        'breath': raw.get('breath', True),
        'voice': str(raw['voice']).strip() if raw.get('voice') else None,
        'look_at': look_cfg,
        'eyes': tuple(eyes),
        'head': head_cfg,
        'mouth': mouth_cfg,
        'brows': raw.get('brows'),
        'sprites': tuple(extra_sprites),
        'pin_idx': dict(pin_idx),
    }


def _pose_channel(F, pname, ch, t, default=0.0):
    if F is None or not pname:
        return default
    f = F
    while f is not None:
        P = getattr(f, 'poses', {}).get(pname)
        if P is not None:
            if ch in P['defaults']:
                return float(F.pose(pname, ch, t))
            return default
        f = getattr(f, '_parent_film', None)
    return default


def _auto_blink(t, seed=0):
    """Natural asymmetric double/single blink curve 0..1 (~150 ms closure every 3.4-4.5 s, deterministic at any t)."""
    period = 3.8
    k = int(math.floor((t + 0.7 * (seed + 1)) / period))
    jitter = 0.55 * math.sin(k * 12.9898 + seed * 4.1415)
    t_center = (k + 0.48) * period - 0.7 * (seed + 1) + jitter
    dt = t - t_center
    # Fast close (55 ms), slightly slower open (95 ms)
    if -0.055 <= dt <= 0.0:
        u = (dt + 0.055) / 0.055
        return _smooth01(u)
    if 0.0 < dt <= 0.105:
        u = 1.0 - dt / 0.105
        return _smooth01(u)
    return 0.0


def _filtered_look_vec(F, L, look_cfg, eye_center, t, lag, max_amp=None):
    """Stateless exponential low-pass look vector `(dx, dy)` in layer px at time `t` with time constant `lag` s.
    When `max_amp` is given, saturates each sample to `max_amp` *before* filtering so distant targets don't overdrive neck speed."""
    from .puppet import _eval_ik_target
    tg = look_cfg['target']
    if tg is None:
        return (0.0, 0.0)

    def sample_at(tau):
        gx, gy = _eval_ik_target(F, L, tg, tau)
        dx, dy = gx - eye_center[0], gy - eye_center[1]
        if max_amp is not None:
            if max_amp <= 0.0:
                return (0.0, 0.0)
            r = math.hypot(dx, dy)
            if r > 1e-5:
                k = max_amp * math.tanh(r / max(120.0, max_amp * 4.0)) / r
                return (dx * k, dy * k)
        return (dx, dy)

    if lag <= 1e-4:
        return sample_at(t)
    # 16-tap causal exponential kernel over 4.0 * lag (stateless & exact at random frame jumps)
    win = min(1.2, max(0.02, 4.0 * lag))
    M = 16
    acc_x, acc_y, w_tot = 0.0, 0.0, 0.0
    t_min = float(L.get('in', 0.0))
    for k in range(M):
        s = win * (k / (M - 1))
        w = math.exp(-s / lag)
        dx, dy = sample_at(max(t_min, t - s))
        acc_x += w * dx
        acc_y += w * dy
        w_tot += w
    return (acc_x / w_tot, acc_y / w_tot)


def eval_face_state(F, L, t):
    """Evaluate all 2D face channels at time `t`: blink `lid`, gaze `(ex, ey)`, head shift `(hx, hy, hrot)`,
    brow/smile/jaw expression and speech viseme `(vis, mouth_open)`."""
    fc = L.get('face')
    if fc is None:
        return None
    fcache = L.setdefault('_face_cache', {})
    tq = round(float(t), 4)
    hit = fcache.get(tq)
    if hit is not None:
        return hit
    if len(fcache) > 256:
        fcache.clear()
    pname = fc['pose']
    lid_p = _pose_channel(F, pname, 'lid', t, 0.0)
    lid_auto = _auto_blink(t, hash(L['id']) & 15) if fc['blink'] else 0.0
    lid = min(1.0, max(0.0, max(lid_p, lid_auto)))

    up = _pose_channel(F, pname, 'up', t, 0.0)
    worry = _pose_channel(F, pname, 'worry', t, 0.0)
    smile = _pose_channel(F, pname, 'smile', t, 0.0)
    hy = _pose_channel(F, pname, 'hy', t, 0.0)
    hp = _pose_channel(F, pname, 'hp', t, 0.0)
    hr = _pose_channel(F, pname, 'hr', t, 0.0)
    lx = _pose_channel(F, pname, 'lx', t, 0.0)
    ly = _pose_channel(F, pname, 'ly', t, 0.0)
    m_pose = _pose_channel(F, pname, 'open', t, _pose_channel(F, pname, 'mouth', t, 0.0))

    breath = 0.0
    if fc['breath']:
        breath = math.sin(2.0 * math.pi * 0.28 * t) * 0.5 + 0.5

    # Eye midpoint in picture px
    if fc['eyes']:
        ecx = sum(e['at'][0] for e in fc['eyes']) / len(fc['eyes'])
        ecy = sum(e['at'][1] for e in fc['eyes']) / len(fc['eyes'])
    elif fc['head'] and fc['head']['at'] is not None:
        ecx, ecy = fc['head']['at']
    else:
        ecx, ecy = L['psize'][0] * 0.5, L['psize'][1] * 0.25

    eye_dx, eye_dy = lx * 6.0, ly * 4.5
    head_dx, head_dy = hy * 12.0, -hp * 10.0

    lk = fc['look_at']
    if lk is not None:
        me = lk['max_eye']
        mh = lk['max_head']
        # Eyes snap fast (`eye_lag`), head follows later (`head_lag`) -> authentic eye-leads-head anticipation!
        raw_ex, raw_ey = _filtered_look_vec(F, L, lk, (ecx, ecy), t, lk['eye_lag'])
        hx_f, hy_f = _filtered_look_vec(F, L, lk, (ecx, ecy), t, lk['head_lag'], max_amp=mh)
        head_dx += hx_f
        head_dy += hy_f
        # Eyes aim relative to where the head is currently pointing, clamped strictly to `max_eye`
        rem_x, rem_y = raw_ex - hx_f, raw_ey - hy_f
        re_d = math.hypot(rem_x, rem_y)
        if re_d > 1e-5:
            ke = me * math.tanh(re_d / max(60.0, me * 4.0)) / re_d
            eye_dx += rem_x * ke
            eye_dy += rem_y * ke

    vis, v_open = viseme_at(F, t, fc['voice'])
    gain = fc['mouth']['gain'] if fc['mouth'] else 1.0
    m_open = min(1.0, max(0.0, max(m_pose, v_open * gain)))
    if vis == 'rest' and m_open > 0.12:
        vis = 'A' if m_open > 0.55 else 'C'

    res = {
        'lid': lid, 'up': up, 'worry': worry, 'smile': smile,
        'eye': (eye_dx, eye_dy), 'head': (head_dx, head_dy), 'hr': hr,
        'breath': breath, 'viseme': vis, 'open': m_open,
    }
    fcache[tq] = res
    return res


def apply_face_pins(F, L, t, pin_out):
    """Drive named body/face pins (`head`, `brow_l`, `brow_r`, `mouth`, `mouth_l`, `mouth_r`, `jaw`, `chest`, `shoulder*`)
    from the evaluated `face` state before IK runs so IK shoulders adapt naturally to breathing."""
    st = eval_face_state(F, L, t)
    if st is None:
        return st
    pidx = L['face']['pin_idx']
    hx, hy = st['head']
    br_dy = -(st['breath'] - 0.5) * 3.0 if L['face']['breath'] else 0.0

    if 'head' in pidx:
        i = pidx['head']
        pin_out[i] = (pin_out[i][0] + hx, pin_out[i][1] + hy + br_dy * 0.6)
    for k in ('chest', 'shoulder', 'shoulder_l', 'shoulder_r', 'neck'):
        if k in pidx and abs(br_dy) > 1e-5:
            i = pidx[k]
            pin_out[i] = (pin_out[i][0], pin_out[i][1] + br_dy)
    for side, sgn in (('brow_l', -1.0), ('brow_r', 1.0)):
        if side in pidx:
            i = pidx[side]
            dy_b = -st['up'] * 6.5 - st['worry'] * 3.5
            dx_b = -sgn * st['worry'] * 2.5
            pin_out[i] = (pin_out[i][0] + hx + dx_b, pin_out[i][1] + hy + dy_b)
    for side, sgn in (('mouth_l', -1.0), ('mouth_r', 1.0)):
        if side in pidx:
            i = pidx[side]
            pin_out[i] = (pin_out[i][0] + hx + sgn * st['smile'] * 4.5, pin_out[i][1] + hy - st['smile'] * 3.5)
    if 'jaw' in pidx:
        i = pidx['jaw']
        pin_out[i] = (pin_out[i][0] + hx, pin_out[i][1] + hy + st['open'] * 9.0)
    elif 'chin' in pidx:
        i = pidx['chin']
        pin_out[i] = (pin_out[i][0] + hx, pin_out[i][1] + hy + st['open'] * 7.0)
    return st


@functools.lru_cache(64)
def _sample_skin_color(src, mtime, x, y, rx, ry):
    """Auto-sample upper-eyelid skin RGB from the character PNG just above the eye socket."""
    arr = np.asarray(Image.open(src).convert('RGBA'))
    H, W = arr.shape[:2]
    x0 = max(0, int(round(x - rx * 0.9)))
    x1 = min(W, int(round(x + rx * 0.9)) + 1)
    y0 = max(0, int(round(y - ry * 2.0)))
    y1 = min(H, int(round(y - ry * 1.05)) + 1)
    patch = arr[y0:y1, x0:x1]
    opaque = patch[patch[..., 3] > 180]
    if len(opaque) < 4:
        y0b = max(0, int(round(y + ry * 1.05)))
        y1b = min(H, int(round(y + ry * 2.0)) + 1)
        patch = arr[y0b:y1b, x0:x1]
        opaque = patch[patch[..., 3] > 180]
    if len(opaque) == 0:
        return (224, 180, 148)
    med = np.median(opaque[:, :3], axis=0)
    return (int(round(med[0])), int(round(med[1])), int(round(med[2])))


@functools.lru_cache(64)
def _load_sprite_skia(path, mtime, mask_path=None):
    import skia
    rgba = np.asarray(Image.open(path).convert('RGBA')).copy()
    if mask_path and os.path.isfile(mask_path):
        m = np.asarray(Image.open(mask_path).convert('L').resize((rgba.shape[1], rgba.shape[0]), Image.BILINEAR), np.float32) / 255.0
        rgba[..., 3] = np.round(rgba[..., 3].astype(np.float32) * m).astype(np.uint8)
    pm = rgba.astype(np.float32)
    pm[..., :3] *= pm[..., 3:] / 255.0
    pm = np.ascontiguousarray(np.round(pm).astype(np.uint8))
    return skia.Image.fromarray(pm, colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType, copy=True), rgba.shape[1], rgba.shape[0]


def _mesh_point_xform(pup, P, pt):
    """Map rest-pose point `pt = (x, y)` through deformed mesh vertices `P` → `(dx, dy, angle_rad, scale)`."""
    from .puppet import _bary
    if len(pup.V) == 0:
        return (pt[0], pt[1], 0.0, 1.0)
    for ti in pup._near(pt):
        tri = pup.T[ti]
        w = _bary(pt, *pup.V[tri])
        if min(w) >= -1e-5:
            q = w[0] * P[tri[0]] + w[1] * P[tri[1]] + w[2] * P[tri[2]]
            e0 = pup.V[tri[1]] - pup.V[tri[0]]
            e1 = P[tri[1]] - P[tri[0]]
            ang = math.atan2(e1[1], e1[0]) - math.atan2(e0[1], e0[0]) if (np.hypot(*e0) > 1e-5 and np.hypot(*e1) > 1e-5) else 0.0
            sc = float(np.hypot(*e1) / max(np.hypot(*e0), 1e-5))
            return (float(q[0]), float(q[1]), ang, sc)
    # Nearest vertex fallback
    d2 = ((pup.V[:, 0] - pt[0]) ** 2 + (pup.V[:, 1] - pt[1]) ** 2)
    vi = int(np.argmin(d2))
    dv = P[vi] - pup.V[vi]
    return (float(pt[0] + dv[0]), float(pt[1] + dv[1]), 0.0, 1.0)


def _draw_face_overlays(canvas, L, src_path, pup, P, face_st):
    """Draw procedural/sprite eyes (gaze + curved skin-sampled eyelids + lashes), viseme mouth, and extra pose sprites
    in deformed picture coordinates onto `canvas`."""
    import skia
    fc = L.get('face')
    if fc is None or face_st is None:
        return
    mtime = os.path.getmtime(src_path)
    lid = face_st['lid']
    ex_off, ey_off = face_st['eye']

    # 1. Eyes: iris/pupil gaze inside elliptical socket clip + smooth curved upper/lower skin eyelids & lash line
    for ey in fc['eyes']:
        cx, cy, ang, sc = _mesh_point_xform(pup, P, ey['at'])
        rx, ry = ey['r'][0] * sc, ey['r'][1] * sc
        mg = (ey['max_gaze'] * sc) if ey['max_gaze'] is not None else max(1.0, min(rx - ey['pupil_r'] * sc * 0.55, rx * 0.62))
        gx, gy = ex_off * sc, ey_off * sc
        gd = math.hypot(gx, gy)
        if gd > mg and gd > 1e-6:
            gx, gy = gx / gd * mg, gy / gd * mg

        skin_rgb = ey['skin'] if ey['skin'] is not None else _sample_skin_color(src_path, mtime, ey['at'][0], ey['at'][1], ey['r'][0], ey['r'][1])
        lash_rgb = ey['lash']

        canvas.save()
        canvas.translate(cx, cy)
        canvas.rotate(math.degrees(ang))

        sock = skia.Path()
        sock.addOval(skia.Rect.MakeLTRB(-rx, -ry, rx, ry))

        if ey['pupil_color'] is not None and lid < 0.96:
            canvas.save()
            canvas.clipPath(sock, skia.ClipOp.kIntersect, True)
            pr = ey['pupil_r'] * sc
            pc = ey['pupil_color']
            p_iris = skia.Paint(AntiAlias=True, Color=skia.Color(int(pc[0]), int(pc[1]), int(pc[2]), 255))
            canvas.drawCircle(gx, gy, pr, p_iris)
            # Crisp catchlight highlight on pupil (cinema life spark!)
            p_hi = skia.Paint(AntiAlias=True, Color=skia.Color(255, 255, 255, 225))
            canvas.drawCircle(gx - pr * 0.28, gy - pr * 0.28, max(1.0, pr * 0.24), p_hi)
            canvas.restore()

        if lid > 0.01:
            canvas.save()
            # Slightly larger clip (+1.5 px) so closed eyelid cleanly covers socket anti-aliased edge
            outer_sock = skia.Path()
            outer_sock.addOval(skia.Rect.MakeLTRB(-rx - 2.0, -ry - 2.0, rx + 2.0, ry + 2.0))
            canvas.clipPath(outer_sock, skia.ClipOp.kIntersect, True)

            # Upper lid sweeps down ~82% of socket, lower lid rises ~22% to meet smoothly
            meet_y = -ry + (1.76 * ry) * lid
            ctrl_y = meet_y + (0.35 * ry) * math.sin(math.pi * lid)
            p_skin = skia.Paint(AntiAlias=True, Color=skia.Color(int(skin_rgb[0]), int(skin_rgb[1]), int(skin_rgb[2]), 255))

            up_path = skia.Path()
            up_path.moveTo(-rx - 3.0, -ry - 4.0)
            up_path.lineTo(rx + 3.0, -ry - 4.0)
            up_path.lineTo(rx + 3.0, meet_y)
            up_path.quadTo(0.0, ctrl_y, -rx - 3.0, meet_y)
            up_path.close()
            canvas.drawPath(up_path, p_skin)

            if lid > 0.25:
                lo_y = ry - (0.32 * ry) * ((lid - 0.25) / 0.75)
                lo_path = skia.Path()
                lo_path.moveTo(-rx - 3.0, ry + 4.0)
                lo_path.lineTo(rx + 3.0, ry + 4.0)
                lo_path.lineTo(rx + 3.0, lo_y)
                lo_path.quadTo(0.0, lo_y - 0.12 * ry, -rx - 3.0, lo_y)
                lo_path.close()
                canvas.drawPath(lo_path, p_skin)

            # Eyelash crease curve along upper lid rim
            lash_p = skia.Path()
            lash_p.moveTo(-rx * 0.96, meet_y * 0.92)
            lash_p.quadTo(0.0, ctrl_y, rx * 0.96, meet_y * 0.92)
            p_lash = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style,
                                StrokeWidth=max(1.4, ry * 0.18), StrokeCap=skia.Paint.kRound_Cap,
                                Color=skia.Color(int(lash_rgb[0]), int(lash_rgb[1]), int(lash_rgb[2]), int(round(110 + 135 * lid))))
            canvas.drawPath(lash_p, p_lash)
            canvas.restore()

        canvas.restore()

    # 2. Mouth: swappable viseme sprites OR procedural painted viseme shapes
    mc = fc['mouth']
    if mc is not None and mc['at'] is not None:
        mx, my, mang, msc = _mesh_point_xform(pup, P, mc['at'])
        vis = face_st['viseme']
        mopen = face_st['open']
        smile = face_st['smile']
        canvas.save()
        canvas.translate(mx, my)
        canvas.rotate(math.degrees(mang))
        canvas.scale(msc, msc)
        if mc['sprites']:
            sp_file = mc['sprites'].get(vis) or (mc['sprites'].get('A') if mopen > 0.25 else None) or mc['sprites'].get('rest') or next(iter(mc['sprites'].values()))
            s_im, sw, sh = _load_sprite_skia(sp_file, os.path.getmtime(sp_file), mc['mask'])
            canvas.drawImage(s_im, -sw * 0.5, -sh * 0.5, skia.SamplingOptions(skia.FilterMode.kLinear))
        else:
            mw, mh = mc['size']
            lc = mc['lip_color']
            ic = mc['color']
            p_in = skia.Paint(AntiAlias=True, Color=skia.Color(int(ic[0]), int(ic[1]), int(ic[2]), 255))
            p_lip = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.8, mh * 0.14),
                               StrokeCap=skia.Paint.kRound_Cap, Color=skia.Color(int(lc[0]), int(lc[1]), int(lc[2]), 255))
            if vis in ('rest', 'M') or mopen < 0.06:
                # Closed / pressed lip curve modulated by smile
                lp = skia.Path()
                hw = mw * (0.44 if vis == 'M' else 0.48)
                bend_y = smile * mh * 0.32
                lp.moveTo(-hw, -bend_y * 0.4)
                lp.quadTo(0.0, bend_y, hw, -bend_y * 0.4)
                canvas.drawPath(lp, p_lip)
            elif vis == 'O':
                rx_m = mw * (0.24 + 0.10 * mopen)
                ry_m = mh * (0.25 + 0.34 * mopen)
                r_ov = skia.Rect.MakeLTRB(-rx_m, -ry_m, rx_m, ry_m)
                canvas.drawOval(r_ov, p_in)
                canvas.drawOval(r_ov, p_lip)
            else:
                w_k = {'A': 0.46, 'E': 0.54, 'C': 0.44, 'F': 0.40}.get(vis, 0.46)
                h_k = {'A': 0.52, 'E': 0.34, 'C': 0.24, 'F': 0.16}.get(vis, 0.36)
                hw = mw * w_k
                hh = max(1.5, mh * h_k * (0.35 + 0.65 * mopen))
                mp = skia.Path()
                sy = -smile * mh * 0.15
                mp.moveTo(-hw, sy)
                mp.quadTo(0.0, -hh * 0.45, hw, sy)
                mp.quadTo(0.0, hh * 1.15, -hw, sy)
                mp.close()
                canvas.drawPath(mp, p_in)
                if vis in ('E', 'C', 'F', 'A') and hh > 3.0:
                    # Subtle upper teeth bar clipped inside mouth
                    canvas.save()
                    canvas.clipPath(mp, skia.ClipOp.kIntersect, True)
                    p_t = skia.Paint(AntiAlias=True, Color=skia.Color(246, 246, 248, 235))
                    canvas.drawRect(skia.Rect.MakeLTRB(-hw * 0.78, -hh * 0.5, hw * 0.78, hh * 0.08), p_t)
                    canvas.restore()
                canvas.drawPath(mp, p_lip)
        canvas.restore()

    # 3. Extra channel-driven sprite groups (`face.sprites`)
    for sg in fc['sprites']:
        sx, sy, sang, ssc = _mesh_point_xform(pup, P, sg['at'])
        ch_name = sg['channel']
        if ch_name == 'viseme':
            key = face_st['viseme']
        else:
            val = face_st.get(ch_name, _pose_channel(L.get('parent'), fc['pose'], ch_name, 0.0, 0.0))
            if isinstance(val, (int, float)):
                key = 'active' if val > 0.5 and 'active' in sg['map'] else (ch_name if val > 0.5 and ch_name in sg['map'] else 'rest')
            else:
                key = str(val)
        sp_file = sg['map'].get(key) or sg['map'].get('rest')
        if sp_file:
            s_im, sw, sh = _load_sprite_skia(sp_file, os.path.getmtime(sp_file), sg['mask'])
            canvas.save()
            canvas.translate(sx, sy)
            canvas.rotate(math.degrees(sang))
            canvas.scale(ssc, ssc)
            canvas.drawImage(s_im, -sw * 0.5, -sh * 0.5, skia.SamplingOptions(skia.FilterMode.kLinear))
            canvas.restore()


# ==============================================================================
# Unified avatar render entry point (handles `rigid`, `limbs`, `face`, `takes`)
# ==============================================================================

def active_take_blend(L, t):
    """Resolve `takes` at time `t` → `[(src_path, weight, shift_xy)]` (1 entry normally, 2 during a cross-swap)."""
    takes = L.get('takes')
    if not takes:
        return [(L['src'], 1.0, (0.0, 0.0))]
    chosen = 0
    for i, tk in enumerate(takes):
        if t >= tk['at'] - 1e-7:
            chosen = i
        else:
            break
    cur = takes[chosen]
    if chosen > 0 and cur['transition'] > 1e-5:
        dt = t - cur['at']
        if 0.0 <= dt < cur['transition']:
            u = _smooth01(dt / cur['transition'])
            prev = takes[chosen - 1]
            px, py = cur['push']
            # Equal-power-leaning crossfade so silhouette never goes transparent mid-swap
            w_prev = math.pow(max(0.0, 1.0 - u), 0.75)
            w_cur = math.pow(max(0.0, u), 0.75)
            norm = max(1.0, (w_prev + w_cur) * 0.82)
            return [
                (prev['src'], min(1.0, w_prev / norm), (px * u, py * u)),
                (cur['src'], min(1.0, w_cur / norm), (-px * (1.0 - u), -py * (1.0 - u))),
            ]
    return [(cur['src'], 1.0, (0.0, 0.0))]


def _blit_or_draw_piece(canvas, cache_dict, slot_key, pup, P, tex, sc, L=None, src_path=None, face_st=None):
    """Draw a deformed mesh piece (and optional `face_st` overlays), reusing a tight cached `skia.Image` whenever the
    piece's vertices moved by `< 0.45 px` and face state did not change — avoids redundant software `drawVertices` on
    stationary torsos/limbs across 8x shutter subframes while fast-moving parts still blur at full sub-frame rate."""
    import skia
    if not len(pup.V) or not len(pup.T):
        return
    f_sig = None if face_st is None else (
        round(face_st['lid'] * 25), round(face_st['eye'][0] * 2), round(face_st['eye'][1] * 2),
        face_st['viseme'], round(face_st['open'] * 25), round(face_st['smile'] * 25),
    )
    prev = cache_dict.get(slot_key)
    if prev is not None and prev[0] == src_path and abs(prev[1] - sc) < 1e-4 and prev[2] == f_sig:
        if float(np.abs(P - prev[3]).max()) < 0.45:
            im_c, x0_c, y0_c = prev[4], prev[5], prev[6]
            canvas.save()
            canvas.scale(1.0 / sc, 1.0 / sc)
            canvas.drawImage(im_c, x0_c * sc, y0_c * sc, skia.SamplingOptions(skia.FilterMode.kLinear))
            canvas.restore()
            return

    pad_p = 20.0 if face_st is not None else 2.0
    p_lo = np.floor(P.min(0)) - pad_p
    p_hi = np.ceil(P.max(0)) + pad_p
    pw = max(1, int(math.ceil((p_hi[0] - p_lo[0]) * sc)))
    ph = max(1, int(math.ceil((p_hi[1] - p_lo[1]) * sc)))
    pbuf = np.zeros((ph, pw, 4), np.uint8)
    psurf = skia.Surface(pbuf, colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType)
    pc = psurf.getCanvas()
    pc.scale(sc, sc)
    pc.translate(-float(p_lo[0]), -float(p_lo[1]))
    _draw_mesh_piece(pc, pup, P, tex, sc)
    if face_st is not None and L is not None and src_path is not None:
        _draw_face_overlays(pc, L, src_path, pup, P, face_st)
    psurf.flushAndSubmit()
    im_c = skia.Image.fromarray(pbuf, colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType, copy=True)
    x0_c, y0_c = float(p_lo[0]), float(p_lo[1])
    cache_dict[slot_key] = (src_path, sc, f_sig, P.copy(), im_c, x0_c, y0_c)
    canvas.save()
    canvas.scale(1.0 / sc, 1.0 / sc)
    canvas.drawImage(im_c, x0_c * sc, y0_c * sc, skia.SamplingOptions(skia.FilterMode.kLinear))
    canvas.restore()


def _draw_mesh_piece(canvas, pup, P, img_pair, sc, alpha_mul=1.0):
    import skia
    if not len(pup.V) or not len(pup.T):
        return
    img, img_mip = img_pair
    uv_idx = getattr(pup, '_skia_uv_idx', None)
    if uv_idx is None:
        uv_idx = pup._skia_uv_idx = (
            [skia.Point(float(x), float(y)) for x, y in pup.V],
            [int(i) for i in pup.T.ravel()],
        )
    samp = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kNone if sc >= .85 else skia.MipmapMode.kLinear)
    paint = skia.Paint(Shader=(img if sc >= .85 else img_mip).makeShader(skia.TileMode.kDecal, skia.TileMode.kDecal, samp))
    if alpha_mul < 0.999:
        paint.setAlphaf(float(alpha_mul))
    vt = skia.Vertices(skia.Vertices.kTriangles_VertexMode, [skia.Point(float(x), float(y)) for x, y in P], uv_idx[0], None, uv_idx[1])
    canvas.drawVertices(vt, paint)


def render_avatar(F, L, t, sc, view=None, to=None):
    """Render `type: puppet` when any advanced avatar feature (`rigid`, `limbs`, `face`, `takes`) is active."""
    import skia
    from .puppet import puppet_of, targets, _picture, Puppet, _alpha
    if to is None:
        to = targets(L, t, F)
    face_st = eval_face_state(F, L, t) if L.get('face') is not None else None
    blends = active_take_blend(L, t)

    pieces = []
    all_pts = []

    for src_path, weight, (sx, sy) in blends:
        if L.get('limbs'):
            rig = limb_rig_of(L, src_override=src_path)
            t_to = to[list(rig['torso_pins'])]
            P_torso = solve_puppet(rig['torso_pup'], rig['torso_L'], t_to) + np.array([sx, sy])
            all_pts.append(P_torso)
            under_draw, over_draw = [], []
            for le in rig['limbs']:
                l_to = to[list(le['pin_indices'])]
                if le['spec']['rigid'] and len(le['pin_indices']) >= 2:
                    l_L = {'rigid': [{'pins': tuple(range(len(le['pin_indices']))), 'at': None, 'radius': le['spec']['width'], 'box': None, 'feather': 12.0}]}
                else:
                    l_L = None
                P_limb = solve_puppet(le['pup'], l_L, l_to) + np.array([sx, sy])
                all_pts.append(P_limb)
                (under_draw if le['spec']['under'] else over_draw).append((le['pup'], P_limb, le['tex']))
            pieces.append((weight, src_path, rig['torso_pup'], P_torso, rig['torso_tex'], under_draw, over_draw))
        else:
            if src_path == L['src']:
                pup = puppet_of(L)
            else:
                al = _alpha(src_path, L['cutout'])
                ck = ('take_pup', src_path, os.path.getmtime(src_path), L['cutout'], L['mesh'], tuple(map(tuple, L['pin_at'])))
                pup = _LIMB_RIG_CACHE.get(ck)
                if pup is None:
                    pup = _LIMB_RIG_CACHE[ck] = Puppet(al, L['mesh'], L['pin_at'])
            P = solve_puppet(pup, L, to) + np.array([sx, sy])
            all_pts.append(P)
            tex = _picture(src_path, os.path.getmtime(src_path), L['cutout'])
            pieces.append((weight, src_path, pup, P, tex, (), ()))

    if not all_pts or any(len(p) == 0 for p in all_pts):
        return None
    cat = np.concatenate(all_pts, 0)
    pad_extra = 24.0 if face_st is not None else 2.0
    lo, hi = np.floor(cat.min(0)) - pad_extra, np.ceil(cat.max(0)) + pad_extra
    if view is not None:
        lo = np.maximum(lo, [math.floor(view[0]), math.floor(view[1])])
        hi = np.minimum(hi, [math.ceil(view[2]), math.ceil(view[3])])
    if hi[0] <= lo[0] or hi[1] <= lo[1]:
        return None
    sc = min(sc, math.sqrt(40e6 / max(1.0, float((hi - lo).prod()))))
    W, H = int(math.ceil((hi[0] - lo[0]) * sc)), int(math.ceil((hi[1] - lo[1]) * sc))
    if W <= 0 or H <= 0:
        return None

    buf = np.zeros((H, W, 4), np.uint8)
    surf = skia.Surface(buf, colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType)
    c = surf.getCanvas()
    c.scale(sc, sc)
    c.translate(-float(lo[0]), -float(lo[1]))

    pcache = L.setdefault('_piece_cache', {})
    if len(pcache) > 24:
        pcache.clear()
    for weight, src_path, t_pup, P_torso, t_tex, under_draw, over_draw in pieces:
        if weight < 0.999:
            c.saveLayerAlpha(None, max(0, min(255, int(round(float(weight) * 255.0)))))
        for li_u, (l_pup, P_l, l_tex) in enumerate(under_draw):
            _blit_or_draw_piece(c, pcache, ('u', src_path, li_u), l_pup, P_l, l_tex, sc, src_path=src_path)
        _blit_or_draw_piece(c, pcache, ('torso', src_path), t_pup, P_torso, t_tex, sc, L=L, src_path=src_path, face_st=face_st)
        for li_o, (l_pup, P_l, l_tex) in enumerate(over_draw):
            _blit_or_draw_piece(c, pcache, ('o', src_path, li_o), l_pup, P_l, l_tex, sc, src_path=src_path)
        if weight < 0.999:
            c.restore()

    surf.flushAndSubmit()
    if not buf[..., 3].any():
        return None
    return float(lo[0]), float(lo[1]), W / sc, H / sc, Image.fromarray(buf, 'RGBa')
