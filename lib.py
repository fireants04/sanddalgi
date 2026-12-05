"""산딸기 - 공용 그림 도구. 순수 Python (numpy, pycairo, opencv), 모든 시드 고정."""
import math
import numpy as np, cairo, cv2

W, H = 2048, 1152
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)

# ------------------------------------------------------------------ 기본 도구
def hexc(h, a=1.0):
    h = h.lstrip('#'); return (int(h[0:2],16)/255, int(h[2:4],16)/255, int(h[4:6],16)/255, a)

def jit(c, amt, rng):
    d = rng.normal(0, amt, 3)
    return tuple(float(min(1, max(0, c[i]+d[i]))) for i in range(3)) + (c[3],)

def mixc(a, b, t):
    a, b = hexc(a), hexc(b); return tuple(a[i]*(1-t)+b[i]*t for i in range(3)) + (1.0,)

def cr(pts, n=14, closed=False):
    P = [np.array(p, float) for p in pts]
    if closed: P = [P[-1]] + P + [P[0], P[1]]
    else: P = [2*P[0]-P[1]] + P + [2*P[-1]-P[-2]]
    out = []
    for i in range(1, len(P)-2):
        p0, p1, p2, p3 = P[i-1], P[i], P[i+1], P[i+2]
        for t in np.linspace(0, 1, n, endpoint=False):
            t2, t3 = t*t, t*t*t
            out.append(0.5*((2*p1) + (-p0+p2)*t + (2*p0-5*p1+4*p2-p3)*t2 + (-p0+3*p1-3*p2+p3)*t3))
    if not closed: out.append(P[-2])
    return np.array(out)

def path(ctx, pts):
    ctx.move_to(*pts[0])
    for p in pts[1:]: ctx.line_to(*p)
    ctx.close_path()

def ribbon(ctx, pts, w0, w1=None, t0=.18, t1=.22, seed=0, wob=.12):
    """압력이 변하는 붓 선: 양 끝이 가늘어지는 리본."""
    rng = np.random.default_rng(abs(int(seed)))
    p = np.asarray(pts, float)
    if len(p) < 2: return
    w1 = w0 if w1 is None else w1
    d = np.gradient(p, axis=0); d /= (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)
    nrm = np.stack([-d[:,1], d[:,0]], 1)
    s = np.linspace(0, 1, len(p))
    w = w0 + (w1-w0)*s
    a = np.clip(s/t0, 0, 1)**.6 if t0 > 0 else np.ones_like(s)
    b = np.clip((1-s)/t1, 0, 1)**.6 if t1 > 0 else np.ones_like(s)
    k = max(3, len(p)//6)
    wn = np.interp(s, np.linspace(0,1,k), 1 + rng.uniform(-wob, wob, k))
    w = np.maximum(w*np.minimum(a, b)*wn, .15)
    L = p + nrm*w[:,None]/2; R = p - nrm*w[:,None]/2
    path(ctx, np.concatenate([L, R[::-1]])); ctx.fill()

def fbm(h, w, scales, seed):
    rng = np.random.default_rng(seed); out = np.zeros((h, w), np.float32)
    for i, s in enumerate(scales):
        g = rng.standard_normal((max(2,int(h/s))+2, max(2,int(w/s))+2)).astype(np.float32)
        out += cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC) * (0.6**i)
    return (out - out.mean()) / (out.std() + 1e-6)

def new(scale=1):
    s = cairo.ImageSurface(cairo.FORMAT_ARGB32, W*scale, H*scale); c = cairo.Context(s)
    c.set_antialias(cairo.ANTIALIAS_BEST); c.scale(scale, scale); return s, c

def surf_rgba(s):
    s.flush()
    a = np.ndarray((s.get_height(), s.get_width(), 4), np.uint8, s.get_data(), strides=(s.get_stride(), 4, 1))
    a = a.astype(np.float32)/255.0
    return a[..., [2,1,0]].copy(), a[..., 3:4].copy()

def rot(pts, ang, cx=0, cy=0):
    ca, sa = math.cos(ang), math.sin(ang); p = np.asarray(pts, float)
    return np.stack([cx + p[:,0]*ca - p[:,1]*sa, cy + p[:,0]*sa + p[:,1]*ca], 1)

def strokes(ctx, rng, region_fn, n, colfn, lmin, lmax, wmin, wmax, ang=0.0, angj=.5, alpha=(.25,.55), curv=.25):
    for _ in range(n):
        x, y = region_fn(rng)
        L = rng.uniform(lmin, lmax); a = ang + rng.normal(0, angj)
        c = colfn(x, y, rng)
        ctx.set_source_rgba(c[0], c[1], c[2], rng.uniform(*alpha))
        dx, dy = math.cos(a)*L/2, math.sin(a)*L/2
        bend = rng.normal(0, curv)*L
        pts = cr([(x-dx, y-dy), (x - dy*bend/L, y + dx*bend/L), (x+dx, y+dy)], n=6)
        ribbon(ctx, pts, rng.uniform(wmin, wmax), t0=.25, t1=.35, seed=int(rng.integers(1e9)), wob=.25)

# ------------------------------------------------------------------ 배경 그리기
def sky(c, stops, y_end=H*.72, glow=None, n=520, seed=1, alpha=(.12, .3)):
    g = cairo.LinearGradient(0, 0, 0, y_end)
    for t, col in stops: g.add_color_stop_rgb(t, *hexc(col)[:3])
    c.set_source(g); c.paint()
    if glow:   # (x, y, 색, 세기, 반경)
        x, y, col, amt, rad = glow
        rg = cairo.RadialGradient(x, y, 20, x, y, rad)
        rg.add_color_stop_rgba(0, *hexc(col)[:3], amt); rg.add_color_stop_rgba(.4, *hexc(col)[:3], amt*.35); rg.add_color_stop_rgba(1, 1, 1, 1, 0)
        c.set_source(rg); c.paint()
    cols = [hexc(col) for _, col in stops]; ts = [t for t, _ in stops]
    def colf(x, y, r):
        t = min(1, max(0, y/y_end)); rgb = [np.interp(t, ts, [cc[i] for cc in cols]) for i in range(3)]
        return jit(tuple(rgb)+(1,), .022, r)
    strokes(c, np.random.default_rng(seed), lambda r: (r.uniform(-50, W+50), r.uniform(0, y_end*.85)), n, colf, 90, 300, 18, 46, ang=-.06, angj=.08, alpha=alpha, curv=.08)

def cloud(c, cx, cy, sx, sy, seed, lit='#fff6e2', mid='#e9dcd6', sh='#b5b2cc', a=1.0):
    r = np.random.default_rng(seed); lobes = []
    for i in range(int(40*sx/300)+10):
        u = r.uniform(-1, 1); lx = cx + u*sx; top = sy*(1-u*u)**.7
        ly = cy - r.uniform(0, 1)**.7*top
        lr = r.uniform(.08, .45)**1.2*sy*1.3*(1.15-abs(u)*.6)
        lobes.append((lx, ly, lr))
    for col, dx, dy, s, al in [(sh, 0, .18, 1, .9), (mid, .08, -.08, .9, .95), (lit, .2, -.25, .62, .9)]:
        for lx, ly, lr in lobes:
            c.set_source_rgba(*hexc(col)[:3], al*a); c.arc(lx+lr*dx, ly+lr*dy, lr*s, 0, 2*math.pi); c.fill()
    for i in range(int(60*sx/300)):
        u = r.uniform(-1, 1); x = cx + u*sx; y = cy + r.uniform(-.1, .25)*sy
        c.set_source_rgba(*hexc(r.choice([sh, mid]))[:3], r.uniform(.3, .6)*a)
        L = r.uniform(30, 90); ribbon(c, cr([(x-L/2, y), (x, y-r.uniform(-3, 4)), (x+L/2, y+r.uniform(-3, 3))], n=6), r.uniform(6, 14), t0=.3, t1=.4, seed=int(r.integers(1e9)), wob=.3)

def cirrus(c, x0, y0, length, seed, cols=('#f6f1ea', '#e8e6ee', '#fff6e6'), n=60):
    r = np.random.default_rng(seed)
    for i in range(n):
        x = x0 + r.uniform(0, length); y = y0 + r.normal(0, 14) + (x-x0)*-.05
        c.set_source_rgba(*hexc(r.choice(cols))[:3], r.uniform(.25, .55))
        L = r.uniform(60, 200)
        ribbon(c, cr([(x, y), (x+L*.5, y-r.uniform(2, 8)), (x+L, y-r.uniform(0, 14))], n=8), r.uniform(4, 12), t0=.4, t1=.5, seed=int(r.integers(1e9)), wob=.3)

def ridge(c, base, amp, seed, col, col2, n_str, freq=1.3):
    r = np.random.default_rng(seed)
    xs = np.linspace(-20, W+20, 60); f = fbm(1, 60, [12, 5, 2], seed)[0]
    ys = base - amp*(0.55 + 0.45*np.sin(xs/W*math.pi*freq + seed)) - f*amp*.18
    pts = cr(list(zip(xs, ys)), n=6)
    poly = np.concatenate([pts, [[W+20, H+10], [-20, H+10]]])
    c.set_source_rgb(*hexc(col)[:3]); path(c, poly); c.fill()
    c.save(); path(c, poly); c.clip()
    yi = np.interp(np.arange(W), pts[:,0], pts[:,1])
    strokes(c, r, lambda q: (x := q.uniform(0, W), q.uniform(yi[int(min(W-1,max(0,x)))], base+40)),
            n_str, lambda x, y, q: jit(hexc(col2), .03, q), 40, 140, 10, 26, ang=-.5, angj=.35, alpha=(.2,.45))
    c.restore(); return yi

def hill(c, base, amp, seed, top, bot, cols, n=900, phase=.4, freq=.9):
    r = np.random.default_rng(seed)
    xs = np.linspace(-20, W+20, 40)
    hy = base - amp*np.sin(xs/W*math.pi*freq+phase) - fbm(1, 40, [8, 3], seed)[0]*14
    hp = cr(list(zip(xs, hy)), n=6); poly = np.concatenate([hp, [[W+20, H+10], [-20, H+10]]])
    g = cairo.LinearGradient(0, base-amp, 0, H)
    g.add_color_stop_rgb(0, *hexc(top)[:3]); g.add_color_stop_rgb(1, *hexc(bot)[:3])
    c.set_source(g); path(c, poly); c.fill()
    yi = np.interp(np.arange(W), hp[:,0], hp[:,1])
    c.save(); path(c, poly); c.clip()
    strokes(c, r, lambda q: (x := q.uniform(0, W), q.uniform(yi[int(min(W-1,max(0,x)))], H)), n,
            lambda x, y, q: jit(hexc(q.choice(cols)), .02, q), 30, 110, 8, 22, ang=-.12, angj=.25, alpha=(.25,.5))
    c.restore(); return yi

def trees(c, yi, n, seed, cols=('#55704e', '#4b6248', '#5e7a52'), light='#8fa56b', shadow='#5a6f73', smin=18, smax=48):
    r = np.random.default_rng(seed)
    for i in range(n):
        tx = r.uniform(0, W-1); ty = yi[int(tx)] + 6; s = r.uniform(smin, smax)
        for k in range(int(r.integers(14, 26))):
            bx = tx + r.normal(0, s*.6); by = ty - abs(r.normal(0, s*.45)) - s*.25; br = s*r.uniform(.12, .42)
            c.set_source_rgba(*hexc(r.choice(cols))[:3], .95); c.arc(bx, by, br, 0, 2*math.pi); c.fill()
            c.set_source_rgba(*hexc(light)[:3], .7); c.arc(bx+br*.25, by-br*.3, br*.55, 0, 2*math.pi); c.fill()
        c.set_source_rgba(*hexc(shadow)[:3], .35); c.rectangle(tx-s*.8, ty-2, s*1.6, 6); c.fill()

def meadow(c, y0, y1, n, cols, hmin, hmax, wmin, wmax, seed, lean0=.25):
    q = np.random.default_rng(seed); clumps = q.uniform(-30, W+30, max(2, n//12))
    for _ in range(n):
        x = q.choice(clumps) + q.normal(0, 40); y = q.uniform(y0, y1)
        h = q.uniform(hmin, hmax)*(0.6 + 0.6*(y-y0)/(y1-y0+1)); lean = q.normal(lean0, .25)
        col = jit(hexc(q.choice(cols)), .025, q)
        c.set_source_rgba(*col[:3], q.uniform(.6, .95))
        ribbon(c, cr([(x, y), (x+lean*h*.3, y-h*.55), (x+lean*h*.8, y-h)], n=8), q.uniform(wmin, wmax), t0=0, t1=.9, seed=int(q.integers(1e9)), wob=.1)

def post_bg(surf, blur=1.3, haze_y=None, haze_col='#f7ead2', haze_amt=.18, haze_w=120, mottle=.022):
    img, _ = surf_rgba(surf)
    img *= (1 + mottle*fbm(H, W, [72, 26, 10.5, 4.5], 5)[..., None])
    if blur: img = cv2.GaussianBlur(img, (0, 0), blur)
    if haze_y is not None:
        hz = (np.exp(-((YY-haze_y)/haze_w)**2)*haze_amt)[..., None]
        img = img*(1-hz) + np.array(hexc(haze_col)[:3], np.float32)*hz
    return img

def cel_down(surf, S=2):
    cp, ca = surf_rgba(surf)
    cp = cv2.resize(cp, (W, H), interpolation=cv2.INTER_LANCZOS4)
    ca = np.clip(cv2.resize(ca[..., 0], (W, H), interpolation=cv2.INTER_LANCZOS4), 0, 1)[..., None]
    return np.clip(cp, 0, ca), ca

def over(img, cp, ca, warm=None):
    if warm:   # 셀에도 장면의 빛을 입힌다: (x, y, 반경, 세기, 색)
        x, y, rad, amt, col = warm
        w = np.clip(1 - np.hypot(XX-x, YY-y)/rad, 0, 1)[..., None]
        cp = cp*(1 + amt*w*np.array(hexc(col)[:3], np.float32))
    return img*(1-ca) + cp

def bokeh(img, surf, radius=16, amt=.92):
    fp, fa = surf_rgba(surf)
    n = radius*2+9; ker = np.zeros((n, n), np.float32); cv2.circle(ker, (n//2, n//2), radius, 1, -1, cv2.LINE_AA); ker /= ker.sum()
    fp = cv2.filter2D(fp, -1, ker); fa = cv2.filter2D(fa[..., 0], -1, ker)[..., None]
    return img*(1-fa*amt) + fp*amt

def glow_dots(img, pts, col='#fff1c0', seed=0):
    """햇빛 속 꽃가루, 반짝임: 작은 점 + 번짐."""
    layer = np.zeros((H, W), np.float32); r = np.random.default_rng(seed)
    for x, y, s in pts:
        cv2.circle(layer, (int(x), int(y)), max(1, int(s)), float(r.uniform(.6, 1)), -1, cv2.LINE_AA)
    g = layer*.7 + cv2.GaussianBlur(layer, (0, 0), 6)*1.2
    g = np.clip(g, 0, 1)[..., None]*np.array(hexc(col)[:3], np.float32)
    return 1 - (1-img)*(1-g)

def finish(img, vig=.13, vc=(.55, .45), hal_tint=(1, .93, .8), grain=.018, seed=77):
    lum = (img @ np.array([.299, .587, .114], np.float32))[..., None]
    hi = np.clip(lum - .78, 0, 1)*img
    hal = sum(cv2.GaussianBlur(hi, (0, 0), s)*w for s, w in [(6.5, .5), (24, .35), (72, .25)])
    img = 1 - (1-img)*(1 - np.clip(hal*np.array(hal_tint, np.float32), 0, 1)*.6)
    v = 1 - vig*np.clip((np.hypot((XX-W*vc[0])/W, (YY-H*vc[1])/H)*1.6)**2, 0, 1)
    img = img*v[..., None]
    img = .015 + img*.985
    kn, ce = .8, .965
    img = np.where(img > kn, kn + (ce-kn)*np.tanh((img-kn)/(ce-kn)), img)
    lum = img @ np.array([.299, .587, .114], np.float32)
    env = np.clip(1.12 - .95*np.clip(lum, 0, 1)**1.55, .12, 1.12)[..., None]
    gr = cv2.GaussianBlur(np.random.default_rng(seed).standard_normal((H, W)).astype(np.float32), (0, 0), .7)[..., None]
    img = img + gr*env*grain
    img *= 1 + fbm(H, W, [3, 1.6], 88)[..., None]*.012
    return (np.clip(img, 0, 1)*255 + .5).astype(np.uint8)

def save(out, fn):
    cv2.imwrite(fn, out[..., ::-1])

# ------------------------------------------------------------------ 셀 (선화 + 단색 + 단단한 그림자)
INK = hexc('#3b2622')

def cel_shape(k, pts, col, shadow_col=None, off=(10, -10), rim=None, rim_off=(-5, 6), n=10, closed=True, sp=None):
    sp = cr(pts, n=n, closed=closed) if sp is None else sp
    k.set_source_rgba(*hexc(col)); path(k, sp); k.fill()
    for c2, o in ((shadow_col, off), (rim, rim_off)):
        if c2:
            k.save(); path(k, sp); k.clip()
            k.set_fill_rule(cairo.FILL_RULE_EVEN_ODD); k.rectangle(-W, -H, 3*W, 3*H); path(k, sp + np.array(o))
            k.set_source_rgba(*hexc(c2)); k.fill(); k.set_fill_rule(cairo.FILL_RULE_WINDING); k.restore()
    return sp

def ink_closed(k, sp, w, seed, breaks=2, ink=INK):
    q = np.random.default_rng(seed); n = len(sp)
    cuts = sorted(q.choice(n, breaks, replace=False)); cuts.append(cuts[0] + n)
    k.set_source_rgba(*ink)
    for a, b in zip(cuts[:-1], cuts[1:]):
        idx = np.arange(a+2, b-1) % n
        if len(idx) > 3: ribbon(k, sp[idx], w*q.uniform(.85, 1.15), t0=.08, t1=.1, seed=int(q.integers(1e9)))

def tube(pts, wid, seed=0):
    d = np.gradient(pts, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    nrm = np.stack([-d[:,1], d[:,0]], 1)
    rr = np.random.default_rng(seed)
    bump = 1 + 0.06*np.interp(np.linspace(0,1,len(pts)), np.linspace(0,1,12), rr.standard_normal(12))
    return pts + nrm*(wid*bump/2)[:,None], pts - nrm*(wid*bump/2)[:,None], nrm

def branch(k, pts, wid, seed, base='#8a6a58', shade='#5c4252', lit='#d9b48c', grain='#5e4441', thorns=0, thorn_col='#7a3b3b'):
    A, B, nrm = tube(pts, wid, seed)
    poly = np.concatenate([A, B[::-1]])
    k.set_source_rgba(*hexc(base)); path(k, poly); k.fill()
    k.save(); path(k, poly); k.clip()
    k.set_source_rgba(*hexc(shade)); path(k, np.concatenate([pts + (pts - B)*-.05, B[::-1]])); k.fill()
    k.set_source_rgba(*hexc(lit, .9)); ribbon(k, A + (pts-A)*.25, max(1.2, float(np.mean(wid))*.12), t0=.1, t1=.3, seed=seed)
    q = np.random.default_rng(seed)
    for i in range(int(len(pts)*.5)):
        j = int(q.integers(2, len(pts)-4)); t = q.uniform(-.35, .35); j2 = j+3
        p0 = pts[j] + (A[j]-pts[j])*t*2; p1 = pts[j2] + (A[j2]-pts[j2])*t*2
        k.set_source_rgba(*hexc(grain, .55)); ribbon(k, cr([p0, (p0+p1)/2 + q.normal(0, 1, 2), p1], n=5), q.uniform(.8, 1.8), seed=int(q.integers(1e9)))
    k.restore()
    # 가시
    q = np.random.default_rng(seed+5)
    for i in range(thorns):
        j = int(q.integers(3, len(pts)-3)); side = q.choice([-1, 1])
        w = (np.atleast_1d(wid)[min(j, len(np.atleast_1d(wid))-1)] if np.ndim(wid) else wid)
        base_p = pts[j] + nrm[j]*side*w*.45; d = pts[j+1]-pts[j-1]; d /= np.linalg.norm(d)+1e-9
        tip = base_p + nrm[j]*side*w*.6 + d*w*.25
        tri = [base_p - d*w*.28, tip, base_p + d*w*.18]
        k.set_source_rgba(*hexc(thorn_col)); path(k, np.array(tri)); k.fill()
        k.set_source_rgba(*INK); ribbon(k, np.array(tri), .9, t0=.1, t1=.1, seed=int(q.integers(1e9)))
    k.set_source_rgba(*INK); ribbon(k, A, 2.0, 1.3, t0=.05, t1=.15, seed=seed+1)
    ribbon(k, B, 2.6, 1.5, t0=.05, t1=.15, seed=seed+2)

def bud(k, x, y, a, col='#a8c06a', sh='#73904f', s=1.0):
    k.save(); k.translate(x, y); k.rotate(a); k.scale(s, s)
    b = cr([(0, -5), (9, -6), (18, 0), (9, 6), (0, 5)], n=6, closed=True)
    k.set_source_rgba(*hexc(col)); path(k, b); k.fill()
    k.set_source_rgba(*hexc(sh)); path(k, cr([(0, 0), (9, 1), (18, 0), (9, 6), (0, 5)], n=6, closed=True)); k.fill()
    k.set_source_rgba(*INK); ribbon(k, b, 1.4/s, t0=.05, t1=.05, seed=int(x*7+y))
    k.restore()

# ------------------------------------------------------------------ 산딸기
def leaf(k, x, y, ang, size, seed, col='#6f9a52', sh='#4b7046', vein='#3f5f3c', lit='#a5c47a', young=False, toothed=True, veins=True, width=.36):
    """톱니 가장자리 잎사귀 하나 (잎자루 쪽이 (x, y))."""
    r = np.random.default_rng(seed); n = 46
    t = np.linspace(0, 1, n)
    half = size*(width + r.uniform(-.04, .04))*np.sin(np.pi*np.clip(t, 0, 1))**.85*(1 - .35*t)
    teeth = (np.mod(t*r.uniform(9, 12), 1.0))*size*.035*(t > .08)*(1 if toothed else 0)
    bend = r.normal(0, .06)*size*np.sin(np.pi*t)
    L = np.stack([t*size, -half - teeth + bend], 1); R = np.stack([t*size, half + teeth + bend], 1)
    out = np.concatenate([L, R[::-1]])
    P = rot(out, ang, x, y); mid = rot(np.stack([t*size, bend], 1), ang, x, y)
    if young: col, sh, lit = '#9cc46a', '#6f9a52', '#c8de95'
    k.set_source_rgba(*hexc(col)); path(k, P); k.fill()
    k.save(); path(k, P); k.clip()
    k.set_source_rgba(*hexc(sh)); path(k, rot(np.concatenate([np.stack([t*size, bend], 1), R[::-1]]), ang, x, y)); k.fill()
    k.set_source_rgba(*hexc(lit, .85)); ribbon(k, rot(np.stack([t*size, -half*.7 + bend], 1)[8:-8], ang, x, y), size*.05, t0=.3, t1=.4, seed=seed+1)
    k.set_source_rgba(*hexc(vein, .9)); ribbon(k, mid[2:-4], max(1.0, size*.025), size*.008, t0=.02, t1=.3, seed=seed+2)
    for i, tt in enumerate(np.linspace(.18, .8, 6) if veins else []):
        j = int(tt*(n-1)); sgn = 1 if i % 2 else -1
        for sg in (-1, 1):
            e = np.array([(tt+.12)*size, sg*half[j]*.8 + bend[j]])
            vv = rot(np.array([[tt*size, bend[j]], [(tt+.06)*size, sg*half[j]*.4 + bend[j]], e]), ang, x, y)
            k.set_source_rgba(*hexc(vein, .6)); ribbon(k, cr(vv, n=5), max(.7, size*.012), t0=.05, t1=.6, seed=seed+10+i*2+sg)
    k.restore()
    ink_closed(k, P, max(1.3, size*.024), seed+3, breaks=2)

def leaf3(k, x, y, ang, size, seed, young=False, **kw):
    """산딸기 잎 (작은잎 세 장)."""
    leaf(k, x, y, ang - .75, size*.72, seed+1, young=young, **kw)
    leaf(k, x, y, ang + .75, size*.72, seed+2, young=young, **kw)
    leaf(k, x, y, ang, size, seed, young=young, **kw)

def flower(k, x, y, size, ang, seed, face=1.0):
    """하얀 꽃잎 다섯 장, 노르스름한 꽃술. face: 1이면 정면, 작을수록 옆으로 기움."""
    r = np.random.default_rng(seed)
    k.save(); k.translate(x, y); k.rotate(ang); k.scale(1, face)
    for i in range(5):   # 꽃받침
        a = i*2*math.pi/5 + math.pi/5 + r.normal(0, .08)
        sp = rot(cr([(0, -size*.08), (size*.55, -size*.06), (size*.72, 0), (size*.55, size*.06), (0, size*.08)], n=5, closed=True), a)
        k.set_source_rgba(*hexc('#7f9e55')); path(k, sp); k.fill()
        k.set_source_rgba(*INK); ribbon(k, sp, 1.0, t0=.05, t1=.05, seed=seed+i)
    for i in range(5):   # 꽃잎
        a = i*2*math.pi/5 + r.normal(0, .12); s = size*r.uniform(.88, 1.08)
        pts = [(size*.12, 0), (s*.35, -s*.30), (s*.72, -s*.36), (s*.98, -s*.12), (s*1.0, s*.12), (s*.72, s*.36), (s*.35, s*.30)]
        sp = rot(cr(pts, n=6, closed=True), a)
        k.set_source_rgba(*hexc('#fbf8ef')); path(k, sp); k.fill()
        k.save(); path(k, sp); k.clip(); k.set_fill_rule(cairo.FILL_RULE_EVEN_ODD); k.rectangle(-500, -500, 1000, 1000)
        path(k, sp + np.array([-size*.08*math.cos(a+1), -size*.08*math.sin(a+1)]))
        k.set_source_rgba(*hexc('#d8d4e6')); k.fill(); k.set_fill_rule(cairo.FILL_RULE_WINDING); k.restore()
        k.set_source_rgba(*hexc('#e2dccb', .8)); ribbon(k, rot(np.array([[size*.2, 0], [s*.6, r.normal(0, s*.04)]]), a), 1.0, t0=.1, t1=.5, seed=seed+20+i)
        k.set_source_rgba(*INK); ribbon(k, sp, max(1.0, size*.04), t0=.05, t1=.05, seed=seed+30+i)
    k.set_source_rgba(*hexc('#c9c46a')); k.arc(0, 0, size*.26, 0, 2*math.pi); k.fill()
    k.set_source_rgba(*hexc('#9fa452')); k.arc(size*.05, size*.05, size*.17, 0, 2*math.pi); k.fill()
    for i in range(22):   # 수술
        a = i*2*math.pi/22 + r.normal(0, .1); rr = size*r.uniform(.25, .36)
        k.set_source_rgba(*hexc(r.choice(['#f3d97a', '#e8c35a', '#fbe8a4']))); k.arc(rr*math.cos(a), rr*math.sin(a), max(1.0, size*.04), 0, 2*math.pi); k.fill()
    k.restore()

RIPE = [(0, '#a9c46c'), (.35, '#e6d46e'), (.6, '#f0a052'), (.8, '#e0563f'), (1, '#c8303a')]
def ripe_col(t):
    ts = [a for a, _ in RIPE]; cs = [hexc(b) for _, b in RIPE]
    return tuple(float(np.interp(t, ts, [c[i] for c in cs])) for i in range(3)) + (1.0,)

def berry(k, x, y, rad, ripe, seed, ang=0.0):
    """산딸기 열매: 둥근 골무 모양에 작은 구슬 알갱이가 입체적으로 모여 있다. 위쪽(꽃받침)이 줄기에 붙는다."""
    r = np.random.default_rng(seed); c0 = ripe_col(ripe)
    dk = tuple(v*.55 for v in c0[:3]) + (1,)
    sh = tuple(v*.72 for v in c0[:3]) + (1,)
    lt = tuple(min(1, v*1.08 + .06) for v in c0[:3]) + (1,)
    k.save(); k.translate(x, y); k.rotate(ang)
    rx, ry = rad, rad*1.12
    # 몸통 (알갱이 사이 어두운 틈)
    body = cr([(0, -ry*.92), (rx*.9, -ry*.6), (rx*1.0, ry*.05), (rx*.78, ry*.68), (0, ry*1.0), (-rx*.78, ry*.68), (-rx*1.0, ry*.05), (-rx*.9, -ry*.6)], n=6, closed=True)
    k.set_source_rgba(*dk); path(k, body); k.fill()
    L = np.array([-.55, -.6, .58]); L /= np.linalg.norm(L)
    drs = []
    nrow = 6
    for i, lat in enumerate(np.linspace(-1.0, 1.1, nrow)):
        ncol = max(3, int(round(8*math.cos(lat*.8))))
        off = (i % 2)*.5
        for j in range(ncol):
            lon = -1.45 + (j + off + r.uniform(-.12, .12))*2.9/ncol
            if abs(lon) > 1.5: continue
            nx, ny, nz = math.sin(lon)*math.cos(lat), -math.sin(lat), math.cos(lon)*math.cos(lat)
            px, py = rx*.86*nx, ry*.86*(-ny) if False else ry*.86*math.sin(lat)
            drs.append((nz, px, py, nx, math.sin(lat), nz))
    drs.sort(key=lambda d: d[0])
    dr = rad*.27
    for nz, px, py, nx, nyy, _ in drs:
        n = np.array([nx, nyy, max(nz, .05)]); lam = float(n @ L)
        fs = max(.5, nz)
        ra = math.atan2(py, px) if (px*px + py*py) > 1 else 0
        t = np.clip((lam + .2)/.9, 0, 1)
        base = tuple(sh[i]*(1-t) + c0[i]*t for i in range(3))
        k.save(); k.translate(px, py); k.rotate(ra); k.scale(fs, 1)
        k.set_source_rgba(*dk[:3], 1); k.arc(0, 0, dr, 0, 2*math.pi); k.fill()          # 알갱이 사이 틈
        k.set_source_rgba(*base, 1); k.arc(0, 0, dr*.84, 0, 2*math.pi); k.fill()
        k.save(); k.arc(0, 0, dr*.84, 0, 2*math.pi); k.clip()                         # 단단한 그림자 반달
        k.rotate(-ra)
        k.set_fill_rule(cairo.FILL_RULE_EVEN_ODD); k.rectangle(-dr*3, -dr*3, dr*6, dr*6); k.arc(-dr*.32, -dr*.32, dr*.92, 0, 2*math.pi)
        k.set_source_rgba(*tuple(v*.8 for v in base), 1); k.fill(); k.set_fill_rule(cairo.FILL_RULE_WINDING)
        k.restore()
        if lam > .35:
            k.rotate(-ra); k.set_source_rgba(1, .97, .93, min(.95, (lam-.3)*1.6) if ripe > .5 else min(.6, lam-.3))
            k.save(); k.translate(-dr*.32, -dr*.36); k.scale(1, .65); k.arc(0, 0, dr*.2, 0, 2*math.pi); k.fill(); k.restore()
        k.restore()
    k.set_source_rgba(*INK); ribbon(k, body, max(1.2, rad*.05), t0=.05, t1=.05, seed=seed+9)
    # 꽃받침: 위쪽에서 뒤로 젖혀진 가는 잎 다섯 장
    for i in range(5):
        a2 = -math.pi/2 + (i-2)*.62 + r.normal(0, .08)
        base_p = np.array([math.cos(a2)*rx*.32, -ry*.84 + abs(i-2)*ry*.05])
        tip = base_p + np.array([math.cos(a2)*rad*.75, math.sin(a2)*rad*.25 + rad*.32])
        sp = cr([base_p, (base_p + tip)/2 + np.array([0, -rad*.12]), tip], n=6)
        k.set_source_rgba(*hexc('#6f8f4c')); ribbon(k, sp, rad*.15, t0=.05, t1=.95, seed=seed+i)
        k.set_source_rgba(*INK); ribbon(k, sp + np.array([0, rad*.04]), max(.8, rad*.025), t0=.1, t1=.8, seed=seed+20+i)
    k.restore()

def bokeh_discs(img, n, seed, col='#ffe6b0', rmin=12, rmax=48, amt=(.08, .22), region=(0, 0, W, H), bias=None):
    """햇빛 받은 잎 사이로 보이는 부드러운 빛망울 (원형 조리개 모양, 가장자리 살짝 밝음)."""
    r = np.random.default_rng(seed); layer = np.zeros((H, W), np.float32)
    x0, y0, x1, y1 = region
    for i in range(n):
        x, y = r.uniform(x0, x1), r.uniform(y0, y1)
        if bias is not None and r.uniform() > np.exp(-np.hypot(x-bias[0], y-bias[1])/bias[2]): continue
        rr = int(r.uniform(rmin, rmax)); a = r.uniform(*amt)
        tmp = np.zeros_like(layer); cv2.circle(tmp, (int(x), int(y)), rr, a, -1, cv2.LINE_AA)
        cv2.circle(tmp, (int(x), int(y)), rr, a*1.5, max(1, rr//10), cv2.LINE_AA)
        layer = np.maximum(layer, tmp)
    layer = cv2.GaussianBlur(layer, (0, 0), 1.5)[..., None]*np.array(hexc(col)[:3], np.float32)
    return 1 - (1-img)*(1-layer)

def bee(k, x, y, s, ang, seed, wing=0.0):
    """보송보송한 꿀벌: 둥근 몸, 큰 눈, 투명한 날개, 다리에 꽃가루 뭉치."""
    r = np.random.default_rng(seed)
    k.save(); k.translate(x, y); k.rotate(ang); k.scale(s, s)
    for i, (wx, a0) in enumerate(((-2, -1.05 - wing*.3), (6, -.62 - wing*.3))):   # 날개 두 장
        k.save(); k.translate(wx, -8); k.rotate(a0)
        sp = cr([(0, 0), (10, -7), (30, -9), (40, -2), (34, 6), (14, 6)], n=6, closed=True)
        k.set_source_rgba(.92, .97, 1, .55); path(k, sp); k.fill()
        k.set_source_rgba(1, 1, 1, .8); ribbon(k, cr([(8, -4), (22, -6), (32, -3)], n=5), 1.4, t0=.2, t1=.4, seed=seed+i)
        k.set_source_rgba(*INK[:3], .55); ribbon(k, cr([(4, 0), (20, -2), (34, 0)], n=5), .6, seed=seed+5+i)
        k.set_source_rgba(*INK[:3], .85); ribbon(k, sp, 1.0, t0=.03, t1=.03, seed=seed+10+i)
        k.restore()
    for i, (lx, ly) in enumerate([(-6, 10), (2, 12), (10, 10)]):   # 다리
        lp = cr([(lx, ly), (lx-2, ly+8), (lx-1, ly+14)], n=5)
        k.set_source_rgba(*hexc('#3a2a24')); ribbon(k, lp, 1.8, 1.2, t0=0, t1=.3, seed=seed+20+i)
        if i == 0:
            k.save(); k.translate(lx-1.5, ly+7); k.scale(1, 1.3); k.set_source_rgba(*hexc('#f3c64a')); k.arc(0, 0, 3.6, 0, 2*math.pi); k.fill()
            k.set_source_rgba(*INK); k.set_line_width(.7); k.arc(0, 0, 3.6, 0, 2*math.pi); k.stroke(); k.restore()
    body = cr([(-22, 0), (-16, -11), (0, -14), (12, -10), (16, 0), (12, 10), (0, 14), (-16, 11)], n=6, closed=True)
    cel_shape(k, None, '#f6c544', '#cf8f3a', off=(3, -4), rim='#fde49a', rim_off=(-1.5, 2), sp=body)
    k.save(); path(k, body); k.clip()
    for sx in (-14, -4, 6):
        k.set_source_rgba(*hexc('#3a2a24')); path(k, cr([(sx, -16), (sx+5, -16), (sx+6, 0), (sx+5, 16), (sx, 16), (sx+1, 0)], n=4, closed=True)); k.fill()
    k.restore()
    for i in range(26):   # 보송보송한 털
        t = i/26*2*math.pi; px, py = 18*math.cos(t)*1.05 - 3, 13*math.sin(t)*1.05
        k.set_source_rgba(*hexc('#f8d76a' if math.sin(t) < 0 else '#d99a3e')); ribbon(k, np.array([[px, py], [px*1.12 + r.normal(0, .6), py*1.15 + r.normal(0, .6)]]), 1.3, t0=.1, t1=.8, seed=seed+30+i)
    k.set_source_rgba(*hexc('#3a2a24')); ribbon(k, cr([(-22, 0), (-26, 1), (-29, 2)], n=4), 2.4, t0=0, t1=.9, seed=seed+60)   # 침
    ink_closed(k, body, 1.4, seed+61, 2)
    head = cr([(14, -2), (18, -10), (27, -11), (33, -4), (32, 6), (24, 10), (16, 6)], n=6, closed=True)
    cel_shape(k, None, '#4a3830', '#2e221e', off=(2, -3), sp=head)
    ink_closed(k, head, 1.2, seed+62, 1)
    k.set_source_rgba(*hexc('#1e1614')); k.arc(26, -2, 4.6, 0, 2*math.pi); k.fill()        # 큰 눈
    k.set_source_rgba(1, 1, 1, 1); k.arc(27.4, -3.6, 1.8, 0, 2*math.pi); k.fill(); k.arc(24.8, -.4, .8, 0, 2*math.pi); k.fill()
    k.set_source_rgba(*hexc('#f09a8c', .8)); k.arc(29, 4, 2, 0, 2*math.pi); k.fill()
    for i, (ax, ay) in enumerate([(24, -10), (28, -10)]):   # 더듬이
        k.set_source_rgba(*hexc('#2e221e')); ribbon(k, cr([(ax, ay), (ax+3, ay-7), (ax+8, ay-11)], n=5), 1.3, t0=0, t1=.2, seed=seed+70+i)
        k.arc(ax+8, ay-11, 1.6, 0, 2*math.pi); k.fill()
    k.restore()

def poop(k, DX, DY, s=1.5, speed=True, seed=500):
    q = np.random.default_rng(seed)
    if speed:
        for i, ox in enumerate((-7, 0, 8)):
            y0 = DY - 120*s/1.5 + q.uniform(-6, 6); y1 = DY - 30*s/1.5 + q.uniform(-6, 6)
            k.set_source_rgba(*hexc('#f8f1e2', .75)); ribbon(k, cr([(DX+ox*s/1.5, y0), (DX+ox*s/1.5+.5, (y0+y1)/2), (DX+ox*s/1.5, y1)], n=8), (3.2 - abs(ox)*.15)*s/1.5, t0=.5, t1=.15, seed=seed+1+i)
    Z = lambda pts: [(DX + x*s, DY + y*s) for x, y in pts]
    drop = cr(Z([(0, -24), (11, -6), (15, 8), (6, 17), (-7, 17), (-15, 8), (-11, -6)]), n=8, closed=True)
    cel_shape(k, None, '#f7f3ea', '#b9b4c9', off=(4*s/1.5, -5*s/1.5), sp=drop)
    k.save(); path(k, drop); k.clip()
    k.set_source_rgba(*hexc('#6b5a5a')); path(k, cr(Z([(-4, 2), (5, 0), (8, 9), (0, 13), (-7, 9)]), n=6, closed=True)); k.fill()
    seed_dot(k, DX + 1*s/1.5, DY + 6*s, 4.2*s/1.5)
    k.restore()
    k.set_source_rgba(*INK); ribbon(k, drop, 2.0*min(1.4, s/1.5), t0=.05, t1=.05, seed=seed+20)

def seed_dot(k, x, y, r, ang=.5, crack=False):
    k.save(); k.translate(x, y); k.rotate(ang); k.scale(1, .7)
    k.set_source_rgba(*hexc('#e4b85e')); k.arc(0, 0, r, 0, 2*math.pi); k.fill()
    k.set_source_rgba(*hexc('#c48d3e')); k.arc(r*.25, r*.25, r*.7, 0, 2*math.pi); k.fill()
    k.set_source_rgba(*hexc('#e4b85e')); k.arc(-r*.1, -r*.1, r*.7, 0, 2*math.pi); k.fill()
    k.set_source_rgba(*hexc('#fff0c4')); k.arc(-r*.3, -r*.3, r*.3, 0, 2*math.pi); k.fill()
    k.restore()

# ------------------------------------------------------------------ 새
def bird(k, BX, BY, SC, pose='perch', eye='open', tail_up=False, flip=False, legs=True, berry_in_beak=False, wing_phase=0.0, seed=0, sqx=1.0, sqy=1.0, rot=0.0, tail_ang=None):
    """동글동글한 참새. 원점은 발이 가지에 닿는 점. pose: perch | fly."""
    sx = -1 if flip else 1
    cr_, sr_ = math.cos(rot), math.sin(rot)
    def T(pts):
        out = []
        for x, y in pts:
            x, y = x*sqx, y*sqy
            x, y = x*cr_ - y*sr_, x*sr_ + y*cr_
            out.append((BX + sx*x*SC, BY + y*SC))
        return np.array(out)
    lw = SC/1.3
    def fly_wing(dx, dy, sc_, base, dark, stripe, sd):
        """깃털이 갈라진 날개: 첫째날개깃 5장 + 덮깃."""
        up = wing_phase
        W_ = lambda pts: T([(dx + x*sc_, dy + y*sc_) for x, y in pts])
        wrist = (-38, -206 - 38*up)
        tips = [(-112, -300 - 78*up), (-122, -276 - 66*up), (-124, -246 - 50*up), (-118, -214 - 34*up), (-104, -184 - 20*up), (-86, -160 - 10*up)]
        for i, tp in enumerate(tips):
            b0 = (wrist[0] + 18 - i*6, wrist[1] + 10 + i*12)
            fe = W_([b0, ((b0[0]+tp[0])/2 - 4, (b0[1]+tp[1])/2 - 4), tp])
            k.set_source_rgba(*hexc(base if i % 2 else dark)); ribbon(k, cr(fe, n=8), 30*SC*sc_, 18*SC*sc_, t0=.02, t1=.3, seed=sd+i, wob=.05)
            k.set_source_rgba(*INK); ribbon(k, cr(fe + np.array([0, 3*SC*sc_]), n=8), 1.4*lw, t0=.1, t1=.5, seed=sd+10+i)
        cov = W_([(12, -140), (-6, -186 - 28*up), (-30, -224 - 44*up), (-62, -232 - 46*up), (-80, -206 - 34*up), (-74, -170 - 16*up), (-48, -134), (-20, -110), (12, -104)])
        sp = cel_shape(k, cov, base, dark, off=(6*sx, -10))
        k.save(); path(k, sp); k.clip()
        for i, (a_, b_) in enumerate([((0, -128), (-66, -214 - 40*up)), ((-12, -116), (-74, -184 - 25*up))]):
            k.set_source_rgba(*hexc(stripe)); ribbon(k, W_([a_, ((a_[0]+b_[0])/2, (a_[1]+b_[1])/2 - 4), b_]), 6*lw*sc_, t0=.1, t1=.6, seed=sd+20+i)
        k.restore()
        ink_closed(k, sp, 2.4*lw, sd+30)
    if pose == 'fly':   # 먼 쪽 날개 (몸 뒤, 어둡고 조금 작게)
        fly_wing(-14, 6, .86, '#6a4636', '#4b3140', '#9a7458', seed+1)
    if legs and pose != 'fly':
        for fx in (-6, 26):
            lp = T([(fx, -14), (fx+2, -4), (fx+3, 2)])
            k.set_source_rgba(*hexc('#c48a78')); ribbon(k, lp, 4.2*lw, t0=0, t1=0, seed=fx+50)
            for dx in (-9, 0, 10):
                toe = T([(fx+3, 1), (fx+3+dx*.6, 4), (fx+3+dx, 8)])
                k.set_source_rgba(*hexc('#a96f66')); ribbon(k, toe, 3.4*lw, t0=0, t1=.5, seed=abs(fx*7+dx))
                k.set_source_rgba(*INK); ribbon(k, toe, 1.2*lw, t0=.1, t1=.5, seed=abs(fx*7+dx)+1)
            k.set_source_rgba(*INK); ribbon(k, lp, 1.3*lw, t0=.1, t1=.1, seed=fx+51)
    # 꼬리: 깃털 세 장이 겹쳐 끝이 뾰족하게 모인다. tail_ang = 수평에서 위로 들린 각도(라디안)
    if tail_ang is None:
        tail_ang = {('fly', False): .08, ('fly', True): .6, ('perch', False): .35, ('perch', True): .95}[('fly' if pose == 'fly' else 'perch', bool(tail_up))]
    tb = np.array([-58.0, -46.0])
    for i, (da, L, w, col, shc) in enumerate([(.16, 96, 24, '#6a4636', '#4a3040'), (-.16, 96, 24, '#6a4636', '#4a3040'), (0, 112, 30, '#7f5642', '#55394a')]):
        a_ = tail_ang + da
        u = np.array([-math.cos(a_), -math.sin(a_)]); v = np.array([-u[1], u[0]])
        prof = [(0, -.5), (.45, -.52), (.78, -.3), (1.0, 0), (.78, .3), (.45, .52), (0, .5)]
        fe = T([tuple(tb + u*L*pu + v*w*pv) for pu, pv in prof])
        sp = cel_shape(k, fe, col, shc, off=(5*sx, 6), n=6)
        k.set_source_rgba(*hexc('#b48a68', .9)); ribbon(k, T([tuple(tb + u*L*.12), tuple(tb + u*L*.55 + v*1.5), tuple(tb + u*L*.9)]), 1.6*lw, t0=.1, t1=.5, seed=seed+60+i)
        ink_closed(k, sp, 2.3*lw, seed+61+i, 1)
    body = T([(30, -196), (72, -186), (98, -160), (104, -132), (98, -96), (80, -56), (50, -24), (10, -12),
              (-30, -20), (-62, -44), (-78, -82), (-72, -124), (-48, -168), (-12, -192)])
    bsp = cel_shape(k, body, '#a87556', '#755062', off=(14*sx, -16), rim='#f0cfa0', rim_off=(-5*sx, 6))
    k.save(); path(k, bsp); k.clip()
    blsp = cr(T([(98, -110), (92, -80), (74, -50), (44, -24), (6, -14), (2, -40), (26, -76), (60, -100)]), n=10, closed=True)
    cel_shape(k, None, '#f2e3c8', '#d8c2b4', off=(16*sx, -18), sp=blsp)
    csp = cr(T([(-30, -182), (0, -196), (40, -197), (76, -184), (96, -160), (70, -164), (36, -170), (0, -170), (-34, -160), (-54, -150)]), n=10, closed=True)
    k.set_source_rgba(*hexc('#8f5a42')); path(k, csp); k.fill()
    cx, cy = T([(34, -132)])[0]
    k.save(); k.translate(cx, cy); k.scale(1, .8); k.set_source_rgba(*hexc('#3d2b2e')); k.arc(0, 0, 8*lw, 0, 2*math.pi); k.fill(); k.restore()
    px, py = T([(72, -128)])[0]
    k.save(); k.translate(px, py); k.scale(1.5, .8); k.set_source_rgba(*hexc('#f09a8c', .75)); k.arc(0, 0, 10*lw, 0, 2*math.pi); k.fill(); k.restore()
    for i, (x0, y0) in enumerate([(70, -80), (52, -60), (80, -96), (34, -44)]):
        k.set_source_rgba(*hexc('#d7c1a8', .9)); ribbon(k, T([(x0, y0), (x0+8, y0+5), (x0+16, y0+2)]), 1.6*lw, seed=200+i)
    k.restore()
    ink_closed(k, bsp, 3.0*lw, seed+71, 3)
    # 날개 (가까운 쪽)
    if pose == 'fly':
        fly_wing(0, 0, 1.0, '#8b5c43', '#5b3c45', '#d6ad7c', seed+300)
    else:
        wing = T([(4, -150), (-30, -142), (-66, -118), (-100, -92), (-112, -86), (-80, -66), (-40, -58), (2, -70), (22, -100), (20, -132)])
        stripes = [((-4, -126), (-96, -88)), ((0, -106), (-84, -76)), ((4, -88), (-60, -64))]
        wsp = cel_shape(k, wing, '#8b5c43', '#5b3c45', off=(6*sx, -10))
        k.save(); path(k, wsp); k.clip()
        for i, ((a, b), cc) in enumerate(zip(stripes, ['#d6ad7c', '#c99b6c', '#e1bd8d'])):
            k.set_source_rgba(*hexc(cc)); ribbon(k, T([a, ((a[0]+b[0])/2, (a[1]+b[1])/2 - 4), b]), 6.5*lw, t0=.1, t1=.6, seed=300+i)
            k.set_source_rgba(*hexc('#4a2f2e', .8)); ribbon(k, T([(a[0]-2, a[1]+7), ((a[0]+b[0])/2-2, (a[1]+b[1])/2 + 5), (b[0]+6, b[1]+5)]), 1.5*lw, t0=.1, t1=.4, seed=310+i)
        k.restore()
        ink_closed(k, wsp, 2.4*lw, seed+81)
    # 부리
    beak = T([(98, -150), (124, -140), (98, -128)])
    k.set_source_rgba(*hexc('#e8b26a')); path(k, cr(beak, n=6, closed=True)); k.fill()
    k.set_source_rgba(*hexc('#b97a48')); path(k, cr(T([(98, -139), (124, -140), (98, -128)]), n=6, closed=True)); k.fill()
    k.set_source_rgba(*INK); ribbon(k, cr(beak, n=6, closed=True), 2.2*lw, t0=.05, t1=.05, seed=90)
    if berry_in_beak:
        bx, by = T([(132, -130)])[0]
        berry(k, bx, by, 16*SC, 1.0, seed+700, ang=.3*sx)
        k.set_source_rgba(*hexc('#c8303a', .9)); jx, jy = T([(112, -128)])[0]; k.arc(jx, jy, 3*lw, 0, 2*math.pi); k.fill()
    # 눈
    if eye == 'happy':
        k.set_source_rgba(*INK); ribbon(k, cr(T([(44, -146), (52, -158), (62, -162), (72, -156), (78, -146)]), n=10), 5.2*lw, t0=.2, t1=.25, seed=95)
        ribbon(k, cr(T([(78, -147), (84, -150), (88, -155)]), n=6), 2.0*lw, t0=.1, t1=.7, seed=98)
    else:
        ex, ey = T([(62, -150)])[0]
        k.save(); k.translate(ex, ey); k.scale(1, 1.18)
        k.set_source_rgba(*hexc('#2a1c1e')); k.arc(0, 0, 11*SC, 0, 2*math.pi); k.fill()
        k.set_source_rgba(1, 1, 1, 1); k.arc(3*SC*sx, -4*SC, 4.2*SC if eye == 'sparkle' else 3.2*SC, 0, 2*math.pi); k.fill()
        if eye == 'sparkle':
            k.arc(-4*SC*sx, 4*SC, 2*SC, 0, 2*math.pi); k.fill()
        k.restore()
    k.set_source_rgba(*INK); ribbon(k, cr(T([(30, -194), (34, -208), (44, -214)]), n=8), 2.2*lw, t0=.1, t1=.6, seed=96)
    ribbon(k, cr(T([(38, -194), (46, -204), (56, -205)]), n=8), 1.8*lw, t0=.1, t1=.6, seed=97)
    return T

def bird_far(k, x, y, s, phase, col='#4a3440', rim=None, seed=0, flip=False):
    """멀리 나는 작은 새 실루엣."""
    sx = -1 if flip else 1
    T = lambda pts: np.array([(x + sx*a*s, y + b*s) for a, b in pts])
    up = phase
    body = cr(T([(14, -2), (6, -8), (-10, -7), (-22, -2), (-10, 5), (6, 6)]), n=6, closed=True)
    w1 = cr(T([(2, -4), (-6, -20*up - 4), (-14, -30*up - 6), (-18, -28*up - 4), (-10, -4)]), n=5, closed=True)
    w2 = cr(T([(4, -3), (8, -18*up - 4), (2, -26*up - 6), (-4, -24*up - 4), (-4, -3)]), n=5, closed=True)
    for sp in (w2, body, w1):
        k.set_source_rgba(*hexc(col)); path(k, sp); k.fill()
    if rim:
        k.set_source_rgba(*hexc(rim, .9)); ribbon(k, T([(-18, -3), (-6, -8), (8, -7)]), 1.4*s/2, t0=.2, t1=.2, seed=seed)
