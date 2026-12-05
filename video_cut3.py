"""산딸기 - 컷 3 "씨앗" 영상 (6초, 24fps, 소리 포함).
봄비가 똥 위로 떨어지고, 빗물이 흙으로 스며들어 씨앗까지 내려간다.
씨앗이 물을 머금고 부풀다가 껍질이 톡 갈라지며 뿌리가 나온다.
카메라는 땅 위에서 시작해 빗물을 따라 땅속으로 천천히 내려간다 (1컷).
씨앗·뿌리·물방울·똥은 2컷(두 프레임마다 새 그림), 비와 튀는 물은 1컷.
사용법: python3 video_cut3.py  ->  video/cut3.mp4"""
import os, math, wave, subprocess, shutil
from multiprocessing import Pool
import numpy as np, cv2
from lib import *
from video_cut2 import ease, lerp, keyed

FPS, N = 24, 144
OUT = 'video'; FR = os.path.join(OUT, 'frames3')
GY = 560
SX, SY = 1010, 840                 # 씨앗 중심
L_ = 2.6

SOAK0, SWELL0 = 24, 50             # 스며들기 시작, 씨앗이 부풀기 시작
SHAKE_F, CRACK_F, POP_F = 92, 104, 114
ROOT_END = 140

def mixh(a, b, t):
    return '#' + ''.join(f'{int(round(v*255)):02x}' for v in mixc(a, b, t)[:3])

# ------------------------------------------------------------------ 움직이지 않는 부분
def static_layers():
    s, c = new(1)
    sky(c, [(0,'#7f8ba1'), (.55,'#aab3bf'), (1,'#d2d4d0')], y_end=420, seed=301, n=300)
    q = np.random.default_rng(302)
    for i in range(90):
        x, y = q.uniform(-100, W+100), q.uniform(0, 260); L = q.uniform(200, 520)
        c.set_source_rgba(*hexc(q.choice(['#9aa2b2', '#b6bcc6', '#8a93a6', '#c6cad0']))[:3], q.uniform(.25, .5))
        ribbon(c, cr([(x, y), (x+L*.5, y+q.normal(0, 8)), (x+L, y+q.normal(0, 8))], n=8), q.uniform(30, 70), t0=.3, t1=.4, seed=int(q.integers(1e9)), wob=.3)
    yi = hill(c, 400, 26, 331, '#8c9a70', '#6f7d58', ['#8f9c6c', '#7f8e60', '#9aa476'], n=400)
    trees(c, yi, 9, 333, cols=('#4f6450', '#46594a'), light='#728866', smin=24, smax=50)
    c.set_source_rgb(*hexc('#71805a')[:3]); c.rectangle(0, 420, W, 200); c.fill()
    meadow(c, 420, 540, 900, ['#8f9a66', '#a3a271', '#7d8c5a', '#b0ad7c'], 60, 150, 6, 12, 341)
    img = post_bg(s, 8.0, 380, '#d8dbe0', .3, 90)
    cs, k = new(2)
    xs = np.linspace(-20, W+20, 50)
    surf = GY - 40 + fbm(1, 50, [6, 2], 351)[0]*5
    face = GY + fbm(1, 50, [5, 2], 352)[0]*4
    sp_, fp_ = cr(list(zip(xs, surf)), n=6), cr(list(zip(xs, face)), n=6)
    k.set_source_rgba(*hexc('#5e4637')); path(k, np.concatenate([sp_, fp_[::-1]])); k.fill()
    k.save(); path(k, np.concatenate([sp_, fp_[::-1]])); k.clip()
    strokes(k, np.random.default_rng(353), lambda r: (r.uniform(0, W), r.uniform(GY-42, GY+4)), 500, lambda x, y, r: jit(hexc(r.choice(['#6e5444', '#523d31', '#7a5f4c'])), .02, r), 20, 70, 4, 9, ang=0, angj=.1, alpha=(.4, .7))
    puddles = []
    for i in range(10):
        x = np.random.default_rng(354+i).uniform(0, W); w_ = np.random.default_rng(355+i).uniform(60, 160)
        if abs(x - SX) < 170: continue
        puddles.append((x, GY-20, w_))
        k.save(); k.translate(x, GY-20); k.scale(1, .16); k.set_source_rgba(*hexc('#a9b3c2', .8)); k.arc(0, 0, w_/2, 0, 2*math.pi); k.fill(); k.restore()
    k.restore()
    g = cairo.LinearGradient(0, GY, 0, H)
    for t, col in [(0, '#6a4e3e'), (.4, '#57402f'), (1, '#3e2c26')]: g.add_color_stop_rgb(t, *hexc(col)[:3])
    k.set_source(g); path(k, np.concatenate([fp_, [[W+20, H+10], [-20, H+10]]])); k.fill()
    k.save(); path(k, np.concatenate([fp_, [[W+20, H+10], [-20, H+10]]])); k.clip()
    strokes(k, np.random.default_rng(360), lambda r: (r.uniform(0, W), r.uniform(GY, H)), 1100, lambda x, y, r: jit(hexc(r.choice(['#6b4f3d', '#4d3a2e', '#7a5a43', '#5c4434'])), .02, r), 20, 80, 6, 16, ang=0, angj=.35, alpha=(.3, .6))
    k.restore()
    q = np.random.default_rng(370)
    for i in range(38):
        x, y = q.uniform(0, W), q.uniform(GY+30, H+20); rr = q.uniform(8, 32)
        if abs(x-SX) < 210 and abs(y-SY) < 150: continue
        pts = [(x + rr*q.uniform(.8, 1.25)*math.cos(a_), y + rr*.7*q.uniform(.8, 1.2)*math.sin(a_)) for a_ in np.linspace(0, 2*math.pi, 7)[:-1]]
        sp = cel_shape(k, pts, q.choice(['#8c7a6c', '#7a6a62', '#9a8676', '#6f625e']), '#4c3f42', off=(rr*.25, -rr*.25), rim='#b3a090', rim_off=(-rr*.12, rr*.15), n=6)
        ink_closed(k, sp, 1.6, 371+i, 1)
    for i in range(12):
        x = q.uniform(0, W)
        if abs(x-SX) < 180: continue
        L = q.uniform(100, 260)
        k.set_source_rgba(*hexc('#c9b28f', .75)); ribbon(k, cr([(x, GY), (x + q.normal(0, 24), GY+L*.5), (x + q.normal(0, 50), GY+L)], n=10), q.uniform(2.5, 5), t0=0, t1=.9, seed=380+i)
    k.set_source_rgba(*INK); ribbon(k, fp_, 3.0, t0=0, t1=0, seed=430)
    cp, ca = cel_down(cs)
    return over(img, cp, ca), puddles

# ------------------------------------------------------------------ 카메라: 땅 위 -> 땅속 (1컷)
def cam(f):
    u = ease(min(1, max(0, (f - 30)/72)))
    z = lerp(1.45, 1.13, u)
    cx = lerp(1010, 1030, u)
    cy = lerp(H/(2*1.45) + 2, H - H/(2*1.13), u)
    cy = min(max(cy, H/(2*z)), H - H/(2*z))
    return z, cx, cy

def cam_apply(img, f):
    z, cx, cy = cam(f)
    M = np.float32([[z, 0, W/2 - z*cx], [0, z, H/2 - z*cy]])
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

# ------------------------------------------------------------------ 빗물 방울 (흙 속)
PATHS = [cr(p, n=10) for p in [[(950, GY), (930, 640), (960, 720), (975, 770)],
                               [(1010, GY), (1030, 650), (1005, 720), (1010, 760)],
                               [(1080, GY), (1100, 660), (1070, 740), (1050, 780)]]]
TRAVEL = 30
DROPS = [(pi, t0) for pi in range(3) for t0 in range(SOAK0 + pi*3, 100, 9)]   # (길, 출발 프레임)
ARRIVALS = sorted(t0 + TRAVEL for _, t0 in DROPS)

def drops(k, d):
    for pi, t0 in DROPS:
        u = (d - t0)/TRAVEL
        if not 0 <= u <= 1: continue
        pp = PATHS[pi]; t = u**1.4
        x, y = pp[int(t*(len(pp)-1))]
        rr = (7.5 - t*3)*min(1, u*5)                  # 흙에서 스며 나오며 맺힌다
        a = .95*min(1, (1 - u)*5)                     # 씨앗에 닿으며 스며든다
        k.save(); k.translate(x, y); k.scale(1, 1.12)
        k.set_source_rgba(*hexc('#a9c8e2')[:3], a); k.arc(0, 0, rr, 0, 2*math.pi); k.fill()
        k.set_source_rgba(1, 1, 1, a); k.arc(-rr*.35, -rr*.35, rr*.35, 0, 2*math.pi); k.fill()
        k.set_source_rgba(*INK[:3], .6*a); k.set_line_width(1.2); k.arc(0, 0, rr, 0, 2*math.pi); k.stroke()
        k.restore()

def wet(d):
    return ease(min(1, max(0, (d - SWELL0)/50)))

# ------------------------------------------------------------------ 씨앗
CRACK = np.array([(50*L_, -4*L_), (36*L_, -10*L_), (28*L_, 2*L_), (16*L_, -4*L_), (6*L_, 6*L_)])
SHELL = cr([(-48*L_, 0), (-34*L_, -26*L_), (0, -34*L_), (36*L_, -24*L_), (50*L_, 0), (36*L_, 24*L_), (0, 32*L_), (-34*L_, 24*L_)], n=8, closed=True)
ROOT = cr([(1128, 862), (1162, 905), (1166, 960), (1150, 1006), (1166, 1040)], n=12)

def seed_scale(d):
    s = 1 + .055*wet(d)
    for a in ARRIVALS:                                # 물방울을 꿀꺽 삼킬 때마다 살짝 부풂
        if a >= SWELL0 and 0 <= d - a < 8: s += .018*math.sin(math.pi*(d - a)/8)
    return s

def seed_draw(k, d):
    sc = seed_scale(d)
    sh = 0.0
    if SHAKE_F <= d < POP_F:                          # 꿈틀꿈틀, 점점 세게
        amp = .012 + .035*(d - SHAKE_F)/(POP_F - SHAKE_F)
        sh = amp*(1 if (d//2) % 2 else -1)
    if POP_F <= d < POP_F + 8: sh = keyed(d, [(POP_F, -.05), (POP_F + 4, .02), (POP_F + 8, 0)])
    sqy = keyed(d, [(POP_F - 2, 1.0), (POP_F, .94), (POP_F + 4, 1.03), (POP_F + 8, 1.0)]) if POP_F - 2 <= d < POP_F + 8 else 1.0
    # 젖은 흙 자국
    w = wet(d)
    if w > 0:
        rg = cairo.RadialGradient(SX, SY, 20, SX, SY, 330)
        rg.add_color_stop_rgba(0, .16, .1, .1, .55*w); rg.add_color_stop_rgba(1, 0, 0, 0, 0); k.set_source(rg); k.paint()
    k.save(); k.translate(SX, SY); k.rotate(.3 + sh); k.scale(sc/sqy**.5, sc*sqy)
    base = mixh('#e2b45c', '#c99848', w*.5); shade = mixh('#b98339', '#9c6c2e', w*.5)
    cel_shape(k, None, base, shade, off=(14, -16), rim='#fbe3a2', rim_off=(-8, 10), sp=SHELL)
    k.save(); path(k, SHELL); k.clip()
    for i in range(6):
        x0 = -36*L_ + i*14*L_
        k.set_source_rgba(*hexc('#c99a4a', .8)); ribbon(k, cr([(x0, -26*L_), (x0+4*L_, 0), (x0, 26*L_)], n=8), 3.2, seed=390+i)
    if w > .3:                                        # 물기 반짝임
        k.set_source_rgba(1, 1, 1, .55*(w - .3)/.7); ribbon(k, cr([(-30*L_, -22*L_), (-10*L_, -29*L_), (10*L_, -29*L_)], n=8), 6, t0=.3, t1=.4, seed=388)
    k.restore()
    ink_closed(k, SHELL, 4.0, 395, 2)
    cf = min(1, max(0, (d - CRACK_F)/(POP_F - CRACK_F)))   # 금이 오른쪽 끝에서부터 번진다
    if cf > 0:
        full = cr(CRACK, n=6); m = max(3, int(round(cf*len(full))))
        op = 1 + .8*min(1, max(0, (d - POP_F)/6))
        k.set_source_rgba(*hexc('#3b2622')); ribbon(k, full[:m], 5*op, t0=.05, t1=.6, seed=396)
        k.set_source_rgba(*hexc('#f3e6c0')); ribbon(k, full[:m] + np.array([0, 4]), 2.2, t0=.1, t1=.6, seed=397)
    k.restore()
    return sc

def root_draw(k, d, sc):
    g = ease(min(1, max(0, (d - POP_F)/(ROOT_END - POP_F))))**.8
    if g <= 0: return
    pts = (ROOT - [SX, SY])*sc + [SX, SY]
    m = max(4, int(round(g*len(pts))))
    rp = pts[:m].copy()
    ss = np.linspace(0, 1, m)
    rp[:, 0] += 6*np.sin(d*.5)*ss**2*(1 - g*.7)       # 뿌리 끝이 길을 더듬는다
    wid = np.linspace(22*(.6 + .4*g), 6 + 8*(1 - g), m)
    k.set_source_rgba(*hexc('#f7f0dc')); ribbon(k, rp, wid[0], wid[-1], t0=.02, t1=.45, seed=398)
    k.set_source_rgba(*hexc('#d8cba8')); ribbon(k, rp + np.array([5, 0]), wid[0]*.3, 2, t0=.02, t1=.5, seed=399)
    A, B, _ = tube(rp, wid, 400)
    k.set_source_rgba(*INK); ribbon(k, A, 2.2, t0=.05, t1=.3, seed=401); ribbon(k, B, 2.4, t0=.05, t1=.3, seed=402)
    h = min(1, max(0, (d - 128)/12))                  # 뿌리털
    q = np.random.default_rng(403)
    for i in range(10):
        j = int(q.integers(4, len(ROOT)-2)); side = A if i % 2 else B; L = q.uniform(10, 18); nz = q.normal(0, 2, 2)
        if j >= m - 2 or h <= 0: continue
        p0 = side[j]; dv = side[j] - rp[j]; dv /= np.linalg.norm(dv) + 1e-9
        k.set_source_rgba(*hexc('#f7f0dc', .9)); ribbon(k, np.array([p0, p0 + dv*L*h + nz*h]), 1.4, t0=.1, t1=.7, seed=403+i)

def pop_lines(k, d):
    if not POP_F <= d < POP_F + 8: return
    a = 1 - (d - POP_F)/8; ox, oy = 1136, 872; r0 = 26 + (d - POP_F)*5
    for i, ang in enumerate([-1.3, -.7, -.1, .5]):
        k.set_source_rgba(*hexc('#fff4cf')[:3], a)
        ribbon(k, np.array([(ox + r0*math.cos(ang), oy + r0*math.sin(ang)), (ox + (r0 + 24)*math.cos(ang), oy + (r0 + 24)*math.sin(ang))]), 4, t0=.1, t1=.6, seed=450+i)

# ------------------------------------------------------------------ 땅 위의 똥: 빗물에 젖어 퍼진다
POOP_HITS = [8, 22]
def poop_draw(k, d):
    q2 = np.random.default_rng(415)
    ang_ = np.linspace(0, 2*math.pi, 15)[:-1]
    rad_ = 1 + q2.uniform(-.18, .22, len(ang_))
    soak = ease(min(1, d/70))
    hit = 0.0
    for h in POOP_HITS:
        if 0 <= d - h < 6: hit = max(hit, 1 - (d - h)/6)
    rx = 120*(1 + .07*soak + .04*hit); ry = 26*(1 - .12*soak - .1*hit)
    splat = cr([(SX + rx*r_*math.cos(t), GY - 34 + 6*soak + ry*r_*math.sin(t) - 10*(1 - .3*soak)*max(0, -math.sin(t))) for t, r_ in zip(ang_, rad_)], n=6, closed=True)
    for i, (x0, x1) in enumerate([(905, 892), (1118, 1136), (1060, 1066)]):   # 녹아 흘러내린 자국이 점점 길어진다
        L = .35 + .65*soak
        k.set_source_rgba(*hexc('#e4dfd4', .75)); ribbon(k, cr([(x0, GY-28), (x0 + (x1-x0)*L*.5, GY-28 + 11*L), (x0 + (x1-x0)*L, GY-28 + 22*L)], n=6), 9, 4, t0=0, t1=.6, seed=410+i)
    cel_shape(k, None, mixh('#ece8de', '#ddd6c8', soak), '#bdb6c6', off=(6, -8), rim='#ffffff', rim_off=(-3, 4), sp=splat)
    k.save(); path(k, splat); k.clip()
    for i, (cx, cy, rx_, ry_) in enumerate([(985, GY-42, 34, 10), (1040, GY-36, 22, 8), (1070, GY-46, 12, 5)]):
        pts = [(cx + rx_*q2.uniform(.7, 1.2)*math.cos(t), cy + 6*soak + ry_*q2.uniform(.7, 1.3)*math.sin(t)) for t in np.linspace(0, 2*math.pi, 8)[:-1]]
        k.set_source_rgba(*hexc('#6f6060', .85 - .25*soak)); path(k, cr(pts, n=5, closed=True)); k.fill()
    for i, (x, y) in enumerate([(960, GY-30), (1022, GY-46), (1098, GY-32)]):
        seed_dot(k, x, y + 6*soak, 5.5, ang=q2.uniform(0, 3))
    k.restore()
    ink_closed(k, splat, 2.4, 399, 3)
    for h in POOP_HITS:                               # 똥 위로 떨어진 큰 빗방울: 왕관처럼 튄다
        t = d - h
        if not 0 <= t < 6: continue
        a = 1 - t/6; hx, hy = (1000 if h == 8 else 1052), GY - 44
        for j, dx in enumerate((-1.2, -.5, .5, 1.2)):
            k.set_source_rgba(*hexc('#eef3f8')[:3], .9*a)
            ribbon(k, cr([(hx + dx*8, hy), (hx + dx*(14 + t*5), hy - 10 - t*4), (hx + dx*(20 + t*8), hy - 16 - t*3)], n=5), 3, t0=0, t1=.6, seed=460+j)
            k.arc(hx + dx*(22 + t*9), hy - 20 - t*2 + t*t*.8, 3.2, 0, 2*math.pi); k.fill()

# ------------------------------------------------------------------ 비 (1컷)
RQ = np.random.default_rng(440)
RAIN = [(RQ.uniform(-100, W+200), RQ.uniform(0, 900), RQ.uniform(30, 100), RQ.uniform(1, 2.4), RQ.uniform(.15, .45), RQ.uniform(38, 52)) for _ in range(700)]
BIG = [(RQ.uniform(0, W+200), RQ.uniform(0, 900), RQ.uniform(120, 220), RQ.uniform(60, 80)) for _ in range(45)]
SPL = [(RQ.uniform(0, W), GY - RQ.uniform(8, 38), RQ.uniform(10, 26), int(RQ.integers(0, N))) for _ in range(150)]

def rain_layer(f, puddles):
    rs, rc = new(1)
    for x, y0, L, lw, a, v in RAIN:
        y = (y0 + v*f) % 900 - 120; x_ = x - (y + 120)*.15
        if y + L > GY - 30: continue
        rc.set_source_rgba(.93, .95, 1, a); rc.set_line_width(lw); rc.move_to(x_, y); rc.line_to(x_ - L*.15, y + L); rc.stroke()
    for x, y, rx, t0 in SPL:                          # 땅에 떨어져 튀는 물: 고리가 퍼지며 사라짐
        t = (f - t0) % 24
        if t >= 7 or 870 < x < 1150: continue
        a = 1 - t/7; r = rx*(.4 + .12*t)
        rc.save(); rc.translate(x, y); rc.scale(1, .28); rc.set_source_rgba(.89, .91, .94, .75*a); rc.set_line_width(2.4); rc.arc(0, 0, r, 0, 2*math.pi); rc.stroke(); rc.restore()
        if t < 3:
            for dx in (-1, 0, 1):
                rc.set_source_rgba(.93, .95, .97, .85*(1 - t/3)); rc.set_line_width(2)
                rc.move_to(x + dx*rx*.3, y); rc.line_to(x + dx*rx*(.5 + .15*t), y - 8 - 5*t); rc.stroke()
    for i, (x, y, w_) in enumerate(puddles):          # 웅덩이 물결
        for j in range(2):
            t = (f + i*7 + j*11) % 18
            r = w_*.08 + t*w_*.025; a = (1 - t/18)*.6
            rc.save(); rc.translate(x + (j - .5)*w_*.3, y); rc.scale(1, .16); rc.set_source_rgba(.95, .96, 1, a); rc.set_line_width(4); rc.arc(0, 0, r, 0, 2*math.pi); rc.stroke(); rc.restore()
    bs, bc = new(1)
    for x, y0, L, v in BIG:
        y = (y0 + v*f) % 900 - 220; x_ = x - (y + 220)*.15
        if y + L > GY - 30: continue
        bc.set_source_rgba(.95, .97, 1, .55); bc.set_line_width(5); bc.move_to(x_, y); bc.line_to(x_ - L*.15, y + L); bc.stroke()
    return rs, bs

# ------------------------------------------------------------------ 프레임 합성 (병렬)
G = {}
def frame(f):
    bg, puddles = G['layers']
    d = f - f % 2
    cs, k = new(2)
    seedw = seed_draw(k, d); root_draw(k, d, seedw); pop_lines(k, d)
    drops(k, d); poop_draw(k, d)
    cp, ca = cel_down(cs)
    img = over(bg, cp, ca)
    rs, bs = rain_layer(f, puddles)
    rp, ra = surf_rgba(rs); img = img*(1 - ra) + rp
    img = bokeh(img, bs, 8, .6)
    img = cam_apply(img, f)
    out = finish(img, vig=.17, hal_tint=(.95, .97, 1), seed=77 + d)
    cv2.imwrite(os.path.join(FR, f'{f:04d}.png'), out[..., ::-1])
    return f

# ------------------------------------------------------------------ 소리
SR = 48000
def render_audio(fn):
    n = int(SR*N/FPS); t = np.arange(n)/SR; out = np.zeros(n)
    rng = np.random.default_rng(13)
    def lp(x, k_): return np.convolve(x, np.ones(k_)/k_, 'same')
    def env(a, d_, L):
        e = np.ones(L); A = max(1, int(a*SR)); D = max(1, int(d_*SR))
        e[:A] = np.linspace(0, 1, A); e[-D:] *= np.linspace(1, 0, D); return e
    def place(sig, t0, gain):
        i = int(t0*SR); j = min(n, i + len(sig)); out[i:j] += sig[:j-i]*gain
    # 비: 땅 위에서는 쏴아 밝게, 카메라가 땅속으로 내려가면 먹먹하게
    wn = rng.standard_normal(n)
    bright = wn - lp(wn, 6); dark = lp(wn, 60)
    ticks = lp(rng.standard_normal(n)*(rng.uniform(size=n) < .004), 3)*6
    u = np.array([ease(min(1, max(0, (tt*FPS - 30)/72))) for tt in t[::480]]); u = np.interp(np.arange(n), np.arange(0, n, 480), u)
    out += (bright*.11 + ticks*.25)*(1 - .85*u) + dark*(.25 + .35*u)
    rb = lp(np.cumsum(rng.standard_normal(int(2.2*SR))), 400); rb /= np.abs(rb).max()   # 먼 천둥
    place(rb*env(.4, 1.4, len(rb)), .15, .3)
    for h in POOP_HITS:                                                                   # 똥 위로 투둑
        L = int(.04*SR); s_ = rng.standard_normal(L)*np.exp(-np.arange(L)/(SR*.006))
        place(s_, h/FPS, .35)
    for a in ARRIVALS:                                                                    # 똑... 씨앗이 물을 머금는 소리
        if a >= N: continue
        L = int(.12*SR); tt = np.arange(L)/SR; fr = 900 - 2200*tt
        place(np.sin(2*math.pi*np.cumsum(fr)/SR)*np.exp(-tt/.03), a/FPS, .05 + .05*(a > SWELL0))
    for d in range(SHAKE_F, POP_F, 4):                                                     # 꿈틀 (작은 삐걱)
        L = int(.06*SR); tt = np.arange(L)/SR
        place(np.sin(2*math.pi*np.cumsum(np.linspace(260, 200, L))/SR)*env(.01, .04, L)*(1 + .4*rng.standard_normal(L)), d/FPS, .06)
    for d in range(CRACK_F, POP_F, 3):                                                     # 금이 가는 소리 (짧은 딱딱)
        L = int(.015*SR); place(rng.standard_normal(L)*np.exp(-np.arange(L)/(SR*.002)), d/FPS, .18)
    L = int(.08*SR); tt = np.arange(L)/SR                                                   # 톡!
    place(np.sin(2*math.pi*1300*tt)*np.exp(-tt/.012) + rng.standard_normal(L)*np.exp(-tt/.003)*.6, POP_F/FPS, .45)
    L = int((ROOT_END - POP_F + 10)/FPS*SR); tt = np.arange(L)/SR                         # 뿌리가 자라는 반짝임
    sh = sum(np.sin(2*math.pi*np.cumsum(np.linspace(f0, f0*1.5, L))/SR)*g for f0, g in [(880, 1), (1320, .6), (1760, .35)])
    sh *= env(.15, .5, L)*(.6 + .4*np.sin(2*math.pi*7*tt))
    place(sh, (POP_F + 1)/FPS, .05)
    out[:int(.1*SR)] *= np.linspace(0, 1, int(.1*SR)); out[-int(.2*SR):] *= np.linspace(1, .5, int(.2*SR))
    out = np.tanh(out*1.2)*.8
    st = np.stack([out, out], 1)
    with wave.open(fn, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((st*32767).astype(np.int16).tobytes())

if __name__ == '__main__':
    import sys
    os.makedirs(FR, exist_ok=True)
    G['layers'] = static_layers()
    frames = [int(a) for a in sys.argv[1:]] or list(range(N))
    with Pool(4) as pool:
        for f in pool.imap_unordered(frame, frames):
            if f % 24 == 0: print('frame', f, flush=True)
    if len(frames) < N: raise SystemExit
    render_audio(os.path.join(OUT, 'cut3.wav'))
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(FPS), '-i', os.path.join(FR, '%04d.png'), '-i', os.path.join(OUT, 'cut3.wav'),
                    '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart',
                    os.path.join(OUT, 'cut3.mp4')], check=True)
    shutil.rmtree(FR)
    print('video/cut3.mp4 ok')
