"""산딸기 - 컷 3 "씨앗" 영상 (6초, 24fps, 소리 포함).
새가 똥을 싼 바로 그 자리. 봄비가 똥을 씻어내리며 그 속의 씨앗이 비를 맞는다.
씨앗이 물을 머금고 부풀다가 껍질이 톡 갈라지고, 뿌리는 흙 속으로, 싹은 위로 자란다.
카메라는 똥 자리 가까이에서 아주 천천히 다가간다 (1컷).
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
L_ = 1.05
PX = 1000                          # 똥 한가운데
SX, SY = 1048, GY - 26 - 20*L_     # 씨앗 중심: 똥 속에 반쯤 묻힘, 땅 위
SWELL0 = 30                        # 씨앗이 물을 머금기 시작
SHAKE_F, CRACK_F, POP_F = 70, 80, 88
ROOT_END = 116
SPROUT_F = 100
SPROUT_HITS = [124]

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
        if abs(x-SX-40) < 170 and y < GY + 330: continue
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

# ------------------------------------------------------------------ 카메라: 똥 자리 가까이, 아주 천천히 다가간다 (1컷)
def cam(f):
    u = ease(f/(N - 1))
    z = lerp(1.85, 2.05, u)
    cx, cy = lerp(1020, 1050, u), lerp(GY + 10, GY - 10, u)
    cy = min(max(cy, H/(2*z)), H - H/(2*z))
    return z, cx, cy

def cam_apply(img, f):
    z, cx, cy = cam(f)
    M = np.float32([[z, 0, W/2 - z*cx], [0, z, H/2 - z*cy]])
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

# ------------------------------------------------------------------ 흙으로 스며드는 빗물
PATHS = [cr(p, n=10) for p in [[(SX - 120, GY), (SX - 130, GY + 60), (SX - 105, GY + 130)],
                               [(SX - 40, GY), (SX - 20, GY + 70), (SX - 35, GY + 150)],
                               [(SX + 130, GY), (SX + 150, GY + 80), (SX + 125, GY + 160)]]]
TRAVEL = 26
DROPS = [(pi, t0) for pi in range(3) for t0 in range(14 + pi*4, 120, 11)]

def drops(k, d):
    for pi, t0 in DROPS:
        u = (d - t0)/TRAVEL
        if not 0 <= u <= 1: continue
        pp = PATHS[pi]; t = u**1.3
        x, y = pp[int(t*(len(pp)-1))]
        rr = 5.5*min(1, u*5)*(1 - .4*t); a = .9*min(1, (1 - u)*4)
        k.save(); k.translate(x, y); k.scale(1, 1.12)
        k.set_source_rgba(*hexc('#a9c8e2')[:3], a); k.arc(0, 0, rr, 0, 2*math.pi); k.fill()
        k.set_source_rgba(1, 1, 1, a); k.arc(-rr*.35, -rr*.35, rr*.35, 0, 2*math.pi); k.fill()
        k.set_source_rgba(*INK[:3], .6*a); k.set_line_width(1.1); k.arc(0, 0, rr, 0, 2*math.pi); k.stroke()
        k.restore()

def wet(d):
    return ease(min(1, max(0, (d - SWELL0)/40)))

# ------------------------------------------------------------------ 씨앗 (똥 속, 땅 위)
SANG = .12
CRACK = np.array([(50*L_, -4*L_), (36*L_, -10*L_), (28*L_, 2*L_), (16*L_, -4*L_), (6*L_, 6*L_)])
SHELL = cr([(-48*L_, 0), (-34*L_, -26*L_), (0, -34*L_), (36*L_, -24*L_), (50*L_, 0), (36*L_, 24*L_), (0, 32*L_), (-34*L_, 24*L_)], n=8, closed=True)
def at_seed(px, py):                                  # 씨앗 좌표 -> 화면 좌표
    c_, s_ = math.cos(SANG), math.sin(SANG)
    return SX + px*c_ - py*s_, SY + px*s_ + py*c_
RB = at_seed(46*L_, 10*L_)                            # 뿌리가 나오는 곳 (아래쪽 끝)
ROOT = cr([RB, (RB[0] + 22, GY + 10), (RB[0] + 10, GY + 90), (RB[0] + 30, GY + 170), (RB[0] + 18, GY + 250)], n=12)
SB = at_seed(30*L_, -22*L_)                           # 싹이 나오는 곳 (위쪽 금)
SEED_HITS = [40, 66]                                  # 씨앗 위로 떨어지는 굵은 빗방울

def seed_scale(d):
    return 1 + .06*wet(d)

def seed_motion(d):
    sh, dy = 0.0, 0.0
    for h in SEED_HITS:                               # 빗방울 맞고 움찔
        if 0 <= d - h < 8: dy += keyed(d - h, [(0, 5), (4, -1.5), (8, 0)]); sh += keyed(d - h, [(0, .04), (4, -.015), (8, 0)])
    if SHAKE_F <= d < POP_F:
        amp = .012 + .035*(d - SHAKE_F)/(POP_F - SHAKE_F)
        sh += amp*(1 if (d//2) % 2 else -1)
    if POP_F <= d < POP_F + 8: sh += keyed(d, [(POP_F, -.05), (POP_F + 4, .02), (POP_F + 8, 0)])
    sqy = keyed(d, [(POP_F - 2, 1.0), (POP_F, .94), (POP_F + 4, 1.03), (POP_F + 8, 1.0)]) if POP_F - 2 <= d < POP_F + 8 else 1.0
    return sh, dy, sqy

def soil_wet(k, d):
    w = ease(min(1, max(0, (d - 14)/80)))
    if w <= 0: return
    rg = cairo.RadialGradient(SX + 20, GY + 60, 20, SX + 20, GY + 60, 300)
    rg.add_color_stop_rgba(0, .14, .08, .08, .5*w); rg.add_color_stop_rgba(1, 0, 0, 0, 0)
    k.save(); k.rectangle(0, GY - 2, W, H); k.clip(); k.set_source(rg); k.paint(); k.restore()

def seed_draw(k, d):
    sc = seed_scale(d); sh, dy, sqy = seed_motion(d); w = wet(d)
    k.save(); k.translate(SX, SY + dy); k.rotate(SANG + sh); k.scale(sc/sqy**.5, sc*sqy)
    base = mixh('#e2b45c', '#c99848', w*.5); shade = mixh('#b98339', '#9c6c2e', w*.5)
    cel_shape(k, None, base, shade, off=(8, -9), rim='#fbe3a2', rim_off=(-5, 6), sp=SHELL)
    k.save(); path(k, SHELL); k.clip()
    for i in range(6):
        x0 = -36*L_ + i*14*L_
        k.set_source_rgba(*hexc('#c99a4a', .8)); ribbon(k, cr([(x0, -26*L_), (x0+4*L_, 0), (x0, 26*L_)], n=8), 2.2, seed=390+i)
    k.set_source_rgba(1, 1, 1, .35 + .4*w); ribbon(k, cr([(-30*L_, -22*L_), (-10*L_, -29*L_), (10*L_, -29*L_)], n=8), 4.5, t0=.3, t1=.4, seed=388)
    k.restore()
    ink_closed(k, SHELL, 3.0, 395, 2)
    cf = min(1, max(0, (d - CRACK_F)/(POP_F - CRACK_F)))
    if cf > 0:
        full = cr(CRACK, n=6); m = max(3, int(round(cf*len(full))))
        op = 1 + .8*min(1, max(0, (d - POP_F)/6))
        k.set_source_rgba(*hexc('#3b2622')); ribbon(k, full[:m], 3.6*op, t0=.05, t1=.6, seed=396)
        k.set_source_rgba(*hexc('#f3e6c0')); ribbon(k, full[:m] + np.array([0, 3]), 1.6, t0=.1, t1=.6, seed=397)
    k.restore()
    for h in SEED_HITS:                               # 씨앗 위에서 톡 튀는 물
        t = d - h
        if not 0 <= t < 6: continue
        a = 1 - t/6; hx, hy = SX - 10, SY - 34*L_ + 4
        for j, dx in enumerate((-1.2, -.5, .5, 1.2)):
            k.set_source_rgba(*hexc('#eef3f8')[:3], .9*a)
            ribbon(k, cr([(hx + dx*6, hy), (hx + dx*(12 + t*5), hy - 8 - t*4), (hx + dx*(18 + t*7), hy - 12 - t*3)], n=5), 2.6, t0=0, t1=.6, seed=470+j)
            k.arc(hx + dx*(20 + t*8), hy - 16 - t*2 + t*t*.8, 2.8, 0, 2*math.pi); k.fill()

def poop_lip(k, d):
    """처음엔 씨앗 아랫부분이 똥에 묻혀 있다가, 비에 씻겨 드러난다."""
    a = 1 - ease(min(1, d/76))
    if a <= 0: return
    q = np.random.default_rng(417); sink = 12*a
    pts = [(SX + 70*L_*math.cos(t)*q.uniform(.9, 1.1), SY + 22*L_ - 4 + sink + 18*L_*math.sin(t)*q.uniform(.85, 1.15)) for t in np.linspace(0, 2*math.pi, 11)[:-1]]
    sp = cr(pts, n=6, closed=True)
    k.push_group()
    cel_shape(k, None, '#ece8de', '#c9c2cc', off=(4, -5), rim='#ffffff', rim_off=(-2, 3), sp=sp)
    k.set_source_rgba(*hexc('#6f6060', .7)); k.arc(SX - 30*L_, SY + 22*L_ + sink, 8, 0, 2*math.pi); k.fill()
    ink_closed(k, sp, 2.0, 418, 2)
    k.pop_group_to_source(); k.paint_with_alpha(a)

def root_draw(k, d):
    g = ease(min(1, max(0, (d - POP_F)/(ROOT_END - POP_F))))**.8
    if g <= 0: return
    m = max(4, int(round(g*len(ROOT)))); rp = ROOT[:m].copy(); ss = np.linspace(0, 1, m)
    rp[:, 0] += 5*np.sin(d*.5)*ss**2*(1 - g*.7)
    wid = np.linspace(15*(.6 + .4*g), 4 + 6*(1 - g), m)
    k.set_source_rgba(*hexc('#f7f0dc')); ribbon(k, rp, wid[0], wid[-1], t0=.02, t1=.45, seed=398)
    k.set_source_rgba(*hexc('#d8cba8')); ribbon(k, rp + np.array([4, 0]), wid[0]*.3, 1.5, t0=.02, t1=.5, seed=399)
    A, B, _ = tube(rp, wid, 400)
    k.set_source_rgba(*INK); ribbon(k, A, 1.8, t0=.05, t1=.3, seed=401); ribbon(k, B, 2.0, t0=.05, t1=.3, seed=402)
    h = min(1, max(0, (d - ROOT_END + 10)/12)); q = np.random.default_rng(403)
    for i in range(10):
        j = int(q.integers(5, len(ROOT)-2)); side = A if i % 2 else B; L = q.uniform(8, 14); nz = q.normal(0, 2, 2)
        if j >= m - 2 or h <= 0: continue
        p0 = side[j]; dv = side[j] - rp[j]; dv /= np.linalg.norm(dv) + 1e-9
        k.set_source_rgba(*hexc('#f7f0dc', .9)); ribbon(k, np.array([p0, p0 + dv*L*h + nz*h]), 1.1, t0=.1, t1=.7, seed=403+i)

def sprout_draw(k, d):
    """싹: 갈고리처럼 고개를 숙인 채 위로 밀고 올라온다. 끝에는 접힌 떡잎."""
    g = ease(min(1, max(0, (d - SPROUT_F)/(N - 2 - SPROUT_F))))
    if g <= 0: return
    bx, by = SB; Hs = 12 + 150*g; hook = 1 - .35*g
    nod = 0.0
    for h in SPROUT_HITS:
        if 0 <= d - h < 10: nod += keyed(d - h, [(0, 14), (4, -5), (10, 0)])
    sway = 3*math.sin(d*.35)
    pts = [(bx, by + 4), (bx + 8, by - Hs*.45), (bx + 4 + sway*.5, by - Hs), (bx - 16*hook + sway + nod*.4, by - Hs - 14*hook), (bx - 30*hook + sway + nod, by - Hs + 6*hook + nod*.6)]
    if g < .25: pts = pts[:3]
    sp = cr(pts, n=10)
    wid = np.linspace(13, 10, len(sp))
    k.set_source_rgba(*hexc('#c9dc8e')); ribbon(k, sp, 13, 10, t0=.02, t1=.05, seed=480)
    k.set_source_rgba(*hexc('#a3bf6a')); ribbon(k, sp + np.array([4, 0]), 4, 3, t0=.05, t1=.1, seed=481)
    A, B, _ = tube(sp, wid, 482)
    k.set_source_rgba(*INK); ribbon(k, A, 1.8, t0=.05, t1=.15, seed=483); ribbon(k, B, 2.0, t0=.05, t1=.15, seed=484)
    if g >= .25:                                      # 접힌 떡잎 (아직 씨껍질 조각을 모자처럼 쓰고 있다)
        tx, ty = sp[-1]; d_ = sp[-1] - sp[-4]; ang = math.atan2(d_[1], d_[0])
        leaf_ = rot(cr([(0, -7), (14, -9), (26, -3), (30, 4), (18, 9), (4, 7)], n=8, closed=True), ang, tx, ty)
        cel_shape(k, None, '#b3d06e', '#8fb259', off=(3, -3), sp=leaf_); ink_closed(k, leaf_, 1.8, 485, 1)
        cap = rot(cr([(16, -11), (30, -8), (36, 2), (30, 10), (22, 4)], n=6, closed=True), ang, tx, ty)
        cel_shape(k, None, '#d9a955', '#b07c35', off=(3, -3), sp=cap); ink_closed(k, cap, 1.8, 486, 1)

def pop_lines(k, d):
    if not POP_F <= d < POP_F + 8: return
    a = 1 - (d - POP_F)/8; ox, oy = at_seed(40*L_, -6*L_); r0 = 18 + (d - POP_F)*4
    for i, ang in enumerate([-1.9, -1.2, -.5, .2]):
        k.set_source_rgba(*hexc('#fff4cf')[:3], a)
        ribbon(k, np.array([(ox + r0*math.cos(ang), oy + r0*math.sin(ang)), (ox + (r0 + 18)*math.cos(ang), oy + (r0 + 18)*math.sin(ang))]), 3.2, t0=.1, t1=.6, seed=450+i)

# ------------------------------------------------------------------ 땅 위의 똥: 빗물에 씻겨 옅어지고 씨앗이 드러난다
POOP_HITS = [8, 22]
def poop_draw(k, d):
    q2 = np.random.default_rng(415)
    ang_ = np.linspace(0, 2*math.pi, 15)[:-1]
    rad_ = 1 + q2.uniform(-.18, .22, len(ang_))
    soak = ease(min(1, d/90))
    hit = 0.0
    for h in POOP_HITS:
        if 0 <= d - h < 6: hit = max(hit, 1 - (d - h)/6)
    rx = 175*(1 + .12*soak + .04*hit); ry = 34*(1 - .25*soak - .1*hit)
    cy0 = GY - 30 + 8*soak
    splat = cr([(PX + rx*r_*math.cos(t), cy0 + ry*r_*math.sin(t) - 12*(1 - .5*soak)*max(0, -math.sin(t))) for t, r_ in zip(ang_, rad_)], n=6, closed=True)
    al = 1 - .55*soak
    for i, (x0, x1) in enumerate([(PX - 150, PX - 175), (PX + 150, PX + 180), (PX + 60, PX + 70)]):
        L = .3 + .7*soak
        k.set_source_rgba(*hexc('#e4dfd4')[:3], .7*al); ribbon(k, cr([(x0, GY-22), (x0 + (x1-x0)*L*.5, GY-22 + 10*L), (x0 + (x1-x0)*L, GY-22 + 20*L)], n=6), 10, 4, t0=0, t1=.6, seed=410+i)
    k.push_group()
    cel_shape(k, None, '#ece8de', '#bdb6c6', off=(6, -8), rim='#ffffff', rim_off=(-3, 4), sp=splat)
    k.save(); path(k, splat); k.clip()
    for i, (cx, cy, rx_, ry_) in enumerate([(PX - 110, GY-36, 30, 9), (PX + 95, GY-32, 24, 8), (PX + 135, GY-40, 12, 5)]):
        pts = [(cx + rx_*q2.uniform(.7, 1.2)*math.cos(t), cy + 6*soak + ry_*q2.uniform(.7, 1.3)*math.sin(t)) for t in np.linspace(0, 2*math.pi, 8)[:-1]]
        k.set_source_rgba(*hexc('#6f6060', .85 - .35*soak)); path(k, cr(pts, n=5, closed=True)); k.fill()
    for i, (x, y) in enumerate([(PX - 140, GY-26), (PX + 112, GY-44), (PX + 150, GY-28)]):   # 다른 작은 씨앗들
        seed_dot(k, x, y + 6*soak, 5, ang=q2.uniform(0, 3))
    k.restore()
    ink_closed(k, splat, 2.4, 399, 3)
    k.pop_group_to_source(); k.paint_with_alpha(al)
    for h in POOP_HITS:
        t = d - h
        if not 0 <= t < 6: continue
        a = 1 - t/6; hx, hy = (PX - 100 if h == 8 else PX + 110), GY - 44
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
        if t >= 7 or SX - 200 < x < SX + 200: continue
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
    soil_wet(k, d); drops(k, d); root_draw(k, d)
    poop_draw(k, d); sprout_draw(k, d); seed_draw(k, d); poop_lip(k, d); pop_lines(k, d)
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
    """자연의 소리만: 부드러운 빗소리, 빗방울 톡톡, 껍질이 갈라지는 작은 소리. 음악은 없다."""
    n = int(SR*N/FPS); t = np.arange(n)/SR; out = np.zeros(n)
    rng = np.random.default_rng(13)
    def lp(x, k_): return np.convolve(x, np.ones(k_)/k_, 'same')
    def place(sig, t0, gain):
        i = int(t0*SR); j = min(n, i + len(sig)); out[i:j] += sig[:j-i]*gain
    def tap(L_s, decay, smooth):                       # 물방울 하나: 짧고 둥근 '톡'
        L = int(L_s*SR); x = lp(rng.standard_normal(L), smooth)*np.exp(-np.arange(L)/(SR*decay)); return x/np.abs(x).max()
    # 빗소리: 고르게 '사아아' (거친 고음은 걸러냄) + 아주 성긴 빗방울
    wn = rng.standard_normal(n)
    hiss = lp(wn, 10) - lp(wn, 120)
    hiss *= .9 + .1*np.sin(2*math.pi*t*.23)
    out += hiss*.12 + lp(wn, 200)*.6
    for i in range(int(N/FPS*14)):
        place(tap(.03, .006, 6), rng.uniform(0, N/FPS), rng.uniform(.015, .05))
    for h in POOP_HITS + SEED_HITS + SPROUT_HITS:      # 가까이 떨어지는 굵은 빗방울
        place(tap(.05, .01, 5), h/FPS, .18)
    for d in range(SHAKE_F, POP_F, 4):                  # 꿈틀: 흙이 사각
        place(tap(.04, .012, 3), d/FPS, .05)
    for d in range(CRACK_F, POP_F, 3):                  # 금 가는 소리
        place(tap(.015, .002, 1), d/FPS, .09)
    place(tap(.05, .006, 2), POP_F/FPS, .22)            # 톡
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
