"""산딸기 - 컷별 시안. 사용법: python3 cuts.py 1 2 3 ...  ->  stills/cutN.png"""
import sys, math
import numpy as np, cairo, cv2
from lib import *

def spring_bg(c, stops, glow, seed=0):
    sky(c, stops, glow=glow, seed=seed+1)
    cloud(c, 380, 560, 330, 120, seed+3); cloud(c, 1650, 520, 380, 140, seed+5); cloud(c, 1050, 600, 260, 80, seed+9, sh='#c2bccf')
    cirrus(c, 1450, 230, 520, seed+11); cirrus(c, 120, 190, 420, seed+13)
    ridge(c, 760, 230, seed+21, '#9fb0cd', '#b7c3d9', 260)
    ridge(c, 830, 190, seed+23, '#7f97b5', '#92a6c0', 320)
    yi = hill(c, 860, 70, seed+31, '#a9b77d', '#7d8f5c', ['#b6c184', '#9fae70', '#c7c48c', '#8c9e63', '#a7a86f'])
    trees(c, yi, 16, seed+33)
    c.set_source_rgb(*hexc('#8d9a5f')[:3]); c.rectangle(0, 1010, W, H); c.fill()
    meadow(c, 930, 1060, 900, ['#b7b27a', '#c9bf86', '#9caa69', '#b9c779', '#8f9c5e'], 20, 45, 2, 4, seed+41)
    meadow(c, 1000, 1160, 1100, ['#a9a56b', '#c3b67b', '#90a25a', '#acc06c', '#7f8f52', '#d2c690'], 35, 80, 3, 6, seed+43)

def fg_grass(cols=('#6f7d48', '#8a9454', '#a3a062', '#5f6d44'), left=(-80, 420, 26), right=(1800, 2140, 10), seed=900, hmin=260, hmax=560):
    s, f = new(1); q = np.random.default_rng(seed)
    for lo, hi, n, sgn in [(left[0], left[1], left[2], 1), (right[0], right[1], right[2], -1)]:
        for i in range(n):
            x = q.uniform(lo, hi); y = H + 40; h = q.uniform(hmin, hmax)*(1 if sgn > 0 else .6); lean = sgn*q.uniform(.1, .6)
            f.set_source_rgba(*hexc(q.choice(cols))[:3], .95)
            ribbon(f, cr([(x, y), (x + lean*h*.3, y-h*.55), (x + lean*h*.9, y-h)], n=10), q.uniform(10, 22), t0=0, t1=.9, seed=seed+i+int(lo))
    return s

def speed_lines(k, pts, col='#fbf4e4', a=.7, seed=0):
    q = np.random.default_rng(seed)
    for i, (x, y, L) in enumerate(pts):
        k.set_source_rgba(*hexc(col)[:3], a); ribbon(k, cr([(x, y), (x+L*.5, y+q.normal(0, 1.5)), (x+L, y)], n=8), q.uniform(2, 4), t0=.6, t1=.1, seed=seed+i)

SPRING_LEAF = [dict(col='#9cc46a', sh='#6f9a52', lit='#cfe59c', vein='#6f9450'),
               dict(col='#8cbc5e', sh='#5f8a46', lit='#c2de8c', vein='#5f8446'),
               dict(col='#aacd74', sh='#7aa356', lit='#dcedab', vein='#7a9e58')]

def leafy(k, pts, seed, step=26, smin=40, smax=70, start=.12, tip=3, avoid=None, density=.85, per=1):
    """가지를 따라 엇갈려 난 봄 잎 + 가지 끝에 모여 난 잎. per: 마디마다 잎 수."""
    r = np.random.default_rng(seed); n = len(pts)
    for j in range(int(n*start), n-3, step):
        if r.uniform() > density: continue
        p = pts[j]; d = pts[j+1] - pts[j-1]; base = math.atan2(d[1], d[0])
        side = 1 if (j//step) % 2 else -1
        if avoid and any(a0 < p[0] < a1 and (sd == 0 or sd == side) for a0, a1, sd in avoid): continue
        for m in range(per):
            ang = base + side*(r.uniform(.45, 1.0) + m*.5) + (.25 if side > 0 else 0)   # 아래쪽 잎은 살짝 처짐
            leaf(k, p[0], p[1], ang, r.uniform(smin, smax)*(1 - m*.15), int(r.integers(1e6)), **SPRING_LEAF[int(r.integers(3))])
    p = pts[-1]; d = pts[-1] - pts[-4]; base = math.atan2(d[1], d[0])
    for i in range(tip):
        leaf(k, p[0], p[1], base + (i - (tip-1)/2)*.7 + r.normal(0, .1), r.uniform(smin*.8, smax*.9), int(r.integers(1e6)), **SPRING_LEAF[int(r.integers(3))])

# ================================================================== 컷 1: 날아오다
def cut1():
    s, c = new(1)
    spring_bg(c, [(0,'#6f93c4'), (.4,'#a7bfd8'), (.75,'#f0dccb'), (1,'#f9dcb4')], (W*.86, 700, '#ffe2a8', .75, 1000), seed=100)
    img = post_bg(s, 1.3, 770, '#f9e4c4', .22)
    cs, k = new(2)
    bp = cr([(W+60, 712), (1900, 702), (1720, 712), (1560, 704), (1420, 690)], n=16)
    ss = np.linspace(0, 1, len(bp))
    for i, tw in enumerate([[(1760, 708), (1700, 640), (1660, 600)], [(1600, 706), (1560, 760), (1520, 790)], [(1880, 702), (1860, 630), (1880, 580)]]):
        tp = cr(tw, n=14); branch(k, tp, 11*(1-np.linspace(0, 1, len(tp)))**.9 + 2.5, 30+i)
        leafy(k, tp, 40+i, step=5, smin=40, smax=62, start=.2, tip=4, per=2, density=.95)
    branch(k, bp, 34*(1-ss)**.8 + 6, 21)
    leafy(k, bp, 25, step=5, smin=48, smax=76, start=.1, tip=4, per=2, density=.95)
    for (x, y, a) in [(1800, 690, -1.9), (1640, 712, 1.7), (1720, 700, -1.2)]: bud(k, x, y, a)
    speed_lines(k, [(420, 470, 230), (470, 520, 260), (440, 575, 200), (520, 400, 150)], seed=10)
    bird(k, 820, 600, 1.05, pose='fly', eye='open', wing_phase=.9, seed=5)
    cp, ca = cel_down(cs)
    img = over(img, cp, ca, warm=(W*.86, 700, 1400, .1, '#ffd08a'))
    img = bokeh(img, fg_grass())
    return finish(img)

# ================================================================== 컷 2: 선물 ("퐁")
def cut2():
    s, c = new(1)
    spring_bg(c, [(0,'#7fa6cf'), (.35,'#a9c6dc'), (.7,'#dbe5df'), (1,'#f6e7c6')], (W*1.02, -60, '#fff2cf', .85, W*.75), seed=0)
    img = post_bg(s, 1.3, 770, '#f7ead2', .18)
    cs, k = new(2)
    bp = cr([(-60, 652), (260, 622), (620, 600), (930, 582), (1180, 566), (1420, 548), (1640, 516), (1760, 498)], n=20)
    ss = np.linspace(0, 1, len(bp))
    twigs = [[(470, 610), (520, 540), (548, 470), (590, 420)], [(540, 530), (500, 480), (470, 452)],
             [(1360, 552), (1420, 480), (1470, 440), (1530, 418)], [(1430, 470), (1470, 425), (1480, 385)],
             [(820, 590), (900, 640), (960, 672)], [(1600, 522), (1690, 470), (1740, 452)], [(230, 628), (190, 560), (205, 500)]]
    for i, tw in enumerate(twigs):
        tp = cr(tw, n=16); branch(k, tp, 13*(1-np.linspace(0, 1, len(tp)))**.9 + 2.5, 100+i)
        leafy(k, tp, 200+i, step=5, smin=42, smax=64, start=.2, tip=4, per=2, density=.95, avoid=[(1000, 1110, 0)])
    branch(k, bp, 40*(1-ss)**.8 + 5, 7)
    leafy(k, bp, 220, step=5, smin=50, smax=80, start=.03, tip=4, per=2, density=.95, avoid=[(960, 1330, -1), (1010, 1130, 1)])
    for (x, y, a) in [(380, 612, -1.7), (700, 594, 1.8), (1520, 535, -1.5)]: bud(k, x, y, a)
    bird(k, 1180, 566, 1.3, eye='happy', tail_up=True, seed=0)
    for i, (a_, b_) in enumerate([((-112, -32), (-128, -24)), ((-104, -14), (-118, -2)), ((-92, 0), (-100, 14))]):
        k.set_source_rgba(*INK); ribbon(k, cr(np.array([(1180 + a_[0]*1.3, 566 + a_[1]*1.3), (1180 + b_[0]*1.3, 566 + b_[1]*1.3)]), n=6), 2.4, t0=.1, t1=.6, seed=400+i)
    poop(k, 1068, 690, s=1.5)
    cp, ca = cel_down(cs)
    img = over(img, cp, ca, warm=(W, -60, W*1.1, .08, '#ffb34a'))
    img = bokeh(img, fg_grass())
    return finish(img)

# ================================================================== 컷 3: 씨앗 (땅 가까이: 위는 비 오는 땅, 아래는 땅속 단면)
def cut3():
    GY = 560   # 땅 단면이 시작되는 높이
    s, c = new(1)
    sky(c, [(0,'#7f8ba1'), (.55,'#aab3bf'), (1,'#d2d4d0')], y_end=420, seed=301, n=300)
    q = np.random.default_rng(302)
    for i in range(90):   # 흐린 비구름: 낮게 깔린 회색 붓질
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
    surf = GY - 40 + fbm(1, 50, [6, 2], 351)[0]*5      # 땅 윗면 (비스듬히 보이는 얇은 띠)
    face = GY + fbm(1, 50, [5, 2], 352)[0]*4           # 단면 경계
    sp_, fp_ = cr(list(zip(xs, surf)), n=6), cr(list(zip(xs, face)), n=6)
    k.set_source_rgba(*hexc('#5e4637')); path(k, np.concatenate([sp_, fp_[::-1]])); k.fill()
    k.save(); path(k, np.concatenate([sp_, fp_[::-1]])); k.clip()
    strokes(k, np.random.default_rng(353), lambda r: (r.uniform(0, W), r.uniform(GY-42, GY+4)), 500, lambda x, y, r: jit(hexc(r.choice(['#6e5444', '#523d31', '#7a5f4c'])), .02, r), 20, 70, 4, 9, ang=0, angj=.1, alpha=(.4, .7))
    for i in range(10):   # 빗물 웅덩이 (하늘빛 반사)
        x = np.random.default_rng(354+i).uniform(0, W); w_ = np.random.default_rng(355+i).uniform(60, 160)
        k.save(); k.translate(x, GY-20); k.scale(1, .16); k.set_source_rgba(*hexc('#a9b3c2', .8)); k.arc(0, 0, w_/2, 0, 2*math.pi); k.fill(); k.restore()
    k.restore()
    g = cairo.LinearGradient(0, GY, 0, H)
    for t, col in [(0, '#6a4e3e'), (.4, '#57402f'), (1, '#3e2c26')]: g.add_color_stop_rgb(t, *hexc(col)[:3])
    k.set_source(g); path(k, np.concatenate([fp_, [[W+20, H+10], [-20, H+10]]])); k.fill()
    k.save(); path(k, np.concatenate([fp_, [[W+20, H+10], [-20, H+10]]])); k.clip()
    strokes(k, np.random.default_rng(360), lambda r: (r.uniform(0, W), r.uniform(GY, H)), 1100, lambda x, y, r: jit(hexc(r.choice(['#6b4f3d', '#4d3a2e', '#7a5a43', '#5c4434'])), .02, r), 20, 80, 6, 16, ang=0, angj=.35, alpha=(.3, .6))
    rg = cairo.RadialGradient(1010, 840, 20, 1010, 840, 330)   # 씨앗 주변 젖은 흙
    rg.add_color_stop_rgba(0, .16, .1, .1, .5); rg.add_color_stop_rgba(1, 0, 0, 0, 0); k.set_source(rg); k.paint()
    k.restore()
    q = np.random.default_rng(370)
    for i in range(38):   # 흙 알갱이와 자갈
        x, y = q.uniform(0, W), q.uniform(GY+30, H+20); rr = q.uniform(8, 32)
        if abs(x-1010) < 210 and abs(y-840) < 150: continue
        pts = [(x + rr*q.uniform(.8, 1.25)*math.cos(a_), y + rr*.7*q.uniform(.8, 1.2)*math.sin(a_)) for a_ in np.linspace(0, 2*math.pi, 7)[:-1]]
        sp = cel_shape(k, pts, q.choice(['#8c7a6c', '#7a6a62', '#9a8676', '#6f625e']), '#4c3f42', off=(rr*.25, -rr*.25), rim='#b3a090', rim_off=(-rr*.12, rr*.15), n=6)
        ink_closed(k, sp, 1.6, 371+i, 1)
    for i in range(12):   # 풀뿌리
        x = q.uniform(0, W)
        if abs(x-1010) < 180: continue
        L = q.uniform(100, 260)
        k.set_source_rgba(*hexc('#c9b28f', .75)); ribbon(k, cr([(x, GY), (x + q.normal(0, 24), GY+L*.5), (x + q.normal(0, 50), GY+L)], n=10), q.uniform(2.5, 5), t0=0, t1=.9, seed=380+i)
    # 스며드는 빗물: 흙 사이를 타고 씨앗까지 내려오는 물방울 길
    for i, path_ in enumerate([[(950, GY), (930, 640), (960, 720), (975, 770)], [(1010, GY), (1030, 650), (1005, 720)], [(1080, GY), (1100, 660), (1070, 740), (1050, 780)]]):
        pp = cr(path_, n=10)
        for j, t in enumerate(np.linspace(.15, .95, 5)):
            x, y = pp[int(t*(len(pp)-1))]; rr = 7.5 - t*3
            k.set_source_rgba(*hexc('#a9c8e2', .95)); k.arc(x, y, rr, 0, 2*math.pi); k.fill()
            k.set_source_rgba(1, 1, 1, .95); k.arc(x - rr*.35, y - rr*.35, rr*.35, 0, 2*math.pi); k.fill()
            k.set_source_rgba(*INK[:3], .6); k.set_line_width(1.2); k.arc(x, y, rr, 0, 2*math.pi); k.stroke()
    # 씨앗: 크게, 물을 머금어 통통하고, 껍질이 갈라져 뿌리가 나온다
    k.save(); k.translate(1010, 840); k.rotate(.3)
    L_ = 2.6
    shell = cr([(-48*L_, 0), (-34*L_, -26*L_), (0, -34*L_), (36*L_, -24*L_), (50*L_, 0), (36*L_, 24*L_), (0, 32*L_), (-34*L_, 24*L_)], n=8, closed=True)
    cel_shape(k, None, '#e2b45c', '#b98339', off=(14, -16), rim='#fbe3a2', rim_off=(-8, 10), sp=shell)
    k.save(); path(k, shell); k.clip()
    for i in range(6):   # 씨앗 겉의 결
        x0 = -36*L_ + i*14*L_
        k.set_source_rgba(*hexc('#c99a4a', .8)); ribbon(k, cr([(x0, -26*L_), (x0+4*L_, 0), (x0, 26*L_)], n=8), 3.2, seed=390+i)
    k.restore()
    ink_closed(k, shell, 4.0, 395, 2)
    crack = np.array([(50*L_, -4*L_), (36*L_, -10*L_), (28*L_, 2*L_), (16*L_, -4*L_), (6*L_, 6*L_)])
    k.set_source_rgba(*hexc('#3b2622')); ribbon(k, cr(crack, n=6), 5, t0=.05, t1=.6, seed=396)
    k.set_source_rgba(*hexc('#f3e6c0')); ribbon(k, cr(crack + np.array([0, 4]), n=6), 2.2, t0=.1, t1=.6, seed=397)
    k.restore()
    root = cr([(1128, 862), (1162, 905), (1166, 960), (1150, 1006), (1166, 1040)], n=12)
    k.set_source_rgba(*hexc('#f7f0dc')); ribbon(k, root, 22, 6, t0=.02, t1=.4, seed=398)
    k.set_source_rgba(*hexc('#d8cba8')); ribbon(k, root + np.array([6, 0]), 6, 2, t0=.02, t1=.5, seed=399)
    A, B, _ = tube(root, np.linspace(22, 6, len(root)), 400)
    k.set_source_rgba(*INK); ribbon(k, A, 2.2, t0=.05, t1=.3, seed=401); ribbon(k, B, 2.4, t0=.05, t1=.3, seed=402)
    for i in range(10):   # 뿌리털
        j = int(q.integers(4, len(root)-2)); side, sg = (A, 1) if i % 2 else (B, -1); p0 = side[j]
        d = side[j] - root[j]; d /= np.linalg.norm(d) + 1e-9
        k.set_source_rgba(*hexc('#f7f0dc', .9)); ribbon(k, np.array([p0, p0 + d*q.uniform(10, 18) + q.normal(0, 2, 2)]), 1.4, t0=.1, t1=.7, seed=403+i)
    # 땅 위: 비에 젖어 퍼진 똥 (가운데가 거무스름, 가장자리는 녹아 흐름)
    q2 = np.random.default_rng(415)
    ang_ = np.linspace(0, 2*math.pi, 15)[:-1]
    rad_ = 1 + q2.uniform(-.18, .22, len(ang_))
    splat = cr([(1010 + 120*r_*math.cos(t), GY - 34 + 26*r_*math.sin(t) - 10*max(0, -math.sin(t))) for t, r_ in zip(ang_, rad_)], n=6, closed=True)
    cel_shape(k, None, '#ece8de', '#bdb6c6', off=(6, -8), rim='#ffffff', rim_off=(-3, 4), sp=splat)
    k.save(); path(k, splat); k.clip()
    for i, (cx, cy, rx, ry) in enumerate([(985, GY-42, 34, 10), (1040, GY-36, 22, 8), (1070, GY-46, 12, 5)]):
        pts = [(cx + rx*q2.uniform(.7, 1.2)*math.cos(t), cy + ry*q2.uniform(.7, 1.3)*math.sin(t)) for t in np.linspace(0, 2*math.pi, 8)[:-1]]
        k.set_source_rgba(*hexc('#6f6060', .85)); path(k, cr(pts, n=5, closed=True)); k.fill()
    for i, (x, y) in enumerate([(960, GY-30), (1022, GY-46), (1098, GY-32)]):   # 아직 남은 작은 씨앗들
        seed_dot(k, x, y, 5.5, ang=q2.uniform(0, 3))
    k.restore()
    for i, (x0, x1) in enumerate([(905, 892), (1118, 1136), (1060, 1066)]):   # 빗물에 녹아 흘러내린 자국
        k.set_source_rgba(*hexc('#e4dfd4', .75)); ribbon(k, cr([(x0, GY-28), ((x0+x1)/2, GY-16), (x1, GY-6)], n=6), 9, 4, t0=0, t1=.6, seed=410+i)
    ink_closed(k, splat, 2.4, 399, 3)
    # 빗방울 튀는 왕관과 고리
    for i in range(26):
        x = q.uniform(0, W); y = GY - q.uniform(8, 38); rx = q.uniform(10, 26)
        if 860 < x < 1160: continue
        k.save(); k.translate(x, y); k.scale(1, .28); k.set_source_rgba(*hexc('#e3e9f0', .75)); k.set_line_width(2.6); k.arc(0, 0, rx, 0, 2*math.pi); k.stroke(); k.restore()
        if i % 3 == 0:
            for dx in (-1, 0, 1):
                k.set_source_rgba(*hexc('#eef3f8', .85)); ribbon(k, cr([(x + dx*rx*.5, y), (x + dx*rx*.8, y - 12), (x + dx*rx*1.0, y - 20)], n=5), 2.2, t0=0, t1=.6, seed=420+i*3+dx)
    k.set_source_rgba(*INK); ribbon(k, fp_, 3.0, t0=0, t1=0, seed=430)
    cp, ca = cel_down(cs)
    img = over(img, cp, ca)
    # 비 줄기: 앞쪽 큰 빗줄기는 흐리게, 뒤쪽은 가늘게
    rs, rc = new(1); q = np.random.default_rng(440)
    for i in range(650):
        x, y = q.uniform(-100, W+100), q.uniform(-50, GY-20); L = q.uniform(30, 100)
        if y + L > GY - 10: continue
        rc.set_source_rgba(.93, .95, 1, q.uniform(.15, .45)); rc.set_line_width(q.uniform(1, 2.4)); rc.move_to(x, y); rc.line_to(x - L*.15, y + L); rc.stroke()
    rp, ra = surf_rgba(rs); img = img*(1-ra) + rp
    bs, bc = new(1)
    for i in range(30):
        x, y = q.uniform(0, W), q.uniform(-50, GY-150); L = q.uniform(120, 220)
        bc.set_source_rgba(.95, .97, 1, .55); bc.set_line_width(5); bc.move_to(x, y); bc.line_to(x - L*.15, y + L); bc.stroke()
    img = bokeh(img, bs, 8, .6)
    return finish(img, vig=.17, hal_tint=(.95, .97, 1))

# ================================================================== 컷 4: 싹 (땅바닥 높이 클로즈업)
def cotyledon(k, x, y, ang, L, seed, cup=0.0):
    """떡잎: 도톰하고 동글동글한 타원, 밑동만 살짝 좁다."""
    q = np.random.default_rng(seed)
    loc = [(0, 0), (L*.12, -L*.16), (L*.4, -L*.33), (L*.72, -L*.33), (L*.95, -L*.18), (L*1.0, 0), (L*.94, L*.17 + cup), (L*.7, L*.3 + cup), (L*.4, L*.3 + cup), (L*.12, L*.15)]
    sp = rot(cr(loc, n=8, closed=True), ang, x, y)
    cel_shape(k, None, '#a9cc6e', '#7ea457', off=(0, 0), sp=sp)
    k.save(); path(k, sp); k.clip()
    k.set_source_rgba(*hexc('#82a95a')); path(k, rot(cr([(0, 0), (L*.5, L*.04), (L*1.05, 0), (L*.94, L*.2 + cup), (L*.7, L*.34 + cup), (L*.4, L*.34 + cup), (L*.1, L*.18)], n=8, closed=True), ang, x, y)); k.fill()
    k.set_source_rgba(*hexc('#ddefae', .95)); ribbon(k, rot(cr([(L*.25, -L*.17), (L*.55, -L*.22), (L*.8, -L*.17)], n=8), ang, x, y), L*.05, t0=.3, t1=.4, seed=seed+1)
    k.set_source_rgba(*hexc('#8cb262', .9)); ribbon(k, rot(cr([(L*.06, 0), (L*.5, L*.02), (L*.88, 0)], n=8), ang, x, y), L*.018, t0=.05, t1=.5, seed=seed+2)
    k.restore()
    ink_closed(k, sp, L*.013 + 1.2, seed+3, 2)

def cut4():
    s, c = new(1)
    sky(c, [(0,'#8fb4d6'), (.5,'#c6dbe2'), (1,'#f6eccf')], y_end=560, glow=(W*.95, 40, '#fff1c8', .9, 1100), seed=401)
    cloud(c, 420, 400, 420, 110, 403); cloud(c, 1650, 430, 360, 90, 405)
    yi = hill(c, 600, 40, 431, '#b4c088', '#94a36c', ['#b6c184', '#a7b578', '#c7c48c'], n=500)
    trees(c, yi, 10, 433, smin=30, smax=70)
    c.set_source_rgb(*hexc('#9aa96e')[:3]); c.rectangle(0, 640, W, 400); c.fill()
    meadow(c, 640, 900, 1300, ['#b7b27a', '#c9bf86', '#a6b46f', '#c4d084', '#98a666'], 60, 160, 5, 10, 441)
    img = post_bg(s, 9.0, 600, '#fbf1d8', .3, 110)
    img = bokeh_discs(img, 50, 402, rmin=14, rmax=40, amt=(.08, .2), region=(1100, 0, W, 700), bias=(W*.95, 40, 800))
    cs, k = new(2)
    # 흙: 앞쪽 바닥 + 싹이 밀어 올린 둔덕
    xs = np.linspace(-20, W+20, 60)
    top = 900 - 70*np.exp(-((xs-1010)/300)**2) + fbm(1, 60, [5, 2], 450)[0]*8
    tp = cr(list(zip(xs, top)), n=6); soil = np.concatenate([tp, [[W+20, H+10], [-20, H+10]]])
    g = cairo.LinearGradient(0, 820, 0, H); g.add_color_stop_rgb(0, *hexc('#8a6a54')[:3]); g.add_color_stop_rgb(1, *hexc('#6a4f40')[:3])
    k.set_source(g); path(k, soil); k.fill()
    k.save(); path(k, soil); k.clip()
    k.set_source_rgba(*hexc('#b08a68')); ribbon(k, tp + np.array([0, 6]), 8, t0=0, t1=0, seed=453)
    q = np.random.default_rng(454)
    strokes(k, q, lambda r: (x := r.uniform(0, W), r.uniform(np.interp(x, xs, top) + 10, H)), 700,
            lambda x, y, r: jit(hexc(r.choice(['#94735b', '#7a5d49', '#a3826a', '#6c5141'])), .02, r), 16, 70, 5, 14, ang=0, angj=.25, alpha=(.35, .7))
    k.restore()
    q = np.random.default_rng(451)
    # 흙 알갱이: 앞쪽(아래)일수록 크게
    for i in range(170):
        x = q.uniform(0, W); y0 = np.interp(x, xs, top); y = y0 + q.uniform(6, 300)
        rr = q.uniform(3, 9) + (y - 880)*.045
        pts = [(x + rr*q.uniform(.7, 1.3)*math.cos(a_), y + rr*.72*math.sin(a_)) for a_ in np.linspace(0, 2*math.pi, 7)[:-1]]
        sp = cel_shape(k, pts, q.choice(['#8a6b54', '#6f5442', '#9b7a5f', '#80634e']), '#4e3a33', off=(rr*.3, -rr*.3), rim='#c09a74' if q.uniform() < .5 else None, rim_off=(-rr*.15, rr*.2), n=6)
        if rr > 7: ink_closed(k, sp, 1.3, 460+i, 1)
    k.set_source_rgba(*INK); ribbon(k, tp, 2.6, t0=0, t1=0, seed=452)
    # 싹이 밀고 나온 자리: 갈라진 흙덩이들
    for j, (dx, dy, rr, a_) in enumerate([(-80, -4, 34, .2), (70, -2, 30, -.3), (-140, 14, 22, .5), (130, 12, 24, -.4), (-30, 18, 18, 0), (20, 24, 16, .3)]):
        cx = 1010 + dx; cy = np.interp(cx, xs, top) + dy
        pts = rot(np.array([(rr*q.uniform(.8, 1.2)*math.cos(t), rr*.6*q.uniform(.8, 1.2)*math.sin(t)) for t in np.linspace(0, 2*math.pi, 8)[:-1]]), a_, cx, cy)
        sp = cel_shape(k, pts, '#8e6e56', '#57402f', off=(rr*.25, -rr*.35), rim='#c7a27c', rim_off=(-rr*.1, rr*.25), n=6)
        ink_closed(k, sp, 2.0, 490+j, 1)
    # 깨진 씨앗 껍질 두 조각
    for j, (x, y, a_) in enumerate([(1190, 866, .3), (1240, 880, -.7)]):
        k.save(); k.translate(x, y); k.rotate(a_); k.scale(2.2, 2.2)
        sh = cr([(-16, 0), (-10, -10), (8, -11), (16, -2), (4, 2)], n=5, closed=True)
        cel_shape(k, None, '#e2b45c', '#b98339', off=(3, -3), rim='#fbe3a2', rim_off=(-1.5, 2), sp=sh); ink_closed(k, sh, .9, 470+j, 1); k.restore()
    # 줄기: 아래는 붉은빛, 위로 갈수록 연두
    stem = cr([(1010, 860), (994, 740), (1000, 600), (1022, 470), (1030, 420)], n=18)
    wids = np.linspace(34, 24, len(stem))
    A, B, _ = tube(stem, wids, 480)
    poly = np.concatenate([A, B[::-1]])
    g = cairo.LinearGradient(0, 860, 0, 420); g.add_color_stop_rgb(0, *hexc('#b07a6a')[:3]); g.add_color_stop_rgb(.35, *hexc('#a9c271')[:3]); g.add_color_stop_rgb(1, *hexc('#b8d67e')[:3])
    k.set_source(g); path(k, poly); k.fill()
    k.save(); path(k, poly); k.clip()
    k.set_source_rgba(*hexc('#6f9450', .9)); path(k, np.concatenate([stem + (B-stem)*.1, B[::-1]])); k.fill()
    k.set_source_rgba(*hexc('#eef6c8', .9)); ribbon(k, A + (stem - A)*.3, 4, t0=.1, t1=.2, seed=483)
    for i in range(14):   # 잔털
        j = int(q.integers(2, len(stem)-2)); side = q.choice([A, B]); p0 = side[j]
        k.set_source_rgba(*hexc('#e8f2c6', .8)); ribbon(k, np.array([p0, p0 + (side[j]-stem[j])*.35 + q.normal(0, 2, 2)]), 1.2, t0=.1, t1=.6, seed=484+i)
    k.restore()
    k.set_source_rgba(*INK); ribbon(k, A, 2.8, t0=.02, t1=.02, seed=481); ribbon(k, B, 3.2, t0=.02, t1=.02, seed=482)
    # 떡잎 두 장 (도톰하고 매끈한 가장자리) + 가운데 첫 본잎 두 장
    cotyledon(k, 1020, 432, -2.62, 250, 490)
    cotyledon(k, 1036, 432, -.5, 262, 491, cup=6)
    leaf(k, 1030, 430, -1.95, 150, 492, young=True)
    leaf(k, 1032, 430, -1.2, 130, 493, young=True)
    # 이슬방울
    for (x, y, rr) in [(1180, 320, 14), (1232, 298, 8), (850, 330, 10), (1130, 350, 6)]:
        k.set_source_rgba(*hexc('#e6f4ee', .8)); k.arc(x, y, rr, 0, 2*math.pi); k.fill()
        k.set_source_rgba(*hexc('#9fc46e', .7)); k.arc(x+rr*.15, y+rr*.2, rr*.6, 0, 2*math.pi); k.fill()
        k.set_source_rgba(1, 1, 1, 1); k.arc(x-rr*.35, y-rr*.4, rr*.3, 0, 2*math.pi); k.fill()
        k.set_source_rgba(*INK[:3], .75); k.set_line_width(1.6); k.arc(x, y, rr, 0, 2*math.pi); k.stroke()
    cp, ca = cel_down(cs)
    img = over(img, cp, ca, warm=(W*.95, 40, 1700, .14, '#ffd890'))
    # 햇살 한 줄기: 오른쪽 위에서 떡잎으로
    shaft = np.zeros((H, W), np.float32)
    cv2.fillPoly(shaft, [np.array([[W*.78, -10], [W*1.04, -10], [1260, 820], [880, 820]], np.int32)], 1.0)
    shaft = cv2.GaussianBlur(shaft, (0, 0), 50)*np.clip(1 - YY/1050, 0, 1)
    img = 1 - (1-img)*(1 - (shaft*.3)[..., None]*np.array(hexc('#fff0c4')[:3], np.float32))
    q = np.random.default_rng(499)
    img = glow_dots(img, [(q.uniform(900, 1700), q.uniform(60, 760), q.uniform(1, 2.6)) for _ in range(45)], seed=499)
    # 앞쪽 초점 밖 풀잎
    img = bokeh(img, fg_grass(cols=('#7f9a55', '#93aa62', '#6d8a4a'), left=(-60, 300, 10), right=(1820, 2120, 8), seed=905, hmin=300, hmax=600), 22)
    return finish(img, vc=(.5, .5))

# ================================================================== 덤불 (컷 5, 6 공용)
def bush(k, bx, by, seed, flowers=False, buds=False, scale=1.0):
    r = np.random.default_rng(seed); canes = []
    for i, a in enumerate(np.linspace(-2.75, -.4, 10) + r.normal(0, .08, 10)):
        L = r.uniform(330, 600)*scale; dx, dy = math.cos(a), math.sin(a)
        p0 = (bx + r.normal(0, 30)*scale, by)
        p1 = (p0[0] + dx*L*.35, p0[1] + dy*L*.55 - 60*scale)
        p2 = (p0[0] + dx*L*.75, p0[1] + dy*L*.65 - 40*scale)
        p3 = (p0[0] + dx*L*1.0, p0[1] + dy*L*.45 + r.uniform(20, 90)*scale)
        canes.append((r.uniform(), cr([p0, p1, p2, p3], n=18)))
    canes.sort(key=lambda t: t[0])
    for i, (_, cp_) in enumerate(canes):
        wid = np.linspace(16, 5, len(cp_))*scale
        branch(k, cp_, wid, seed+10+i, base='#9a4f46', shade='#6a3440', lit='#d58a72', grain='#6a3a3a', thorns=int(len(cp_)*.35), thorn_col='#c9776a')
        for j in range(6, len(cp_)-2, 7):   # 마디마다 잎
            p = cp_[j]; d = cp_[j+1]-cp_[j-1]; ang = math.atan2(d[1], d[0]) + (-.9 if j % 2 else .9)
            leaf3(k, p[0], p[1], ang, r.uniform(55, 85)*scale, seed+100+i*40+j, young=r.uniform() < .25)
            if flowers and r.uniform() < .8:
                for f in range(int(r.integers(1, 4))):
                    fp = p + r.normal(0, 26*scale, 2); flower(k, fp[0], fp[1], r.uniform(22, 32)*scale, r.uniform(0, 6), seed+900+i*50+j*3+f, face=r.uniform(.7, 1))
            if buds and r.uniform() < .6:
                fp = p + r.normal(0, 20*scale, 2); bud(k, fp[0], fp[1], r.uniform(-2.5, -.6), col='#e9efd6', sh='#a9c07a', s=1.6*scale)
        tip = cp_[-1]; d = cp_[-1] - cp_[-3]
        leaf(k, tip[0], tip[1], math.atan2(d[1], d[0]), 50*scale, seed+77+i, young=True)

def summer_bg(c, golden=False, seed=500):
    if golden:
        sky(c, [(0,'#6f9ccc'), (.45,'#b9d0d8'), (.8,'#f6e2b0'), (1,'#fbd892')], glow=(W*.9, 60, '#fff0c0', .95, 1300), seed=seed+1)
        lit, mid, sh = '#fff4d8', '#f3dcc0', '#c9b3c4'
    else:
        sky(c, [(0,'#5f8fc4'), (.5,'#9cc0dc'), (1,'#e4ecdc')], glow=(W*.95, 30, '#fff6dc', .6, 900), seed=seed+1)
        lit, mid, sh = '#ffffff', '#eceaf0', '#b4bad4'
    cloud(c, 420, 560, 380, 220, seed+3, lit=lit, mid=mid, sh=sh); cloud(c, 1600, 600, 420, 260, seed+5, lit=lit, mid=mid, sh=sh)
    cirrus(c, 900, 160, 600, seed+7)
    ridge(c, 800, 200, seed+21, '#8eaad0' if not golden else '#a9b0cc', '#a3bbd9', 260)
    yi = hill(c, 860, 80, seed+31, '#8fb065' if not golden else '#a8b36e', '#5f8048', ['#97b46a', '#86a65e', '#a9bf74', '#7a9a55'])
    trees(c, yi, 18, seed+33, cols=('#3f6a44', '#36603e', '#4a7548'), light='#7ea25e')
    c.set_source_rgb(*hexc('#6f8f4c')[:3]); c.rectangle(0, 980, W, H); c.fill()
    meadow(c, 900, 1060, 1100, ['#7fa253', '#93b263', '#6b8f49', '#a6bd6c', '#86a25a'], 30, 70, 2, 5, seed+41)
    meadow(c, 1000, 1160, 1200, ['#6c8d47', '#89a85a', '#5f7f43', '#9fb867'], 50, 110, 3, 7, seed+43)

# ================================================================== 컷 5: 덤불
def cut5():
    s, c = new(1); summer_bg(c, seed=500)
    img = post_bg(s, 1.6, 800, '#eef0e4', .18)
    cs, k = new(2)
    bush(k, 980, 990, 510, buds=False, scale=1.25)
    speed_lines(k, [(1420, 250, 110), (1440, 290, 130)], seed=55)
    bird(k, 1620, 330, .42, pose='fly', eye='open', wing_phase=.7, seed=5)
    cp, ca = cel_down(cs)
    img = over(img, cp, ca, warm=(W*.95, 30, 1500, .08, '#fff0c0'))
    img = bokeh(img, fg_grass(cols=('#4f7a3e', '#668d47', '#7ea254', '#456c3a'), seed=950), 16)
    return finish(img)

# ================================================================== 컷 6: 꽃
def cut6():
    s, c = new(1); summer_bg(c, golden=True, seed=600)
    img = post_bg(s, 1.6, 790, '#fbe9c2', .26)
    cs, k = new(2)
    bush(k, 980, 990, 510, flowers=True, scale=1.25)
    speed_lines(k, [(1300, 420, 70), (1310, 448, 60)], col='#fff6dc', a=.7, seed=66)
    bee(k, 1440, 430, 3.0, -.2, 3, wing=.2)
    bee(k, 640, 520, 2.0, .25, 4, wing=-.3)
    cp, ca = cel_down(cs)
    img = over(img, cp, ca, warm=(W*.9, 60, 1700, .18, '#ffd888'))
    q = np.random.default_rng(650)
    img = glow_dots(img, [(q.uniform(500, 1600), q.uniform(250, 900), q.uniform(1, 3)) for _ in range(140)], seed=651)
    img = bokeh(img, fg_grass(cols=('#5f8040', '#7b9a4e', '#93ad5c', '#55743c'), seed=960), 16)
    return finish(img)

# ================================================================== 컷 7: 열매
def petal(k, x, y, s, a, seed, tilt=1.0):
    """흩날리는 꽃잎 한 장: 둥근 끝, 좁은 밑동, 살짝 말린 가장자리, 잎맥 몇 줄."""
    q = np.random.default_rng(seed)
    pts = [(0, 0), (s*.25, -s*.22), (s*.62, -s*.42), (s*.95, -s*.36), (s*1.1, -s*.05), (s*1.0, s*.28), (s*.66, s*.42), (s*.28, s*.2)]
    loc = np.array(pts)*np.array([1, tilt])
    sp = rot(cr(loc, n=6, closed=True), a, x, y)
    cel_shape(k, None, '#fdfaf2', '#ddd6e6', off=(s*.1*math.cos(a+1), s*.1*math.sin(a+1)), sp=sp)
    for i, yy in enumerate((-.18, 0, .18)):
        v = rot(np.array([[s*.12, 0], [s*.55, yy*s*tilt*.9], [s*.9, yy*s*tilt*1.4]]), a, x, y)
        k.set_source_rgba(*hexc('#e3dccb', .9)); ribbon(k, cr(v, n=5), 1.0, t0=.1, t1=.5, seed=seed+i)
    curl = rot(np.array([[s*.7, -s*.38*tilt], [s*1.0, -s*.3*tilt], [s*1.08, -s*.08*tilt]]), a, x, y)
    k.set_source_rgba(*hexc('#f4efe4', 1)); ribbon(k, cr(curl, n=6), s*.07, t0=.2, t1=.3, seed=seed+5)
    ink_closed(k, sp, 1.5, seed, 2)

def warm_blur_bg(seed, sky_stops, leafy=True, sun=(W*.85, 120)):
    """초점 밖 덤불 배경: 잎 모양 그대로 그린 뒤 크게 흐린다 (동그라미 얼룩이 아니라 진짜 잎의 형태가 남도록)."""
    s, c = new(1)
    sky(c, sky_stops, y_end=H, glow=(sun[0], sun[1], '#fff0c8', .9, 1200), seed=seed)
    q = np.random.default_rng(seed+1)
    if leafy:
        # 멀리 있는 덤불 덩어리: 위는 빛, 아래는 그늘
        for i in range(22):
            x, y = q.uniform(-200, W+200), q.uniform(520, H+150); rr = q.uniform(160, 360)
            c.set_source_rgba(*hexc(q.choice(['#4d6c3d', '#3f5a36', '#5a7a44']))[:3], .9); c.arc(x, y, rr, 0, 2*math.pi); c.fill()
        for i in range(70):   # 잎과 줄기
            x, y = q.uniform(-100, W+100), q.uniform(380, H+60)
            col = q.choice(['#6f9a52', '#7fa85a', '#5c8446', '#9ab868'])
            leaf(c, x, y, q.uniform(0, 6.28), q.uniform(90, 200), int(q.integers(1e6)), col=col, sh='#4b7046', lit='#b9d088', vein=col, veins=False)
        for i in range(6):
            x0 = q.uniform(0, W); pts = cr([(x0, H+40), (x0 + q.normal(0, 120), q.uniform(600, 800)), (x0 + q.normal(0, 260), q.uniform(380, 560))], n=12)
            c.set_source_rgba(*hexc('#8a4a44')[:3], .9); ribbon(c, pts, 18, 8, t0=0, t1=.3, seed=int(q.integers(1e6)))
        for i in range(10):   # 멀리 익은 열매 몇 알 (빨간 색점)
            c.set_source_rgba(*hexc(q.choice(['#c8303a', '#e0563f']))[:3], .9); c.arc(q.uniform(0, W), q.uniform(620, H), q.uniform(14, 26), 0, 2*math.pi); c.fill()
    img = post_bg(s, 16, None, mottle=.0)
    img *= (1 + .03*fbm(H, W, [60, 20], seed+5)[..., None])
    return img

def cut7():
    img = warm_blur_bg(700, [(0, '#9cbfd6'), (.4, '#efe3bf'), (1, '#e9c58f')])
    img = bokeh_discs(img, 90, 701, rmin=16, rmax=54, amt=(.1, .26), region=(800, 0, W, 700), bias=(W*.85, 120, 700))
    img = bokeh_discs(img, 30, 702, col='#fff2cc', rmin=8, rmax=22, amt=(.12, .3), region=(0, 300, W, H))
    cs, k = new(2)
    cane = cr([(-60, 250), (420, 320), (900, 450), (1350, 610), (1800, 820), (2120, 960)], n=20)
    leaf3(k, 560, 370, -.95, 280, 710); leaf3(k, 1180, 560, -2.4, 200, 712); leaf3(k, 1560, 700, .45, 250, 711)
    branch(k, cane, np.linspace(30, 18, len(cane)), 720, base='#9a4f46', shade='#6a3440', lit='#d58a72', grain='#6a3a3a', thorns=26, thorn_col='#c9776a')
    q = np.random.default_rng(725)
    for i, (t, rip, rad) in enumerate([(.13, .05, 48), (.29, .33, 56), (.45, .58, 62), (.61, .82, 70), (.79, 1.0, 78)]):
        j = int(t*(len(cane)-1)); p = cane[j]
        L = 70 + rad*.4; sway = q.uniform(-10, 18)
        top = np.array([p[0] + sway, p[1] + L])
        stem = cr([p, p + np.array([sway*.2 + 14, L*.45]), top], n=10)
        k.set_source_rgba(*hexc('#7f9e55')); ribbon(k, stem, 8, 5, t0=0, t1=0, seed=730+i)
        k.set_source_rgba(*INK); ribbon(k, stem + np.array([3.5, 0]), 1.5, t0=.05, t1=.2, seed=735+i)
        berry(k, top[0], top[1] + rad*1.0, rad, rip, 740+i, ang=-sway*.004)
    for i, (x, y) in enumerate([(300, 120), (840, 230), (1240, 180), (360, 820), (980, 900), (1700, 330), (1500, 1020)]):
        petal(k, x, y, q.uniform(48, 66), q.uniform(0, 6), 760+i, tilt=q.uniform(.55, 1.0))
    cp, ca = cel_down(cs)
    img = over(img, cp, ca, warm=(W*.85, 120, 1800, .15, '#ffcc80'))
    # 앞쪽 초점 밖 잎 (왼쪽 아래) 으로 깊이
    fs, f = new(1)
    leaf3(f, 120, 1250, -1.1, 520, 790); leaf(f, 2120, 1260, -2.3, 360, 791)
    img = bokeh(img, fs, 26, .95)
    return finish(img, vig=.16)

def cut8():
    img = warm_blur_bg(800, [(0, '#8fb7d6'), (.45, '#e3dcc2'), (1, '#dcb98a')], sun=(W*.15, 140))
    cs, k = new(2)
    cane = cr([(-60, 800), (450, 720), (1000, 690), (1500, 720), (2120, 840)], n=20)
    leaf3(k, 380, 735, -2.2, 230, 810); leaf3(k, 1650, 740, -.6, 210, 811); leaf3(k, 1850, 800, .9, 200, 812)
    for i, (x, a_, sz) in enumerate([(120, -2.0, 190), (560, -1.0, 170), (820, 2.1, 160), (1300, -2.4, 180), (1450, 1.3, 170), (2000, -1.2, 180)]):
        y = 800 if x < 200 else None
        leaf3(k, x, np.interp(x, [-60, 450, 1000, 1500, 2120], [800, 720, 690, 720, 840]), a_, sz, 813+i)
    branch(k, cane, np.linspace(28, 18, len(cane)), 820, base='#9a4f46', shade='#6a3440', lit='#d58a72', grain='#6a3a3a', thorns=24, thorn_col='#c9776a')
    for i, (x, rip, rad) in enumerate([(640, 1.0, 58), (1420, .95, 62), (1560, .7, 52), (260, .85, 50)]):
        y = np.interp(x, cane[:, 0], cane[:, 1])
        hang = np.array([x + 8, y + 60 + rad*.6])
        k.set_source_rgba(*hexc('#7f9e55')); ribbon(k, cr([(x, y), (x+14, y+30), hang - np.array([0, rad*.8])], n=8), 6, 4, t0=0, t1=0, seed=830+i)
        berry(k, hang[0], hang[1], rad, rip, 840+i)
    bird(k, 1050, 690, 1.4, eye='sparkle', berry_in_beak=True, seed=8)
    cp, ca = cel_down(cs)
    img = over(img, cp, ca, warm=(W*.15, 140, 1900, .14, '#ffcc80'))
    return finish(img, vig=.15)

# ================================================================== 컷 9: 그리고 또
def stratus(c, y, x0, x1, seed, body='#9a7aa0', lit='#ffc896', hot='#fff0c8', sun_x=1420, n=40):
    """노을에 길게 누운 구름 띠: 몸은 보랏빛, 해를 향한 아랫면은 금빛으로 빛난다."""
    r = np.random.default_rng(seed)
    for i in range(n):
        x = r.uniform(x0, x1); L = r.uniform(120, 420); yy = y + r.normal(0, 10)
        th = r.uniform(10, 26)
        c.set_source_rgba(*hexc(body)[:3], r.uniform(.55, .85))
        ribbon(c, cr([(x, yy), (x+L*.5, yy-r.uniform(2, 8)), (x+L, yy+r.uniform(-4, 4))], n=10), th, t0=.35, t1=.45, seed=int(r.integers(1e9)), wob=.3)
        near = math.exp(-abs(x + L/2 - sun_x)/700)
        c.set_source_rgba(*hexc(hot if near > .5 else lit)[:3], .55 + .4*near)
        ribbon(c, cr([(x+L*.1, yy+th*.38), (x+L*.5, yy+th*.42 - 2), (x+L*.9, yy+th*.35)], n=10), th*.35, t0=.4, t1=.5, seed=int(r.integers(1e9)), wob=.3)

def cut9():
    s, c = new(1)
    sky(c, [(0,'#3a4a84'), (.32,'#7f6a9a'), (.6,'#e09a80'), (.82,'#f6c27a'), (1,'#fde4a6')], y_end=780, glow=(1420, 700, '#fff0c0', 1.0, 1000), seed=901)
    stratus(c, 250, 150, 1300, 903, body='#7d6894', lit='#e59a86', hot='#f6b48c', n=46)
    stratus(c, 170, 1000, 2000, 904, body='#6f6090', lit='#d99088', hot='#f0aa88', n=36)
    stratus(c, 540, 0, 900, 905, body='#a07c98', lit='#ffc48e', hot='#ffe0a8', n=40)
    stratus(c, 600, 1500, 2100, 906, body='#a88098', lit='#ffcc94', hot='#fff0c0', n=30)
    # 해: 먼 산 능선에 반쯤 걸림
    rg = cairo.RadialGradient(1420, 700, 40, 1420, 700, 260)
    rg.add_color_stop_rgba(0, 1, .97, .85, .9); rg.add_color_stop_rgba(1, 1, .85, .6, 0); c.set_source(rg); c.paint()
    c.set_source_rgb(*hexc('#fff6dc')[:3]); c.arc(1420, 676, 64, 0, 2*math.pi); c.fill()
    ridge(c, 790, 110, 921, '#8c6f95', '#9b7c9e', 200)
    yi = hill(c, 860, 50, 931, '#5c4a68', '#2f2840', ['#5f4c6a', '#54445f', '#6a5470'], n=500)
    trees(c, yi, 12, 933, cols=('#3e3250', '#463859'), light='#8a5f6e', shadow='#2e2640')
    meadow(c, 900, 1160, 1600, ['#4a3d56', '#5a4760', '#6c5266', '#3f344c', '#8a6066', '#b0786a'], 30, 90, 2, 5, 941)
    img = post_bg(s, 1.4, 760, '#ffd6a8', .28, 110)
    cs, k = new(2)
    # 새: 노을 속 다른 언덕을 향해 날아가며 꼬리를 들썩, 그리고 "퐁"
    speed_lines(k, [(1040, 500, 150), (1070, 540, 170), (1030, 580, 120)], col='#ffe2c0', a=.6, seed=990)
    bird(k, 1300, 600, .55, pose='fly', eye='happy', tail_up=True, wing_phase=.35, seed=9)
    for i, (a_, b_) in enumerate([((-120, -20), (-134, -10)), ((-110, -4), (-122, 8))]):
        k.set_source_rgba(*INK); ribbon(k, cr(np.array([(1300 + a_[0]*.55, 600 + a_[1]*.55), (1300 + b_[0]*.55, 600 + b_[1]*.55)]), n=5), 2.4, t0=.1, t1=.6, seed=995+i)
    poop(k, 1262, 690, s=.8, speed=True, seed=970)
    # 앞쪽 왼쪽: 노을에 물든 산딸기 덤불 (잎이 무성하고, 테두리에 노을빛)
    dark = dict(col='#4a3a52', sh='#30263c', lit='#e8946e', vein='#2c2236')
    canes = [([(-80, 980), (120, 760), (330, 690), (520, 730)], 22), ([(-80, 1080), (140, 900), (360, 850), (470, 880)], 18),
             ([(40, 1200), (120, 1000), (250, 930), (380, 940)], 16), ([(-80, 760), (60, 640), (200, 600), (300, 630)], 14)]
    for i, (pts, w0) in enumerate(canes):
        cp_ = cr(pts, n=18)
        branch(k, cp_, np.linspace(w0, 5, len(cp_)), 950+i, base='#4a2f40', shade='#33223a', lit='#f0a070', grain='#2e2236', thorns=10, thorn_col='#6a3a4c')
        for j in range(5, len(cp_)-2, 8):
            p = cp_[j]; d = cp_[j+1]-cp_[j-1]; ang = math.atan2(d[1], d[0]) + (-.9 if (j//8) % 2 else .9)
            leaf3(k, p[0], p[1], ang, 80, 980+i*30+j, **dark)
    for i, (x, y, rad, rip) in enumerate([(300, 700, 30, 1.0), (440, 735, 28, .95), (230, 860, 30, 1.0), (360, 865, 26, .8), (160, 610, 24, 1.0)]):
        k.set_source_rgba(*hexc('#4a3a52')); ribbon(k, cr([(x-4, y-10), (x, y+20), (x+2, y+40)], n=6), 5, 4, t0=0, t1=0, seed=1000+i)
        berry(k, x+2, y+40 + rad, rad, rip, 960+i)
        # 역광: 열매에도 노을 그늘을 덮는다 (이미 그린 곳에만)
        k.save(); k.set_operator(cairo.OPERATOR_ATOP)
        rg = cairo.RadialGradient(x + rad*.6, y + 40 + rad*.6, rad*.2, x, y + 40 + rad, rad*1.4)
        rg.add_color_stop_rgba(0, *hexc('#3a2848')[:3], .5); rg.add_color_stop_rgba(1, *hexc('#3a2848')[:3], .25)
        k.set_source(rg); k.arc(x+2, y+40+rad, rad*1.3, 0, 2*math.pi); k.fill(); k.restore()
        k.set_source_rgba(*hexc('#ffb27a', .9)); k.set_line_width(2.2); k.arc(x+2, y+40+rad, rad*.98, -2.4, -.9); k.stroke()
    cp, ca = cel_down(cs)
    img = over(img, cp, ca, warm=(1420, 700, 1300, .14, '#ffb070'))
    q = np.random.default_rng(1010)
    img = glow_dots(img, [(q.uniform(900, 1900), q.uniform(400, 900), q.uniform(1, 2.2)) for _ in range(40)], col='#ffe0b0', seed=1011)
    return finish(img, vig=.2, hal_tint=(1, .85, .7))

if __name__ == '__main__':
    for a in sys.argv[1:]:
        out = globals()['cut' + a]()
        save(out, f'stills/cut{a}.png'); print('cut', a, 'ok')
