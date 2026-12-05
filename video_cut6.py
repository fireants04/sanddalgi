"""산딸기 - 컷 6 "꽃" 영상 (약 11.4초, 24fps, 소리 포함). 클라이맥스.
덤불 곳곳에 작은 봉오리가 맺히고, 한 박자 멈춘다. 이어 꽃 한 송이를 크게 잡아(클로즈업)
꽃받침이 젖혀지고 꽃잎이 한 장씩 펴지며 수술이 일어서는 모습을 보여 준 뒤,
다시 넓게 빠져 하얀 꽃이 가운데서부터 연달아 피어난다.
덤불 전체가 하얀 꽃으로 뒤덮이고, 금빛 햇살과 꽃가루가 퍼지며 벌 두 마리가 날아든다.
덤불·꽃은 2컷, 벌 날갯짓·빛·꽃가루·카메라는 1컷. 소리는 자연의 소리만.
사용법: python3 video_cut6.py  ->  video/cut6.mp4"""
import os, sys, math, wave, subprocess, shutil
from multiprocessing import Pool
import numpy as np, cv2
from lib import *
from cuts import summer_bg, fg_grass, speed_lines
from video_cut2 import ease, lerp, keyed, warp, grass_at
from video_cut5 import bend

FPS, N0 = 24, 192                      # N0: 넓은 화면 원래 타임라인 길이
CU, CU_AT, RESUME = 84, 58, 60         # 클로즈업 길이, 끼워 넣는 위치, 넓은 화면으로 돌아올 때의 원래 프레임
N = CU_AT + CU + (N0 - RESUME)
def to_new(o):
    """넓은 화면 원래 프레임 -> 최종 프레임 (멈춤 뒤에 클로즈업이 끼어든다)."""
    return o if o < CU_AT else o - RESUME + CU_AT + CU
OUT = 'video'; FR = os.path.join(OUT, 'frames6')
BX, BY, SCALE, BSEED = 980, 990, 1.25, 510
BUD0, PAUSE0, BLOOM0 = 4, 38, 58       # 봉오리 맺힘, 멈춤, 피기 시작
BEE1, BEE2 = 112, 128

# ------------------------------------------------------------------ 덤불 설계도 (cuts.bush(flowers=True)와 같은 난수 순서)
def bush_spec():
    r = np.random.default_rng(BSEED); canes = []
    for i, a in enumerate(np.linspace(-2.75, -.4, 10) + r.normal(0, .08, 10)):
        L = r.uniform(330, 600)*SCALE; dx, dy = math.cos(a), math.sin(a)
        p0 = (BX + r.normal(0, 30)*SCALE, BY)
        p1 = (p0[0] + dx*L*.35, p0[1] + dy*L*.55 - 60*SCALE)
        p2 = (p0[0] + dx*L*.75, p0[1] + dy*L*.65 - 40*SCALE)
        p3 = (p0[0] + dx*L*1.0, p0[1] + dy*L*.45 + r.uniform(20, 90)*SCALE)
        canes.append((r.uniform(), cr([p0, p1, p2, p3], n=18)))
    canes.sort(key=lambda t: t[0])
    spec = []
    for i, (_, cp_) in enumerate(canes):
        nodes = []
        for j in range(6, len(cp_)-2, 7):
            size, young = r.uniform(55, 85)*SCALE, r.uniform() < .25
            fl = []
            if r.uniform() < .8:
                for f in range(int(r.integers(1, 4))):
                    off = r.normal(0, 26*SCALE, 2)
                    fs, fa = r.uniform(22, 32)*SCALE, r.uniform(0, 6)
                    fl.append(dict(off=off, size=fs, ang=fa, seed=BSEED + 900 + i*50 + j*3 + f, face=r.uniform(.7, 1)))
            nodes.append((j, size, young, fl))
        spec.append(dict(pts=cp_, nodes=nodes, i=i))
    q = np.random.default_rng(611)
    for c in spec:
        for (j, _, _, fl) in c['nodes']:
            for F in fl:
                p = c['pts'][j] + F['off']
                F['bud_t'] = BUD0 + q.uniform(0, 26)
                F['open_t'] = BLOOM0 + np.hypot(p[0] - 990, (p[1] - 640)*1.3)/560*36 + q.uniform(0, 8)
    return spec
SPEC = bush_spec()

def wind(d):
    t = d/FPS
    return .1*math.sin(2*math.pi*t*.35) + .04*math.sin(2*math.pi*t*1.1)

def bloom(F, d):
    """0: 없음, 0~1: 봉오리, 1~2: 피는 중, 2: 활짝."""
    if d < F['bud_t']: return 0.0
    if d < F['open_t']: return min(1, (d - F['bud_t'])/14)
    return 1 + min(1, (d - F['open_t'])/10)

def flower_bud(k, x, y, a, s, seed, g):
    """꽃봉오리: 초록 꽃받침 컵 위로 하얀 꽃잎 끝이 동그랗게 비친다 (g가 클수록 하얀 부분이 커짐)."""
    k.save(); k.translate(x, y); k.rotate(a + math.pi/2); k.scale(s, s)
    w = 7 + 3*g
    tip = cr([(-w*.85, -6), (-w*.6, -6 - 9*g), (0, -8 - 13*g), (w*.6, -6 - 9*g), (w*.85, -6)], n=6)
    body = np.concatenate([tip, [[w*.7, 2], [0, 6], [-w*.7, 2]]])
    k.set_source_rgba(*hexc('#fbf8ef')); path(k, cr(body, n=4, closed=True)); k.fill()
    k.set_source_rgba(*hexc('#e4dfd8')); path(k, cr([(w*.1, -8 - 12*g), (w*.6, -6 - 9*g), (w*.85, -6), (w*.3, -4)], n=5, closed=True)); k.fill()
    k.set_source_rgba(*INK); ribbon(k, cr(body, n=4, closed=True), 1.3/s, t0=.05, t1=.05, seed=seed)
    for i, sx in enumerate((-1, 0, 1)):                # 꽃받침 세 갈래
        sep = cr([(sx*w*.25 - 3, 6), (sx*w*.75, -2), (sx*w*(.55 + .2*abs(sx)), -6 - 5*g*(1 - .4*abs(sx))), (sx*w*.25 + 3, 4)], n=5, closed=True)
        k.set_source_rgba(*hexc('#86a85a' if sx else '#7a9c50')); path(k, sep); k.fill()
        k.set_source_rgba(*INK); ribbon(k, sep, 1.1/s, t0=.05, t1=.05, seed=seed + 5 + i)
    k.set_source_rgba(*hexc('#6f8f4a')); ribbon(k, np.array([(0, 6), (0, 13)]), 2.4/s, seed=seed + 9)
    k.restore()

def draw_flower(k, x, y, F, b, d):
    if b <= 0: return
    if b <= 1.0 or b < 1.15:                         # 봉오리: 통통해지며 끝이 하얗게
        s = 1.6*SCALE*(.4 + .6*ease(min(1, b)))
        sw = 1 + .06*math.sin(d*1.3 + F['seed']) if PAUSE0 <= d < BLOOM0 else 1   # 멈춘 동안 살짝 떨림
        flower_bud(k, x, y, -1.57 + (F['ang'] % 1 - .5)*1.4, s*sw*.62, F['seed'], min(1, b))
        if b <= 1.0: return
    u = b - 1                                         # 피어남: 빙그르 돌며 펼쳐지고 살짝 넘쳤다 제자리
    sc = keyed(u, [(0, .3), (.55, 1.12), (.8, .96), (1, 1)])
    flower(k, x, y, F['size']*sc, F['ang'] + (1 - ease(u))*.9, F['seed'], face=F['face']*lerp(.55, 1, ease(u)))
    if u < .7:                                        # 피는 순간 반짝
        a = 1 - u/.7; r0 = F['size']*(.9 + u*1.4)
        for i in range(6):
            an = i*math.pi/3 + F['ang']
            k.set_source_rgba(1, .97, .85, a)
            ribbon(k, np.array([(x + r0*math.cos(an), y + r0*math.sin(an)), (x + (r0 + 16)*math.cos(an), y + (r0 + 16)*math.sin(an))]), 2.6, t0=.1, t1=.6, seed=F['seed'] + i)

def draw_bush(k, d):
    w = wind(d)
    for c in SPEC:
        pts = bend(c['pts'], w, c['pts'][0]); m = len(pts)
        wid = np.linspace(16, 5, m)*SCALE
        branch(k, pts, wid, BSEED + 10 + c['i'], base='#9a4f46', shade='#6a3440', lit='#d58a72', grain='#6a3a3a', thorns=int(m*.35), thorn_col='#c9776a')
        for (j, size, young, fl) in c['nodes']:
            p = pts[j]; dv = pts[j+1] - pts[j-1]; ang = math.atan2(dv[1], dv[0]) + (-.9 if j % 2 else .9)
            leaf3(k, p[0], p[1], ang + .35*w, size, BSEED + 100 + c['i']*40 + j, young=young)
            for F in fl:
                draw_flower(k, p[0] + F['off'][0], p[1] + F['off'][1], F, bloom(F, d), d)
        tip = pts[-1]; dv = pts[-1] - pts[-3]
        leaf(k, tip[0], tip[1], math.atan2(dv[1], dv[0]), 50*SCALE, BSEED + 77 + c['i'], young=True)

def opened(d):
    fs = [F for c in SPEC for (_, _, _, fl) in c['nodes'] for F in fl]
    return sum(1 for F in fs if d >= F['open_t'])/len(fs)

# ------------------------------------------------------------------ 벌 (날갯짓은 1컷)
def bee_state(f, which):
    if which == 1:
        if f < BEE1: return None
        u = min(1, (f - BEE1)/44)
        x = lerp(2250, 1440, ease(u)) + 60*math.sin(u*math.pi*2)*(1 - u)
        y = lerp(260, 430, ease(u)) + 40*math.sin(u*math.pi*3)*(1 - u) + 8*math.sin(f*.35)
        ang = -.2 + .25*math.sin(f*.2)*(1 - u*.6); s = 3.0
        return x, y, s, ang, 3, u < .75
    if f < BEE2: return None
    u = min(1, (f - BEE2)/46)
    x = lerp(-160, 640, ease(u)) + 50*math.sin(u*math.pi*2.5)*(1 - u)
    y = lerp(640, 520, ease(u)) - 30*math.sin(u*math.pi*2)*(1 - u) + 6*math.sin(f*.4 + 1)
    return x, y, 2.0, .25 + .2*math.sin(f*.23), 4, u < .7

def draw_bees(k, f):
    for which in (1, 2):
        st = bee_state(f, which)
        if st is None: continue
        x, y, s, ang, seed, fast = st
        if fast:
            dirx = -1 if which == 1 else 1
            speed_lines(k, [(x - dirx*(50*s) - (60 if dirx > 0 else 0), y - 6*s, 60), (x - dirx*(50*s) - (50 if dirx > 0 else 0), y + 4*s, 50)], col='#fff6dc', a=.7, seed=66 + which)
        k.save()
        if which == 1:                                # 오른쪽에서 오는 벌은 좌우를 뒤집어 머리가 꽃 쪽(왼쪽)을 보게
            k.translate(x, 0); k.scale(-1, 1); k.translate(-x, 0)
        bee(k, x, y, s, ang, seed, wing=.35 if f % 2 == 0 else -.35)
        k.restore()

# ------------------------------------------------------------------ 합성
def static_layers():
    s, c = new(1); summer_bg(c, golden=True, seed=600)
    bg = post_bg(s, 1.6, 790, '#fbe9c2', .26)
    fp, fa = surf_rgba(fg_grass(cols=('#5f8040', '#7b9a4e', '#93ad5c', '#55743c'), seed=960))
    n_ = 16*2+9; ker = np.zeros((n_, n_), np.float32); cv2.circle(ker, (n_//2, n_//2), 16, 1, -1, cv2.LINE_AA); ker /= ker.sum()
    fp = cv2.filter2D(fp, -1, ker); fa = cv2.filter2D(fa[..., 0], -1, ker)[..., None]
    shaft = np.zeros((H, W), np.float32)
    cv2.fillPoly(shaft, [np.array([[W*.72, -10], [W*1.05, -10], [1350, 1000], [760, 1000]], np.int32)], 1.0)
    shaft = (cv2.GaussianBlur(shaft, (0, 0), 60)*np.clip(1 - YY/1150, 0, 1))[..., None]
    return (bg, fp, fa, shaft) + cu_layers()

# ------------------------------------------------------------------ 클로즈업: 꽃 한 송이가 피어난다
CX, CY, R, TILT, FACE = 1020, 560, 430, -.18, .86
SEP_T = [10 + 3*i for i in range(5)]           # 꽃받침이 하나씩 젖혀지는 시작 프레임
PET_T = [22, 28, 33, 39, 44]                    # 꽃잎이 한 장씩 펴지는 시작 프레임
PET_LEN, STAM0, SPARK_F = 24, 46, 58
CQ = np.random.default_rng(6060)
SEP_A = [i*2*math.pi/5 + math.pi/5 + CQ.normal(0, .07) for i in range(5)]
PET_A = [i*2*math.pi/5 + CQ.normal(0, .08) for i in range(5)]
PET_S = [CQ.uniform(.92, 1.06) for _ in range(5)]
STAM = [(CQ.uniform(0, 2*math.pi), CQ.uniform(.6, 1.0), CQ.choice(['#f3d97a', '#e8c35a', '#fbe8a4'])) for _ in range(46)]
PIST = [(CQ.uniform(0, 2*math.pi), math.sqrt(CQ.uniform())*.1) for _ in range(26)]
CPOL = [(CQ.uniform(-1, 1), CQ.uniform(0, 1), CQ.uniform(1.2, 3.4), CQ.uniform(0, 6.3), CQ.uniform(.4, 1)) for _ in range(90)]

def cu_layers():
    """클로즈업 배경: 초점 밖 덤불, 흐릿한 다른 꽃들, 빛망울. 앞쪽에 흐린 잎."""
    from cuts import warm_blur_bg
    bg = warm_blur_bg(6100, [(0, '#a9c6d8'), (.4, '#f1e4bf'), (1, '#e4c08a')], sun=(W*.88, 90))
    s, c = new(1); q = np.random.default_rng(6101)
    for i in range(14):                               # 멀리 핀 꽃과 봉오리 (흐릿하게)
        x, y = q.uniform(0, W), q.uniform(150, H)
        if abs(x - CX) < 560 and abs(y - CY) < 460: continue
        flower(c, x, y, q.uniform(40, 90), q.uniform(0, 6), 6110 + i, face=q.uniform(.6, 1))
    img_, a_ = surf_rgba(s)
    img_ = cv2.GaussianBlur(img_, (0, 0), 10); a_ = cv2.GaussianBlur(a_[..., 0], (0, 0), 10)[..., None]
    bg = bg*(1 - a_*.85) + img_*.85
    bg = bokeh_discs(bg, 60, 6102, rmin=14, rmax=50, amt=(.08, .22), region=(900, 0, W, 650), bias=(W*.88, 90, 800))
    bg = bokeh_discs(bg, 24, 6103, col='#fff2cc', rmin=8, rmax=20, amt=(.1, .26))
    s, c = new(1)                                     # 앞쪽 흐린 잎
    leaf3(c, 140, 1110, -.7, 420, 6120); leaf(c, 1960, 1180, -2.0, 360, 6121)
    lp_, la_ = surf_rgba(s)
    lp_ = cv2.GaussianBlur(lp_, (0, 0), 16); la_ = cv2.GaussianBlur(la_[..., 0], (0, 0), 16)[..., None]
    shaft = np.zeros((H, W), np.float32)
    cv2.fillPoly(shaft, [np.array([[W*.70, -10], [W*1.05, -10], [1300, 1100], [700, 1100]], np.int32)], 1.0)
    shaft = (cv2.GaussianBlur(shaft, (0, 0), 70)*np.clip(1 - YY/1200, 0, 1))[..., None]
    return bg, lp_, la_, shaft

def pet_p(c, i):
    return float(np.clip((c - PET_T[i])/PET_LEN, 0, 1))

def cu_sepal(k, a, o, seed, rb):
    """꽃받침 한 장. o=0: 봉오리를 감싸 안쪽을 향함(위에 그림), o=1: 뒤로 젖혀져 바깥을 향함."""
    e = ease(o); rt = lerp(.06*R, 1.0*R, e); r0 = lerp(rb*1.04, .22*R, e)
    wf = lerp(1, .22, e/.37) if e < .37 else lerp(.22, 1, (e - .37)/.63)   # 뒤집히는 순간엔 옆모습이라 가늘다
    mid = lerp(r0, rt, .45)
    if e < .37:                                       # 감싼 꽃받침: 테두리에서 가운데로 모이는 쐐기
        wb = rb*.62*wf
        ha = math.asin(min(.95, wb/r0)); xb = r0*math.cos(ha)
        pts = [(xb, -wb), (lerp(xb, rt, .45), -wb*.66), (lerp(xb, rt, .8), -wb*.25), (rt, 0), (lerp(xb, rt, .8), wb*.25), (lerp(xb, rt, .45), wb*.66), (xb, wb)]
        pts += [(r0*1.03*math.cos(t), r0*1.03*math.sin(t)) for t in np.linspace(ha, -ha, 6)[1:-1]]   # 바깥쪽은 둥글게
    else:
        w = .2*R*wf
        pts = [(r0, -w*.8), (mid, -w), (lerp(mid, rt, .6), -w*.55), (rt, 0), (lerp(mid, rt, .6), w*.55), (mid, w), (r0, w*.8)]
    sp = rot(cr(pts, n=6, closed=True), a)
    cel_shape(k, None, '#86a85a', '#6f8f4a', off=(R*.03*math.cos(a + 1.2), R*.03*math.sin(a + 1.2)), rim='#a9c47a', rim_off=(-4, 5), sp=sp)
    k.set_source_rgba(*hexc('#5f7d42', .7)); ribbon(k, rot(cr([(r0 + 4, 0), (mid, 0), (lerp(mid, rt, .8), 0)], n=5), a), 2.0, t0=.1, t1=.6, seed=seed + 3)
    ink_closed(k, sp, 2.2, seed, 2)

def cu_petal(k, a, sz, p, seed, c):
    """꽃잎 한 장. p=0: 구겨져 오므린 상태, 1: 활짝 (조금 넘쳤다가 제자리)."""
    e = ease(p); L = R*sz*keyed(p, [(0, .42), (.6, 1.06), (.82, .98), (1, 1)])
    wf = lerp(.48, 1, e); W_ = L*wf
    crum = 1 - e
    base = [(R*.1, 0), (L*.35, -W_*.30), (L*.72, -W_*.38), (L*.98, -W_*.12), (L*1.0, W_*.12), (L*.72, W_*.38), (L*.35, W_*.30)]
    sp = cr(base, n=8, closed=True)
    if crum > 0:                                      # 구김: 가장자리가 물결치고 끝이 살짝 말려 있다
        t = np.linspace(0, 1, len(sp))
        sp = sp*np.stack([1 + crum*.06*np.sin(t*2*math.pi*7 + seed), 1 + crum*.18*np.sin(t*2*math.pi*5 + seed*.7)], 1)
    a2 = a + crum*.45                                 # 펴지면서 빙그르 제자리로
    sp = rot(sp, a2)
    cup = lerp(.34, .14, e)                           # 오므렸을수록 안쪽 그늘이 크다
    cel_shape(k, None, '#fcf9f1', '#d9d3e6', off=(-L*cup*.4*math.cos(a2 + .9), -L*cup*.4*math.sin(a2 + .9)), sp=sp)
    k.save(); path(k, sp); k.clip()                   # 밑동 쪽 연한 초록빛
    g = cairo.RadialGradient(0, 0, R*.05, 0, 0, L*.55)
    g.add_color_stop_rgba(0, *hexc('#d8e4a8')[:3], .8); g.add_color_stop_rgba(1, *hexc('#d8e4a8')[:3], 0)
    k.set_source(g); k.paint(); k.restore()
    for j, yy in enumerate((-.2, -.07, .07, .2)):     # 잎맥
        v = rot(np.array([[R*.14, 0], [L*.55, yy*W_*.8], [L*.88, yy*W_*1.3]]), a2)
        k.set_source_rgba(*hexc('#e3dccb', .9)); ribbon(k, cr(v, n=5), 1.6, t0=.1, t1=.5, seed=seed + 10 + j)
    if crum > .05:                                    # 구김 주름
        q = np.random.default_rng(seed)
        for j in range(4):
            y0 = q.uniform(-.25, .25)*W_
            zz = np.array([[L*(.25 + .15*m), y0*(1 + .3*m) + (-1)**m*W_*.06] for m in range(5)])
            k.set_source_rgba(*hexc('#c9c1d6', .85*crum)); ribbon(k, rot(cr(zz, n=4), a2), 2.0, t0=.1, t1=.3, seed=seed + 20 + j)
    k.set_source_rgba(*hexc('#f4efe4')); ribbon(k, rot(cr([(L*.7, -W_*.36), (L*.95, -W_*.18), (L*1.0, 0)], n=6), a2), max(2, L*.025), t0=.2, t1=.3, seed=seed + 5)
    ink_closed(k, sp, 2.6, seed, 2)

def bud_ball(k, r, a):
    """오므린 봉오리: 하얀 꽃잎이 겹겹이 감싼 동그란 공."""
    k.save(); k.push_group()
    sp = cr([(r*math.cos(t), r*math.sin(t)*(1 + .04*math.sin(3*t))) for t in np.linspace(0, 2*math.pi, 13)[:-1]], n=6, closed=True)
    cel_shape(k, None, '#fcf9f1', '#d9d3e6', off=(r*.22, r*.18), rim='#ffffff', rim_off=(-r*.08, -r*.1), sp=sp)
    k.save(); path(k, sp); k.clip()
    g = cairo.RadialGradient(r*.2, r*.25, r*.1, 0, 0, r*1.1)
    g.add_color_stop_rgba(0, *hexc('#d8e4a8')[:3], 0); g.add_color_stop_rgba(1, *hexc('#d8e4a8')[:3], .35)
    k.set_source(g); k.paint(); k.restore()
    for j in range(5):                                # 꽃잎이 겹친 결 (소용돌이)
        a0 = j*2*math.pi/5 + .4
        arc = np.array([(r*rr*math.cos(a0 + 1.6*rr), r*rr*math.sin(a0 + 1.6*rr)) for rr in np.linspace(.12, .98, 8)])
        k.set_source_rgba(*hexc('#c9c1d6', .95)); ribbon(k, cr(arc, n=4), 2.4, t0=.2, t1=.1, seed=6700 + j)
    ink_closed(k, sp, 2.8, 6710, 2)
    k.pop_group_to_source(); k.paint_with_alpha(a); k.restore()

def draw_cu_flower(k, c):
    d = c - c % 2
    br = 1 + .025*math.sin(d*.45)*(1 - min(1, d/22))  # 봉오리가 숨 쉬듯
    tr = .012*math.sin(d*1.4) if d < 20 else 0        # 피기 직전 떨림
    k.save(); k.translate(CX, CY); k.rotate(TILT + tr); k.scale(br, br*FACE)
    # 꽃자루: 아래 줄기에서 꽃 뒤로 올라온다
    k.save(); k.scale(1, 1/FACE); k.rotate(-TILT)
    stem = cr([(170, 600), (110, 380), (40, 160), (0, 0)], n=12)
    k.set_source_rgba(*hexc('#7f9e55')); ribbon(k, stem, 26, 22, t0=0, t1=0, seed=6201)
    k.set_source_rgba(*hexc('#a9c47a', .7)); ribbon(k, stem - np.array([7, 0]), 5, t0=.1, t1=.3, seed=6202)
    k.set_source_rgba(*INK); ribbon(k, stem + np.array([12, 0]), 2.2, t0=.05, t1=.2, seed=6203)
    k.restore()
    sep = [float(np.clip((d - t)/10, 0, 1)) for t in SEP_T]
    pp = [pet_p(d, i) for i in range(5)]
    rb = R*.34
    for i in range(5):                                # 젖혀진 꽃받침은 꽃잎 뒤에
        if ease(sep[i]) > .37: cu_sepal(k, SEP_A[i], sep[i], 6210 + i, rb)
    # 꽃 가운데 (암술 무더기 = 나중에 산딸기가 될 자리)
    k.set_source_rgba(*hexc('#c9c46a')); k.arc(0, 0, R*.2, 0, 2*math.pi); k.fill()
    st = ease(float(np.clip((d - STAM0)/22, 0, 1)))
    for i, (an, ln, col) in enumerate(STAM):          # 수술: 꽃잎이 열리면 일어선다
        r0 = R*.16; r1 = r0 + R*(.04 + .15*st*ln)
        x0, y0, x1, y1 = r0*math.cos(an), r0*math.sin(an), r1*math.cos(an + .05), r1*math.sin(an + .05)
        k.set_source_rgba(*hexc('#f2ecc8')); ribbon(k, np.array([(x0, y0), ((x0 + x1)/2, (y0 + y1)/2), (x1, y1)]), 2.0, t0=0, t1=.3, seed=6300 + i)
        k.set_source_rgba(*hexc(col)); k.arc(x1, y1, R*(.017 + .008*st), 0, 2*math.pi); k.fill()
        k.set_source_rgba(*hexc('#b58e3a', .8)); k.arc(x1 + 1.5, y1 + 1.5, R*.008, 0, 2*math.pi); k.fill()
    k.set_source_rgba(*hexc('#9fb05a')); k.arc(0, 0, R*.13, 0, 2*math.pi); k.fill()
    for (an, rr) in PIST:
        k.set_source_rgba(*hexc('#c5d27a')); k.arc(R*rr*math.cos(an), R*rr*math.sin(an), R*.022, 0, 2*math.pi); k.fill()
    order = sorted(range(5), key=lambda i: -pp[i])    # 많이 펴진 꽃잎이 아래, 오므린 꽃잎이 위 (봉오리처럼 덮음)
    for i in order:
        if pp[i] > 0: cu_petal(k, PET_A[i], PET_S[i], pp[i], 6400 + i, d)
    v = 1 - ease(float(np.clip(np.mean(pp)*1.5, 0, 1)))
    if v > 0: bud_ball(k, rb*lerp(.3, 1, v)*(1 + .06*ease(min(1, d/20))), min(1, v*3))
    for i in range(5):                                # 아직 감싸고 있는 꽃받침은 위에
        if ease(sep[i]) <= .37: cu_sepal(k, SEP_A[i], sep[i], 6210 + i, rb)
    k.restore()
    if SPARK_F <= d < SPARK_F + 16:                   # 활짝 핀 순간 반짝
        u = (d - SPARK_F)/16; r0 = R*(1.05 + u*.5)
        for i in range(10):
            an = i*math.pi/5 + .2
            k.set_source_rgba(1, .97, .85, 1 - u)
            ribbon(k, np.array([(CX + r0*math.cos(an), CY + r0*FACE*math.sin(an)), (CX + (r0 + 40)*math.cos(an), CY + (r0 + 40)*FACE*math.sin(an))]), 4, t0=.1, t1=.6, seed=6500 + i)

def cu_open(c):
    return float(np.mean([ease(pet_p(c, i)) for i in range(5)]))

def closeup(c):
    bg, lp_, la_, shaft = G['layers'][4:]
    op = cu_open(c); glow = .3 + .7*op
    cs, k = new(2); draw_cu_flower(k, c)
    cp, ca = cel_down(cs)
    img = over(bg, cp, ca, warm=(W*.88, 90, 1800, .08 + .14*glow, '#ffd888'))
    img = 1 - (1 - img)*(1 - shaft*(.1 + .25*glow)*np.array(hexc('#fff0c4')[:3], np.float32))
    pts = []                                          # 꽃가루: 수술이 서면 피어오른다
    n = int(len(CPOL)*ease(float(np.clip((c - STAM0)/30, 0, 1))))
    for ux, uy, s0, ph, sp in CPOL[:n]:
        t = (c - STAM0)/FPS
        x = CX + ux*R*.3 + 60*ux*t*sp + 14*math.sin(c*.08*sp + ph)
        y = CY - R*.1 - (uy*80 + t*120*sp)
        pts.append((x, y, s0))
    img = glow_dots(img, pts, seed=6600)
    img = img*(1 - la_*.9) + lp_*.9                   # 앞쪽 흐린 잎
    z = 1.02 + .07*ease(c/(CU - 1))
    M = np.float32([[z, 0, (1 - z)*CX], [0, z, (1 - z)*CY]])
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return finish(img, hal_tint=(1, .93, .78), seed=91 + c - c % 2)

PQ = np.random.default_rng(650)
POLLEN = [(PQ.uniform(400, 1700), PQ.uniform(200, 1000), PQ.uniform(1, 3.2), PQ.uniform(0, 6.3), PQ.uniform(.3, 1)) for _ in range(220)]
G = {}
def frame(f):
    if f < CU_AT: img = wide(f)
    elif f < CU_AT + CU: img = closeup(f - CU_AT)
    else: img = wide(f - CU_AT - CU + RESUME)
    cv2.imwrite(os.path.join(FR, f'{f:04d}.png'), img[..., ::-1])
    return f

def wide(f):
    """넓은 화면 (f는 원래 타임라인 프레임)."""
    bg, fp, fa, shaft = G['layers'][:4]
    d = f - f % 2; op = opened(f)
    glow = .25 + .75*ease(op)
    cs, k = new(2); draw_bush(k, d); draw_bees(k, f)
    cp, ca = cel_down(cs)
    img = over(bg, cp, ca, warm=(W*.9, 60, 1700, .1 + .12*glow, '#ffd888'))
    g1, g2 = grass_at(d, fp, fa); img = img*(1 - g2) + g1
    img = 1 - (1 - img)*(1 - shaft*(.12 + .22*glow)*np.array(hexc('#fff0c4')[:3], np.float32))   # 금빛 햇살
    n = int(40 + 180*ease(op))                        # 꽃가루: 꽃이 필수록 많아지고 위로 떠오른다
    pts = []
    for x0, y0, s0, ph, sp in POLLEN[:n]:
        y = (y0 - f*sp*2.2 - 200) % 900 + 150
        pts.append((x0 + 18*math.sin(f*.05*sp + ph), y, s0))
    img = glow_dots(img, pts, seed=651)
    z = 1 + .06*ease(f/(N0 - 1))
    M = np.float32([[z, 0, (1 - z)*1000], [0, z, (1 - z)*640]])
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return finish(img, hal_tint=(1, .93, .78), seed=77 + d)

# ------------------------------------------------------------------ 소리: 자연의 소리만
SR = 48000
def render_audio(fn):
    n = int(SR*N/FPS); t = np.arange(n)/SR; out = np.zeros(n)
    rng = np.random.default_rng(23)
    def lp(x, k_): return np.convolve(x, np.ones(k_)/k_, 'same')
    def place(sig, t0, gain):
        i = int(t0*SR); j = min(n, i + len(sig)); out[i:j] += sig[:j-i]*gain
    def chirp(f0, f1, dur):
        tt = np.arange(int(dur*SR))/SR; fr = np.linspace(f0, f1, len(tt)) + 100*np.sin(2*math.pi*36*tt)
        return np.sin(2*math.pi*np.cumsum(fr)/SR)*np.minimum(1, tt/.006)*np.linspace(1, 0, len(tt))**1.5
    fr_ = np.arange(n)*FPS/SR
    E = CU_AT + CU                                    # 넓은 화면으로 돌아오는 프레임
    hush = np.interp(fr_, [0, PAUSE0 - 4, PAUSE0 + 4, CU_AT + PET_T[0], CU_AT + 64, E, E + 10, N], [1, 1, .35, .35, .7, .8, 1, 1])   # 멈춤과 클로즈업: 숨죽인 듯 조용히
    wn = rng.standard_normal(n)
    br = np.cumsum(wn); br -= np.convolve(br, np.ones(4800)/4800, 'same'); br /= np.abs(br).max()
    out += br*.06*hush
    rs = rng.standard_normal(n)*(rng.uniform(size=n) < .02); rs = lp(rs, 20); out += rs/np.abs(rs).max()*.025*hush
    for t0, f0, f1, g in [(.3, 3200, 4100, .025), (.45, 3600, 3000, .02), (3.4, 3300, 4300, .03), (3.55, 3700, 3100, .025), (5.9, 3100, 4000, .025)]:
        place(chirp(f0, f1, .07), to_new(t0*FPS)/FPS, g)
    fs = sorted(F['open_t'] for c in SPEC for (_, _, _, fl) in c['nodes'] for F in fl)
    for ot in fs:                                     # 꽃잎이 펼쳐지는 아주 작은 사락
        L = int(.08*SR); s_ = lp(rng.standard_normal(L)*(rng.uniform(size=L) < .2), 6)*np.sin(np.linspace(0, math.pi, L))
        if ot >= RESUME: place(s_/np.abs(s_).max(), to_new(ot)/FPS, .008)
    for i in range(5):                                # 클로즈업: 꽃받침이 젖혀지는 톡, 꽃잎이 펴지는 사락 (아주 작게)
        L = int(.05*SR); s_ = lp(rng.standard_normal(L), 4)*np.exp(-np.linspace(0, 6, L))
        place(s_/np.abs(s_).max(), (CU_AT + SEP_T[i] + 4)/FPS, .006)
        L = int(.35*SR); s_ = lp(rng.standard_normal(L)*(rng.uniform(size=L) < .15), 8)*np.sin(np.linspace(0, math.pi, L))
        place(s_/np.abs(s_).max(), (CU_AT + PET_T[i] + 2)/FPS, .01)
    for which, f0, base in ((1, BEE1, 230), (2, BEE2, 260)):   # 벌 붕붕: 가까워질수록 크게
        i0 = int(to_new(f0)/FPS*SR); L = n - i0; tt = np.arange(L)/SR
        ph = 2*math.pi*np.cumsum(base + 12*np.sin(2*math.pi*3*tt) + 4*rng.standard_normal(L).cumsum()/SR*0)/SR
        saw = (ph/(2*math.pi)) % 1*2 - 1
        bz = lp(saw, 6)*(1 + .3*np.sin(2*math.pi*31*tt))
        dist = np.array([bee_state(f0 + int(x*FPS), which) for x in np.arange(0, L/SR, 1/FPS)], dtype=object)
        xs = np.array([d_[0] for d_ in dist]); vol = np.interp(tt*FPS, np.arange(len(xs)), np.clip(1 - np.abs(xs - 1024)/1400, .15, 1))
        out[i0:] += bz*vol*np.minimum(1, tt/.4)*(.05 if which == 1 else .035)
    out[:int(.15*SR)] *= np.linspace(0, 1, int(.15*SR)); out[-int(.25*SR):] *= np.linspace(1, .5, int(.25*SR))
    out = np.tanh(out*1.2)*.8
    st = np.stack([out, out], 1)
    with wave.open(fn, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((st*32767).astype(np.int16).tobytes())

if __name__ == '__main__':
    os.makedirs(FR, exist_ok=True)
    G['layers'] = static_layers()
    frames = [int(a) for a in sys.argv[1:]] or list(range(N))
    with Pool(4) as pool:
        for f in pool.imap_unordered(frame, frames):
            if f % 24 == 0: print('frame', f, flush=True)
    if len(frames) < N: raise SystemExit
    render_audio(os.path.join(OUT, 'cut6.wav'))
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(FPS), '-i', os.path.join(FR, '%04d.png'), '-i', os.path.join(OUT, 'cut6.wav'),
                    '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart',
                    os.path.join(OUT, 'cut6.mp4')], check=True)
    shutil.rmtree(FR)
    print('video/cut6.mp4 ok')
