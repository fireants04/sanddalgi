"""산딸기 - 컷 5 "덤불" 영상 (9초, 24fps, 소리 포함).
시간이 빠르게 흐른다(타임랩스). 해가 지고 달이 지나고 다시 해가 뜬다.
그사이 작은 싹에서 가시 돋은 붉은 줄기가 하나씩 아치처럼 뻗어 나와 잎이 무성한 덤불이 된다.
소나기와 거센 바람을 견디고, 비가 갠 하늘 멀리 그 새가 한 번 지나간다.
덤불은 2컷(두 프레임마다 새 그림), 하늘·빛·비·카메라는 1컷. 소리는 자연의 소리만.
사용법: python3 video_cut5.py  ->  video/cut5.mp4"""
import os, sys, math, wave, subprocess, shutil
from multiprocessing import Pool
import numpy as np, cv2
from lib import *
from cuts import fg_grass, cotyledon, speed_lines
from video_cut2 import ease, lerp, keyed, warp

FPS, N = 24, 216
OUT = 'video'; FR = os.path.join(OUT, 'frames5')
BX, BY, SCALE, BSEED = 980, 990, 1.25, 510       # 컷 6과 같은 덤불
STORM0, STORM1 = 136, 180                         # 소나기
BIRD0 = 182                                       # 새가 지나간다

# ------------------------------------------------------------------ 시간대 (타임랩스)
#            프레임, 땅 색 곱, 하늘 색 곱
TOD = [(0,   (1, 1, 1),        (1, 1, 1)),
       (26,  (1, 1, 1),        (1, 1, 1)),
       (40,  (1.04, .8, .66),  (1.15, .78, .7)),     # 노을
       (52,  (.3, .34, .55),   (.17, .2, .4)),       # 밤
       (84,  (.3, .34, .55),   (.17, .2, .4)),
       (95,  (1.0, .82, .78),  (1.05, .82, .86)),    # 새벽
       (106, (1, 1, 1),        (1, 1, 1)),
       (STORM0 - 4, (1, 1, 1), (1, 1, 1)),
       (STORM0 + 6, (.62, .66, .72), (.55, .6, .68)),   # 소나기 먹구름
       (STORM1 - 6, (.62, .66, .72), (.55, .6, .68)),
       (STORM1 + 6, (1.03, 1.03, 1.0), (1.02, 1.03, 1.03)),
       (N, (1, 1, 1), (1, 1, 1))]
def tod(f):
    for (f0, a0, b0), (f1, a1, b1) in zip(TOD[:-1], TOD[1:]):
        if f0 <= f <= f1:
            u = ease((f - f0)/max(1, f1 - f0))
            return np.array([lerp(x, y, u) for x, y in zip(a0, a1)], np.float32), np.array([lerp(x, y, u) for x, y in zip(b0, b1)], np.float32)
    return np.ones(3, np.float32), np.ones(3, np.float32)

def night(f): return keyed(f, [(40, 0), (52, 1), (84, 1), (96, 0)]) if 40 <= f <= 96 else 0.0
def sunset(f): return max(keyed(f, [(28, 0), (42, 1), (54, 0)]) if 28 <= f <= 54 else 0, keyed(f, [(84, 0), (94, .8), (104, 0)]) if 84 <= f <= 104 else 0)
def storm(f): return keyed(f, [(STORM0 - 4, 0), (STORM0 + 6, 1), (STORM1 - 6, 1), (STORM1 + 6, 0)]) if STORM0 - 4 <= f <= STORM1 + 6 else 0.0

def sun_pos(f):
    if f < 50:                                        # 첫날: 오른쪽으로 저문다
        u = f/50; return lerp(1450, 2150, u), 180 + 700*u**1.6
    if f > 88:                                        # 다음 날: 왼쪽에서 떠서 하늘 높이
        u = min(1, (f - 88)/128); x = lerp(-80, 1900, u); return x, 140 + 700*(1 - math.sin(math.pi*min(1, u*1.25)/2*1.0))**1.3
    return None
def moon_pos(f):
    if not 42 <= f <= 100: return None
    u = (f - 42)/58; return lerp(-60, 2100, u), 150 + 680*(2*u - 1)**2

# ------------------------------------------------------------------ 움직이지 않는 부분
def layer(s, blur=1.6):
    p, a = surf_rgba(s)
    return cv2.GaussianBlur(p, (0, 0), blur), cv2.GaussianBlur(a[..., 0], (0, 0), blur)[..., None]

def static_layers():
    seed = 500
    s1, c1 = new(1)
    sky(c1, [(0,'#5f8fc4'), (.5,'#9cc0dc'), (1,'#e4ecdc')], glow=(W*.95, 30, '#fff6dc', .6, 900), seed=seed+1)
    skyp, _ = surf_rgba(s1); skyp = cv2.GaussianBlur(skyp, (0, 0), 1.6)
    s2, c2 = new(1)
    cloud(c2, 420, 560, 380, 220, seed+3, lit='#ffffff', mid='#eceaf0', sh='#b4bad4'); cloud(c2, 1600, 600, 420, 260, seed+5, lit='#ffffff', mid='#eceaf0', sh='#b4bad4')
    cirrus(c2, 900, 160, 600, seed+7)
    clp, cla = layer(s2)
    s3, c3 = new(1)
    ridge(c3, 800, 200, seed+21, '#8eaad0', '#a3bbd9', 260)
    yi = hill(c3, 860, 80, seed+31, '#8fb065', '#5f8048', ['#97b46a', '#86a65e', '#a9bf74', '#7a9a55'])
    trees(c3, yi, 18, seed+33, cols=('#3f6a44', '#36603e', '#4a7548'), light='#7ea25e')
    c3.set_source_rgb(*hexc('#6f8f4c')[:3]); c3.rectangle(0, 980, W, H); c3.fill()
    meadow(c3, 900, 1060, 1100, ['#7fa253', '#93b263', '#6b8f49', '#a6bd6c', '#86a25a'], 30, 70, 2, 5, seed+41)
    meadow(c3, 1000, 1160, 1200, ['#6c8d47', '#89a85a', '#5f7f43', '#9fb867'], 50, 110, 3, 7, seed+43)
    lap, laa = layer(s3)
    mott = (1 + .022*fbm(H, W, [72, 26, 10.5, 4.5], 5))[..., None].astype(np.float32)
    hz = (np.exp(-((YY - 800)/120)**2)*.18)[..., None].astype(np.float32)
    q = np.random.default_rng(530); st = np.zeros((H, W), np.float32)   # 별
    for i in range(260):
        x, y = q.uniform(0, W), q.uniform(0, 720)*q.uniform(.4, 1)
        cv2.circle(st, (int(x), int(y)), int(q.choice([1, 1, 1, 2])), float(q.uniform(.4, 1)), -1, cv2.LINE_AA)
    st = st*.8 + cv2.GaussianBlur(st, (0, 0), 3)*1.5
    fp, fa = surf_rgba(fg_grass(cols=('#4f7a3e', '#668d47', '#7ea254', '#456c3a'), seed=950))
    n_ = 16*2+9; ker = np.zeros((n_, n_), np.float32); cv2.circle(ker, (n_//2, n_//2), 16, 1, -1, cv2.LINE_AA); ker /= ker.sum()
    fp = cv2.filter2D(fp, -1, ker); fa = cv2.filter2D(fa[..., 0], -1, ker)[..., None]
    return skyp, clp, cla, lap, laa, mott, hz, st, fp, fa

# ------------------------------------------------------------------ 덤불 설계도 (cuts.bush와 같은 난수 순서)
def bush_spec():
    r = np.random.default_rng(BSEED); canes = []
    for i, a in enumerate(np.linspace(-2.75, -.4, 10) + r.normal(0, .08, 10)):
        L = r.uniform(330, 600)*SCALE; dx, dy = math.cos(a), math.sin(a)
        p0 = (BX + r.normal(0, 30)*SCALE, BY)
        p1 = (p0[0] + dx*L*.35, p0[1] + dy*L*.55 - 60*SCALE)
        p2 = (p0[0] + dx*L*.75, p0[1] + dy*L*.65 - 40*SCALE)
        p3 = (p0[0] + dx*L*1.0, p0[1] + dy*L*.45 + r.uniform(20, 90)*SCALE)
        canes.append((r.uniform(), cr([p0, p1, p2, p3], n=18), a))
    canes.sort(key=lambda t: t[0])
    spec = []
    for i, (_, cp_, a) in enumerate(canes):
        nodes = []
        for j in range(6, len(cp_)-2, 7):
            nodes.append((j, r.uniform(55, 85)*SCALE, r.uniform() < .25))
        spec.append(dict(pts=cp_, ang=a, nodes=nodes, i=i))
    order = sorted(range(len(spec)), key=lambda i: abs(spec[i]['ang'] + math.pi/2))   # 가운데 줄기부터 자란다
    for rank, i in enumerate(order): spec[i]['start'] = rank*.055
    return spec
SPEC = bush_spec()

def growth(d):
    return ease(min(1, max(0, (d - 4)/196)))

def wind(d):
    t = d/FPS
    w = .12*math.sin(2*math.pi*t*.35) + .05*math.sin(2*math.pi*t*1.1)
    s = storm(d)
    if s > 0: w += s*(.55 + .35*math.sin(2*math.pi*t*1.7) + .25*math.sin(2*math.pi*t*3.3 + 1))
    return w

def bend(pts, w, p0):
    """바람: 밑동에서 멀수록 크게 휜다 (오른쪽으로)."""
    d_ = np.hypot(pts[:, 0] - p0[0], pts[:, 1] - p0[1])
    k_ = (d_/450)**2
    out = pts.copy(); out[:, 0] += w*60*k_; out[:, 1] += abs(w)*14*k_
    return out

def draw_seedling(k, d, a):
    if a <= 0: return
    k.push_group()
    sx, sy = BX, BY
    stem = cr([(sx, sy), (sx - 3, sy - 30), (sx + 2, sy - 62)], n=8)
    k.set_source_rgba(*hexc('#a9c271')); ribbon(k, stem, 8, 6, t0=.02, t1=.05, seed=520)
    k.set_source_rgba(*INK); ribbon(k, stem + [4, 0], 1.4, t0=.05, t1=.1, seed=521); ribbon(k, stem - [4, 0], 1.4, t0=.05, t1=.1, seed=522)
    cotyledon(k, sx, sy - 62, -2.62, 46, 490); cotyledon(k, sx + 3, sy - 62, -.5, 48, 491)
    leaf3(k, sx + 1, sy - 64, -1.57, 34 + 20*(1 - a), 523, young=True)
    k.pop_group_to_source(); k.paint_with_alpha(a)

def draw_bush(k, d):
    G = growth(d); w = wind(d)
    draw_seedling(k, d, 1 - min(1, G/.22))
    for c in SPEC:
        fr = min(1, max(0, (G - c['start'])/.48))
        if fr <= 0: continue
        full = c['pts']; n = len(full)
        m = max(3, int(round(fr*(n - 1))) + 1)
        pts = bend(full[:m], w, full[0])
        wid = np.linspace(16*(.45 + .55*G), 5 + 4*(1 - fr), m)*SCALE
        if m < 8:                                     # 막 돋은 순: 짧은 붉은 순
            k.set_source_rgba(*hexc('#9a4f46')); ribbon(k, pts, wid[0], wid[-1], t0=.02, t1=.5, seed=BSEED + c['i'])
            A, B, _ = tube(pts, wid, 1)
            k.set_source_rgba(*INK); ribbon(k, A, 1.6, t0=.05, t1=.4, seed=2); ribbon(k, B, 1.8, t0=.05, t1=.4, seed=3)
        else: branch(k, pts, wid, BSEED + 10 + c['i'], base='#9a4f46', shade='#6a3440', lit='#d58a72', grain='#6a3a3a', thorns=int(m*.35), thorn_col='#c9776a')
        for (j, size, young) in c['nodes']:
            if j + 1 >= m: continue
            g = min(1, (m - 1 - j)/9)
            p = pts[j]; dv = pts[j+1] - pts[j-1]; ang = math.atan2(dv[1], dv[0]) + (-.9 if j % 2 else .9)
            leaf3(k, p[0], p[1], ang + .35*w*g, size*(.25 + .75*g), BSEED + 100 + c['i']*40 + j, young=young or g < .6)
        tip = pts[-1]; dv = pts[-1] - pts[-3]
        leaf(k, tip[0], tip[1], math.atan2(dv[1], dv[0]), 50*SCALE*min(1, .4 + fr), BSEED + 77 + c['i'], young=True)

# ------------------------------------------------------------------ 새: 비 갠 하늘을 멀리 가로질러
FLAP = [.95, .45, .05, .45]
def draw_bird(k, d):
    if d < BIRD0: return
    u = (d - BIRD0)/(N - BIRD0)
    x = lerp(1180, 2250, u); y = 340 - 30*math.sin(u*math.pi*2.2)
    climbing = math.cos(u*math.pi*2.2) > -.3
    wp = FLAP[(d//2) % 4] if climbing else .7
    speed_lines(k, [(x - 220, y - 70, 110), (x - 240, y - 30, 130)], seed=55 + d)
    bird(k, x, y, .42, pose='fly', eye='open', wing_phase=wp, seed=5, rot=-math.cos(u*math.pi*2.2)*.1)

# ------------------------------------------------------------------ 비 (1컷)
RQ = np.random.default_rng(560)
RAIN = [(RQ.uniform(-100, W+300), RQ.uniform(0, 1300), RQ.uniform(40, 120), RQ.uniform(1, 2.6), RQ.uniform(.2, .5), RQ.uniform(55, 75)) for _ in range(900)]
def rain(f, s):
    rs, rc = new(1)
    for x, y0, L, lw, a, v in RAIN:
        y = (y0 + v*f) % 1300 - 150; x_ = x - (y + 150)*.28
        rc.set_source_rgba(.92, .94, .98, a*s); rc.set_line_width(lw); rc.move_to(x_, y); rc.line_to(x_ - L*.28, y + L); rc.stroke()
    return surf_rgba(rs)

# ------------------------------------------------------------------ 프레임 합성
G_ = {}
def frame(f):
    skyp, clp, cla, lap, laa, mott, hz, st, fp, fa = G_['layers']
    d = f - f % 2
    lm, sm = tod(f); nt, ss, sto = night(f), sunset(f), storm(f)
    # 하늘
    img = skyp*sm
    if ss > 0:
        glow = np.exp(-((YY - 760)/260)**2)[..., None]*ss
        img = img*(1 - glow*.5) + glow*.5*np.array([1.0, .62, .42], np.float32)
    if sto > 0:
        lum = (img @ np.array([.3, .59, .11], np.float32))[..., None]; img = img*(1 - .6*sto) + lum*.6*sto
    sky_vis = 1 - laa
    shift = int(-f*3.2) % W                          # 구름이 빠르게 흘러간다
    cp_, ca_ = np.roll(clp, shift, 1), np.roll(cla, shift, 1)
    astro = np.zeros((H, W), np.float32); col = np.zeros(3, np.float32)
    sp = sun_pos(f)
    if sp is not None:
        sun_l = np.exp(-(np.hypot(XX - sp[0], YY - sp[1])/38)**8) + .45*np.exp(-np.hypot(XX - sp[0], YY - sp[1])/150)
        a_ = (1 - nt)*(1 - sto)
        tint = np.array([1, .96, .85], np.float32) if ss < .3 else np.array([1, .7, .45], np.float32)
        img = 1 - (1 - img)*(1 - (sun_l*a_)[..., None]*tint*.95)
    mp = moon_pos(f)
    if mp is not None:
        rr = np.hypot(XX - mp[0], YY - mp[1])
        disc = np.clip(26 - rr, 0, 1.5)/1.5
        shade = np.clip((np.hypot(XX - mp[0] - 12, YY - mp[1] + 6) - 22)/3, 0, 1)    # 초승달 모양 그림자
        moon = disc*(.25 + .75*shade) + .25*np.exp(-rr/90)
        img = 1 - (1 - img)*(1 - (moon*nt)[..., None]*np.array([.95, .96, 1], np.float32))
    if nt > 0:
        tw = .75 + .25*np.sin(f*.7 + XX*.13 + YY*.07)
        img = 1 - (1 - img)*(1 - (st*tw*nt*(1 - laa[..., 0]))[..., None])
    cl_m = lm*(1 - .25*sto)
    img = img*(1 - ca_) + cp_*cl_m
    # 땅
    img = img*(1 - laa) + lap*lm
    img *= mott
    hzc = np.array(hexc('#eef0e4')[:3], np.float32)*lm
    img = img*(1 - hz) + hzc*hz
    # 덤불, 새
    cs, k = new(2); draw_bush(k, d); draw_bird(k, d)
    cp, ca = cel_down(cs)
    warm = (sp[0], sp[1], 1500, .08 + .1*ss, '#ffd8a0') if sp is not None else None
    img = img*(1 - ca) + over(np.zeros_like(img), cp, ca, warm=warm)*lm
    # 앞쪽 풀 (바람 따라)
    t = d/FPS; wv = np.clip((H - YY)/520, 0, 1)**1.5
    amp = 9 + 40*sto
    dx = (amp*np.sin(2*math.pi*t*(.45 + .8*sto) + YY*.003) + 3*np.sin(2*math.pi*t*1.2 + XX*.01) + 30*sto)*wv
    g1, g2 = warp(fp, dx, 0), warp(fa, dx, 0)
    img = img*(1 - g2) + g1*lm
    if sto > 0:
        rp, ra = rain(f, sto); img = img*(1 - ra) + rp*lm
    z = 1 + .04*ease(f/(N - 1))
    M = np.float32([[z, 0, (1 - z)*1000], [0, z, (1 - z)*720]])
    img = cv2.warpAffine(np.clip(img, 0, 1.2), M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = finish(img, seed=77 + d)
    cv2.imwrite(os.path.join(FR, f'{f:04d}.png'), out[..., ::-1])
    return f

# ------------------------------------------------------------------ 소리: 자연의 소리만
SR = 48000
def render_audio(fn):
    n = int(SR*N/FPS); t = np.arange(n)/SR; out = np.zeros(n)
    rng = np.random.default_rng(19)
    def lp(x, k_): return np.convolve(x, np.ones(k_)/k_, 'same')
    def place(sig, t0, gain):
        i = int(t0*SR); j = min(n, i + len(sig)); out[i:j] += sig[:j-i]*gain
    def tap(L_s, decay, smooth):
        L = int(L_s*SR); x = lp(rng.standard_normal(L), smooth)*np.exp(-np.arange(L)/(SR*decay)); return x/np.abs(x).max()
    def chirp(f0, f1, dur):
        tt = np.arange(int(dur*SR))/SR; fr = np.linspace(f0, f1, len(tt)) + 100*np.sin(2*math.pi*36*tt)
        return np.sin(2*math.pi*np.cumsum(fr)/SR)*np.minimum(1, tt/.006)*np.linspace(1, 0, len(tt))**1.5
    fr_ = np.arange(n)*FPS/SR
    env = lambda fn_: np.interp(fr_, np.arange(N + 1), [fn_(i) for i in range(N + 1)])
    nt, sto = env(night), env(storm)
    wn = rng.standard_normal(n)
    br = np.cumsum(wn); br -= np.convolve(br, np.ones(4800)/4800, 'same'); br /= np.abs(br).max()
    gust = 1 + .6*np.sin(2*math.pi*t*.6)
    out += br*(.06 + .22*sto*gust)                                                 # 바람 (소나기 때 거세게)
    hiss = lp(wn, 10) - lp(wn, 120); out += hiss*.12*sto + lp(wn, 200)*.6*sto      # 부드러운 빗소리 (컷 3과 같은 결)
    rs = rng.standard_normal(n)*(rng.uniform(size=n) < .03); rs = lp(rs, 20)
    out += rs/np.abs(rs).max()*(.03 + .12*sto*gust)                                # 잎 사각거림
    cr_ = np.zeros(n)                                                              # 밤: 풀벌레
    for i in range(0, n, int(.42*SR)):
        L = int(.16*SR); tt = np.arange(L)/SR
        s_ = np.sin(2*math.pi*4400*tt)*(np.sin(2*math.pi*38*tt) > 0)*np.sin(np.pi*tt/tt[-1])
        j = min(n, i + L); cr_[i:j] += s_[:j-i]
    out += cr_*nt*.025
    for t0, f0, f1, g in [(.4, 3200, 4100, .025), (.55, 3600, 3000, .02), (4.3, 3300, 4300, .03), (4.45, 3700, 3100, .025)]:
        place(chirp(f0, f1, .07), t0, g)                                           # 낮·아침 새소리 (멀리)
    for d in range(BIRD0, N, 2):                                                   # 그 새의 날갯짓 + 짹
        u = (d - BIRD0)/(N - BIRD0)
        if math.cos(u*math.pi*2.2) > -.3 and (d//2) % 4 == 0:
            L = int(.05*SR); fl = lp(rng.standard_normal(L), 9)*np.hanning(L); place(fl, d/FPS, .12)
    place(chirp(3000, 4200, .09), (BIRD0 + 8)/FPS, .06); place(chirp(3500, 4400, .07), (BIRD0 + 11)/FPS, .05)
    out[:int(.15*SR)] *= np.linspace(0, 1, int(.15*SR)); out[-int(.25*SR):] *= np.linspace(1, .5, int(.25*SR))
    out = np.tanh(out*1.2)*.8
    st = np.stack([out, out], 1)
    with wave.open(fn, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((st*32767).astype(np.int16).tobytes())

if __name__ == '__main__':
    os.makedirs(FR, exist_ok=True)
    G_['layers'] = static_layers()
    frames = [int(a) for a in sys.argv[1:]] or list(range(N))
    with Pool(4) as pool:
        for f in pool.imap_unordered(frame, frames):
            if f % 24 == 0: print('frame', f, flush=True)
    if len(frames) < N: raise SystemExit
    render_audio(os.path.join(OUT, 'cut5.wav'))
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(FPS), '-i', os.path.join(FR, '%04d.png'), '-i', os.path.join(OUT, 'cut5.wav'),
                    '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart',
                    os.path.join(OUT, 'cut5.mp4')], check=True)
    shutil.rmtree(FR)
    print('video/cut5.mp4 ok')
