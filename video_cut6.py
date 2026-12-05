"""산딸기 - 컷 6 "꽃" 영상 (8초, 24fps, 소리 포함). 클라이맥스.
덤불 곳곳에 작은 봉오리가 맺히고, 한 박자 멈춘 뒤 하얀 꽃이 가운데서부터 연달아 피어난다.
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

FPS, N = 24, 192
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
    return bg, fp, fa, shaft

PQ = np.random.default_rng(650)
POLLEN = [(PQ.uniform(400, 1700), PQ.uniform(200, 1000), PQ.uniform(1, 3.2), PQ.uniform(0, 6.3), PQ.uniform(.3, 1)) for _ in range(220)]
G = {}
def frame(f):
    bg, fp, fa, shaft = G['layers']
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
    z = 1 + .06*ease(f/(N - 1))
    M = np.float32([[z, 0, (1 - z)*1000], [0, z, (1 - z)*640]])
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = finish(img, hal_tint=(1, .93, .78), seed=77 + d)
    cv2.imwrite(os.path.join(FR, f'{f:04d}.png'), out[..., ::-1])
    return f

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
    hush = np.interp(fr_, [0, PAUSE0 - 4, PAUSE0 + 4, BLOOM0 - 2, BLOOM0 + 10, N], [1, 1, .35, .35, 1, 1])   # 한 박자 멈춤: 숨죽인 듯 조용히
    wn = rng.standard_normal(n)
    br = np.cumsum(wn); br -= np.convolve(br, np.ones(4800)/4800, 'same'); br /= np.abs(br).max()
    out += br*.06*hush
    rs = rng.standard_normal(n)*(rng.uniform(size=n) < .02); rs = lp(rs, 20); out += rs/np.abs(rs).max()*.025*hush
    for t0, f0, f1, g in [(.3, 3200, 4100, .025), (.45, 3600, 3000, .02), (3.4, 3300, 4300, .03), (3.55, 3700, 3100, .025), (5.9, 3100, 4000, .025)]:
        place(chirp(f0, f1, .07), t0, g)
    fs = sorted(F['open_t'] for c in SPEC for (_, _, _, fl) in c['nodes'] for F in fl)
    for ot in fs:                                     # 꽃잎이 펼쳐지는 아주 작은 사락
        L = int(.08*SR); s_ = lp(rng.standard_normal(L)*(rng.uniform(size=L) < .2), 6)*np.sin(np.linspace(0, math.pi, L))
        place(s_/np.abs(s_).max(), ot/FPS, .008)
    for which, f0, base in ((1, BEE1, 230), (2, BEE2, 260)):   # 벌 붕붕: 가까워질수록 크게
        i0 = int(f0/FPS*SR); L = n - i0; tt = np.arange(L)/SR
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
