"""산딸기 - 컷 7 "열매" 영상 (8초, 24fps, 소리 포함).
산들바람에 하얀 꽃잎이 한 장씩 떨어져 흩날리고, 그 자리에 작은 초록 열매가 맺힌다.
열매는 노랑, 주황을 거쳐 새빨갛게 익어 가고(오른쪽부터 차례로), 다 익은 열매에 햇빛이 반짝인다.
초여름 오후의 따뜻한 빛. 가지·열매·꽃잎은 2컷, 반짝임·빛·카메라는 1컷. 소리는 자연의 소리만.
사용법: python3 video_cut7.py  ->  video/cut7.mp4"""
import os, sys, math, wave, subprocess, shutil
from multiprocessing import Pool
import numpy as np, cv2
from lib import *
from cuts import warm_blur_bg, petal
from video_cut2 import ease, lerp, keyed

FPS, N = 24, 192
OUT = 'video'; FR = os.path.join(OUT, 'frames7')
CANE = cr([(-60, 250), (420, 320), (900, 450), (1350, 610), (1800, 820), (2120, 960)], n=20)
BERRIES = [(.13, 48), (.29, 56), (.45, 62), (.61, 70), (.79, 78)]
GUST0, GUST1 = 6, 60                    # 꽃잎을 날리는 바람
GROW0 = 34                              # 초록 열매가 맺혀 커지기 시작
RIPE0, RIPE_LEN, RIPE_STEP = 72, 72, 11 # 익기 시작, 한 알이 익는 시간, 알마다 늦어지는 간격

def gust(d):
    return keyed(d, [(GUST0, 0), (GUST0 + 10, 1), (GUST1 - 16, .8), (GUST1, 0)]) if GUST0 <= d <= GUST1 else 0.0

def sway(d):
    t = d/FPS
    return 1.0*math.sin(2*math.pi*t*.4) + 7*gust(d)*math.sin(2*math.pi*t*1.3)

# ------------------------------------------------------------------ 가지와 열매의 연기
def berry_setup():
    q = np.random.default_rng(725); out = []
    for i, (t, rad) in enumerate(BERRIES):
        j = int(t*(len(CANE)-1)); L = 70 + rad*.4; sw = q.uniform(-10, 18)
        out.append(dict(j=j, L=L, sw=sw, rad=rad, i=i))
    return out
BS = berry_setup()

def ripe(i, d):
    return min(1, max(0, (d - RIPE0 - (4 - i)*RIPE_STEP)/RIPE_LEN))

def grow(i, d):
    return ease(min(1, max(0, (d - GROW0 - (4 - i)*3)/40)))

def cane_at(d):
    s_ = sway(d); u = np.linspace(0, 1, len(CANE))
    return CANE + np.stack([u*s_*.4, u**1.5*s_*1.6], 1)

def petal_spec():
    """꽃 다섯 송이 x 꽃잎 다섯 장: 떨어지는 시각, 날아가는 방향."""
    q = np.random.default_rng(770); out = []
    for b in range(5):
        a0 = q.uniform(0, 1.2)
        for i in range(5):
            out.append(dict(b=b, i=i, a=a0 + i*2*math.pi/5 + q.normal(0, .1), t=GUST0 + 6 + (4 - b)*4 + i*5 + q.uniform(0, 6),
                            vx=q.uniform(7, 12), vy=q.uniform(-4, 1), spin=q.uniform(-.25, .25), ph=q.uniform(0, 6), seed=780 + b*10 + i))
    return out
PETALS = petal_spec()

DRIFT = [dict(x=q[0], y=q[1], s=q[2], a=q[3], seed=860 + k_, ph=q[4]) for k_, q in enumerate(np.random.default_rng(850).uniform([-300, -200, 44, 0, 0], [1600, 700, 62, 6.3, 6.3], (12, 5)))]

def stem_and_center(b, cane, d):
    B = BS[b]; p = cane[B['j']]
    pend = sway(d)*.006 + .05*gust(d)*math.sin(d*.9 + b)          # 열매 꼭지는 진자처럼 흔들
    top = p + np.array([B['sw'] + math.sin(pend)*B['L'], B['L']*math.cos(pend)])
    c = top + np.array([0, B['rad']])
    return p, top, c, pend

def draw_branch(k, d):
    cane = cane_at(d); u_ = sway(d)
    for (x, y, a, s_, sd) in [(560, 370, -.95, 280, 710), (1180, 560, -2.4, 200, 712), (1560, 700, .45, 250, 711)]:
        j = int(np.argmin(np.hypot(CANE[:, 0] - x, CANE[:, 1] - y))); off = cane[j] - CANE[j]
        leaf3(k, x + off[0], y + off[1], a + .02*u_ + .08*gust(d)*math.sin(d*.7 + sd), s_, sd)
    branch(k, cane, np.linspace(30, 18, len(cane)), 720, base='#9a4f46', shade='#6a3440', lit='#d58a72', grain='#6a3a3a', thorns=26, thorn_col='#c9776a')
    glints = []
    for b, B in enumerate(BS):
        p, top, c, pend = stem_and_center(b, cane, d)
        stem = cr([p, p + (top - p)*.45 + np.array([14, 0]), top], n=10)
        k.set_source_rgba(*hexc('#7f9e55')); ribbon(k, stem, 8, 5, t0=0, t1=0, seed=730 + b)
        k.set_source_rgba(*INK); ribbon(k, stem + np.array([3.5, 0]), 1.5, t0=.05, t1=.2, seed=735 + b)
        g = grow(b, d); r_ = ripe(b, d)
        attached = [P for P in PETALS if P['b'] == b and d < P['t']]
        if attached or g < .2:                        # 아직 꽃: 꽃받침 + 붙어 있는 꽃잎 + 꽃술
            fs = B['rad']*.95
            for i in range(5):
                a = i*2*math.pi/5 + math.pi/5
                sp = rot(cr([(0, -fs*.1), (fs*.6, -fs*.08), (fs*.8, 0), (fs*.6, fs*.08), (0, fs*.1)], n=5, closed=True), a, c[0], c[1] - B['rad']*.6)
                k.set_source_rgba(*hexc('#7f9e55')); path(k, sp); k.fill(); k.set_source_rgba(*INK); ribbon(k, sp, 1.0, t0=.05, t1=.05, seed=800 + b*5 + i)
            for P in attached:
                petal(k, c[0], c[1] - B['rad']*.6, fs*1.05, P['a'] + pend, P['seed'], tilt=.85)
        if g > 0:                                     # 초록 열매가 맺혀 부풀고, 익어 간다
            rad = B['rad']*(.32 + .68*g)
            berry(k, c[0], top[1] + rad, rad, r_*.999 if r_ > 0 else 0, 740 + b, ang=-B['sw']*.004 - pend*.6)
            if r_ > .85: glints.append((c[0] - rad*.4, top[1] + rad*.55, rad, (r_ - .85)/.15))
        if attached and g < .5:                       # 꽃술
            cx, cy = c[0], c[1] - B['rad']*.6
            k.set_source_rgba(*hexc('#c9c46a')); k.arc(cx, cy, B['rad']*.22, 0, 2*math.pi); k.fill()
            q = np.random.default_rng(810 + b)
            for i in range(16):
                a = i*2*math.pi/16; rr = B['rad']*q.uniform(.2, .32)
                k.set_source_rgba(*hexc(q.choice(['#f3d97a', '#e8c35a']))); k.arc(cx + rr*math.cos(a), cy + rr*math.sin(a), 2.4, 0, 2*math.pi); k.fill()
    return cane, glints

def draw_petals(k, d):
    cane = cane_at(d)
    for P in PETALS:                                  # 떨어진 꽃잎: 바람 따라 팔랑팔랑
        if d < P['t']: continue
        B = BS[P['b']]; p, top, c, pend = stem_and_center(P['b'], cane, int(P['t']))
        t = d - P['t']; base = np.array([c[0], c[1] - B['rad']*.6])
        x = base[0] + math.cos(P['a'])*B['rad']*.5 + P['vx']*t*(.4 + .6*min(1, gust(d) + .3)) + 20*math.sin(t*.25 + P['ph'])
        y = base[1] + math.sin(P['a'])*B['rad']*.5 + P['vy']*t + .09*t*t + 10*math.cos(t*.3 + P['ph'])
        if x > W + 120 or y > H + 120: continue
        petal(k, x, y, B['rad']*.95, P['a'] + P['spin']*t, P['seed'], tilt=.25 + .75*abs(math.cos(t*.22 + P['ph'])))
    for D in DRIFT:                                   # 위쪽 꽃에서 날려 온 꽃잎들
        t = d
        x = D['x'] + 9*t + 30*math.sin(t*.08 + D['ph']); y = D['y'] + 2.6*t + 20*math.cos(t*.1 + D['ph'])
        if x > W + 120 or y > H + 120 or t > 130: continue
        petal(k, x, y, D['s'], D['a'] + .05*t, D['seed'], tilt=.3 + .7*abs(math.cos(t*.15 + D['ph'])))

# ------------------------------------------------------------------ 합성
def static_layers():
    img = warm_blur_bg(700, [(0, '#9cbfd6'), (.4, '#efe3bf'), (1, '#e9c58f')])
    img = bokeh_discs(img, 90, 701, rmin=16, rmax=54, amt=(.1, .26), region=(800, 0, W, 700), bias=(W*.85, 120, 700))
    img = bokeh_discs(img, 30, 702, col='#fff2cc', rmin=8, rmax=22, amt=(.12, .3), region=(0, 300, W, H))
    fs, f = new(1)
    leaf3(f, 120, 1250, -1.1, 520, 790); leaf(f, 2120, 1260, -2.3, 360, 791)
    fp, fa = surf_rgba(fs)
    n_ = 26*2+9; ker = np.zeros((n_, n_), np.float32); cv2.circle(ker, (n_//2, n_//2), 26, 1, -1, cv2.LINE_AA); ker /= ker.sum()
    fp = cv2.filter2D(fp, -1, ker); fa = cv2.filter2D(fa[..., 0], -1, ker)[..., None]
    return img, fp, fa

G = {}
def frame(f):
    bg, fp, fa = G['layers']
    d = f - f % 2
    warmth = .35 + .65*ease(f/(N - 1))               # 오후의 빛이 점점 따뜻하고 깊어진다
    sh = int(round(-f*.25))                           # 배경은 아주 천천히 흘러 깊이감
    img = np.roll(bg, sh, 1)
    img = img*(1 + .08*warmth*np.array([.12, .02, -.12], np.float32))
    cs, k = new(2)
    cane, glints = draw_branch(k, d); draw_petals(k, d)
    cp, ca = cel_down(cs)
    img = over(img, cp, ca, warm=(W*.85, 120, 1800, .08 + .12*warmth, '#ffcc80'))
    fx = int(round(f*.6))
    img = img*(1 - .95*np.roll(fa, fx, 1)) + .95*np.roll(fp, fx, 1)
    if glints:                                        # 익은 열매에 햇빛이 반짝
        sl = np.zeros((H, W), np.float32)
        for i, (x, y, rr, a) in enumerate(glints):
            tw = a*(.55 + .45*math.sin(f*.45 + i*1.9))
            for an, ln in ((0, 2.2), (math.pi/2, 2.2), (math.pi/4, 1.0), (-math.pi/4, 1.0)):
                dx, dy = math.cos(an)*rr*.55*ln*tw, math.sin(an)*rr*.55*ln*tw
                cv2.line(sl, (int(x - dx), int(y - dy)), (int(x + dx), int(y + dy)), float(tw), 2, cv2.LINE_AA)
            cv2.circle(sl, (int(x), int(y)), max(1, int(rr*.12*tw)), float(tw), -1, cv2.LINE_AA)
        sl = sl + cv2.GaussianBlur(sl, (0, 0), 5)*1.2
        img = 1 - (1 - img)*(1 - np.clip(sl, 0, 1)[..., None]*np.array([1, .97, .85], np.float32))
    z = 1 + .05*ease(f/(N - 1))
    M = np.float32([[z, 0, (1 - z)*1250], [0, z, (1 - z)*700]])
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = finish(img, vig=.16, hal_tint=(1, .92, .78), seed=77 + d)
    cv2.imwrite(os.path.join(FR, f'{f:04d}.png'), out[..., ::-1])
    return f

# ------------------------------------------------------------------ 소리: 자연의 소리만
SR = 48000
def render_audio(fn):
    n = int(SR*N/FPS); t = np.arange(n)/SR; out = np.zeros(n)
    rng = np.random.default_rng(29)
    def lp(x, k_): return np.convolve(x, np.ones(k_)/k_, 'same')
    def place(sig, t0, gain):
        i = int(t0*SR); j = min(n, i + len(sig)); out[i:j] += sig[:j-i]*gain
    def chirp(f0, f1, dur):
        tt = np.arange(int(dur*SR))/SR; fr = np.linspace(f0, f1, len(tt)) + 100*np.sin(2*math.pi*36*tt)
        return np.sin(2*math.pi*np.cumsum(fr)/SR)*np.minimum(1, tt/.006)*np.linspace(1, 0, len(tt))**1.5
    fr_ = np.arange(n)*FPS/SR
    gs = np.interp(fr_, np.arange(N + 1), [gust(i) for i in range(N + 1)])
    wn = rng.standard_normal(n)
    br = np.cumsum(wn); br -= np.convolve(br, np.ones(4800)/4800, 'same'); br /= np.abs(br).max()
    out += br*(.05 + .06*gs)                                                     # 산들바람 (꽃잎 날릴 때 조금 세게)
    rs = rng.standard_normal(n)*(rng.uniform(size=n) < .02); rs = lp(rs, 20); out += rs/np.abs(rs).max()*(.02 + .03*gs)   # 잎 사각
    for t0, f0, f1, g in [(.5, 3200, 4100, .02), (.65, 3600, 3000, .018), (3.1, 3300, 4300, .025), (5.2, 3100, 4000, .02), (5.35, 3500, 2900, .018), (7.0, 3300, 4200, .02)]:
        place(chirp(f0, f1, .07), t0, g)                                         # 먼 새소리
    L = n; tt = np.arange(L)/SR; ph = 2*math.pi*np.cumsum(240 + 10*np.sin(2*math.pi*2.3*tt))/SR
    bz = lp((ph/(2*math.pi)) % 1*2 - 1, 6)*(.5 + .5*np.sin(2*math.pi*.21*tt + 1))**2
    out += bz*.006                                                               # 아주 멀리 벌 소리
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
    render_audio(os.path.join(OUT, 'cut7.wav'))
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(FPS), '-i', os.path.join(FR, '%04d.png'), '-i', os.path.join(OUT, 'cut7.wav'),
                    '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart',
                    os.path.join(OUT, 'cut7.mp4')], check=True)
    shutil.rmtree(FR)
    print('video/cut7.mp4 ok')
