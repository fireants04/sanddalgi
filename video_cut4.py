"""산딸기 - 컷 4 "싹" 영상 (7초, 24fps, 소리 포함).
비 갠 새벽. 컷 3의 갈고리 싹이 천천히 고개를 들고, 씨껍질 모자가 톡 떨어진다.
아침 햇살이 처음 닿는 순간 떡잎 두 장이 활짝 펼쳐지고, 가운데서 톱니 첫 잎이 돋는다.
싹은 2컷(두 프레임마다 새 그림), 빛·카메라·반짝임은 1컷. 소리는 자연의 소리만.
사용법: python3 video_cut4.py  ->  video/cut4.mp4"""
import os, sys, math, wave, subprocess, shutil
from multiprocessing import Pool
import numpy as np, cv2
from lib import *
from cuts import fg_grass, cotyledon
from video_cut2 import ease, lerp, keyed

FPS, N = 24, 168
OUT = 'video'; FR = os.path.join(OUT, 'frames4')
BX, BY = 1010, 860                  # 줄기 밑동
STRAIGHT_F, CAP_F = 18, 52          # 고개 들기 시작, 모자가 벗겨지는 순간
OPEN_F, LEAF_F = 64, 104            # 떡잎 펼침, 첫 잎 돋음
SUN_F = 56                          # 햇살이 들기 시작

# ------------------------------------------------------------------ 움직이지 않는 부분
def static_layers():
    s, c = new(1)
    sky(c, [(0,'#8fb4d6'), (.5,'#c6dbe2'), (1,'#f6eccf')], y_end=560, glow=(W*.95, 40, '#fff1c8', .9, 1100), seed=401)
    cloud(c, 420, 400, 420, 110, 403); cloud(c, 1650, 430, 360, 90, 405)
    yi = hill(c, 600, 40, 431, '#b4c088', '#94a36c', ['#b6c184', '#a7b578', '#c7c48c'], n=500)
    trees(c, yi, 10, 433, smin=30, smax=70)
    c.set_source_rgb(*hexc('#9aa96e')[:3]); c.rectangle(0, 640, W, 400); c.fill()
    meadow(c, 640, 900, 1300, ['#b7b27a', '#c9bf86', '#a6b46f', '#c4d084', '#98a666'], 60, 160, 5, 10, 441)
    img = post_bg(s, 9.0, 600, '#fbf1d8', .3, 110)
    bok = bokeh_discs(np.zeros_like(img), 50, 402, rmin=14, rmax=40, amt=(.08, .2), region=(1100, 0, W, 700), bias=(W*.95, 40, 800))
    cs, k = new(2)
    xs = np.linspace(-20, W+20, 60)
    top = 900 - 70*np.exp(-((xs-1010)/300)**2) + fbm(1, 60, [5, 2], 450)[0]*8
    tp = cr(list(zip(xs, top)), n=6); soil = np.concatenate([tp, [[W+20, H+10], [-20, H+10]]])
    g = cairo.LinearGradient(0, 820, 0, H); g.add_color_stop_rgb(0, *hexc('#7d5f4b')[:3]); g.add_color_stop_rgb(1, *hexc('#5f4639')[:3])   # 비에 젖어 조금 어두운 흙
    k.set_source(g); path(k, soil); k.fill()
    k.save(); path(k, soil); k.clip()
    k.set_source_rgba(*hexc('#a3805f')); ribbon(k, tp + np.array([0, 6]), 8, t0=0, t1=0, seed=453)
    q = np.random.default_rng(454)
    strokes(k, q, lambda r: (x := r.uniform(0, W), r.uniform(np.interp(x, xs, top) + 10, H)), 700,
            lambda x, y, r: jit(hexc(r.choice(['#8a6a53', '#705443', '#977660', '#634a3c'])), .02, r), 16, 70, 5, 14, ang=0, angj=.25, alpha=(.35, .7))
    k.restore()
    q = np.random.default_rng(451)
    for i in range(170):
        x = q.uniform(0, W); y0 = np.interp(x, xs, top); y = y0 + q.uniform(6, 300)
        rr = q.uniform(3, 9) + (y - 880)*.045
        pts = [(x + rr*q.uniform(.7, 1.3)*math.cos(a_), y + rr*.72*math.sin(a_)) for a_ in np.linspace(0, 2*math.pi, 7)[:-1]]
        sp = cel_shape(k, pts, q.choice(['#8a6b54', '#6f5442', '#9b7a5f', '#80634e']), '#4e3a33', off=(rr*.3, -rr*.3), rim='#c09a74' if q.uniform() < .5 else None, rim_off=(-rr*.15, rr*.2), n=6)
        if rr > 7: ink_closed(k, sp, 1.3, 460+i, 1)
    k.set_source_rgba(*INK); ribbon(k, tp, 2.6, t0=0, t1=0, seed=452)
    for j, (dx, dy, rr, a_) in enumerate([(-80, -4, 34, .2), (70, -2, 30, -.3), (-140, 14, 22, .5), (130, 12, 24, -.4), (-30, 18, 18, 0), (20, 24, 16, .3)]):
        cx = 1010 + dx; cy = np.interp(cx, xs, top) + dy
        pts = rot(np.array([(rr*q.uniform(.8, 1.2)*math.cos(t), rr*.6*q.uniform(.8, 1.2)*math.sin(t)) for t in np.linspace(0, 2*math.pi, 8)[:-1]]), a_, cx, cy)
        sp = cel_shape(k, pts, '#8e6e56', '#57402f', off=(rr*.25, -rr*.35), rim='#c7a27c', rim_off=(-rr*.1, rr*.25), n=6)
        ink_closed(k, sp, 2.0, 490+j, 1)
    shell_piece(k, 1240, 880, -.7, 471)               # 먼저 떨어져 있던 씨껍질 아래쪽 조각
    cp, ca = cel_down(cs)
    soil_p, soil_a = cp, ca
    fp, fa = surf_rgba(fg_grass(cols=('#7f9a55', '#93aa62', '#6d8a4a'), left=(-60, 300, 10), right=(1820, 2120, 8), seed=905, hmin=300, hmax=600))
    n_ = 22*2+9; ker = np.zeros((n_, n_), np.float32); cv2.circle(ker, (n_//2, n_//2), 22, 1, -1, cv2.LINE_AA); ker /= ker.sum()
    fp = cv2.filter2D(fp, -1, ker); fa = cv2.filter2D(fa[..., 0], -1, ker)[..., None]
    shaft = np.zeros((H, W), np.float32)
    cv2.fillPoly(shaft, [np.array([[W*.78, -10], [W*1.04, -10], [1260, 820], [880, 820]], np.int32)], 1.0)
    shaft = (cv2.GaussianBlur(shaft, (0, 0), 50)*np.clip(1 - YY/1050, 0, 1))[..., None]
    return img, bok, soil_p, soil_a, fp, fa, shaft

def shell_piece(k, x, y, a_, seed, s=2.2):
    k.save(); k.translate(x, y); k.rotate(a_); k.scale(s, s)
    sh = cr([(-16, 0), (-10, -10), (8, -11), (16, -2), (4, 2)], n=5, closed=True)
    cel_shape(k, None, '#e2b45c', '#b98339', off=(3, -3), rim='#fbe3a2', rim_off=(-1.5, 2), sp=sh); ink_closed(k, sh, .9, seed, 1); k.restore()

# ------------------------------------------------------------------ 싹의 연기 (2컷)
def plant(d):
    hook = keyed(d, [(0, 1), (STRAIGHT_F, 1), (STRAIGHT_F + 8, .9), (46, -.1), (54, .05), (60, 0)])
    Ls = keyed(d, [(0, 250), (STRAIGHT_F, 255), (56, 410), (110, 440), (N, 448)])
    op = 0.0 if d < OPEN_F else keyed(d, [(OPEN_F, 0), (OPEN_F + 6, .15), (OPEN_F + 24, 1.08), (OPEN_F + 32, .96), (OPEN_F + 40, 1)])
    lf = 0.0 if d < LEAF_F else ease(min(1, (d - LEAF_F)/44))
    return hook, Ls, op, lf

def stem_pts(d, hook, Ls):
    n = 40; s = np.linspace(0, 1, n)
    sway = .035*math.sin(2*math.pi*d/FPS*.45) + .02*math.sin(2*math.pi*d/FPS*1.1 + 1)
    th = -math.pi/2 + .09*np.sin(s*math.pi*1.4 + .5) - .06*s - hook*2.7*np.clip((s - .55)/.45, 0, 1)**1.6 + sway*s**2
    ds = Ls/(n - 1)
    x = BX + np.concatenate([[0], np.cumsum(np.cos(th[:-1])*ds)]); y = BY + np.concatenate([[0], np.cumsum(np.sin(th[:-1])*ds)])
    return np.stack([x, y], 1), th[-1]

def closed_len(d):
    return 78 + 30*min(1, d/60)

def draw_plant(k, d):
    hook, Ls, op, lf = plant(d)
    stem, th = stem_pts(d, hook, Ls)
    grow = min(1, Ls/440)
    wids = np.linspace(22 + 12*grow, 16 + 8*grow, len(stem))
    A, B, _ = tube(stem, wids, 480)
    poly = np.concatenate([A, B[::-1]])
    ty = stem[-1, 1]
    g = cairo.LinearGradient(0, BY, 0, min(ty, BY - 120))
    g.add_color_stop_rgb(0, *hexc('#b07a6a')[:3]); g.add_color_stop_rgb(.35, *hexc('#a9c271')[:3]); g.add_color_stop_rgb(1, *hexc('#b8d67e')[:3])
    k.set_source(g); path(k, poly); k.fill()
    k.save(); path(k, poly); k.clip()
    k.set_source_rgba(*hexc('#6f9450', .9)); path(k, np.concatenate([stem + (B-stem)*.1, B[::-1]])); k.fill()
    k.set_source_rgba(*hexc('#eef6c8', .9)); ribbon(k, A + (stem - A)*.3, 4, t0=.1, t1=.2, seed=483)
    q = np.random.default_rng(484)
    for i in range(14):
        j = int(q.integers(2, len(stem)-2)); side = A if q.uniform() < .5 else B; p0 = side[j]
        k.set_source_rgba(*hexc('#e8f2c6', .8)); ribbon(k, np.array([p0, p0 + (side[j]-stem[j])*.35 + q.normal(0, 2, 2)]), 1.2, t0=.1, t1=.6, seed=485+i)
    k.restore()
    k.set_source_rgba(*INK); ribbon(k, A, 2.8, t0=.02, t1=.02, seed=481); ribbon(k, B, 3.2, t0=.02, t1=.02, seed=482)
    tx, ty = stem[-1]
    # 떡잎: 처음엔 맞붙어 줄기 끝 방향으로 접혀 있다가 좌우로 활짝
    up = th + math.pi/2                               # 줄기 끝이 곧추섰을 때 0
    L0 = closed_len(d)
    La = lerp(L0, 250, ease(min(1, op))); Lb = lerp(L0, 262, ease(min(1, op)))
    aa = th + lerp(-.1, -1.05, op); ab = th + lerp(.1, 1.07, op)
    cotyledon(k, tx - 6*math.cos(th + math.pi/2), ty, aa, La, 490)
    cotyledon(k, tx + 6*math.cos(th + math.pi/2), ty, ab, Lb, 491, cup=6*op)
    if d < CAP_F:                                     # 씨껍질 모자: 떡잎 끝을 덮고 있다
        cx, cy = tx + math.cos(th)*La*.92, ty + math.sin(th)*La*.92
        shell_piece(k, cx, cy, th + math.pi/2, 472, s=2.2)
    if lf > 0:                                        # 가운데서 톱니 첫 잎 두 장
        leaf(k, tx + 2, ty - 2, th + lerp(-.02, -.45, lf), 150*lf, 492, young=True)
        leaf(k, tx + 4, ty - 2, th + lerp(.02, .3, lf), 130*lf, 493, young=True)
    return stem, th, La, Lb, aa, ab, op

def cap_fall(k, d):
    """벗겨진 모자: 톡 튀어 올랐다가 빙글 돌며 떨어져 흙 위에 안착."""
    if d < CAP_F: return
    hook, Ls, _, _ = plant(CAP_F)
    stem, th = stem_pts(CAP_F, hook, Ls)
    x0, y0 = stem[-1, 0] + math.cos(th)*closed_len(CAP_F)*.92, stem[-1, 1] + math.sin(th)*closed_len(CAP_F)*.92
    LX, LY = 1176, 866
    t = (d - CAP_F)/16.0
    if t < 1:
        x = lerp(x0, LX, t); y = lerp(y0, LY, t) - 120*math.sin(math.pi*t)*(1 - t*.3)
        a = th + math.pi/2 + 7*t
    else:
        b = d - CAP_F - 16
        x, y = LX, LY - (10*abs(math.sin(math.pi*b/6)) if b < 6 else 0); a = th + math.pi/2 + 7 + (.2 if b < 6 else .3)
    shell_piece(k, x, y, a, 472, s=2.2)

DEW = [(.55, -.12, 13), (.8, .05, 8), (.35, .1, 7)]
def dew(k, d, tx, ty, La, Lb, aa, ab, op):
    if op < .6: return []
    out = []
    for i, (u, v, rr) in enumerate(DEW):
        L, a = (Lb, ab) if i != 1 else (La, aa)
        x = tx + math.cos(a)*L*u - math.sin(a)*L*v; y = ty + math.sin(a)*L*u + math.cos(a)*L*v
        al = min(1, (op - .6)/.3)
        k.set_source_rgba(*hexc('#e6f4ee')[:3], .8*al); k.arc(x, y, rr, 0, 2*math.pi); k.fill()
        k.set_source_rgba(*hexc('#9fc46e')[:3], .7*al); k.arc(x+rr*.15, y+rr*.2, rr*.6, 0, 2*math.pi); k.fill()
        k.set_source_rgba(1, 1, 1, al); k.arc(x-rr*.35, y-rr*.4, rr*.3, 0, 2*math.pi); k.fill()
        k.set_source_rgba(*INK[:3], .75*al); k.set_line_width(1.6); k.arc(x, y, rr, 0, 2*math.pi); k.stroke()
        out.append((x - rr*.35, y - rr*.4, rr))
    return out

def drip(k, d, stem, th, La, Lb, aa, ab):
    """떡잎이 펼쳐질 때 남아 있던 빗물 한 방울이 끝에서 또르르 떨어진다."""
    t0 = OPEN_F + 22
    if not t0 <= d < t0 + 14: return
    tx, ty = stem[-1]
    x0, y0 = tx + math.cos(ab)*Lb*.98, ty + math.sin(ab)*Lb*.98 + 8
    t = (d - t0)/14; y = y0 + (BY + 10 - y0)*t*t; st = 1 + 1.2*t
    if t > .95: return
    k.save(); k.translate(x0, y); k.scale(1/st**.5, st)
    k.set_source_rgba(*hexc('#d6ebf4')); k.arc(0, 0, 7, 0, 2*math.pi); k.fill()
    k.set_source_rgba(1, 1, 1, 1); k.arc(-2.5, -2.5, 2.2, 0, 2*math.pi); k.fill()
    k.set_source_rgba(*INK[:3], .7); k.set_line_width(1.3); k.arc(0, 0, 7, 0, 2*math.pi); k.stroke(); k.restore()

# ------------------------------------------------------------------ 빛
def sun(f):
    return ease(min(1, max(0, (f - SUN_F)/40)))

DAWN = np.array([.70, .76, .90], np.float32)
G = {}
def frame(f):
    bg, bok, sp_, sa_, fp, fa, shaft = G['layers']
    d = f - f % 2; L = sun(f)
    img = bg + bok*L
    img = over(img, sp_, sa_)
    cs, k = new(2)
    stem, th, La, Lb, aa, ab, op = draw_plant(k, d)
    cap_fall(k, d); drip(k, d, stem, th, La, Lb, aa, ab)
    glints = dew(k, d, stem[-1, 0], stem[-1, 1], La, Lb, aa, ab, op)
    cp, ca = cel_down(cs)
    img = over(img, cp, ca, warm=(W*.95, 40, 1700, .14*L, '#ffd890'))
    img = img*(1 - fa) + fp
    # 새벽빛(푸르고 어둑) -> 아침 햇살
    lum = (img @ np.array([.3, .59, .11], np.float32))[..., None]
    dawn = (img*.55 + lum*.45)*DAWN
    img = dawn*(1 - L) + img*L
    img = 1 - (1-img)*(1 - shaft*(.32*L)*np.array(hexc('#fff0c4')[:3], np.float32))
    if L > 0:
        q = np.random.default_rng(499); pts = []
        for i in range(45):
            x0, y0, s0 = q.uniform(900, 1700), q.uniform(60, 760), q.uniform(1, 2.6); ph = q.uniform(0, 6.3)
            pts.append((x0 + 14*math.sin(f*.05 + ph), y0 - f*.6 + 10*math.sin(f*.07 + ph), s0*L))
        img = glow_dots(img, pts, seed=499)
        if glints and L > .5:                        # 이슬 반짝
            sl = np.zeros((H, W), np.float32)
            for i, (x, y, rr) in enumerate(glints):
                tw = (.5 + .5*math.sin(f*.5 + i*2.1))*(L - .5)*2
                for a_ in (0, math.pi/2):
                    dx, dy = math.cos(a_)*rr*2.4*tw, math.sin(a_)*rr*2.4*tw
                    cv2.line(sl, (int(x - dx), int(y - dy)), (int(x + dx), int(y + dy)), float(tw), 2, cv2.LINE_AA)
            sl = sl + cv2.GaussianBlur(sl, (0, 0), 4)
            img = 1 - (1 - img)*(1 - np.clip(sl, 0, 1)[..., None])
    z = 1.04 + .1*ease(f/(N - 1))
    M = np.float32([[z, 0, (1 - z)*1020], [0, z, (1 - z)*640]])
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = finish(img, vc=(.5, .5), seed=77 + d)
    cv2.imwrite(os.path.join(FR, f'{f:04d}.png'), out[..., ::-1])
    return f

# ------------------------------------------------------------------ 소리: 자연의 소리만
SR = 48000
def render_audio(fn):
    n = int(SR*N/FPS); t = np.arange(n)/SR; out = np.zeros(n)
    rng = np.random.default_rng(17)
    def lp(x, k_): return np.convolve(x, np.ones(k_)/k_, 'same')
    def place(sig, t0, gain):
        i = int(t0*SR); j = min(n, i + len(sig)); out[i:j] += sig[:j-i]*gain
    def tap(L_s, decay, smooth):
        L = int(L_s*SR); x = lp(rng.standard_normal(L), smooth)*np.exp(-np.arange(L)/(SR*decay)); return x/np.abs(x).max()
    def chirp(f0, f1, dur):
        tt = np.arange(int(dur*SR))/SR; fr = np.linspace(f0, f1, len(tt)) + 100*np.sin(2*math.pi*36*tt)
        e = np.minimum(1, tt/.006)*np.linspace(1, 0, len(tt))**1.5
        return np.sin(2*math.pi*np.cumsum(fr)/SR)*e
    wn = rng.standard_normal(n)
    br = np.cumsum(wn); br -= np.convolve(br, np.ones(4800)/4800, 'same'); br /= np.abs(br).max()
    out += br*.07*(.8 + .2*np.sin(2*math.pi*t*.17))                         # 아침 바람 (아주 약하게)
    for i in range(12):                                                         # 비 갠 뒤 잎에서 떨어지는 물방울
        place(tap(.03, .005, 5), rng.uniform(0, N/FPS), rng.uniform(.03, .07))
    for d in range(STRAIGHT_F + 4, 52, 6):                                     # 고개 들 때 흙·줄기 사각
        place(tap(.05, .015, 3), d/FPS, .05)
    place(tap(.03, .004, 2), CAP_F/FPS, .14)                                    # 모자 톡
    place(tap(.03, .006, 4), (CAP_F + 16)/FPS, .1); place(tap(.02, .004, 4), (CAP_F + 19)/FPS, .05)   # 흙 위에 톡, 토
    L = int(.6*SR); rs = rng.standard_normal(L)*(rng.uniform(size=L) < .05); rs = lp(rs, 20)*np.sin(np.linspace(0, math.pi, L))
    place(rs/np.abs(rs).max(), (OPEN_F + 4)/FPS, .06)                          # 떡잎 펼쳐지는 사르륵
    place(tap(.04, .008, 6), (OPEN_F + 22 + 13)/FPS, .12)                      # 물방울 똑
    L = int(.5*SR); rs = rng.standard_normal(L)*(rng.uniform(size=L) < .04); rs = lp(rs, 20)*np.sin(np.linspace(0, math.pi, L))
    place(rs/np.abs(rs).max(), (LEAF_F + 6)/FPS, .04)                          # 첫 잎 사르륵
    for t0, f0, f1, g in [(2.6, 3300, 4200, .03), (2.75, 3600, 3000, .025), (4.4, 3100, 3900, .03), (5.6, 3400, 4300, .025), (5.72, 3700, 3100, .02)]:
        place(chirp(f0, f1, .07), t0, g)                                        # 멀리서 아침 새소리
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
    render_audio(os.path.join(OUT, 'cut4.wav'))
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(FPS), '-i', os.path.join(FR, '%04d.png'), '-i', os.path.join(OUT, 'cut4.wav'),
                    '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart',
                    os.path.join(OUT, 'cut4.mp4')], check=True)
    shutil.rmtree(FR)
    print('video/cut4.mp4 ok')
