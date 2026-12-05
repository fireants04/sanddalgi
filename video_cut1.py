"""산딸기 - 컷 1 "날아오다" 영상 (7초, 24fps, 소리 포함).
캐릭터·가지·풀은 2컷(두 프레임마다 새 그림), 카메라는 1컷으로 아주 천천히 다가간다.
사용법: python3 video_cut1.py  ->  video/cut1.mp4"""
import os, math, wave, subprocess, shutil
from multiprocessing import Pool
import numpy as np, cv2
from lib import *
from cuts import spring_bg, leafy, fg_grass, speed_lines
from video_cut2 import ease, lerp, keyed, warp, grass_at, meadow_at

FPS, N = 24, 168
OUT = 'video'; FR = os.path.join(OUT, 'frames1')

LX, LY = 1640, 698          # 착지 지점 (발이 닿는 곳)
FLY0, LAND_F, TOUCH_F = 24, 100, 108
PUFF_F, TILT_F = 132, 148

# ------------------------------------------------------------------ 움직이지 않는 부분
def static_layers():
    s, c = new(1)
    spring_bg(c, [(0,'#6f93c4'), (.4,'#a7bfd8'), (.75,'#f0dccb'), (1,'#f9dcb4')], (W*.86, 700, '#ffe2a8', .75, 1000), seed=100)
    bg = post_bg(s, 1.3, 770, '#f9e4c4', .22)
    cs, k = new(2)
    bp = cr([(W+60, 712), (1900, 702), (1720, 712), (1560, 704), (1420, 690)], n=16)
    ss = np.linspace(0, 1, len(bp))
    for i, tw in enumerate([[(1760, 708), (1700, 640), (1660, 600)], [(1600, 706), (1560, 760), (1520, 790)], [(1880, 702), (1860, 630), (1880, 580)]]):
        tp = cr(tw, n=14); branch(k, tp, 11*(1-np.linspace(0, 1, len(tp)))**.9 + 2.5, 30+i)
        leafy(k, tp, 40+i, step=5, smin=40, smax=62, start=.2, tip=4, per=2, density=.95)
    branch(k, bp, 34*(1-ss)**.8 + 6, 21)
    leafy(k, bp, 25, step=5, smin=48, smax=76, start=.1, tip=4, per=2, density=.95, avoid=[(1590, 1700, -1)])
    for (x, y, a) in [(1800, 690, -1.9), (1720, 700, -1.2)]: bud(k, x, y, a)
    bp_, ba = cel_down(cs)
    fp, fa = surf_rgba(fg_grass())
    ker = np.zeros((41, 41), np.float32); cv2.circle(ker, (20, 20), 16, 1, -1, cv2.LINE_AA); ker /= ker.sum()
    fp = cv2.filter2D(fp, -1, ker); fa = cv2.filter2D(fa[..., 0], -1, ker)[..., None]
    return bg, bp_, ba, fp, fa

# 가지 휨: 오른쪽(화면 밖)에 고정, 착지 지점에서 1
_s = np.clip((W + 60 - XX)/(W + 60 - 1420), 0, 1.3); _sb = (W + 60 - LX)/(W + 60 - 1420)
BEND = (_s**2*(3 - _s)/2)/(_sb**2*(3 - _sb)/2)

def branch_load(d):
    if d < TOUCH_F: return 0.0
    t = d - TOUCH_F
    return 4 + 18*math.exp(-t/9)*math.cos(2*math.pi*t/12)

def branch_at(d, bp_, ba):
    t = d/FPS
    dy = BEND*branch_load(d) + 2.2*np.sin(2*math.pi*t*.5 + XX*.004)*BEND
    fy = 1.8*np.sin(2*math.pi*t*1.3 + XX*.021 + YY*.033); fx = 1.4*np.sin(2*math.pi*t*1.1 + YY*.027 - XX*.013)
    if d >= TOUCH_F:
        a = 5*math.exp(-(d - TOUCH_F)/8)
        fy += a*np.sin(2*math.pi*t*3.1 + XX*.03); fx += a*np.cos(2*math.pi*t*2.7 + YY*.03)
    return warp(bp_, fx, dy + fy), warp(ba, fx, dy + fy)

# ------------------------------------------------------------------ 새의 연기
FLAP = [.95, .45, .05, .45]
def bird_state(d):
    """새 그림 하나에 필요한 값: 위치, 크기, 포즈."""
    if d < FLY0: return None
    if d < LAND_F:                    # 물결 비행: 파닥파닥 오르고, 날개 접고 미끄러짐
        u = (d - FLY0)/(LAND_F - FLY0)
        x = lerp(-240, 1500, 1 - (1 - u)**1.5)
        wave_ = math.sin(u*math.pi*3.2)
        y = lerp(360, 600, u) - 46*wave_
        climbing = math.cos(u*math.pi*3.2) > -.2
        wp = FLAP[(d//2) % 4] if climbing else .62
        slope = -math.cos(u*math.pi*3.2)*.12
        return dict(x=x, y=y, sc=lerp(1.0, .82, u), pose='fly', wing_phase=wp, rot=slope, sqx=1.0, sqy=1.0, eye='open', speed=u < .75)
    if d < TOUCH_F:                   # 착지 직전: 몸을 세우고 날개를 펼쳐 브레이크
        u = (d - LAND_F)/(TOUCH_F - LAND_F)
        x = lerp(1500, LX - 6, ease(u)); y = lerp(600, LY - 24, ease(u))
        return dict(x=x, y=y, sc=.8, pose='fly', wing_phase=[.95, .7, .95, .6][(d - LAND_F)//2 % 4], rot=-.32, sqx=.96, sqy=1.06, eye='open', tail_ang=-.25, speed=False)
    by = LY + branch_load(d)
    p = dict(x=LX, y=by, sc=.8, pose='perch', rot=0.0, sqx=1.0, sqy=1.0, eye='open', tail_ang=.35, speed=False)
    if d < 120:                       # 쿵! 눌렸다 튕기며 균형 잡기
        p['sqy'] = keyed(d, [(TOUCH_F, .82), (112, 1.07), (116, .96), (120, 1.0)])
        p['sqx'] = keyed(d, [(TOUCH_F, 1.12), (112, .95), (116, 1.03), (120, 1.0)])
        p['tail_ang'] = keyed(d, [(TOUCH_F, .9), (112, .1), (116, .55), (120, .35)])
        p['rot'] = keyed(d, [(TOUCH_F, .08), (112, -.05), (118, 0)])
        p['eye'] = 'happy' if d < 112 else 'open'
    elif d < PUFF_F:
        pass
    elif d < TILT_F:                  # 깃털을 한껏 부풀렸다 가라앉힘
        a = keyed(d, [(PUFF_F, 0), (PUFF_F + 4, 1), (PUFF_F + 10, 1), (TILT_F - 2, 0)])
        p.update(sqx=1 + .1*a, sqy=1 + .06*a, eye='happy' if a > .5 else 'open', fluff=a)
    else:                             # 고개를 갸웃, 중간에 깜빡
        p['rot'] = keyed(d, [(TILT_F, 0), (TILT_F + 6, -.1), (N, -.09)])
        if 156 <= d < 160: p['eye'] = 'happy'
    return p

def draw_frame(k, d):
    p = bird_state(d)
    if p is None: return
    p = dict(p); x, y, sc_, spd, fl = p.pop('x'), p.pop('y'), p.pop('sc'), p.pop('speed'), p.pop('fluff', 0)
    if spd:
        speed_lines(k, [(x - 380*sc_, y - 150*sc_, 200), (x - 420*sc_, y - 100*sc_, 240), (x - 360*sc_, y - 55*sc_, 170)], seed=d)
    bird(k, x, y, sc_, seed=5, **p)
    if fl > .3:   # 부풀린 깃털 표시선
        for i, (ax, ay) in enumerate([(-80, -150), (-40, -205), (30, -222), (-95, -95)]):
            r0 = 1.06 + .05*fl
            k.set_source_rgba(*INK[:3], min(1, fl)); ribbon(k, cr(np.array([(x + ax*sc_*r0, y + ay*sc_*r0), (x + ax*sc_*(r0 + .14), y + ay*sc_*(r0 + .14))]), n=5), 2.2, t0=.1, t1=.6, seed=600+i)

# ------------------------------------------------------------------ 프레임 합성 (병렬)
G = {}
def frame(f):
    bg, bp_, ba, fp, fa = G['layers']
    d = f - f % 2
    img = meadow_at(bg, d)
    b1, b2 = branch_at(d, bp_, ba); img = img*(1 - b2) + b1
    cs, k = new(2); draw_frame(k, d)
    cp, ca = cel_down(cs)
    img = over(img, cp, ca, warm=(W*.86, 700, 1400, .1, '#ffd08a'))
    g1, g2 = grass_at(d, fp, fa); img = img*(1 - g2*.92) + g1*.92
    z = 1 + .03*ease(f/(N - 1))           # 카메라: 아주 천천히 가지 쪽으로 (1컷)
    M = np.float32([[z, 0, (1 - z)*1450], [0, z, (1 - z)*660]])
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = finish(img, seed=77 + d)
    fade = min(1, max(0, (f - 6)/22))      # 검은 화면에서 밝아짐
    out = (out.astype(np.float32)*ease(fade)).astype(np.uint8)
    cv2.imwrite(os.path.join(FR, f'{f:04d}.png'), out[..., ::-1])
    return f

# ------------------------------------------------------------------ 소리
SR = 48000
def render_audio(fn):
    n = int(SR*N/FPS); t = np.arange(n)/SR; out = np.zeros(n)
    rng = np.random.default_rng(11)
    br = np.cumsum(rng.standard_normal(n)); br -= np.convolve(br, np.ones(4800)/4800, 'same'); br /= np.abs(br).max()
    out += br*(.16 - .06*np.clip(t/2, 0, 1))*(0.7 + 0.3*np.sin(2*math.pi*t*.19))          # 바람: 처음엔 크게
    def env(a, d_, L):
        e = np.ones(L); A = max(1, int(a*SR)); D = max(1, int(d_*SR))
        e[:A] = np.linspace(0, 1, A); e[-D:] *= np.linspace(1, 0, D); return e
    def place(sig, t0, gain):
        i = int(t0*SR); j = min(n, i + len(sig)); out[i:j] += sig[:j-i]*gain
    def chirp(f0, f1, dur):
        tt = np.arange(int(dur*SR))/SR; fr = np.linspace(f0, f1, len(tt)) + 120*np.sin(2*math.pi*38*tt)
        return np.sin(2*math.pi*np.cumsum(fr)/SR)*env(.005, dur*.6, len(tt))
    for t0, f0, f1, g in [(.9, 3000, 3900, .05), (1.05, 3500, 2900, .05), (2.6, 3200, 4100, .04)]:   # 멀리 다른 새
        place(chirp(f0, f1, .07), t0, g)
    for d in range(FLY0, LAND_F, 2):                                                          # 날갯짓 (파닥일 때만)
        u = (d - FLY0)/(LAND_F - FLY0)
        if math.cos(u*math.pi*3.2) > -.2 and (d//2) % 4 == 0:
            L = int(.06*SR); fl = np.convolve(rng.standard_normal(L), np.ones(9)/9, 'same')*np.hanning(L)
            place(fl, d/FPS, .25 + .3*u)
    for i in range(5):                                                                       # 착지 브레이크
        L = int(.05*SR); fl = np.convolve(rng.standard_normal(L), np.ones(9)/9, 'same')*np.hanning(L)
        place(fl, LAND_F/FPS + i*.06, .55)
    L = int(.05*SR); th = np.sin(2*math.pi*90*np.arange(L)/SR)*np.exp(-np.arange(L)/(SR*.012))
    place(th, TOUCH_F/FPS, .35)                                                               # 톡
    L = int(1.0*SR); rs = rng.standard_normal(L)*(rng.uniform(size=L) < .08); rs = np.convolve(rs, np.ones(30)/30, 'same')*np.linspace(1, 0, L)**1.5
    place(rs, TOUCH_F/FPS, .8)                                                                # 잎 흔들림
    L = int(.3*SR); cr_ = np.sin(2*math.pi*np.cumsum(np.linspace(150, 100, L))/SR)*env(.02, .25, L)*(1 + .5*rng.standard_normal(L))
    place(cr_, TOUCH_F/FPS + .03, .07)                                                        # 가지 삐걱
    L = int(.35*SR); ru = np.convolve(rng.standard_normal(L), np.ones(4)/4, 'same')*env(.05, .2, L)*(1 + .6*np.sin(2*math.pi*28*np.arange(L)/SR))
    place(ru, (PUFF_F + 2)/FPS, .22)                                                          # 깃털 부풀리기
    q = chirp(2900, 4300, .16); place(q, (TILT_F + 4)/FPS, .16)                               # 삐? (갸웃)
    out[:int(.15*SR)] *= np.linspace(0, 1, int(.15*SR)); out[-int(.25*SR):] *= np.linspace(1, .4, int(.25*SR))
    out = np.tanh(out*1.2)*.8
    st = np.stack([out, out], 1)
    with wave.open(fn, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((st*32767).astype(np.int16).tobytes())

if __name__ == '__main__':
    os.makedirs(FR, exist_ok=True)
    G['layers'] = static_layers()
    with Pool(4) as pool:
        for f in pool.imap_unordered(frame, range(N)):
            if f % 24 == 0: print('frame', f, flush=True)
    render_audio(os.path.join(OUT, 'cut1.wav'))
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(FPS), '-i', os.path.join(FR, '%04d.png'), '-i', os.path.join(OUT, 'cut1.wav'),
                    '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart',
                    os.path.join(OUT, 'cut1.mp4')], check=True)
    shutil.rmtree(FR)
    print('video/cut1.mp4 ok')
