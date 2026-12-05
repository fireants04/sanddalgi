"""산딸기 - 컷 2 "선물" 시범 영상 (5초, 24fps, 소리 포함).
캐릭터는 2컷(두 프레임마다 새 그림), 가지·잎·풀의 흔들림도 2컷으로 맞춘다.
사용법: python3 video_cut2.py  ->  video/cut2.mp4"""
import os, math, wave, subprocess, shutil
import numpy as np, cv2
from lib import *
from cuts import spring_bg, leafy, fg_grass, speed_lines

FPS, N = 24, 120
OUT = 'video'; FR = os.path.join(OUT, 'frames')
os.makedirs(FR, exist_ok=True)

BX, BY, SC = 1180, 566, 1.3
POOP_F, TURN_F, CROUCH_F, FLY_F = 38, 78, 90, 96

def ease(t): t = min(1, max(0, t)); return t*t*(3 - 2*t)
def lerp(a, b, t): return a + (b - a)*t
def keyed(d, keys):
    """(프레임, 값) 키를 부드럽게 잇는다."""
    if d <= keys[0][0]: return keys[0][1]
    for (f0, v0), (f1, v1) in zip(keys, keys[1:]):
        if d <= f1: return lerp(v0, v1, ease((d - f0)/(f1 - f0)))
    return keys[-1][1]

# ------------------------------------------------------------------ 가지의 처짐 (아래로 +)
def branch_load(d):
    if d < FLY_F:
        crouch = keyed(d, [(22, 0), (34, 3.5), (36, -1.5), (40, 1), (46, 0), (CROUCH_F, 0), (FLY_F, 8)])
        return 6 + crouch
    t = d - FLY_F
    return 14*math.exp(-t/9)*math.cos(2*math.pi*t/11) if t > 0 else 14

def static_layers():
    s, c = new(1)
    spring_bg(c, [(0,'#7fa6cf'), (.35,'#a9c6dc'), (.7,'#dbe5df'), (1,'#f6e7c6')], (W*1.02, -60, '#fff2cf', .85, W*.75), seed=0)
    bg = post_bg(s, 1.3, 770, '#f7ead2', .18)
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
    bp_, ba = cel_down(cs)
    fp, fa = surf_rgba(fg_grass())
    n_ = 41; ker = np.zeros((n_, n_), np.float32); cv2.circle(ker, (20, 20), 16, 1, -1, cv2.LINE_AA); ker /= ker.sum()
    fp = cv2.filter2D(fp, -1, ker); fa = cv2.filter2D(fa[..., 0], -1, ker)[..., None]
    return bg, bp_, ba, fp, fa

# 가지 휨 모양: 왼쪽 끝(화면 밖)에 고정된 외팔보, 새가 앉은 자리에서 1이 되도록
_s = np.clip((XX + 60)/1820, 0, 1.2); _sb = (BX + 60)/1820
BEND = (_s**2*(3 - _s)/2)/(_sb**2*(3 - _sb)/2)

def warp(img, dx, dy):
    dx = np.broadcast_to(dx, (H, W)); dy = np.broadcast_to(dy, (H, W))
    out = cv2.remap(img, (XX - dx).astype(np.float32), (YY - dy).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out[..., None] if out.ndim == 2 else out

def branch_at(d, bp_, ba):
    t = d/FPS
    dy = BEND*branch_load(d) + 1.6*np.sin(2*math.pi*t*.55 + XX*.004)*BEND        # 무게 + 바람에 출렁
    flut_y = 1.8*np.sin(2*math.pi*t*1.3 + XX*.021 + YY*.033)                       # 잎이 살랑
    flut_x = 1.4*np.sin(2*math.pi*t*1.1 + YY*.027 - XX*.013)
    if d >= FLY_F:   # 날아오를 때 잎이 크게 털린다
        amp = 4*math.exp(-(d - FLY_F)/8)
        flut_y += amp*np.sin(2*math.pi*t*3.1 + XX*.03); flut_x += amp*np.cos(2*math.pi*t*2.7 + YY*.03)
    return warp(bp_, flut_x, dy + flut_y), warp(ba, flut_x, dy + flut_y)

def grass_at(d, fp, fa):
    t = d/FPS
    w = np.clip((H - YY)/520, 0, 1)**1.5
    dx = (9*np.sin(2*math.pi*t*.45 + YY*.003) + 3*np.sin(2*math.pi*t*1.2 + XX*.01))*w
    return warp(fp, dx, 0), warp(fa, dx, 0)

def meadow_at(bg, d):
    t = d/FPS
    m = np.clip((YY - 900)/80, 0, 1)*np.clip((YY - 900)/260, 0, 1)
    dx = 1.8*np.sin(2*math.pi*t*.5 + XX*.006 - YY*.01)*m
    return warp(bg, dx, 0)

# ------------------------------------------------------------------ 새의 연기
def bird_pose(d):
    p = dict(eye='open', flip=False, sqx=1.0, sqy=1.0, rot=0.0, tail_ang=.35)
    if d < 18:                       # 두리번: 고개 갸웃
        p['rot'] = keyed(d, [(4, 0), (10, -.07), (16, -.05)])
        p['sqy'] = 1 + .012*math.sin(d/6)
    elif d < 22:                     # 깜빡 (두 장)
        p['eye'] = 'happy'; p['rot'] = keyed(d, [(18, -.05), (22, 0)])
    elif d < 34:                     # 웅크림 (예비 동작)
        a = keyed(d, [(22, 0), (32, 1)])
        p.update(eye='happy', sqx=1 + .05*a, sqy=1 - .07*a, tail_ang=.35 - .15*a)
    elif d < POOP_F:                 # 꼬리가 올라가며 몸이 늘어남 (중간 그림)
        p.update(eye='happy', sqx=.99 if d < 36 else .97, sqy=1.03 if d < 36 else 1.07, tail_ang=.65 if d < 36 else .98)
    elif d < 46:                     # 퐁! 부르르
        p.update(eye='happy', sqx=1.0 + (.012 if (d//2) % 2 else -.012), sqy=1.06, tail_ang=1.0)
    elif d < 56:                     # 꼬리가 천천히 내려오고 몸은 반동
        p.update(eye='happy', tail_ang=keyed(d, [(46, 1.0), (54, .35)]), sqy=keyed(d, [(46, 1.06), (50, .97), (54, 1.0)]), sqx=keyed(d, [(46, 1.0), (50, 1.03), (54, 1.0)]))
    elif d < 72:                     # 시원~ 깃털을 부풀렸다 가라앉힘
        a = keyed(d, [(58, 0), (62, 1), (68, 0)])
        p.update(eye='happy', sqx=1 + .04*a, sqy=1 + .025*a)
    elif d < TURN_F:                 # 눈을 뜸
        p['eye'] = 'open'
    elif d < TURN_F + 4:             # 고개 돌리기: 눈 감고 몸이 좁아지는 중간 그림 두 장
        p.update(eye='happy', sqx=.9, flip=d >= TURN_F + 2)
    elif d < CROUCH_F:               # 반대쪽을 보며 갸웃
        p.update(flip=True, rot=keyed(d, [(TURN_F + 4, 0), (TURN_F + 8, .05)]))
    else:                            # 날아오르기 전 웅크림
        a = keyed(d, [(CROUCH_F, 0), (FLY_F - 2, 1)])
        p.update(flip=True, sqx=1 + .07*a, sqy=1 - .12*a, tail_ang=.35 + .35*a, rot=.05*(1 - a))
    return p

def vent(p, by):
    x, y = -50*p['sqx'], -24*p['sqy']
    sx = -1 if p['flip'] else 1
    return BX + sx*x*SC, by + y*SC

def draw_frame(k, d):
    by = BY + branch_load(d)
    # 똥: 새 뒤에서 나와 떨어진다 (빨라질수록 길게 늘어남)
    if d >= POOP_F:
        t = d - POOP_F
        vx, vy = vent(bird_pose(POOP_F), BY + branch_load(POOP_F))
        x = vx - 1.0*t; y = vy + 14 + 5*t + 1.7*t*t
        if y < H + 80:
            k.save(); k.translate(x, y); k.scale(1 - min(.12, t*.008), 1 + min(.3, t*.02)); k.translate(-x, -y)
            poop(k, x, y, s=1.5, speed=t >= 2, seed=500); k.restore()
    if d < FLY_F:
        p = bird_pose(d)
        bird(k, BX, by, SC, seed=0, **p)
        if POOP_F <= d < 54:   # 움찔 표시선: 퍼지며 사라짐
            g = 1 + (d - POOP_F)*.05; al = 1 - (d - POOP_F)/16
            for i, (a_, b_) in enumerate([((-112, -32), (-128, -24)), ((-104, -14), (-118, -2)), ((-92, 0), (-100, 14))]):
                k.set_source_rgba(*INK[:3], al); ribbon(k, cr(np.array([(BX + a_[0]*SC*g, by + a_[1]*SC*g), (BX + b_[0]*SC*g, by + b_[1]*SC*g)]), n=6), 2.6, t0=.1, t1=.6, seed=400+i)
    else:
        t = d - FLY_F
        if t == 0:      # 박차고 오르는 순간: 몸이 위로 쭉 늘어난 스미어
            speed_lines(k, [(BX - 10, by + 10, 60), (BX + 20, by + 4, 50)], seed=d)
            bird(k, BX - 20, by - 30, SC, pose='fly', eye='open', flip=True, wing_phase=.05, sqx=.88, sqy=1.18, rot=.15, seed=5)
        else:
            u = t/(N - FLY_F)
            x = BX - 40 - 1000*u**1.25; y = by - 60 - 640*u**1.05 + 25*math.sin(t*.9)
            sc_ = SC*(1 - .3*u)
            speed_lines(k, [(x + 110*sc_/SC, y - 150*sc_/SC, 170), (x + 140*sc_/SC, y - 100*sc_/SC, 210), (x + 100*sc_/SC, y - 50*sc_/SC, 150)], seed=d)
            bird(k, x, y, sc_, pose='fly', eye='open', flip=True, wing_phase=[.95, .45, .05, .45][(t//2) % 4], rot=-.12, seed=5)

def render_frames():
    bg, bp_, ba, fp, fa = static_layers()
    last = None
    for f in range(N):
        d = f - f % 2
        if last is None or last[0] != d:
            img = meadow_at(bg, d)
            b1, b2 = branch_at(d, bp_, ba)
            img = img*(1 - b2) + b1
            cs, k = new(2); draw_frame(k, d)
            cp, ca = cel_down(cs)
            img = over(img, cp, ca, warm=(W, -60, W*1.1, .08, '#ffb34a'))
            g1, g2 = grass_at(d, fp, fa)
            img = img*(1 - g2*.92) + g1*.92
            last = (d, finish(img, seed=77 + d))
        cv2.imwrite(os.path.join(FR, f'{f:04d}.png'), last[1][..., ::-1])
        if f % 24 == 0: print('frame', f, flush=True)

# ------------------------------------------------------------------ 소리: 모두 코드로 합성
SR = 48000
def render_audio(fn):
    n = int(SR*N/FPS); t = np.arange(n)/SR; out = np.zeros(n)
    rng = np.random.default_rng(3)
    br = np.cumsum(rng.standard_normal(n)); br -= np.convolve(br, np.ones(4800)/4800, 'same'); br /= np.abs(br).max()
    out += br*.10*(0.7 + 0.3*np.sin(2*math.pi*t*.23))                 # 바람
    def env(a, d_, L):
        e = np.ones(L); A = max(1, int(a*SR)); D = max(1, int(d_*SR))
        e[:A] = np.linspace(0, 1, A); e[-D:] *= np.linspace(1, 0, D); return e
    def place(sig, t0, gain):
        i = int(t0*SR); j = min(n, i + len(sig)); out[i:j] += sig[:j-i]*gain
    def chirp(f0, f1, dur):
        tt = np.arange(int(dur*SR))/SR; fr = np.linspace(f0, f1, len(tt)) + 120*np.sin(2*math.pi*38*tt)
        return np.sin(2*math.pi*np.cumsum(fr)/SR)*env(.005, dur*.6, len(tt))
    for t0, f0, f1 in [(.25, 3600, 4600), (.38, 4200, 3300), (3.40, 3800, 4800), (3.51, 4400, 3500), (3.61, 4000, 5000)]:
        place(chirp(f0, f1, .08), t0, .14)                               # 지저귐
    sw = rng.standard_normal(int(.14*SR)); sw = np.convolve(sw, np.ones(6)/6, 'same')*env(.01, .12, len(sw))
    place(sw, 34/FPS, .22)                                               # 꼬리 들썩
    dur = .22; tt = np.arange(int(dur*SR))/SR; fr = 880*np.exp(-tt*9) + 260
    ph = 2*math.pi*np.cumsum(fr)/SR
    pong = (np.sin(ph) + .3*np.sin(2*ph))*np.exp(-tt*14); pong[:int(.004*SR)] *= np.linspace(0, 1, int(.004*SR))
    place(pong, POOP_F/FPS, .55)                                         # 퐁!
    trill = np.sin(2*math.pi*np.cumsum(5200 + 300*np.sin(2*math.pi*22*np.arange(int(.18*SR))/SR))/SR)*env(.01, .1, int(.18*SR))
    place(trill, 60/FPS, .07)                                            # 시원~ 작은 지저귐
    for i in range(10):                                                  # 날갯짓
        L = int(.05*SR); fl = np.convolve(rng.standard_normal(L), np.ones(10)/10, 'same')*np.hanning(L)
        place(fl, FLY_F/FPS + i*.055, .55*(1 - i/11))
    L = int(.9*SR); rs = rng.standard_normal(L)*(rng.uniform(size=L) < .08); rs = np.convolve(rs, np.ones(30)/30, 'same')*np.linspace(1, 0, L)**1.5
    place(rs, FLY_F/FPS, .8)                                             # 가지 흔들리는 잎 소리
    cr_ = np.sin(2*math.pi*np.cumsum(np.linspace(140, 95, int(.25*SR)))/SR)*env(.02, .2, int(.25*SR))*(1 + .5*rng.standard_normal(int(.25*SR)))
    place(cr_, FLY_F/FPS + .02, .08)                                     # 가지 삐걱
    out[:int(.3*SR)] *= np.linspace(0, 1, int(.3*SR)); out[-int(.3*SR):] *= np.linspace(1, 0, int(.3*SR))
    out = np.tanh(out*1.2)*.8
    st = np.stack([out, out], 1)
    with wave.open(fn, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((st*32767).astype(np.int16).tobytes())

if __name__ == '__main__':
    render_frames()
    render_audio(os.path.join(OUT, 'cut2.wav'))
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(FPS), '-i', os.path.join(FR, '%04d.png'), '-i', os.path.join(OUT, 'cut2.wav'),
                    '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart',
                    os.path.join(OUT, 'cut2.mp4')], check=True)
    shutil.rmtree(FR)
    print('video/cut2.mp4 ok')
