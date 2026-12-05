"""산딸기 - 컷 2 "선물" 시범 영상 (5초, 24fps, 2컷 애니메이션, 소리 포함).
사용법: python3 video_cut2.py  ->  video/cut2.mp4"""
import os, math, wave, subprocess, shutil
import numpy as np, cv2
from lib import *
from cuts import spring_bg, leafy, fg_grass, speed_lines

FPS, N = 24, 120
OUT = 'video'; FR = os.path.join(OUT, 'frames')
os.makedirs(FR, exist_ok=True)

# ------------------------------------------------------------------ 움직이지 않는 부분: 한 번만 그린다
def static_layers():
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
    cp, ca = cel_down(cs)
    img = over(img, cp, ca, warm=(W, -60, W*1.1, .08, '#ffb34a'))
    fp, fa = surf_rgba(fg_grass())
    n_ = 16*2+9; ker = np.zeros((n_, n_), np.float32); cv2.circle(ker, (n_//2, n_//2), 16, 1, -1, cv2.LINE_AA); ker /= ker.sum()
    fp = cv2.filter2D(fp, -1, ker); fa = cv2.filter2D(fa[..., 0], -1, ker)[..., None]
    return img, fp, fa

# ------------------------------------------------------------------ 연기 (프레임 번호 -> 그림)
BX, BY, SC = 1180, 566, 1.3
VENT = (BX - 52*SC, BY - 26*SC)
POOP_F = 44          # 퐁!
TURN_F, CROUCH_F, FLY_F = 80, 92, 96

def ease(t): return t*t*(3 - 2*t)

def draw_frame(k, f):
    d = f - f % 2            # 2컷: 두 프레임마다 그림이 바뀐다
    # --- 똥 (새보다 먼저: 새 뒤로 떨어지기 시작)
    if d >= POOP_F:
        t = d - POOP_F
        y = VENT[1] + 20 + 0.5*3.2*t*t + 6*t
        x = VENT[0] - 1.2*t
        if y < H + 60:
            poop(k, x, y, s=1.5, speed=t >= 2, seed=500)
    # --- 새
    if d < 20:                                   # 두리번 (가만히, 숨 쉬듯)
        bird(k, BX, BY, SC, eye='open', seed=0, sqy=1.0 + (.01 if (d//8) % 2 else 0))
    elif d < 26:                                 # 깜빡
        bird(k, BX, BY, SC, eye='happy' if d < 24 else 'open', seed=0)
    elif d < 40:                                 # 웅크림 (예비 동작)
        a = ease(min(1, (d-26)/10))
        bird(k, BX, BY, SC, eye='happy', seed=0, sqx=1 + .04*a, sqy=1 - .06*a)
    elif d < 44:                                 # 꼬리 번쩍 (늘어남)
        bird(k, BX, BY, SC, eye='happy', tail_up=True, seed=0, sqx=.98, sqy=1.05)
    elif d < TURN_F:                             # 퐁! 시원한 표정으로 유지
        bird(k, BX, BY, SC, eye='happy', tail_up=d < 60, seed=0, sqx=1.0, sqy=1.0 + (.02 if d < 50 else 0))
        if d < 58:
            for i, (a_, b_) in enumerate([((-112, -32), (-128, -24)), ((-104, -14), (-118, -2)), ((-92, 0), (-100, 14))]):
                g = 1 + (d - 44)*.04
                k.set_source_rgba(*INK); ribbon(k, cr(np.array([(BX + a_[0]*SC*g, BY + a_[1]*SC*g), (BX + b_[0]*SC*g, BY + b_[1]*SC*g)]), n=6), 2.4, t0=.1, t1=.6, seed=400+i)
    elif d < CROUCH_F:                           # 아무 일 없다는 듯 고개를 돌림
        bird(k, BX, BY, SC, eye='open', flip=True, seed=0)
    elif d < FLY_F:                              # 날아오르기 전 웅크림
        bird(k, BX, BY, SC, eye='open', flip=True, seed=0, sqx=1.05, sqy=.9)
    else:                                        # 포르르! 왼쪽 위로 날아감
        t = (d - FLY_F)/(N - FLY_F)
        x = BX - 900*t**1.3; y = BY - 40 - 620*t**1.1
        if d == FLY_F:
            speed_lines(k, [(BX+40, BY-140, 120), (BX+60, BY-100, 140), (BX+30, BY-60, 100)], seed=d)
        else:
            speed_lines(k, [(x+120, y-160, 180), (x+150, y-110, 220), (x+110, y-60, 160)], seed=d)
        bird(k, x, y, SC*(1 - .25*t), pose='fly', eye='open', flip=True, wing_phase=.95 if (d//2) % 2 else .05, seed=5)

def render_frames():
    base, fp, fa = static_layers()
    cache = {}
    for f in range(N):
        d = f - f % 2
        if d not in cache:
            cs, k = new(2); draw_frame(k, f)
            cp, ca = cel_down(cs)
            img = over(base, cp, ca, warm=(W, -60, W*1.1, .08, '#ffb34a'))
            img = img*(1-fa*.92) + fp*.92
            cache = {d: finish(img, seed=77 + d)}       # 필름 그레인도 2컷마다 바뀜
        cv2.imwrite(os.path.join(FR, f'{f:04d}.png'), cache[d][..., ::-1])
        if f % 24 == 0: print('frame', f)

# ------------------------------------------------------------------ 소리: 모두 코드로 합성
SR = 48000
def render_audio(fn):
    n = int(SR*N/FPS); t = np.arange(n)/SR; out = np.zeros(n)
    rng = np.random.default_rng(3)
    # 바람: 갈색 잡음을 부드럽게 걸러서, 천천히 숨 쉬듯
    br = np.cumsum(rng.standard_normal(n)); br -= np.convolve(br, np.ones(4800)/4800, 'same'); br /= np.abs(br).max()
    out += br*.10*(0.7 + 0.3*np.sin(2*math.pi*t*.23))
    def env(a, d_, L):
        e = np.ones(L); A = int(a*SR); D = int(d_*SR)
        e[:A] = np.linspace(0, 1, A); e[-D:] *= np.linspace(1, 0, D); return e
    def place(sig, t0, gain):
        i = int(t0*SR); j = min(n, i + len(sig)); out[i:j] += sig[:j-i]*gain
    # 새소리: 짧게 두 번 지저귐
    def chirp(f0, f1, dur):
        tt = np.arange(int(dur*SR))/SR; fr = np.linspace(f0, f1, len(tt)) + 120*np.sin(2*math.pi*38*tt)
        ph = 2*math.pi*np.cumsum(fr)/SR; return np.sin(ph)*env(.005, dur*.6, len(tt))
    for t0, f0, f1 in [(.35, 3600, 4600), (.48, 4200, 3300), (3.45, 3800, 4800), (3.56, 4400, 3500), (3.66, 4000, 5000)]:
        place(chirp(f0, f1, .08), t0, .14)
    # 꼬리 들썩: 깃털 스치는 소리
    sw = rng.standard_normal(int(.12*SR)); sw = np.convolve(sw, np.ones(6)/6, 'same')*env(.01, .1, len(sw))
    place(sw, 40/FPS, .25)
    # 퐁!: 음이 뚝 떨어지는 동글한 소리 + 작은 톡
    dur = .22; tt = np.arange(int(dur*SR))/SR; fr = 880*np.exp(-tt*9) + 260
    ph = 2*math.pi*np.cumsum(fr)/SR
    pong = (np.sin(ph) + .3*np.sin(2*ph))*np.exp(-tt*14)
    pong[:int(.004*SR)] *= np.linspace(0, 1, int(.004*SR))
    place(pong, POOP_F/FPS, .55)
    click = rng.standard_normal(int(.01*SR))*np.exp(-np.arange(int(.01*SR))/60); place(click, POOP_F/FPS, .2)
    # 날갯짓: 빠른 바람 덩어리 여러 번, 점점 멀어짐
    for i in range(9):
        L = int(.05*SR); fl = rng.standard_normal(L); fl = np.convolve(fl, np.ones(10)/10, 'same')*np.hanning(L)
        place(fl, FLY_F/FPS + i*.055, .5*(1 - i/10))
    # 가지가 흔들리는 잎 소리
    L = int(.6*SR); rs = rng.standard_normal(L)*(rng.uniform(size=L) < .08); rs = np.convolve(rs, np.ones(30)/30, 'same')*np.linspace(1, 0, L)
    place(rs, FLY_F/FPS, .7)
    # 마무리: 처음 0.3초 페이드 인, 끝 0.3초 페이드 아웃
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
