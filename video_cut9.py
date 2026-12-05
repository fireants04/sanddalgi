"""산딸기 - 컷 9 "그리고 또" 영상 (5초, 24fps, 소리 포함).
배부른 참새가 노을 속으로 멀리 날아간다. 저 멀리 언덕 위에서 꼬리가 살짝 들썩, "퐁."
똥은 먼 언덕으로 떨어지고(다시 순환이 시작된다), 새는 해 속으로 사라진다. 종이색으로 바랬다가 검은 화면.
새·덤불은 2컷, 카메라·빛·페이드는 1컷. 소리는 자연의 소리와 컷 2와 같은 "퐁".
사용법: python3 video_cut9.py  ->  video/cut9.mp4"""
import os, sys, math, wave, subprocess, shutil
from multiprocessing import Pool
import numpy as np, cv2
from lib import *
from cuts import stratus, speed_lines
from video_cut2 import ease, lerp, keyed, warp

FPS, N = 24, 120
OUT = 'video'; FR = os.path.join(OUT, 'frames9')
FLICK_F, POOP_F = 54, 62           # 꼬리 들썩, 퐁
LAND_F = 84                        # 똥이 먼 언덕에 닿음
PAPER0, PAPER1, BLACK1 = 82, 100, 114

# ------------------------------------------------------------------ 움직이지 않는 부분
def static_layers():
    s, c = new(1)
    sky(c, [(0,'#3a4a84'), (.32,'#7f6a9a'), (.6,'#e09a80'), (.82,'#f6c27a'), (1,'#fde4a6')], y_end=780, glow=(1420, 700, '#fff0c0', 1.0, 1000), seed=901)
    stratus(c, 250, 150, 1300, 903, body='#7d6894', lit='#e59a86', hot='#f6b48c', n=46)
    stratus(c, 170, 1000, 2000, 904, body='#6f6090', lit='#d99088', hot='#f0aa88', n=36)
    stratus(c, 540, 0, 900, 905, body='#a07c98', lit='#ffc48e', hot='#ffe0a8', n=40)
    stratus(c, 600, 1500, 2100, 906, body='#a88098', lit='#ffcc94', hot='#fff0c0', n=30)
    rg = cairo.RadialGradient(1420, 700, 40, 1420, 700, 260)
    rg.add_color_stop_rgba(0, 1, .97, .85, .9); rg.add_color_stop_rgba(1, 1, .85, .6, 0); c.set_source(rg); c.paint()
    c.set_source_rgb(*hexc('#fff6dc')[:3]); c.arc(1420, 676, 64, 0, 2*math.pi); c.fill()
    ridge(c, 790, 110, 921, '#8c6f95', '#9b7c9e', 200)
    yi = hill(c, 860, 50, 931, '#5c4a68', '#2f2840', ['#5f4c6a', '#54445f', '#6a5470'], n=500)
    trees(c, yi, 12, 933, cols=('#3e3250', '#463859'), light='#8a5f6e', shadow='#2e2640')
    meadow(c, 900, 1160, 1600, ['#4a3d56', '#5a4760', '#6c5266', '#3f344c', '#8a6066', '#b0786a'], 30, 90, 2, 5, 941)
    bg = post_bg(s, 1.4, 760, '#ffd6a8', .28, 110)
    cs, k = new(2)                                     # 앞쪽 왼쪽: 노을에 물든 산딸기 덤불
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
        k.save(); k.set_operator(cairo.OPERATOR_ATOP)
        rg = cairo.RadialGradient(x + rad*.6, y + 40 + rad*.6, rad*.2, x, y + 40 + rad, rad*1.4)
        rg.add_color_stop_rgba(0, *hexc('#3a2848')[:3], .5); rg.add_color_stop_rgba(1, *hexc('#3a2848')[:3], .25)
        k.set_source(rg); k.arc(x+2, y+40+rad, rad*1.3, 0, 2*math.pi); k.fill(); k.restore()
        k.set_source_rgba(*hexc('#ffb27a', .9)); k.set_line_width(2.2); k.arc(x+2, y+40+rad, rad*.98, -2.4, -.9); k.stroke()
    bp, ba = cel_down(cs)
    paper = (np.array(hexc('#efe5d0')[:3], np.float32)*(1 + .05*fbm(H, W, [80, 24, 8], 77))[..., None]).astype(np.float32)
    return bg, bp, ba, paper

# ------------------------------------------------------------------ 새의 연기
FLAP = [.95, .45, .05, .45]
def bird_state(d):
    if d < FLICK_F:                                    # 노을 쪽으로 파닥파닥 멀어진다
        u = d/FLICK_F
        x = lerp(380, 1250, u); y = lerp(470, 590, u) - 26*math.sin(u*math.pi*2.4)
        climbing = math.cos(u*math.pi*2.4) > -.3
        return dict(x=x, y=y, sc=lerp(.85, .55, u), wing_phase=FLAP[(d//2) % 4] if climbing else .62, rot=-math.cos(u*math.pi*2.4)*.08, tail_ang=.08, speed=True)
    if d < POOP_F + 10:                                # 멈칫, 꼬리 들썩 -> 퐁
        u = (d - FLICK_F)/(POOP_F + 10 - FLICK_F)
        x = lerp(1250, 1320, u); y = 590 + 4*math.sin(u*math.pi)
        ta = keyed(d, [(FLICK_F, .08), (FLICK_F + 4, .9), (POOP_F, 1.0), (POOP_F + 2, .4), (POOP_F + 6, .7), (POOP_F + 10, .15)])
        sq = keyed(d, [(POOP_F - 2, 1.0), (POOP_F, .9), (POOP_F + 3, 1.06), (POOP_F + 8, 1.0)]) if d >= POOP_F - 2 else 1.0
        return dict(x=x, y=y, sc=lerp(.55, .5, u), wing_phase=.35, rot=0.0, tail_ang=ta, sqy=sq, sqx=2 - sq, speed=False, puff=d >= POOP_F)
    u = min(1, (d - POOP_F - 10)/(N - POOP_F - 10))   # 다시 날갯짓하며 해 속으로
    x = lerp(1320, 1440, ease(u)); y = lerp(590, 660, ease(u)) - 10*math.sin(u*math.pi*3)
    return dict(x=x, y=y, sc=lerp(.5, .16, ease(u)), wing_phase=FLAP[(d//2) % 4], rot=-.05, tail_ang=.08, speed=False, fade=ease(min(1, u*1.6)))

def vent(p):
    return p['x'] - 50*p['sc'], p['y'] - 24*p['sc']

def draw_frame(k, d):
    if d >= POOP_F:                                    # 퐁: 똥이 먼 언덕으로 떨어진다
        t = d - POOP_F; vx, vy = vent(bird_state(POOP_F))
        x = vx - .6*t; y = vy + 6 + 3*t + .5*t*t
        if y < 860:
            k.save(); k.translate(x, y); k.scale(1 - min(.12, t*.008), 1 + min(.3, t*.02)); k.translate(-x, -y)
            poop(k, x, y, s=.8*(1 - .3*min(1, t/20)), speed=t >= 2, seed=970); k.restore()
        elif d < LAND_F + 8:                           # 언덕에 톡 닿는 아주 작은 먼지
            a = 1 - (d - LAND_F)/8
            for i in range(5):
                an = math.pi + i*math.pi/4
                k.set_source_rgba(*hexc('#d9b7a0')[:3], .8*a); k.arc(x + math.cos(an)*(6 + (d - LAND_F)*2), 860 + math.sin(an)*(3 + (d - LAND_F)), 2.4, 0, 2*math.pi); k.fill()
    p = dict(bird_state(d)); x, y, sc = p.pop('x'), p.pop('y'), p.pop('sc')
    spd = p.pop('speed', False); puff = p.pop('puff', False); fade = p.pop('fade', 0.0)
    if spd:
        speed_lines(k, [(x - 380*sc, y - 160*sc, 260*sc), (x - 420*sc, y - 100*sc, 300*sc), (x - 360*sc, y - 40*sc, 220*sc)], col='#ffe2c0', a=.6, seed=990 + d)
    k.push_group()
    bird(k, x, y, sc, pose='fly', eye='happy', seed=9, **p)
    if puff and d < POOP_F + 12:                       # 움찔 표시선
        al = 1 - (d - POOP_F)/12; g = 1 + (d - POOP_F)*.04
        for i, (a_, b_) in enumerate([((-120, -20), (-134, -10)), ((-110, -4), (-122, 8))]):
            k.set_source_rgba(*INK[:3], al); ribbon(k, cr(np.array([(x + a_[0]*sc*g, y + a_[1]*sc*g), (x + b_[0]*sc*g, y + b_[1]*sc*g)]), n=5), 2.4, t0=.1, t1=.6, seed=995+i)
    k.pop_group_to_source(); k.paint_with_alpha(1 - .85*fade)   # 해 속으로 녹아든다

# ------------------------------------------------------------------ 합성
G = {}
def frame(f):
    bg, bp, ba, paper = G['layers']
    d = f - f % 2; t = d/FPS
    s_ = np.clip((1 - (XX + 80)/700), 0, 1)**0 * np.clip((1200 - YY)/700, 0, 1)**1.5   # 덤불: 저녁 바람에 살랑
    dx = (5*math.sin(2*math.pi*t*.4) + 2*np.sin(2*math.pi*t*1.3 + YY*.02))*s_
    dy = 1.5*np.sin(2*math.pi*t*1.1 + XX*.03)*s_
    b1, b2 = warp(bp, dx, dy), warp(ba, dx, dy)
    cs, k = new(2); draw_frame(k, d)
    cp, ca = cel_down(cs)
    img = over(bg, cp, ca, warm=(1420, 700, 1300, .14, '#ffb070'))
    img = img*(1 - b2) + b1
    q = np.random.default_rng(1010)
    img = glow_dots(img, [(q.uniform(900, 1900) + 10*math.sin(f*.05 + i), q.uniform(400, 900) - f*.3, q.uniform(1, 2.2)) for i in range(40)], col='#ffe0b0', seed=1011)
    z = 1 + .04*ease(f/(N - 1))
    M = np.float32([[z, 0, (1 - z)*1350], [0, z, (1 - z)*640]])
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = finish(img, seed=77 + d).astype(np.float32)/255
    pa = ease(min(1, max(0, (f - PAPER0)/(PAPER1 - PAPER0))))   # 종이색으로 바랜다
    out = out*(1 - pa) + paper*pa
    bk = ease(min(1, max(0, (f - PAPER1 - 2)/(BLACK1 - PAPER1 - 2))))   # 그리고 검은 화면
    out = out*(1 - bk)
    cv2.imwrite(os.path.join(FR, f'{f:04d}.png'), (np.clip(out, 0, 1)*255).astype(np.uint8)[..., ::-1])
    return f

# ------------------------------------------------------------------ 소리
SR = 48000
def render_audio(fn):
    n = int(SR*N/FPS); t = np.arange(n)/SR; out = np.zeros(n)
    rng = np.random.default_rng(37)
    def lp(x, k_): return np.convolve(x, np.ones(k_)/k_, 'same')
    def place(sig, t0, gain):
        i = int(t0*SR); j = min(n, i + len(sig)); out[i:j] += sig[:j-i]*gain
    def chirp(f0, f1, dur):
        tt = np.arange(int(dur*SR))/SR; fr = np.linspace(f0, f1, len(tt)) + 100*np.sin(2*math.pi*36*tt)
        return np.sin(2*math.pi*np.cumsum(fr)/SR)*np.minimum(1, tt/.006)*np.linspace(1, 0, len(tt))**1.5
    wn = rng.standard_normal(n)
    br = np.cumsum(wn); br -= np.convolve(br, np.ones(4800)/4800, 'same'); br /= np.abs(br).max()
    out += br*.07*(.85 + .15*np.sin(2*math.pi*t*.2))                            # 저녁 바람
    cr_ = np.zeros(n)                                                           # 풀벌레가 울기 시작
    for i in range(0, n, int(.45*SR)):
        L = int(.15*SR); tt = np.arange(L)/SR
        s_ = np.sin(2*math.pi*4300*tt)*(np.sin(2*math.pi*36*tt) > 0)*np.sin(np.pi*tt/tt[-1])
        j = min(n, i + L); cr_[i:j] += s_[:j-i]
    out += cr_*.018*np.clip(t/2, 0, 1)
    for d in range(0, FLICK_F, 2):                                              # 멀어지는 날갯짓
        u = d/FLICK_F
        if math.cos(u*math.pi*2.4) > -.3 and (d//2) % 4 == 0:
            L = int(.05*SR); fl = lp(rng.standard_normal(L), 9)*np.hanning(L); place(fl, d/FPS, .22*(1 - .7*u))
    place(chirp(3400, 4300, .08), .5, .05)                                      # 기분 좋은 짹
    sw = lp(rng.standard_normal(int(.12*SR)), 6)*np.hanning(int(.12*SR)); place(sw, (FLICK_F + 1)/FPS, .1)   # 꼬리 들썩
    dur = .22; tt = np.arange(int(dur*SR))/SR; fr = 880*np.exp(-tt*9) + 260   # 퐁 (컷 2와 같은 소리, 멀리서라 조금 작게)
    ph = 2*math.pi*np.cumsum(fr)/SR
    pong = (np.sin(ph) + .3*np.sin(2*ph))*np.exp(-tt*14); pong[:int(.004*SR)] *= np.linspace(0, 1, int(.004*SR))
    place(pong, POOP_F/FPS, .42)
    fade = np.interp(np.arange(n)*FPS/SR, [0, PAPER0, BLACK1 + 2, N], [1, 1, 0, 0])   # 화면과 함께 소리도 사라진다
    out *= fade
    out[:int(.1*SR)] *= np.linspace(0, 1, int(.1*SR))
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
    render_audio(os.path.join(OUT, 'cut9.wav'))
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(FPS), '-i', os.path.join(FR, '%04d.png'), '-i', os.path.join(OUT, 'cut9.wav'),
                    '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart',
                    os.path.join(OUT, 'cut9.mp4')], check=True)
    shutil.rmtree(FR)
    print('video/cut9.mp4 ok')
