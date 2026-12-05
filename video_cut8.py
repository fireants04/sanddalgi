"""산딸기 - 컷 8 "다시 만나다" 영상 (6초, 24fps, 소리 포함).
그 참새가 날아와 덤불 가지에 앉는다. 발밑 가시에 '삐!' 놀라 조심조심 가시를 건너 자리를 잡고,
빨간 산딸기를 보자 눈이 반짝, 콕 쪼아 따서 꿀꺽. 부리에 빨간 즙이 묻고 만족한 표정.
새·잔가지는 2컷, 가지 출렁임은 이미지 휨, 카메라는 1컷. 소리는 자연의 소리만.
사용법: python3 video_cut8.py  ->  video/cut8.mp4"""
import os, sys, math, wave, subprocess, shutil
from multiprocessing import Pool
import numpy as np, cv2
from lib import *
from cuts import warm_blur_bg, speed_lines
from video_cut2 import ease, lerp, keyed, warp

FPS, N = 24, 144
OUT = 'video'; FR = os.path.join(OUT, 'frames8')
SC = 1.4
CK = [(-60, 800), (450, 720), (1000, 690), (1500, 720), (2120, 840)]
CANE = cr(CK, n=20)
def cane_y(x): return float(np.interp(x, CANE[:, 0], CANE[:, 1]))
THORN_X = 1006
FLY0, FLARE_F, TOUCH_F = 6, 30, 38
EEK_F, HOP_F, HOP_END = 46, 56, 68
SEE_F, BACK_F, PECK_F, GULP_F = 78, 92, 98, 112
X_LAND, X_SIT = 900, 1050

# ------------------------------------------------------------------ 움직이지 않는 부분
def static_layers():
    bg = warm_blur_bg(800, [(0, '#8fb7d6'), (.45, '#e3dcc2'), (1, '#dcb98a')], sun=(W*.15, 140))
    cs, k = new(2)
    leaf3(k, 380, 735, -2.2, 230, 810); leaf3(k, 1650, 740, -.6, 210, 811); leaf3(k, 1850, 800, .9, 200, 812)
    for i, (x, a_, sz) in enumerate([(120, -2.0, 190), (560, -1.0, 170), (820, 2.1, 160), (1300, -2.4, 180), (1450, 1.3, 170), (2000, -1.2, 180)]):
        leaf3(k, x, np.interp(x, [c[0] for c in CK], [c[1] for c in CK]), a_, sz, 813+i)
    branch(k, CANE, np.linspace(28, 18, len(CANE)), 820, base='#9a4f46', shade='#6a3440', lit='#d58a72', grain='#6a3a3a', thorns=24, thorn_col='#c9776a')
    ty = cane_y(THORN_X) - 11                          # 발밑의 큰 가시 하나
    th = cr([(THORN_X - 15, ty + 6), (THORN_X + 8, ty - 42), (THORN_X + 15, ty + 6)], n=5, closed=True)
    cel_shape(k, None, '#c9776a', '#8a4448', off=(3, -3), sp=th); ink_closed(k, th, 1.8, 899, 1)
    for i, (x, rip, rad) in enumerate([(640, 1.0, 58), (1420, .95, 62), (1560, .7, 52), (260, .85, 50)]):
        y = cane_y(x); hang = np.array([x + 8, y + 60 + rad*.6])
        k.set_source_rgba(*hexc('#7f9e55')); ribbon(k, cr([(x, y), (x+14, y+30), hang - np.array([0, rad*.8])], n=8), 6, 4, t0=0, t1=0, seed=830+i)
        berry(k, hang[0], hang[1], rad, rip, 840+i)
    bp, ba = cel_down(cs)
    return bg, bp, ba

# ------------------------------------------------------------------ 가지 출렁임 (양 끝은 화면 밖에 고정)
def load(d):
    if d < TOUCH_F: return 0.0
    a = 4 + 16*math.exp(-(d - TOUCH_F)/9)*math.cos(2*math.pi*(d - TOUCH_F)/12)
    for h in (HOP_F, HOP_END):                         # 깡충 뛸 때 / 내려앉을 때
        if d >= h: a += (-6 if h == HOP_F else 8)*math.exp(-(d - h)/6)*math.cos(2*math.pi*(d - h)/10)
    if d >= PECK_F: a += 6*math.exp(-(d - PECK_F)/6)*math.cos(2*math.pi*(d - PECK_F)/10)
    return a
def bend_w(x, bx): return np.clip(1 - ((x - bx)/1150)**2, 0, 1)

# ------------------------------------------------------------------ 새의 연기
FLAP = [.95, .45, .05, .45]
def bird_x(d):
    if d < HOP_F: return X_LAND
    if d < HOP_END: return lerp(X_LAND, X_SIT, ease((d - HOP_F)/(HOP_END - HOP_F)))
    if PECK_F - 2 <= d < GULP_F: return X_SIT + keyed(d, [(PECK_F - 2, 0), (PECK_F, 60), (PECK_F + 6, 14), (PECK_F + 12, 0)])
    return X_SIT

def bird_state(d):
    if d < FLY0: return None
    if d < FLARE_F:                                    # 왼쪽 위에서 날아 들어온다
        u = (d - FLY0)/(FLARE_F - FLY0)
        x = lerp(-260, X_LAND - 120, 1 - (1 - u)**1.6); y = lerp(330, cane_y(X_LAND) - 80, u) - 40*math.sin(u*math.pi*2)
        return dict(x=x, y=y, pose='fly', wing_phase=FLAP[(d//2) % 4], rot=-math.cos(u*math.pi*2)*.1, speed=True)
    if d < TOUCH_F:                                    # 몸을 세우고 날개로 브레이크
        u = (d - FLARE_F)/(TOUCH_F - FLARE_F)
        return dict(x=lerp(X_LAND - 120, X_LAND - 4, ease(u)), y=lerp(cane_y(X_LAND) - 80, cane_y(X_LAND) - 16, ease(u)), pose='fly',
                    wing_phase=[.95, .7, .95, .6][(d - FLARE_F)//2 % 4], rot=-.3, tail_ang=-.25, sqx=.96, sqy=1.06)
    x = bird_x(d)
    p = dict(x=x, y=cane_y(x) + load(d)*float(bend_w(x, x)), pose='perch', rot=0.0, sqx=1.0, sqy=1.0, eye='open', tail_ang=.35)
    if d < EEK_F:                                      # 쿵, 균형 잡기
        p['sqy'] = keyed(d, [(TOUCH_F, .84), (42, 1.06), (46, 1.0)]); p['sqx'] = keyed(d, [(TOUCH_F, 1.1), (42, .96), (46, 1.0)])
        p['tail_ang'] = keyed(d, [(TOUCH_F, .9), (42, .15), (46, .35)])
    elif d < HOP_F:                                    # 발밑을 내려다보고 '삐!' 깜짝
        p['rot'] = keyed(d, [(EEK_F, .12), (EEK_F + 4, .04), (HOP_F, .02)])
        p['sqy'] = keyed(d, [(EEK_F, 1.0), (EEK_F + 2, 1.1), (EEK_F + 6, .97), (HOP_F, .95)])
        p['tail_ang'] = keyed(d, [(EEK_F, .35), (EEK_F + 2, 1.0), (HOP_F, .6)])
        p['eek'] = True
    elif d < HOP_END:                                  # 조심조심 깡충: 가시를 넘는다
        u = (d - HOP_F)/(HOP_END - HOP_F)
        p['y'] -= 46*math.sin(math.pi*u); p['rot'] = -.08*math.sin(math.pi*u)
        p['sqy'] = 1.06 - .1*abs(math.cos(math.pi*u)); p['tail_ang'] = .7
    elif d < SEE_F:                                    # 내려앉아 자리 잡기
        p['sqy'] = keyed(d, [(HOP_END, .9), (HOP_END + 4, 1.03), (SEE_F, 1.0)])
    elif d < BACK_F:                                   # 산딸기 발견! 눈이 반짝, 신나서 몸이 들썩
        p['eye'] = 'sparkle'; p['rot'] = keyed(d, [(SEE_F, 0), (SEE_F + 4, -.07), (BACK_F, -.04)])
        p['sqy'] = keyed(d, [(SEE_F + 4, 1.0), (SEE_F + 7, 1.08), (SEE_F + 10, .97), (BACK_F, 1.0)]); p['tail_ang'] = .6
        p['sparkle'] = True
    elif d < PECK_F:                                   # 예비 동작: 몸을 뒤로
        p['eye'] = 'sparkle'; p['rot'] = .06; p['sqx'] = 1.06; p['sqy'] = .9; p['tail_ang'] = .7
    elif d < GULP_F:                                   # 콕! 따서 물고 돌아온다
        p['rot'] = keyed(d, [(PECK_F, -.12), (PECK_F + 4, -.08), (PECK_F + 10, 0)]); p['sqy'] = keyed(d, [(PECK_F, 1.08), (PECK_F + 6, 1.0)])
        p['eye'] = 'happy' if d < PECK_F + 4 else 'open'
        p['berry'] = True; p['tail_ang'] = keyed(d, [(PECK_F, .9), (PECK_F + 6, .35)])
    else:                                              # 꿀꺽, 그리고 만족
        p['eye'] = 'happy'
        p['sqy'] = keyed(d, [(GULP_F, 1.0), (GULP_F + 2, .9), (GULP_F + 6, 1.06), (GULP_F + 10, 1.0)]) if d < GULP_F + 10 else 1 + .02*math.sin(d*.5)
        p['rot'] = .05*math.sin((d - GULP_F)*.32) if d > GULP_F + 10 else 0
        p['juice'] = True; p['happy'] = d >= GULP_F + 8
    return p

# 오른쪽 화면 밖에서 참새 머리 높이로 뻗어 온 줄기와, 거기 매달린 목표 산딸기
TWIG = cr([(2140, 452), (1900, 418), (1660, 392), (1440, 370), (1300, 352), (1200, 346)], n=22)
def ix(x): return int(np.argmin(np.abs(TWIG[:, 0] - x)))
ATT = ix(1290)                                        # 꼭지가 달린 곳
def twig_amp(d):
    if d >= PECK_F:                                   # 따는 순간 줄기가 당겨졌다 튕겨 출렁
        return 16*math.exp(-(d - PECK_F)/8)*math.cos(2*math.pi*(d - PECK_F)/9)
    return 2.5*math.sin(d*.18)

def twig_draw(k, d):
    a = twig_amp(d)
    u = (TWIG[0, 0] - TWIG[:, 0])/(TWIG[0, 0] - TWIG[-1, 0])   # 뿌리(오른쪽) 0 -> 끝 1
    tw = TWIG + np.stack([np.zeros_like(u), u**2*a], 1)
    # 줄기 뒤쪽 잎
    for (x_, ang, sz, sd) in [(1980, -2.0, 170, 871), (1720, -1.3, 150, 872), (1480, 1.9, 140, 873), (1840, 2.2, 150, 868)]:
        leaf3(k, *tw[ix(x_)], ang + .02*a, sz, sd)
    branch(k, tw, np.linspace(20, 9, len(tw)), 870, base='#9a4f46', shade='#6a3440', lit='#d58a72', grain='#6a3a3a', thorns=34, thorn_col='#c9776a')
    # 줄기 앞쪽 잎과 끝의 어린잎
    for (x_, ang, sz, sd) in [(1900, 1.2, 160, 874), (1600, -2.3, 130, 875), (1380, -1.9, 110, 876), (2060, .9, 150, 869)]:
        leaf3(k, *tw[ix(x_)], ang + .02*a, sz, sd)
    dv = tw[-1] - tw[-3]; leaf(k, *tw[-1], math.atan2(dv[1], dv[0]) - .3, 70, 877, young=True)
    top = tw[ATT]
    sway = .06*math.sin(d*.2) + (a*.01 if d >= PECK_F else 0)
    if d < PECK_F:                                    # 매달린 산딸기
        hang = top + np.array([-10 + math.sin(sway)*50, 50*math.cos(sway)])
        k.set_source_rgba(*hexc('#7f9e55')); ribbon(k, cr([top, top + (hang - top)*.5 + np.array([-6, 0]), hang], n=8), 7, 5, t0=0, t1=0, seed=878)
        k.set_source_rgba(*INK); ribbon(k, cr([top, hang], n=6) + np.array([3, 0]), 1.3, t0=.05, t1=.3, seed=879)
        berry(k, hang[0], hang[1] + 32, 32, 1.0, 885, ang=-sway)
        return (hang[0], hang[1] + 32)
    # 따인 뒤: 꺾인 꼭지 끝에 꽃받침과 하얀 속심(산딸기를 따면 줄기에 남는 부분)이 남아 흔들린다
    hang = top + np.array([-10 + math.sin(sway)*44, 44*math.cos(sway)])
    k.set_source_rgba(*hexc('#7f9e55')); ribbon(k, cr([top, top + (hang - top)*.5 + np.array([-6, 0]), hang], n=8), 7, 5, t0=0, t1=0, seed=878)
    k.set_source_rgba(*INK); ribbon(k, cr([top, hang], n=6) + np.array([3, 0]), 1.3, t0=.05, t1=.3, seed=879)
    k.save(); k.translate(*hang); k.rotate(-sway)
    core = cr([(-9, 2), (-7, 14), (-3, 24), (0, 27), (3, 24), (7, 14), (9, 2)], n=5, closed=True)
    cel_shape(k, None, '#f3ead2', '#d9c6a0', off=(3, -3), sp=core); ink_closed(k, core, 1.4, 886, 1)
    for i in range(4):                                # 속심의 작은 점들 (알갱이가 붙어 있던 자리)
        k.set_source_rgba(*hexc('#c9a978')); k.arc(-3 + (i % 2)*6, 9 + i*4, 1.3, 0, 2*math.pi); k.fill()
    for i, ang in enumerate((-2.6, -1.9, -1.2, -.55)):  # 뒤로 젖혀진 꽃받침
        sep = cr([(0, 2), (math.cos(ang + .25)*10, 2 + math.sin(ang + .25)*6), (math.cos(ang)*18, 2 - abs(math.sin(ang))*4 + 6), (math.cos(ang - .25)*10, 2 + math.sin(ang - .25)*6)], n=4, closed=True)
        k.set_source_rgba(*hexc('#86a85a')); path(k, sep); k.fill(); k.set_source_rgba(*INK); ribbon(k, sep, 1.0, t0=.05, t1=.05, seed=887 + i)
    k.set_source_rgba(*hexc('#c8303a', .7)); k.arc(2, 22, 2.2, 0, 2*math.pi); k.fill()   # 빨간 즙 한 점
    k.restore()
    return None

def draw_frame(k, d):
    berry_xy = twig_draw(k, d)
    p = bird_state(d)
    if p is None: return berry_xy
    p = dict(p)
    x, y = p.pop('x'), p.pop('y')
    spd = p.pop('speed', False); eek = p.pop('eek', False); spk = p.pop('sparkle', False)
    has_b = p.pop('berry', False); juice = p.pop('juice', False); happy = p.pop('happy', False)
    if spd:
        speed_lines(k, [(x - 420, y - 170, 220), (x - 450, y - 110, 260), (x - 400, y - 60, 180)], seed=d)
    T = bird(k, x, y, SC, seed=8, berry_in_beak=has_b, **p)
    if juice:                                          # 부리에 묻은 빨간 즙
        k.set_source_rgba(*hexc('#c8303a', .95)); ribbon(k, cr(T([(100, -138), (112, -134), (123, -139)]), n=6), 8, t0=.2, t1=.3, seed=880)
        jx, jy = T([(112, -127)])[0]; k.arc(jx, jy + 6, 6, 0, 2*math.pi); k.fill()
        k.set_source_rgba(1, 1, 1, .9); k.arc(jx - 2, jy + 4, 2, 0, 2*math.pi); k.fill()
    if eek:                                            # 깜짝 '!' 와 땀방울
        hx, hy = T([(70, -235)])[0]
        ex_ = cr([(hx - 9, hy - 82), (hx + 9, hy - 84), (hx + 6, hy - 50), (hx + 3, hy - 18), (hx - 1, hy - 18), (hx - 6, hy - 50)], n=4, closed=True)
        k.set_source_rgba(*INK); path(k, ex_); k.fill()
        k.arc(hx + 7, hy + 2, 8, 0, 2*math.pi); k.fill()
        sx_, sy_ = T([(-20, -200)])[0]
        sp = cr([(sx_, sy_ - 30), (sx_ + 14, sy_), (sx_, sy_ + 11), (sx_ - 14, sy_)], n=6, closed=True)
        k.set_source_rgba(*hexc('#bfe0f2')); path(k, sp); k.fill(); k.set_source_rgba(*INK); ribbon(k, sp, 1.6, t0=.05, t1=.05, seed=882)
    if spk or happy:                                   # 반짝반짝 (눈가 / 만족)
        pts = [(120, -235, 18), (-15, -240, 13), (150, -175, 11)] if spk else [(125, -225, 15), (-45, -220, 11)]
        for i, (ax, ay, r_) in enumerate(pts):
            sx_, sy_ = T([(ax, ay)])[0]; s_ = r_*(1 + .35*math.sin(d*.8 + i))
            st = np.array([(0, -s_*2), (s_*.4, -s_*.4), (s_*2, 0), (s_*.4, s_*.4), (0, s_*2), (-s_*.4, s_*.4), (-s_*2, 0), (-s_*.4, -s_*.4)]) + [sx_, sy_]
            k.set_source_rgba(*hexc('#ffe9a0')); path(k, st); k.fill(); k.set_source_rgba(*INK); ribbon(k, np.vstack([st, st[:1]]), 1.4, t0=.05, t1=.05, seed=890 + i)
    return berry_xy

# ------------------------------------------------------------------ 합성
G = {}
def frame(f):
    bg, bp, ba = G['layers']
    d = f - f % 2
    st = bird_state(d); bx = st['x'] if st is not None and st['pose'] == 'perch' else X_LAND
    dy = load(d)*bend_w(XX, bx)*(np.abs(YY - (CANE[0, 1] + (CANE[-1, 1] - CANE[0, 1])*XX/W)) < 420)
    t = d/FPS
    fy = 1.2*np.sin(2*math.pi*t*1.1 + XX*.02 + YY*.03); fx = 1.0*np.sin(2*math.pi*t*.9 + YY*.025)
    img = bg
    b1, b2 = warp(bp, fx, dy + fy), warp(ba, fx, dy + fy)
    img = img*(1 - b2) + b1
    cs, k = new(2); draw_frame(k, d)
    cp, ca = cel_down(cs)
    img = over(img, cp, ca, warm=(W*.15, 140, 1900, .14, '#ffcc80'))
    z = 1 + .07*ease(f/(N - 1))
    M = np.float32([[z, 0, (1 - z)*1120], [0, z, (1 - z)*560]])
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = finish(img, vig=.15, seed=77 + d)
    cv2.imwrite(os.path.join(FR, f'{f:04d}.png'), out[..., ::-1])
    return f

# ------------------------------------------------------------------ 소리: 자연의 소리만
SR = 48000
def render_audio(fn):
    n = int(SR*N/FPS); t = np.arange(n)/SR; out = np.zeros(n)
    rng = np.random.default_rng(31)
    def lp(x, k_): return np.convolve(x, np.ones(k_)/k_, 'same')
    def place(sig, t0, gain):
        i = int(t0*SR); j = min(n, i + len(sig)); out[i:j] += sig[:j-i]*gain
    def tap(L_s, decay, smooth):
        L = int(L_s*SR); x = lp(rng.standard_normal(L), smooth)*np.exp(-np.arange(L)/(SR*decay)); return x/np.abs(x).max()
    def chirp(f0, f1, dur, vib=120):
        tt = np.arange(int(dur*SR))/SR; fr = np.linspace(f0, f1, len(tt)) + vib*np.sin(2*math.pi*38*tt)
        return np.sin(2*math.pi*np.cumsum(fr)/SR)*np.minimum(1, tt/.005)*np.linspace(1, 0, len(tt))**1.3
    def flap(): L = int(.06*SR); return lp(rng.standard_normal(L), 9)*np.hanning(L)
    wn = rng.standard_normal(n)
    br = np.cumsum(wn); br -= np.convolve(br, np.ones(4800)/4800, 'same'); br /= np.abs(br).max()
    out += br*.05
    for t0, f0, f1, g in [(.3, 3300, 4200, .02), (4.6, 3200, 4000, .018)]:
        place(chirp(f0, f1, .07), t0, g)
    for d in range(FLY0, FLARE_F, 2):
        if (d//2) % 4 == 0: place(flap(), d/FPS, .3)
    for i in range(4): place(flap(), FLARE_F/FPS + i*.06, .45)
    place(tap(.05, .012, 4), TOUCH_F/FPS, .3)                                             # 톡 (착지)
    L = int(.8*SR); rs = rng.standard_normal(L)*(rng.uniform(size=L) < .08); rs = lp(rs, 30)*np.linspace(1, 0, L)**1.5
    place(rs, TOUCH_F/FPS, .7)                                                            # 잎 흔들림
    place(chirp(3600, 4600, .09, 60), (EEK_F + 1)/FPS, .1)                                 # 삐!
    place(tap(.04, .01, 4), HOP_F/FPS, .12); place(tap(.05, .012, 4), HOP_END/FPS, .2)    # 깡충, 톡
    place(chirp(3000, 4300, .08), (SEE_F + 5)/FPS, .08); place(chirp(3400, 4500, .07), (SEE_F + 8)/FPS, .07)   # 신나는 짹짹
    place(tap(.03, .004, 2), PECK_F/FPS, .3)                                              # 콕
    L = int(.6*SR); rs = rng.standard_normal(L)*(rng.uniform(size=L) < .08); rs = lp(rs, 30)*np.linspace(1, 0, L)**1.5
    place(rs, PECK_F/FPS, .45)                                                            # 잔가지 출렁
    L = int(.12*SR); tt = np.arange(L)/SR
    place(np.sin(2*math.pi*np.cumsum(np.linspace(300, 140, L))/SR)*np.sin(np.pi*tt/tt[-1])**2, (GULP_F + 1)/FPS, .1)   # 꿀꺽
    for i, (f0, f1) in enumerate([(3200, 4000), (3600, 4400), (3300, 4600)]):             # 만족한 지저귐
        place(chirp(f0, f1, .07), (GULP_F + 12)/FPS + i*.13, .07)
    out[:int(.1*SR)] *= np.linspace(0, 1, int(.1*SR)); out[-int(.25*SR):] *= np.linspace(1, .5, int(.25*SR))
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
    render_audio(os.path.join(OUT, 'cut8.wav'))
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(FPS), '-i', os.path.join(FR, '%04d.png'), '-i', os.path.join(OUT, 'cut8.wav'),
                    '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart',
                    os.path.join(OUT, 'cut8.mp4')], check=True)
    shutil.rmtree(FR)
    print('video/cut8.mp4 ok')
