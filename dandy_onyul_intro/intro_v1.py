"""DANDY ONYUL 채널 인트로 (5초, 1920x1080, 30fps, 소리 포함). 따뜻하고 차분하게.
등불빛 같은 호박색 배경에 빛망울이 천천히 떠다니고, 금빛 선이 DO 모노그램을 그려 낸 뒤
채널명 "DANDY ONYUL"과 슬로건 "Warm Melodies, Timeless Stories"가 차례로 떠오른다.
소리: 부드러운 피아노풍 화음 아르페지오와 잔잔한 패드, 잔향. 모두 코드로 합성.
사용법: python3 intro_v1.py  ->  dandy_onyul_intro_v1.mp4"""
import os, sys, math, wave, subprocess, shutil
from multiprocessing import Pool
import numpy as np, cv2, cairo

W, H, FPS, N = 1920, 1080, 30, 150
FR = 'frames'; OUT = 'dandy_onyul_intro_v1.mp4'
GOLD = (0.93, 0.78, 0.50); CREAM = (0.98, 0.93, 0.84)
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)

def ease(t): t = min(1, max(0, t)); return t*t*(3 - 2*t)
def eo(t): t = min(1, max(0, t)); return 1 - (1 - t)**3
def seg(f, a, b): return (f - a)/(b - a)

# ------------------------------------------------------------------ 배경 (한 번만)
def background():
    c = np.array([(.16, .09, .055)], np.float32)                     # 짙은 고동색
    warm = np.array([(.62, .38, .19)], np.float32)                  # 등불빛 호박색
    r = np.hypot((XX - W*.5)/W, (YY - H*.46)/H*1.15)
    t = np.clip(1 - r/0.62, 0, 1)**1.6
    img = c*(1 - t[..., None]) + warm*t[..., None]
    q = np.random.default_rng(3)                                    # 종이 같은 얼룩
    mot = sum(cv2.resize(q.standard_normal((H//s + 1, W//s + 1)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)*a
              for s, a in ((180, .5), (60, .3), (18, .2)))
    img *= (1 + .035*mot[..., None])
    return img

Q = np.random.default_rng(7)
BOKEH = [(Q.uniform(0, W), Q.uniform(0, H), Q.uniform(18, 70), Q.uniform(.04, .13), Q.uniform(-.25, .25), Q.uniform(-.5, -.1), Q.uniform(0, 6.3)) for _ in range(34)]
def bokeh(f):
    s = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H); k = cairo.Context(s)
    for x, y, r, a, vx, vy, ph in BOKEH:
        x = (x + vx*f*2) % (W + 200) - 100; y = (y + vy*f*2) % (H + 200) - 100
        aa = a*(.7 + .3*math.sin(f*.06 + ph))
        g = cairo.RadialGradient(x, y, 0, x, y, r)
        g.add_color_stop_rgba(0, 1, .82, .55, aa); g.add_color_stop_rgba(.7, 1, .8, .5, aa*.8); g.add_color_stop_rgba(1, 1, .78, .5, 0)
        k.set_source(g); k.arc(x, y, r, 0, 2*math.pi); k.fill()
    a = np.ndarray((H, W, 4), np.uint8, s.get_data()).astype(np.float32)/255
    return a[..., 2::-1], a[..., 3:]

# ------------------------------------------------------------------ DO 모노그램 (글자 외곽선을 선으로 그려 나간다)
MX, MY, MS = W/2, 400, 340
def glyph_paths():
    s = cairo.ImageSurface(cairo.FORMAT_ARGB32, 10, 10); k = cairo.Context(s)
    k.select_font_face('Caladea', cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL); k.set_font_size(MS)
    polys = []; groups = []
    for ch, dx in (('D', -.45), ('O', -.09)):
        ext = k.text_extents(ch)
        k.new_path(); k.move_to(MX + dx*MS - ext.x_bearing, MY + ext.height/2 - (ext.height + ext.y_bearing)); k.text_path(ch)
        cur = []
        for typ, pts in k.copy_path_flat():
            if typ == cairo.PATH_MOVE_TO:
                if len(cur) > 1: polys.append(np.array(cur))
                cur = [pts]
            elif typ == cairo.PATH_LINE_TO: cur.append(pts)
            elif typ == cairo.PATH_CLOSE_PATH and cur: cur.append(cur[0])
        if len(cur) > 1: polys.append(np.array(cur))
        groups.append(len(polys))
    ring = np.array([(MX + 250*math.cos(t), MY + 250*math.sin(t)) for t in np.linspace(-math.pi/2, 1.5*math.pi, 240)])
    return polys, ring, groups
POLYS, RING, GROUPS = glyph_paths()

def partial(k, pts, t):
    if t <= 0: return
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]; L = d[-1]*t
    k.move_to(*pts[0])
    for i in range(1, len(pts)):
        if d[i] <= L: k.line_to(*pts[i])
        else:
            u = (L - d[i-1])/max(1e-6, d[i] - d[i-1]); k.line_to(*(pts[i-1] + (pts[i] - pts[i-1])*u)); break

def text_center(k, s, y, size, face='Caladea', slant=cairo.FONT_SLANT_NORMAL, weight=cairo.FONT_WEIGHT_NORMAL, track=0.0):
    k.select_font_face(face, slant, weight); k.set_font_size(size)
    ws = [k.text_extents(ch).x_advance for ch in s]; total = sum(ws) + track*(len(s) - 1)
    x = W/2 - total/2; out = []
    for ch, w in zip(s, ws): out.append((ch, x)); x += w + track
    return out

def gold_layer(f):
    """금빛 요소를 한 장에: 모노그램 선·채움, 채널명, 구분선, 슬로건."""
    s = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H); k = cairo.Context(s)
    k.set_line_cap(cairo.LINE_CAP_ROUND); k.set_line_join(cairo.LINE_JOIN_ROUND)
    # 원: 0.2~1.4초에 한 바퀴
    k.set_source_rgba(*GOLD, .85); k.set_line_width(3); partial(k, RING, eo(seg(f, 6, 42))); k.stroke()
    # 글자 외곽선: 0.4~1.7초
    t = eo(seg(f, 12, 52))
    for p in POLYS: partial(k, p, t)
    k.set_source_rgba(*GOLD, 1); k.set_line_width(3.2); k.stroke()
    # 채움: 1.4~2.2초에 차오름
    fa = ease(seg(f, 42, 66))
    if fa > 0:
        k.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
        g = cairo.LinearGradient(MX - 200, MY - 160, MX + 200, MY + 160)
        g.add_color_stop_rgba(0, .98, .85, .58, .9*fa); g.add_color_stop_rgba(1, .80, .58, .32, .9*fa)
        for a0, a1 in ((0, GROUPS[0]), (GROUPS[0], GROUPS[1])):   # D와 O를 따로 채워 겹친 곳이 비지 않게
            k.new_path()
            for p in POLYS[a0:a1]:
                k.move_to(*p[0]); [k.line_to(*q) for q in p[1:]]; k.close_path()
            k.set_source(g); k.fill()
        k.set_fill_rule(cairo.FILL_RULE_WINDING)
        k.set_source_rgba(.42, .26, .12, .9*fa); k.set_line_width(2.4)   # O가 D 위에 겹친 테두리
        for p in POLYS[GROUPS[0]:]: partial(k, p, 1)
        k.stroke()
    # 채널명: 2.0~3.0초에 한 글자씩
    letters = text_center(k, 'DANDY ONYUL', 0, 104, weight=cairo.FONT_WEIGHT_BOLD, track=30)
    for i, (ch, x) in enumerate(letters):
        u = eo(seg(f, 60 + i*2.6, 60 + i*2.6 + 16))
        if u <= 0 or ch == ' ': continue
        k.select_font_face('Caladea', cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD); k.set_font_size(104)
        k.move_to(x + (1 - u)*6, 790 + (1 - u)*22); k.set_source_rgba(*CREAM, u); k.show_text(ch)
    # 구분선: 2.8~3.4초에 가운데서 양옆으로
    lw = 260*eo(seg(f, 84, 104))
    if lw > 0:
        k.set_source_rgba(*GOLD, .8); k.set_line_width(2); k.move_to(W/2 - lw, 838); k.line_to(W/2 + lw, 838); k.stroke()
        k.arc(W/2, 838, 4.5*eo(seg(f, 84, 94)), 0, 2*math.pi); k.fill()
    # 슬로건: 3.0~3.8초
    u = ease(seg(f, 92, 116))
    if u > 0:
        k.set_source_rgba(.97, .85, .62, u)
        for ch, x in text_center(k, 'Warm Melodies, Timeless Stories', 0, 58, slant=cairo.FONT_SLANT_ITALIC, track=3):
            k.move_to(x, 920 + (1 - u)*10); k.show_text(ch)
    a = np.ndarray((H, W, 4), np.uint8, s.get_data()).astype(np.float32)/255
    return a[..., 2::-1], a[..., 3:]

def sheen(f):
    """3.6~4.4초: 모노그램 위로 빛이 비스듬히 한 번 지나간다."""
    u = seg(f, 108, 132)
    if not 0 < u < 1: return 0
    x0 = MX - 320 + 640*ease(u)
    band = np.exp(-(((XX - x0) + (YY - MY)*.5)/60)**2)
    box = (np.abs(XX - MX) < 260) & (np.abs(YY - MY) < 240)
    return (band*box*math.sin(u*math.pi))[..., None]

G = {}
def frame(f):
    img = G['bg'].copy()
    bp, ba = bokeh(f); img = img*(1 - ba*.5) + bp*.5 + bp*.25
    gp, ga = gold_layer(f)
    glow = cv2.GaussianBlur(gp, (0, 0), 22)*(.22 + .14*ease(seg(f, 42, 70)))
    img = img*(1 - ga) + gp + glow
    sh = sheen(f)
    if not isinstance(sh, int): img = img + sh*ga*.6
    z = 1 + .035*ease(f/(N - 1))                                    # 아주 천천히 다가간다
    M = np.float32([[z, 0, (1 - z)*W/2], [0, z, (1 - z)*H/2]])
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    v = np.clip(1 - .55*(np.hypot((XX - W/2)/W, (YY - H/2)/H)*1.3)**2, 0, 1)[..., None]   # 비네트
    img *= v
    img += np.random.default_rng(f).standard_normal((H, W, 1)).astype(np.float32)*.012   # 필름 입자
    fade = ease(seg(f, 0, 12))*(1 - ease(seg(f, 132, 149)))         # 처음엔 어둠에서, 끝엔 어둠으로
    img *= fade
    cv2.imwrite(os.path.join(FR, f'{f:04d}.png'), (np.clip(img, 0, 1)[..., ::-1]*255 + .5).astype(np.uint8))
    return f

# ------------------------------------------------------------------ 소리: 피아노풍 아르페지오 + 패드 + 잔향
SR = 48000
def render_audio(fn):
    n = int(SR*N/FPS); out = np.zeros(n); rng = np.random.default_rng(11)
    def hz(m): return 440*2**((m - 69)/12)
    def note(m, dur, g):
        t = np.arange(int(dur*SR))/SR; f0 = hz(m); s = np.zeros_like(t)
        for h, a in ((1, 1), (2, .38), (3, .14), (4, .07), (5, .03)):
            s += a*np.sin(2*math.pi*f0*h*t*(1 + .0004*h))*np.exp(-t*(1.6 + .9*h))
        s *= np.minimum(1, t/.006)
        return s*g
    def place(sig, t0):
        i = int(t0*SR); j = min(n, i + len(sig)); out[i:j] += sig[:j - i]
    # Fmaj9 아르페지오: 원이 그려지는 동안 위로, 채널명이 뜰 때 화음
    for t0, m, g in [(.25, 53, .30), (.55, 60, .26), (.85, 64, .24), (1.15, 67, .22), (1.45, 72, .2), (1.8, 76, .16),
                     (2.05, 41, .26), (2.05, 53, .2), (2.06, 57, .18), (2.07, 64, .16), (2.08, 69, .15),
                     (3.0, 79, .09), (3.2, 84, .07), (3.45, 81, .07)]:
        place(note(m, 3.2, g), t0)
    t = np.arange(n)/SR                                             # 잔잔한 패드
    pad = sum(np.sin(2*math.pi*hz(m)*t + rng.uniform(0, 6))*(1 + .15*np.sin(2*math.pi*.3*t + i)) for i, m in enumerate((53, 57, 60, 64)))
    out += pad*.022*np.interp(t, [0, 1.5, 3.8, 5], [0, 1, 1, 0])
    ir_t = np.arange(int(2.2*SR))/SR                                # 잔향
    ir = rng.standard_normal(len(ir_t))*np.exp(-ir_t*2.6); ir = np.convolve(ir, np.ones(12)/12, 'same'); ir /= np.abs(ir).sum()/6
    from scipy.signal import fftconvolve
    L_ = fftconvolve(out, ir)[:n]; R_ = fftconvolve(out, np.roll(ir, 211))[:n]
    st = np.stack([out*.8 + L_*.5, out*.8 + R_*.5], 1)
    st *= np.interp(t, [0, .05, 4.4, 5], [0, 1, 1, 0])[:, None]
    st = np.tanh(st*1.4); st *= .75/np.abs(st).max()
    with wave.open(fn, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((st*32767).astype(np.int16).tobytes())

if __name__ == '__main__':
    os.makedirs(FR, exist_ok=True); G['bg'] = background()
    frames = [int(a) for a in sys.argv[1:]] or list(range(N))
    with Pool(4) as pool:
        for f in pool.imap_unordered(frame, frames):
            if f % 30 == 0: print('frame', f, flush=True)
    if len(frames) < N: raise SystemExit
    render_audio('intro.wav')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(FPS), '-i', os.path.join(FR, '%04d.png'), '-i', 'intro.wav',
                    '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-shortest',
                    '-movflags', '+faststart', OUT], check=True)
    shutil.rmtree(FR); os.remove('intro.wav')
    print(OUT, 'ok')
