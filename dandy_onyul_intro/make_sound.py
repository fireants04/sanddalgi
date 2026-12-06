"""인트로 소리 (5초): 판 지직거림, 톤암 소리, 바늘 내려앉음, 잔잔한 피아노 화음과 세 음 멜로디. 모두 합성.
사용법: python3 make_sound.py -> intro.wav"""
import math, wave, numpy as np
from scipy.signal import fftconvolve
SR, DUR = 48000, 5.0
n = int(SR*DUR); t = np.arange(n)/SR; out = np.zeros(n); rng = np.random.default_rng(5)
def lp(x, k): return np.convolve(x, np.ones(k)/k, 'same')
def place(sig, t0, g=1.0):
    i = int(t0*SR); j = min(n, i + len(sig)); out[i:j] += sig[:j - i]*g
def hz(m): return 440*2**((m - 69)/12)
def piano(m, dur=3.5, vel=1.0):
    tt = np.arange(int(dur*SR))/SR; f0 = hz(m); s = np.zeros_like(tt)
    for h, a in ((1, 1), (2, .42), (3, .16), (4, .08), (5, .035), (6, .02)):
        s += a*np.sin(2*math.pi*f0*h*tt*(1 + .00035*h*h))*np.exp(-tt*(1.1 + .8*h))
    s += .25*np.sin(2*math.pi*f0*tt)*np.exp(-tt*.5)          # 오래 남는 울림
    return s*np.minimum(1, tt/.004)*vel
# 판 지직거림: 처음부터 끝까지, 바늘이 닿은 뒤엔 조금 더 가깝게
crk = rng.standard_normal(n)*(rng.uniform(size=n) < .0009); crk = lp(crk, 3)
pops = rng.standard_normal(n)*(rng.uniform(size=n) < .00012); pops = lp(pops, 6)
hiss = lp(rng.standard_normal(n), 3) - lp(rng.standard_normal(n), 30)
env = np.interp(t, [0, .3, 1.75, 1.85, 4.6, 5], [0, .6, .6, 1, 1, .7])
out += (crk*.9 + pops*1.4 + hiss*.035)*env*.5
# 톤암: 들어올 때 기계 소리, 내려앉을 때 툭
for t0, g in ((.9, .06), (1.58, .05)):
    L = int(.03*SR); place(lp(rng.standard_normal(L), 3)*np.exp(-np.linspace(0, 8, L)), t0, g)
L = int(.25*SR); tt = np.arange(L)/SR
place(np.sin(2*math.pi*62*tt)*np.exp(-tt*22) + .6*lp(rng.standard_normal(L), 2)*np.exp(-tt*120), 1.80, .16)
# 피아노: 바늘이 닿으면 Fmaj9 화음을 아래에서 위로 굴려 치고, 로고가 자리 잡을 때 세 음
for i, m in enumerate((41, 48, 57, 64, 67)):
    place(piano(m, 3.4, .30 - .025*i), 1.86 + i*.045)
for t0, m, v in ((2.75, 72, .17), (3.12, 76, .15), (3.5, 79, .16)):
    place(piano(m, 2.2, v), t0)
# 잔향과 아주 약한 테이프 흔들림
ir_t = np.arange(int(1.8*SR))/SR
ir = rng.standard_normal(len(ir_t))*np.exp(-ir_t*3.0); ir = lp(ir, 10); ir /= np.abs(ir).sum()/5
L_ = fftconvolve(out, ir)[:n]; R_ = fftconvolve(out, np.roll(ir, 173))[:n]
st = np.stack([out*.85 + L_*.45, out*.85 + R_*.45], 1)
st *= np.interp(t, [0, .04, 4.55, 5], [0, 1, 1, 0])[:, None]
st = np.tanh(st*1.3); st *= .71/np.abs(st).max()
with wave.open('intro.wav', 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((st*32767).astype(np.int16).tobytes())
print('intro.wav ok')
