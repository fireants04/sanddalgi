"""산딸기 - 최종본: 컷 1~9 영상을 차례로 이어 붙인다.
컷 경계에서 '틱' 소리가 나지 않도록 소리만 아주 짧게(20ms) 페이드한다. 그림은 그대로 붙인다(컷 편집).
사용법: python3 make_final.py  ->  video/sanddalgi.mp4"""
import subprocess, json
cuts = [f'video/cut{i}.mp4' for i in range(1, 10)]
dur = [float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', c],
                            capture_output=True, text=True, check=True).stdout) for c in cuts]
args, fl = [], []
for i, (c, d) in enumerate(zip(cuts, dur)):
    args += ['-i', c]
    fl.append(f'[{i}:a]afade=t=in:d=0.02,afade=t=out:st={d - .02:.3f}:d=0.02[a{i}]')
fl.append(''.join(f'[{i}:v][a{i}]' for i in range(len(cuts))) + f'concat=n={len(cuts)}:v=1:a=1[v][a]')
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', *args, '-filter_complex', ';'.join(fl), '-map', '[v]', '-map', '[a]',
                '-c:v', 'libx264', '-preset', 'slow', '-crf', '19', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k',
                '-movflags', '+faststart', 'video/sanddalgi.mp4'], check=True)
print('video/sanddalgi.mp4 ok, %.1fs' % sum(dur))
