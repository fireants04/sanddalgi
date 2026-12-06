# 산딸기

작은 참새가 무심코 남긴 "퐁" 속의 산딸기 씨앗이 자라 꽃을 피우고 열매를 맺고, 그 열매를 다시 참새가 먹는 이야기입니다. 자연은 그렇게 돌고 돕니다.

60초짜리 손그림 스타일 2D 애니메이션을 목표로 하는 작업입니다. 이미지 생성 AI, 이미지 파일, 폰트, 음원 샘플은 하나도 쓰지 않았습니다. 모든 그림과 소리는 이 폴더의 Python 코드에서 나오고, 모든 랜덤 시드가 고정되어 있어서 언제 돌려도 같은 결과가 나옵니다.

이야기와 연출 기획은 [PROMPT.md](PROMPT.md)에 있습니다.

## 지금 있는 것

| 파일 | 내용 |
|---|---|
| **`video/sanddalgi.mp4`** | **최종본: 컷 1~9를 이어 붙인 완성 영상 (약 64초, 2048×1152, 24fps, 소리 포함)** |
| `stills/cut1.png` ~ `cut9.png` | 9컷 시안 (2048×1152) |
| `stills/전체시안.png` | 9컷을 한 장에 모은 것 |
| `video/cut1.mp4` | 컷 1 "도착" 영상 (7초, 24fps, 소리 포함) |
| `video/cut2.mp4` | 컷 2 "선물" 시범 영상 (5초, 24fps, 소리 포함) |
| `video/cut3.mp4` | 컷 3 "씨앗" 영상 (6초, 24fps, 소리 포함) |
| `video/cut4.mp4` | 컷 4 "싹" 영상 (7초, 24fps, 소리 포함) |
| `video/cut5.mp4` | 컷 5 "덤불" 영상 (9초, 24fps, 소리 포함) |
| `video/cut6.mp4` | 컷 6 "꽃" 영상 (약 11.4초, 24fps, 소리 포함) |
| `video/cut7.mp4` | 컷 7 "열매" 영상 (8초, 24fps, 소리 포함) |
| `video/cut8.mp4` | 컷 8 "다시 만나다" 영상 (6초, 24fps, 소리 포함) |
| `video/cut9.mp4` | 컷 9 "다시, 처음" 영상 (5초, 24fps, 소리 포함) |

## 함께 있는 작업

- [`dandy_onyul_intro/`](dandy_onyul_intro/LOG.md): DANDY ONYUL 채널 인트로(5초)와 작업 기록

## 다시 그리기

Python 3과 아래 라이브러리가 필요합니다. 영상을 만들려면 ffmpeg도 필요합니다.

```bash
pip install numpy opencv-python-headless pycairo
```

시안 다시 그리기 (번호를 원하는 컷으로):

```bash
python3 cuts.py 1 2 3 4 5 6 7 8 9
```

컷 영상 다시 만들기 (컷마다 2~7분 걸림):

```bash
python3 video_cut1.py
python3 video_cut2.py
python3 video_cut3.py
python3 video_cut4.py
python3 video_cut5.py
python3 video_cut6.py
python3 video_cut7.py
python3 video_cut8.py
python3 video_cut9.py
```

컷 1~9를 이어 붙여 최종본 만들기:

```bash
python3 make_final.py
```

## 코드 구성

| 파일 | 하는 일 |
|---|---|
| `lib.py` | 공용 그림 도구: 붓 선, 과슈 질감, 하늘·구름·산·언덕·풀밭, 셀 채색, 참새, 벌, 산딸기 줄기·잎·꽃·열매, 필름 마감 |
| `cuts.py` | 컷 1~9 장면 구성 |
| `video_cut1.py` | 컷 1 애니메이션(비행·착지·가지 반동)과 소리 합성 |
| `video_cut2.py` | 컷 2 애니메이션(2컷 타이밍)과 소리 합성 |
| `video_cut3.py` | 컷 3 애니메이션(똥 자리에서 비를 맞은 씨앗이 뿌리와 싹을 냄)과 자연음 합성 |
| `video_cut4.py` | 컷 4 애니메이션(싹이 고개를 들고 떡잎·첫 잎을 펼침, 아침 햇살)과 자연음 합성 |
| `video_cut5.py` | 컷 5 타임랩스(낮·밤·소나기, 줄기가 뻗어 덤불이 됨, 새가 지나감)와 자연음 합성 |
| `video_cut6.py` | 컷 6 클라이맥스(봉오리, 멈춤, 꽃 한 송이 클로즈업으로 피어남, 연달아 피는 꽃, 금빛 햇살과 꽃가루, 벌)와 자연음 합성 |
| `video_cut7.py` | 컷 7 애니메이션(꽃잎이 흩날리고 열매가 맺혀 빨갛게 익음, 햇빛 반짝)과 자연음 합성 |
| `video_cut8.py` | 컷 8 애니메이션(날아와 앉고, 가시를 피해 깡충, 산딸기를 콕 따 먹음)과 자연음 합성 |
| `make_final.py` | 컷 1~9 영상을 차례로 이어 붙여 최종본 `video/sanddalgi.mp4`를 만듦 (컷 경계의 소리만 아주 짧게 페이드) |
| `video_cut9.py` | 컷 9 애니메이션(노을 속으로 날아가며 "퐁", 씨앗 똥이 언덕에 떨어짐, 종이색→검정 페이드)과 자연음 합성 |

참새나 산딸기 모양을 `lib.py`에서 고치면 모든 컷에 함께 반영됩니다.
