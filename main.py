"""
PPT Hand Gesture Controller — Swipe Detection
=============================================
Mac 손쉬운 사용(Accessibility) 권한 필요:
  시스템 설정 → 개인 정보 보호 및 보안 → 손쉬운 사용 → 터미널(또는 실행 앱) 허용
  권한 없이 실행하면 pyautogui 키 입력이 무시됩니다.

실행:
  uv run python main.py
"""

import sys
import time
import textwrap
import urllib.request
import subprocess
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# ---------------------------------------------------------------------------
# 설정 상수
# ---------------------------------------------------------------------------
SWIPE_THRESHOLD: float = 0.12   # 화면 너비 대비 이동 비율 (0.0 ~ 1.0)
COOLDOWN: float = 1.0            # 연속 입력 방지 쿨다운 (초)
WEBCAM_INDEX: int = 0            # 웹캠 디바이스 인덱스
WINDOW_TITLE: str = "PPT Gesture Controller (q: 종료)"

# MediaPipe 모델 파일
MODEL_PATH = Path(__file__).parent / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# MediaPipe HandLandmarker 설정
MAX_NUM_HANDS: int = 1
MIN_HAND_DETECTION_CONFIDENCE: float = 0.7
MIN_HAND_PRESENCE_CONFIDENCE: float = 0.6
MIN_TRACKING_CONFIDENCE: float = 0.6

# 손바닥 중심 랜드마크 인덱스 (MIDDLE_FINGER_MCP) — 위치 추적 기준점
PALM_LANDMARK_INDEX: int = 9

# 손가락 tip / pip 랜드마크 인덱스 쌍 (접힘 판별용)
# (tip_idx, pip_idx) : tip.y < pip.y → 펴짐, tip.y >= pip.y → 접힘
_FINGER_TIP_PIP = {
    "index":  (8,  6),
    "middle": (12, 10),
    "ring":   (16, 14),
    "pinky":  (20, 18),
}

# 손 뼈대 연결 정의 (MediaPipe Hand topology)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

# HUD 텍스트 설정
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE: float = 1.2
FONT_THICKNESS: int = 3
COLOR_GREEN = (50, 220, 50)
COLOR_BLUE = (50, 100, 220)
COLOR_RED = (30, 30, 220)
COLOR_WHITE = (255, 255, 255)
COLOR_YELLOW = (0, 220, 220)

# HUD 표시 지속 시간 (초)
HUD_DISPLAY_DURATION: float = 0.8


# ---------------------------------------------------------------------------
# 제스처 판별
# ---------------------------------------------------------------------------
def is_pointing(landmarks) -> bool:
    """검지만 펴고 나머지(중지·약지·소지)는 접힌 상태인지 확인합니다."""
    tip, pip = _FINGER_TIP_PIP["index"]
    index_extended = landmarks[tip].y < landmarks[pip].y

    others_folded = all(
        landmarks[t].y >= landmarks[p].y
        for finger, (t, p) in _FINGER_TIP_PIP.items()
        if finger != "index"
    )
    return index_extended and others_folded


def is_right_hand(handedness_list) -> bool:
    """사용자의 오른손인지 확인합니다.

    프레임을 좌우 반전(거울 모드)했기 때문에 MediaPipe가 'Left'로 분류한 손이
    실제 사용자의 오른손입니다.
    """
    return handedness_list[0].category_name == "Left"


# ---------------------------------------------------------------------------
# 키 입력 전송
# ---------------------------------------------------------------------------
# key code 124 = 오른쪽 화살표, 123 = 왼쪽 화살표 (macOS Quartz 기준)
_KEY_CODES = {"right": 124, "left": 123}


def _press_key(key: str) -> None:
    """
    osascript(AppleScript)를 통해 시스템 키 이벤트를 전송합니다.
    OpenCV 창이 포커스를 갖고 있어도 최전방 앱(PPT 등)으로 전달됩니다.

    주의: macOS 손쉬운 사용(Accessibility) 권한이 필요합니다.
      시스템 설정 → 개인 정보 보호 및 보안 → 손쉬운 사용 → 터미널 허용
    """
    code = _KEY_CODES[key]
    script = (
        f'tell application "System Events" to key code {code}'
    )
    result = subprocess.run(
        ["osascript", "-e", script],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print(f"[WARN] osascript 실패: {result.stderr.strip()}", file=sys.stderr)


# ---------------------------------------------------------------------------
# 모델 다운로드
# ---------------------------------------------------------------------------
def ensure_model() -> None:
    """모델 파일이 없으면 자동으로 다운로드합니다."""
    if MODEL_PATH.exists():
        return
    print(f"[INFO] 모델 파일 다운로드 중: {MODEL_URL}")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"[INFO] 모델 저장 완료: {MODEL_PATH}")
    except Exception as exc:
        raise RuntimeError(f"모델 다운로드 실패: {exc}") from exc


# ---------------------------------------------------------------------------
# 초기화
# ---------------------------------------------------------------------------
def build_landmarker() -> mp_vision.HandLandmarker:
    """HandLandmarker(VIDEO 모드)를 생성하고 반환합니다."""
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=MAX_NUM_HANDS,
        min_hand_detection_confidence=MIN_HAND_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=MIN_HAND_PRESENCE_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )
    return mp_vision.HandLandmarker.create_from_options(options)


def open_camera(index: int) -> cv2.VideoCapture:
    """웹캠을 열고 VideoCapture 객체를 반환합니다."""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(
            f"웹캠(index={index})을 열 수 없습니다. "
            "다른 앱이 카메라를 점유 중이거나 인덱스가 잘못되었습니다."
        )
    return cap


# ---------------------------------------------------------------------------
# 핵심 로직
# ---------------------------------------------------------------------------
class SwipeDetector:
    """프레임별 손 x 좌표 추적 및 스와이프 감지를 담당합니다."""

    def __init__(self) -> None:
        self.start_x: float | None = None  # 스와이프 측정 기준점 (매 프레임 갱신 안 함)
        self.last_action_time: float = 0.0
        self.hud_text: str = ""
        self.hud_color: tuple[int, int, int] = COLOR_WHITE
        self.hud_until: float = 0.0

    def _is_cooled_down(self) -> bool:
        return (time.monotonic() - self.last_action_time) >= COOLDOWN

    def update(self, normalized_x: float | None) -> None:
        """
        normalized_x: 손이 감지된 경우 [0.0, 1.0] 범위의 x 좌표,
                      손이 없으면 None.

        start_x는 손이 처음 등장하거나 스와이프 후에만 갱신한다.
        매 프레임 갱신하면 느린 동작의 delta가 누적되지 않아 감지 불가.
        """
        if normalized_x is None:
            self.start_x = None
            return

        if self.start_x is None:
            self.start_x = normalized_x
            return

        delta = normalized_x - self.start_x

        if abs(delta) >= SWIPE_THRESHOLD and self._is_cooled_down():
            if delta < 0:
                # 오른->왼 스와이프 -> 다음 슬라이드
                print(f"[SWIPE] 다음 슬라이드 → (delta={delta:.3f})", flush=True)
                _press_key("right")
                self._record_action("-> 다음 슬라이드", COLOR_GREEN)
            else:
                # 왼->오른 스와이프 -> 이전 슬라이드
                print(f"[SWIPE] 이전 슬라이드 ← (delta={delta:.3f})", flush=True)
                _press_key("left")
                self._record_action("<- 이전 슬라이드", COLOR_BLUE)

            # 스와이프 후 기준점을 현재 위치로 초기화
            self.start_x = normalized_x

    def _record_action(self, text: str, color: tuple[int, int, int]) -> None:
        self.last_action_time = time.monotonic()
        self.hud_text = text
        self.hud_color = color
        self.hud_until = time.monotonic() + HUD_DISPLAY_DURATION

    def current_hud(self) -> tuple[str, tuple[int, int, int]] | None:
        """현재 표시할 HUD 텍스트와 색상을 반환합니다. 없으면 None."""
        if time.monotonic() < self.hud_until:
            return self.hud_text, self.hud_color
        return None


# ---------------------------------------------------------------------------
# 렌더링 헬퍼
# ---------------------------------------------------------------------------
def draw_hand(frame, landmarks) -> None:
    """랜드마크 좌표를 사용해 손 뼈대를 직접 그립니다."""
    h, w = frame.shape[:2]
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (0, 180, 0), 2)

    for i, pt in enumerate(points):
        color = COLOR_YELLOW if i == PALM_LANDMARK_INDEX else COLOR_WHITE
        radius = 6 if i == PALM_LANDMARK_INDEX else 4
        cv2.circle(frame, pt, radius, color, -1)


def put_hud(frame, text: str, color: tuple[int, int, int]) -> None:
    h, w = frame.shape[:2]
    (tw, _), _ = cv2.getTextSize(text, FONT, FONT_SCALE, FONT_THICKNESS)
    x = (w - tw) // 2
    y = h - 40
    # 그림자 효과
    cv2.putText(frame, text, (x + 2, y + 2), FONT, FONT_SCALE, (0, 0, 0), FONT_THICKNESS + 2)
    cv2.putText(frame, text, (x, y), FONT, FONT_SCALE, color, FONT_THICKNESS)


def put_status(frame, active: bool, right_hand: bool, pointing: bool) -> None:
    """제스처 상태를 화면 좌상단에 표시합니다."""
    lines = [
        ("RIGHT HAND" if right_hand else "right hand", right_hand),
        ("POINTING"   if pointing   else "pointing",   pointing),
    ]
    for i, (text, ok) in enumerate(lines):
        color = COLOR_GREEN if ok else COLOR_RED
        cv2.putText(frame, text, (10, 30 + i * 26), FONT, 0.65, color, 2)

    if active:
        cv2.putText(frame, "ACTIVE", (10, 82), FONT, 0.8, COLOR_GREEN, 2)


# ---------------------------------------------------------------------------
# 메인 루프
# ---------------------------------------------------------------------------
def run() -> None:
    print(textwrap.dedent("""
    +-------------------------------------------+
    |   PPT Hand Gesture Controller             |
    |   오른->왼 스와이프 : 다음 슬라이드 (->)  |
    |   왼->오른 스와이프 : 이전 슬라이드 (<-)  |
    |   q 키 : 종료                             |
    +-------------------------------------------+
    """))

    try:
        ensure_model()
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

    detector = SwipeDetector()

    try:
        cap = open_camera(WEBCAM_INDEX)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

    # VIDEO 모드: 각 프레임에 단조 증가하는 타임스탬프(ms)를 전달해야 함
    start_time_ns = time.monotonic_ns()

    try:
        with build_landmarker() as landmarker:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("[WARN] 프레임을 읽지 못했습니다. 재시도 중...", file=sys.stderr)
                    continue

                # 좌우 반전(거울 모드) — 직관적 조작을 위해 필요
                frame = cv2.flip(frame, 1)

                # BGR -> RGB 변환
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # MediaPipe Tasks API: VIDEO 모드는 단조 증가 타임스탬프 필수
                timestamp_ms = (time.monotonic_ns() - start_time_ns) // 1_000_000
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                hand_detected = bool(result.hand_landmarks)
                normalized_x: float | None = None
                right_hand = False
                pointing = False

                if hand_detected:
                    landmarks = result.hand_landmarks[0]
                    handedness = result.handedness[0]
                    right_hand = is_right_hand(handedness)
                    pointing = is_pointing(landmarks)
                    draw_hand(frame, landmarks)

                    # 오른손 + 검지 포인팅일 때만 스와이프 감지 활성화
                    if right_hand and pointing:
                        normalized_x = landmarks[PALM_LANDMARK_INDEX].x

                detector.update(normalized_x)

                # HUD 렌더링
                active = right_hand and pointing
                put_status(frame, active, right_hand, pointing)
                hud = detector.current_hud()
                if hud:
                    put_hud(frame, hud[0], hud[1])

                cv2.imshow(WINDOW_TITLE, frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("종료되었습니다.")


if __name__ == "__main__":
    run()
