# CartPole RL Starter

Gymnasium 기반 CartPole 강화학습 입문용 최소 프로젝트입니다.

이 예제는 딥러닝 프레임워크 없이 NumPy로 Q-learning을 구현합니다. 연속 상태인 CartPole 관측값을 구간으로 나누고, 각 구간 상태에 대해 행동별 Q 값을 학습합니다.

## 설치

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

필요한 패키지는 `requirements.txt`에 정리되어 있습니다.

- `gymnasium[classic-control]`: CartPole 환경과 GUI 렌더링에 필요한 classic-control 의존성
- `numpy`: Q-table 계산과 행동 선택

## 실행 순서

1. 랜덤 정책 기준점 확인

```powershell
python -m cartpole_rl.random_agent
```

2. Q-learning 학습

```powershell
python -m cartpole_rl.train
```

3. 학습된 Q-table 평가

```powershell
python -m cartpole_rl.evaluate
```

4. GUI 창으로 학습된 모델 플레이 보기

```powershell
python -m cartpole_rl.evaluate_gui
```

`evaluate.py`와 `evaluate_gui.py`는 `models/q_table.pkl` 파일을 읽습니다. 먼저 학습을 실행하거나 이미 생성된 모델 파일을 준비해야 합니다.

## 파일 역할

- `requirements.txt`: 프로젝트 실행에 필요한 Python 패키지 목록입니다.
- `.gitignore`: 가상환경, 캐시, 학습 산출물처럼 Git에 넣지 않을 파일을 제외합니다.
- `cartpole_rl/__init__.py`: `cartpole_rl` 폴더를 Python 패키지로 인식하게 합니다.
- `cartpole_rl/q_learning.py`: 상태 이산화, Q-table 생성, 행동 선택 같은 공통 Q-learning 로직입니다.
- `cartpole_rl/random_agent.py`: 학습 전 랜덤 행동으로 CartPole 환경을 실행해 기준 성능을 확인합니다.
- `cartpole_rl/train.py`: Q-learning으로 CartPole 정책을 학습하고 `models/q_table.pkl`에 저장합니다.
- `cartpole_rl/evaluate.py`: 저장된 Q-table을 불러와 greedy 정책으로 성능을 측정합니다.
- `cartpole_rl/evaluate_gui.py`: 저장된 Q-table을 불러와 `render_mode="human"` GUI 창에서 3 episode를 재생합니다.
