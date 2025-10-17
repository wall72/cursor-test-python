# PyTorch MNIST 예제 프로젝트

이 프로젝트는 PyTorch를 사용하여 MNIST 손글씨 숫자 인식 모델을 학습하는 예제입니다.

## 프로젝트 개요

- **목적**: PyTorch를 사용한 딥러닝 모델 학습 예제
- **데이터셋**: MNIST (Modified National Institute of Standards and Technology)
- **모델**: 3층 완전연결 신경망 (Fully Connected Neural Network)
- **성능**: 테스트 정확도 97.39%

## 환경 설정

### 가상환경 생성 및 활성화

```bash
# 가상환경 생성
python -m venv .venv

# 가상환경 활성화 (Windows)
.venv\Scripts\Activate.ps1

# 가상환경 활성화 (Linux/Mac)
source .venv/bin/activate
```

### 필요한 패키지 설치

```bash
pip install torch torchvision torchaudio matplotlib
```

## 프로젝트 구조

```
cursor-test-python/
├── .venv/                 # Python 가상환경
├── .gitignore            # Git 무시 파일 목록
├── mnist_example.py      # 메인 MNIST 예제 코드
├── mnist_model.pth       # 학습된 모델 파일 (자동 생성)
├── data/                 # MNIST 데이터셋 (자동 생성)
└── README.md             # 프로젝트 설명서
```

## 사용법

### 1. 환경 설정
```bash
# 가상환경 활성화
.venv\Scripts\Activate.ps1

# 필요한 패키지 설치
pip install torch torchvision torchaudio matplotlib
```

### 2. 모델 학습 및 테스트
```bash
python mnist_example.py
```

## 코드 설명

### 모델 구조
```python
class SimpleNet(nn.Module):
    def __init__(self):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(28 * 28, 128)  # 입력층: 784 → 128
        self.fc2 = nn.Linear(128, 64)       # 은닉층: 128 → 64
        self.fc3 = nn.Linear(64, 10)        # 출력층: 64 → 10
        self.dropout = nn.Dropout(0.2)      # 드롭아웃 (과적합 방지)
```

### 주요 기능
- **자동 데이터 다운로드**: MNIST 데이터셋 자동 다운로드 및 전처리
- **시각화**: 학습 데이터 샘플 이미지 표시
- **학습 진행상황**: 에포크별 손실값과 정확도 출력
- **모델 저장**: 학습된 모델을 `.pth` 파일로 저장
- **성능 평가**: 테스트 데이터셋에서 최종 정확도 측정

## 학습 결과

- **학습 에포크**: 5
- **배치 크기**: 64
- **학습률**: 0.001
- **최종 테스트 정확도**: 97.39%
- **최종 테스트 손실**: 0.0807

### 에포크별 성능
| 에포크 | 학습 정확도 | 학습 손실 |
|--------|-------------|-----------|
| 1      | 89.28%      | 0.3547    |
| 2      | 94.86%      | 0.1719    |
| 3      | 95.91%      | 0.1359    |
| 4      | 96.44%      | 0.1163    |
| 5      | 96.85%      | 0.1037    |

## Git 설정

### 사용자 정보
- **사용자명**: wall72_hanwha
- **이메일**: wall72@hanwha.com

### .gitignore 포함 내용
- Python 관련 파일 (__pycache__, *.pyc 등)
- 가상환경 폴더 (.venv)
- PyTorch 모델 파일 (*.pth, *.pt)
- 데이터 폴더 (data/, datasets/)
- 이미지 파일 (*.jpg, *.png, *.gif 등)
- IDE 설정 파일 (.vscode/, .idea/)
- OS 생성 파일 (.DS_Store, Thumbs.db 등)

## 요구사항

- Python 3.7+
- PyTorch 2.0+
- torchvision
- torchaudio
- matplotlib
- numpy

## 라이선스

이 프로젝트는 교육 목적으로 제작되었습니다.

## 작성자

- **이름**: wall72_hanwha
- **이메일**: wall72@hanwha.com
- **작성일**: 2024년

---

## 실행 예시

```bash
# 가상환경 활성화
.venv\Scripts\Activate.ps1

# MNIST 예제 실행
python mnist_example.py
```

실행하면 다음과 같은 과정을 거칩니다:
1. MNIST 데이터셋 자동 다운로드
2. 샘플 이미지 8개 시각화
3. 5 에포크 동안 모델 학습
4. 테스트 데이터셋에서 성능 평가
5. 학습된 모델을 `mnist_model.pth`로 저장
