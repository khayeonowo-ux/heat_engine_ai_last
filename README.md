# 스털링 엔진 AI 열효율 탐구

## 기능
- Tavily로 재료 관련 웹 자료 검색
- OpenRouter 무료 모델(`openrouter/free`)로 검색 결과의 물성값·조건·출처 추출
- 사용자가 원문을 확인하고 물성값을 직접 승인
- 승인된 물성 평균과 엔진 조건을 실험 데이터 기반 RandomForest에 입력
- 논문 출처 단위 분할 검증(MAE)

## 실행
```bash
pip install -r requirements.txt
streamlit run app.py
```

## API 키
Streamlit Cloud의 앱 설정 > Secrets에 다음을 등록:
```toml
TAVILY_API_KEY = "..."
OPENROUTER_API_KEY = "..."
OPENROUTER_MODEL = "openrouter/free"   # 선택 사항, 생략하면 기본값 openrouter/free
```

- `OPENROUTER_API_KEY`는 https://openrouter.ai 에서 발급합니다(무료 모델만 쓰면 결제 수단 없이 사용 가능).
- `openrouter/free`는 사용 가능한 무료 모델 중 하나를 OpenRouter가 자동으로 골라 줍니다. 요청마다 모델이 달라질 수 있어, 앱은 실제로 사용된 모델명을 화면에 표시합니다.
- 특정 무료 모델로 고정하고 싶으면 `OPENROUTER_MODEL`에 `모델명:free` 형식의 ID를 넣으세요.
- 무료 모델은 요청 횟수 제한이 있습니다(작성 시점 안내 기준: 분당 20회, 크레딧을 구매하지 않은 계정은 하루 50회). 실패한 요청도 횟수에 포함될 수 있으니 분석 버튼을 연속으로 누르지 마세요.

로컬에서는 `.streamlit/secrets.toml.example`을 `.streamlit/secrets.toml`로 복사하고 키를 입력하세요.
실제 키가 포함된 secrets.toml은 GitHub에 올리지 마세요.

## 머신러닝 데이터
`research_data_template.csv`를 내려받아 실제 논문·실험 데이터로 채우세요.
최소 10개 이상의 완전한 행과 3개 이상의 출처가 필요합니다.
모델은 재료 물성 평균(k, cp, rho)을 입력 변수로 사용합니다.
현재는 여러 부품의 물성값을 단순 평균하므로, 부품별 형상·질량·열접촉 면적을 반영하는 물리 모델은 아닙니다.
데이터가 충분하지 않으면 예측하지 않습니다.

## 주의
- AI 추출값은 원문을 대체하지 않습니다. 출처 링크와 단위, 온도 조건을 직접 검토하세요.
- 검색된 재료 물성은 실제 엔진 효율 측정값이 아닙니다.
- 실험 데이터의 출처·조건이 일관되지 않으면 모델 성능과 일반화 가능성이 낮습니다.
- 무료 모델은 품질과 응답 형식이 일정하지 않을 수 있습니다. 같은 검색이라도 결과가 달라질 수 있으니 출처 원문으로 반드시 확인하세요.
- API 무료 사용량과 모델명은 서비스 제공자의 정책에 따라 변경될 수 있습니다.
