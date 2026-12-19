import streamlit as st
import pandas as pd
import numpy as np
from material_research import search_material, extract_material_properties, DEFAULT_MODEL
from model import train_and_predict
from physics import carnot_efficiency

st.set_page_config(page_title="스털링 엔진 AI 열효율 탐구", page_icon="♨️", layout="wide")
st.title("♨️ 스털링 엔진 AI 열효율 탐구")
st.caption("웹 자료 조사 · 재료 물성 비교 · 사용자 검토 · 실험 데이터 기반 머신러닝")

st.info(
    "이 앱은 웹에서 찾은 재료 물성값을 AI가 정리하고, 사용자가 출처와 조건을 확인한 뒤 "
    "실험 데이터 기반 모델에 활용하도록 설계되었습니다. 검색 결과 자체가 실험으로 검증된 값은 아닙니다."
)

def get_secret(name):
    try:
        return st.secrets.get(name, "")
    except Exception:
        return ""

TAVILY_KEY = get_secret("TAVILY_API_KEY")
OPENROUTER_KEY = get_secret("OPENROUTER_API_KEY")
OPENROUTER_MODEL = get_secret("OPENROUTER_MODEL") or DEFAULT_MODEL  # 기본값: openrouter/free

if "materials" not in st.session_state:
    st.session_state.materials = {}
if "latest_research" not in st.session_state:
    st.session_state.latest_research = None

with st.sidebar:
    st.header("API 연결 상태")
    st.write("Tavily 검색:", "연결 키 등록됨" if TAVILY_KEY else "키 미등록")
    st.write("OpenRouter AI 분석:", "연결 키 등록됨" if OPENROUTER_KEY else "키 미등록")
    st.caption(f"AI 모델 설정: {OPENROUTER_MODEL}")
    st.caption("키는 앱 코드에 입력하지 말고 Streamlit Secrets에 저장하세요.")
    st.caption("무료 모델은 요청 횟수 제한이 있습니다(약 분당 20회·하루 50회). 필요할 때만 분석 버튼을 누르세요.")
    st.divider()
    st.markdown("**사용 순서**")
    st.markdown("1. 재료 검색\n2. 출처별 물성 비교\n3. 사용할 값 승인\n4. 엔진 조건 입력\n5. 실험 데이터로 예측")

tabs = st.tabs(["① AI 재료 조사", "② 엔진 조건 및 예측", "③ 실험 데이터 안내"])

with tabs[0]:
    st.subheader("AI가 웹 자료를 검색하고 물성값을 비교합니다")
    c1, c2 = st.columns(2)
    with c1:
        component = st.selectbox(
            "조사할 엔진 부품",
            ["실린더", "피스톤", "디스플레이서", "히터", "쿨러", "재생기", "베어링"]
        )
        material = st.text_input("재료명 또는 화학적 조성", placeholder="예: SUS304 / Fe-18Cr-8Ni")
    with c2:
        extra = st.text_input("추가 검색 조건(선택)", placeholder="예: 300 K 부근, 고온용")
        st.markdown("**조사할 물성**")
        st.caption("열전도율, 비열, 밀도, 조사 조건, 출처를 찾아 비교합니다.")

    if st.button("웹 검색 및 AI 분석", type="primary", disabled=not (material.strip() and TAVILY_KEY and OPENROUTER_KEY)):
        try:
            with st.spinner("웹 자료 검색 중..."):
                results = search_material(TAVILY_KEY, material, component, extra)
            if not results:
                st.warning("검색 결과가 없습니다. 재료명이나 조성을 조금 더 구체적으로 입력해 보세요.")
            else:
                with st.spinner("AI가 검색 자료에서 물성값과 조건을 추출하는 중..."):
                    analysis = extract_material_properties(OPENROUTER_KEY, OPENROUTER_MODEL, material, component, results)
                st.session_state.latest_research = {
                    "component": component, "material": material, "results": results, "analysis": analysis
                }
        except Exception as e:
            st.error(f"검색 또는 AI 분석 오류: {e}")

    if not TAVILY_KEY or not OPENROUTER_KEY:
        st.warning("검색 기능을 사용하려면 TAVILY_API_KEY와 OPENROUTER_API_KEY를 Streamlit Secrets에 등록해야 합니다.")

    research = st.session_state.latest_research
    if research:
        st.divider()
        st.markdown(f"### {research['component']} — {research['material']}")
        st.markdown(research["analysis"].get("summary", "AI 요약을 생성하지 못했습니다."))
        if research["analysis"].get("model_used"):
            st.caption(f"이번 분석에 사용된 AI 모델: {research['analysis']['model_used']} (무료 라우터는 요청마다 모델이 달라질 수 있어 결과가 다를 수 있습니다)")
        rows = research["analysis"].get("properties", [])
        if rows:
            df = pd.DataFrame(rows)
            show_cols = [c for c in ["property", "value", "unit", "conditions", "source_title", "source_url", "confidence", "caveat"] if c in df.columns]
            st.dataframe(df[show_cols], use_container_width=True, hide_index=True)
            st.caption("출처 URL을 직접 열어 값, 단위, 온도 조건이 맞는지 확인하세요. AI가 출처 내용을 잘못 연결했을 가능성도 있습니다.")
            for i, row in enumerate(rows):
                url = row.get("source_url", "")
                title = row.get("source_title", f"자료 {i+1}")
                if url:
                    st.markdown(f"- [{title}]({url})")
        else:
            st.warning("AI가 확인 가능한 물성값을 추출하지 못했습니다. 원문 자료를 확인하거나 검색어를 바꿔 보세요.")

        st.markdown("#### 사용할 물성값 직접 승인")
        st.caption("아래 값은 AI가 추출한 후보입니다. 원문을 확인한 뒤 올바른 값만 입력하세요.")
        k = st.number_input("승인한 열전도율 (W/m·K)", min_value=0.0, value=0.0, step=0.1, format="%.4f", key="approved_k")
        cp = st.number_input("승인한 비열 (J/kg·K)", min_value=0.0, value=0.0, step=1.0, format="%.2f", key="approved_cp")
        rho = st.number_input("승인한 밀도 (kg/m³)", min_value=0.0, value=0.0, step=1.0, format="%.2f", key="approved_rho")
        source_note = st.text_input("확인한 출처 제목 또는 URL", key="approved_source")
        if st.button("이 부품의 재료 정보 저장"):
            if k <= 0 or cp <= 0 or rho <= 0 or not source_note.strip():
                st.error("세 물성값과 출처를 모두 확인해 입력해야 저장할 수 있습니다.")
            else:
                st.session_state.materials[component] = {
                    "material": research["material"], "k": float(k), "cp": float(cp),
                    "rho": float(rho), "source": source_note.strip()
                }
                st.success(f"{component} 재료 정보 저장 완료")
    if st.session_state.materials:
        st.divider()
        st.markdown("#### 현재 승인된 부품별 재료 정보")
        approved_rows = []
        for part, item in st.session_state.materials.items():
            approved_rows.append({
                "부품": part, "재료": item["material"], "열전도율": item["k"],
                "비열": item["cp"], "밀도": item["rho"], "출처": item["source"]
            })
        st.dataframe(pd.DataFrame(approved_rows), use_container_width=True, hide_index=True)
        if st.button("승인한 재료 정보 초기화"):
            st.session_state.materials = {}
            st.rerun()

with tabs[1]:
    st.subheader("엔진 운전 조건")
    a, b, c = st.columns(3)
    with a:
        th = st.number_input("고온부 온도 (K)", min_value=1.0, value=600.0, step=10.0)
        tc = st.number_input("저온부 온도 (K)", min_value=1.0, value=300.0, step=10.0)
    with b:
        pressure = st.number_input("작동 압력 (MPa)", min_value=0.001, value=0.5, step=0.1)
        rpm = st.number_input("회전수 (RPM)", min_value=1, value=600, step=50)
    with c:
        engine_type = st.selectbox("엔진 형식", ["알파형", "베타형", "감마형", "선택안함"])
        gas = st.selectbox("작동 기체", ["공기", "헬륨", "수소", "질소", "선택안함"])
        regenerator = st.selectbox("재생기", ["No. 120 wire mesh", "기타 와이어 메시", "없음", "선택안함"])
    st.markdown("**선택 입력값 (측정값이 있을 때만 입력)**")
    d, e = st.columns(2)
    with d:
        heat_input = st.number_input("공급 열량률 (W)", min_value=0.0, value=0.0, step=1.0)
    with e:
        shaft_power = st.number_input("공급 축출력 (W)", min_value=0.0, value=0.0, step=1.0)

    carnot = carnot_efficiency(th, tc)
    if carnot is not None:
        st.metric("카르노 효율 상한", f"{carnot*100:.2f}%")
    if heat_input > 0 and shaft_power > 0:
        measured = shaft_power / heat_input
        st.metric("입력한 측정값 기준 효율", f"{measured*100:.2f}%")
        if measured > 1:
            st.warning("축출력이 공급 열량률보다 큽니다. 입력 단위와 측정값을 확인하세요.")
        if carnot is not None and measured > carnot:
            st.warning("입력한 효율이 카르노 효율 상한보다 큽니다. 측정 조건과 단위를 다시 확인하세요.")

    st.markdown("#### 승인한 재료 물성 요약")
    if st.session_state.materials:
        mats = list(st.session_state.materials.values())
        k_mean = float(np.mean([m["k"] for m in mats]))
        cp_mean = float(np.mean([m["cp"] for m in mats]))
        rho_mean = float(np.mean([m["rho"] for m in mats]))
        st.write(f"등록 부품 {len(mats)}개 · 평균 열전도율 {k_mean:.4g} W/m·K · 평균 비열 {cp_mean:.4g} J/kg·K · 평균 밀도 {rho_mean:.4g} kg/m³")
    else:
        k_mean = cp_mean = rho_mean = np.nan
        st.info("재료 조사 탭에서 부품별 재료 정보를 승인하면 여기에 반영됩니다.")

    st.divider()
    st.subheader("실험 데이터 기반 머신러닝")
    uploaded = st.file_uploader("실제 논문·실험 데이터 CSV 업로드", type=["csv"])
    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
            features = {
                "TH_K": th, "TC_K": tc, "pressure_MPa": pressure, "rpm": rpm,
                "engine_type": engine_type, "working_gas": gas, "regenerator_type": regenerator,
                "k_mean_W_mK": k_mean, "cp_mean_J_kgK": cp_mean, "rho_mean_kg_m3": rho_mean
            }
            if st.button("실험 데이터로 학습하고 예측"):
                with st.spinner("논문 출처 단위로 데이터를 나누어 검증하고 학습 중..."):
                    result = train_and_predict(data, features)
                if result["ok"]:
                    st.metric("머신러닝 예측 열효율", f"{result['prediction']:.2f}%")
                    st.write(f"검증 데이터 MAE: {result['mae']:.2f}%")
                    st.caption(result["note"])
                else:
                    st.warning(result["message"])
        except Exception as e:
            st.error(f"CSV를 읽는 중 오류: {e}")
    else:
        st.info("실제 실험 데이터 CSV를 업로드해야 예측할 수 있습니다. 데이터가 없으면 임의의 예측값을 만들지 않습니다.")

with tabs[2]:
    st.subheader("실험 데이터 준비")
    st.write("머신러닝은 실제 스털링 엔진 실험값으로 학습해야 합니다. 검색한 재료 물성값만으로 열효율 정답을 만들 수는 없습니다.")
    st.markdown("""
    CSV에는 다음 열이 필요합니다.

    - `TH_K`, `TC_K`: 고온부·저온부 온도(K)
    - `pressure_MPa`, `rpm`: 압력(MPa), 회전수(RPM)
    - `engine_type`, `working_gas`, `regenerator_type`: 엔진·기체·재생기 종류
    - `k_mean_W_mK`, `cp_mean_J_kgK`, `rho_mean_kg_m3`: 해당 실험 엔진의 재료 물성 평균
    - `efficiency_pct`: 실제 측정 열효율(%)
    - `source`: 논문명 또는 실험 출처(같은 논문 데이터는 같은 이름으로)
    """)
    template = pd.DataFrame(columns=[
        "TH_K","TC_K","pressure_MPa","rpm","engine_type","working_gas",
        "regenerator_type","k_mean_W_mK","cp_mean_J_kgK","rho_mean_kg_m3",
        "efficiency_pct","source"
    ])
    st.download_button("실험 데이터 CSV 양식 다운로드", template.to_csv(index=False).encode("utf-8-sig"),
                       "research_data_template.csv", "text/csv")
    st.warning("이 모델은 최소 10개 이상의 완전한 실험 행과 3개 이상의 서로 다른 출처를 요구합니다. 데이터가 적으면 예측을 중단합니다.")
