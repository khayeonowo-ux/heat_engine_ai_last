import requests
import json
import re

TAVILY_URL = "https://api.tavily.com/search"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "openrouter/free"  # 사용 가능한 무료 모델 중 하나를 OpenRouter가 자동 선택

# 무료 모델은 컨텍스트 길이가 모델마다 다르므로 AI에게 넘기는 분량을 제한한다.
MAX_RESULTS = 8
MAX_CHARS_PER_RESULT = 5000


def search_material(api_key, material, component, extra=""):
    query = (
        f"{material} {component} material thermal conductivity specific heat "
        f"density temperature datasheet research paper"
    )
    if extra.strip():
        query += " " + extra.strip()
    payload = {
        "api_key": api_key,
        "query": query,
        "search_depth": "advanced",
        "topic": "general",
        "max_results": MAX_RESULTS,
        "include_answer": False,
        "include_raw_content": True
    }
    response = requests.post(TAVILY_URL, json=payload, timeout=45)
    response.raise_for_status()
    data = response.json()
    return data.get("results", [])


def _error_message(response):
    """OpenRouter 오류 응답에서 사람이 읽을 수 있는 메시지만 꺼낸다(키는 포함하지 않음)."""
    try:
        err = response.json().get("error", {})
        if isinstance(err, dict):
            return str(err.get("message", ""))[:300]
        return str(err)[:300]
    except ValueError:
        return response.text[:300]


def _raise_for_openrouter(response):
    if response.ok:
        return
    hints = {
        401: "OPENROUTER_API_KEY가 올바르지 않습니다. Secrets에 등록한 키를 확인하세요.",
        402: "크레딧 잔액 문제로 요청이 거부되었습니다. OpenRouter 계정 상태를 확인하세요.",
        408: "응답 시간이 초과되었습니다. 잠시 후 다시 시도하세요.",
        429: "무료 모델 요청 한도(분당·일일)에 도달했거나 모델이 혼잡합니다. 잠시 후 다시 시도하세요. "
             "실패한 요청도 일일 횟수에 포함될 수 있으니 연속으로 누르지 마세요.",
        502: "선택된 모델 제공자 쪽 오류입니다. 잠시 후 다시 시도하세요.",
        503: "사용 가능한 모델이 없거나 서비스가 일시적으로 불안정합니다. 잠시 후 다시 시도하세요.",
    }
    hint = hints.get(response.status_code, "OpenRouter 요청이 실패했습니다.")
    detail = _error_message(response)
    raise RuntimeError(f"OpenRouter 오류 {response.status_code}: {hint}" + (f" ({detail})" if detail else ""))


def _post_openrouter(api_key, payload):
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        # 선택 헤더: OpenRouter 앱 식별용(없어도 동작)
        "X-Title": "Stirling Engine AI Research",
    }
    return requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=120)


def _parse_json_loosely(text):
    """무료 모델은 JSON 앞뒤에 설명·코드블록·<think> 태그를 붙이는 경우가 있어 관대하게 파싱한다."""
    if not text or not text.strip():
        raise ValueError("AI 응답이 비어 있습니다. 다시 시도해 주세요.")
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("AI 응답에서 JSON을 찾지 못했습니다. 다시 시도해 주세요.")
        try:
            parsed = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            raise ValueError("AI 응답의 JSON 형식이 올바르지 않습니다. 다시 시도해 주세요.")
    if not isinstance(parsed, dict):
        raise ValueError("AI 응답 형식이 예상과 다릅니다. 다시 시도해 주세요.")
    return parsed


def extract_material_properties(api_key, model, material, component, results):
    compact = []
    for i, item in enumerate(results[:MAX_RESULTS], start=1):
        compact.append({
            "id": i,
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "content": (item.get("raw_content") or item.get("content") or "")[:MAX_CHARS_PER_RESULT]
        })

    system = """
You are a careful materials-science research assistant.
Use ONLY the supplied search results. Never invent numerical values, citations, or conditions.
Return valid JSON only (no markdown, no code fences, no extra text), with this exact structure:
{
 "summary": "brief Korean summary, including uncertainty",
 "properties": [
  {
   "property": "열전도율|비열|밀도",
   "value": number,
   "unit": "W/m·K|J/kg·K|kg/m³",
   "conditions": "temperature, material grade, measurement context or unknown",
   "source_title": "exact supplied title",
   "source_url": "exact supplied URL",
   "confidence": "높음|보통|낮음",
   "caveat": "limitations or missing conditions"
  }
 ]
}
Only include values explicitly present in supplied text. Normalize units only when conversion is unambiguous.
Do not treat search snippets as measured experimental results. If no explicit value exists, return an empty properties list.
"""
    user = {
        "material": material,
        "engine_component": component,
        "search_results": compact
    }
    payload = {
        "model": model or DEFAULT_MODEL,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False)}
        ]
    }

    response = _post_openrouter(api_key, payload)
    # 자동 선택된 모델이 JSON 모드를 지원하지 않아 400이 나오면 JSON 모드를 빼고 딱 한 번만 다시 요청한다.
    # (무료 모델은 실패한 요청도 일일 횟수에 포함될 수 있어 재시도는 이 경우로만 제한)
    if response.status_code == 400:
        msg = _error_message(response).lower()
        if any(word in msg for word in ("response_format", "json", "structured")):
            payload.pop("response_format", None)
            response = _post_openrouter(api_key, payload)
    _raise_for_openrouter(response)

    data = response.json()
    if isinstance(data, dict) and data.get("error"):
        err = data["error"]
        detail = err.get("message", "") if isinstance(err, dict) else str(err)
        raise RuntimeError(f"OpenRouter 오류: {str(detail)[:300]}")
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise RuntimeError("OpenRouter 응답 형식이 예상과 다릅니다. 잠시 후 다시 시도해 주세요.")
    parsed = _parse_json_loosely(content)

    # Do not allow the model to cite a URL that was not actually returned by search.
    allowed = {x.get("url", ""): x.get("title", "") for x in compact}
    clean = []
    props = parsed.get("properties", [])
    if not isinstance(props, list):
        props = []
    for row in props:
        if not isinstance(row, dict):
            continue
        url = row.get("source_url", "")
        if url not in allowed:
            continue
        try:
            value = float(row.get("value"))
        except (TypeError, ValueError):
            continue
        if value <= 0:
            continue
        row["value"] = value
        row["source_title"] = allowed[url]
        clean.append(row)
    parsed["properties"] = clean
    # openrouter/free는 요청마다 모델이 달라질 수 있으므로 실제 사용된 모델을 기록한다.
    parsed["model_used"] = data.get("model") or model or DEFAULT_MODEL
    return parsed
