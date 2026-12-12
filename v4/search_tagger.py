"""기사 분류 태그·키워드 생성기 (교체 가능한 로컬 LLM 인터페이스).

`Tagger`를 구현하면 어떤 모델이든 끼울 수 있다. 기본 구현 `OpenAICompatibleTagger`는
OpenAI 호환 `/v1/chat/completions` 엔드포인트를 부르므로 Ollama, llama.cpp server,
vLLM, LM Studio 등에서 띄운 Qwen·Nemotron을 모델 이름만 바꿔 같은 조건으로 쓸 수 있다.
외부 패키지 없이 표준 라이브러리(urllib)만 쓴다.
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass, field
from typing import Protocol

# 분류 태그 고정 목록. 모델이 목록 밖 값을 내면 버리고, 하나도 없으면 "기타"를 붙인다.
CATEGORIES: tuple[str, ...] = (
    "사건사고", "정치", "경제", "사회", "날씨", "교육", "문화", "스포츠",
    "건강의료", "환경", "교통", "지역행정", "국제", "기타",
)

TAG_KINDS: tuple[str, ...] = ("category", "person", "title", "place", "organization", "keyword")


@dataclass
class ArticleText:
    title: str
    transcript: str
    broadcast_date: str | None = None


@dataclass
class TagResult:
    categories: list[str] = field(default_factory=list)
    people: list[str] = field(default_factory=list)  # 인물 이름
    titles: list[str] = field(default_factory=list)  # 직함 (예: 광주시장, 교육감)
    places: list[str] = field(default_factory=list)  # 지명
    organizations: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    summary: str = ""

    def items(self) -> list[tuple[str, str]]:
        pairs = (
            ("category", self.categories),
            ("person", self.people),
            ("title", self.titles),
            ("place", self.places),
            ("organization", self.organizations),
            ("keyword", self.keywords),
        )
        return [(kind, v) for kind, values in pairs for v in values]


class Tagger(Protocol):
    """모델 이름(버전 기록용)과 tag()만 있으면 된다."""

    name: str

    def tag(self, article: ArticleText) -> TagResult: ...


PROMPT = """다음은 지역 방송 뉴스 기사 한 꼭지의 제목과 전사문이다.
검색용 메타데이터를 JSON 객체 하나로만 답하라. 설명 문장은 쓰지 마라.

필드:
- categories: 다음 목록에서 1~3개 고른다: {categories}
- people: 등장·언급된 인물 이름 (예: "강기정")
- titles: 직함·직위 (예: "광주시장", "전남도지사", "교육감")
- places: 지명 (예: "광주", "북구", "무안공항")
- organizations: 기관·단체·기업 이름
- keywords: 기사 핵심어 3~8개 (본문에 없는 상위 개념어도 좋다)
- summary: 한두 문장 요약

방송일: {date}
제목: {title}
전사문:
{transcript}
"""

_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def _str_list(value: object, limit: int = 12) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for v in value:
        if isinstance(v, str) and v.strip() and v.strip() not in out:
            out.append(v.strip())
    return out[:limit]


def parse_tag_response(text: str) -> TagResult:
    """모델 응답에서 JSON을 꺼내 검증한다. 사고 과정(<think>)·코드 펜스를 견딘다."""
    body = _THINK_RE.sub("", text or "")
    fence = _FENCE_RE.search(body)
    if fence:
        body = fence.group(1)
    start, end = body.find("{"), body.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("tagger response has no JSON object")
    data = json.loads(body[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("tagger response is not a JSON object")
    cats = [c.replace(" ", "") for c in _str_list(data.get("categories"), 3)]
    cats = [c for c in cats if c in CATEGORIES] or ["기타"]
    summary = data.get("summary")
    return TagResult(
        categories=cats,
        people=_str_list(data.get("people")),
        titles=_str_list(data.get("titles")),
        places=_str_list(data.get("places")),
        organizations=_str_list(data.get("organizations")),
        keywords=_str_list(data.get("keywords")),
        summary=summary.strip() if isinstance(summary, str) else "",
    )


def build_prompt(article: ArticleText, max_chars: int = 6000) -> str:
    return PROMPT.format(
        categories=", ".join(CATEGORIES),
        date=article.broadcast_date or "미상",
        title=article.title or "(제목 없음)",
        transcript=(article.transcript or "")[:max_chars],
    )


class OpenAICompatibleTagger:
    """로컬 OpenAI 호환 서버용 태거.

    예) Ollama: base_url="http://localhost:11434/v1", model="qwen3:14b"
        llama.cpp/vLLM: base_url="http://localhost:8000/v1", model="nemotron-..."
    """

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434/v1",
        api_key: str | None = None,
        timeout: float = 300.0,
        temperature: float = 0.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.temperature = temperature
        self.name = f"openai-compatible:{model}"

    def complete(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310 - 로컬 서버
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]

    def tag(self, article: ArticleText) -> TagResult:
        return parse_tag_response(self.complete(build_prompt(article)))
