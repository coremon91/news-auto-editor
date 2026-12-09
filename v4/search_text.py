"""한국어 검색용 텍스트 분석기.

색인과 검색어는 같은 분석기를 거쳐야 한다. 두 가지 신호를 함께 만든다.

- morph: 형태소 토큰. kiwipiepy가 설치되어 있으면 Kiwi 형태소 분석(체언·용언 어간 등 내용어)을
  쓰고, 없으면 공백·조사 제거 기반의 간이 분석을 쓴다.
- gram: 한글 2-gram. 형태소 분석이 "광주시장"을 한 덩어리로 보든 "광주/시장"으로 나누든
  같은 문서가 찾히도록 하는 보조 신호다.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Protocol

_TOKEN_RE = re.compile(r"[0-9A-Za-z가-힣]+")
_HANGUL_RE = re.compile(r"[가-힣]")

# 간이 분석기에서 어절 끝에서 떼어낼 조사·어미 (긴 것부터).
_PARTICLES = sorted(
    {
        "에서는", "에게서", "으로는", "으로서", "으로써", "이라고", "라고", "에서", "에게", "까지",
        "부터", "으로", "이나", "이며", "하고", "와는", "과는", "보다", "처럼", "만큼", "에는",
        "은", "는", "이", "가", "을", "를", "의", "에", "와", "과", "도", "로", "만", "나",
    },
    key=len,
    reverse=True,
)

# Kiwi 품사 중 검색에 쓰는 내용어: 명사류, 동사·형용사 어간, 외국어, 숫자, 어근.
_KIWI_KEEP = ("NN", "NR", "NP", "SL", "SN", "SH", "XR", "VV", "VA", "MAG")


def normalize(text: str) -> str:
    """NFC 정규화와 소문자화."""
    return unicodedata.normalize("NFC", text or "").lower()


def compact(text: str) -> str:
    """태그 비교용: 공백·문장부호를 모두 지운다 ("사건 사고" == "사건사고")."""
    return "".join(_TOKEN_RE.findall(normalize(text)))


def hangul_bigrams(text: str) -> list[str]:
    out: list[str] = []
    for word in _TOKEN_RE.findall(normalize(text)):
        if _HANGUL_RE.search(word) and len(word) >= 2:
            out.extend(word[i : i + 2] for i in range(len(word) - 1))
        elif len(word) >= 1 and not _HANGUL_RE.search(word):
            out.append(word)
    return out


class Analyzer(Protocol):
    name: str

    def morphs(self, text: str) -> list[str]: ...


class SimpleAnalyzer:
    """외부 의존성 없는 간이 분석기: 어절 + 조사 제거 형태."""

    name = "simple/1"

    def morphs(self, text: str) -> list[str]:
        out: list[str] = []
        for word in _TOKEN_RE.findall(normalize(text)):
            out.append(word)
            if _HANGUL_RE.search(word):
                for p in _PARTICLES:
                    if word.endswith(p) and len(word) - len(p) >= 2:
                        out.append(word[: -len(p)])
                        break
        return out


class KiwiAnalyzer:
    """kiwipiepy 형태소 분석기 (pip install kiwipiepy)."""

    name = "kiwi/1"

    def __init__(self) -> None:
        from kiwipiepy import Kiwi  # noqa: PLC0415 - 선택 의존성

        self._kiwi = Kiwi()

    def morphs(self, text: str) -> list[str]:
        out: list[str] = []
        for tok in self._kiwi.tokenize(normalize(text)):
            if tok.tag.startswith(_KIWI_KEEP):
                out.append(tok.form.lower())
        return out


def default_analyzer(prefer: str = "auto") -> Analyzer:
    """prefer: auto(Kiwi 있으면 Kiwi) / kiwi / simple."""
    if prefer == "simple":
        return SimpleAnalyzer()
    try:
        return KiwiAnalyzer()
    except ImportError:
        if prefer == "kiwi":
            raise
        return SimpleAnalyzer()


def fts_phrase(token: str) -> str:
    """FTS5 쿼리 문법에 안전한 따옴표 토큰."""
    return '"' + token.replace('"', '""') + '"'


def join_tokens(tokens: Iterable[str]) -> str:
    return " ".join(t for t in tokens if t)
