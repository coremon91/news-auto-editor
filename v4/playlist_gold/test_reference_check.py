# -*- coding: utf-8 -*-
"""화면 자막(OCR)·앵커 원고 비교 시험. OCR 프로그램 없이도 돕니다."""
import csv
import shutil
import subprocess

import anchor_script as sc
import caption_ocr as cap
import numpy as np
import pytest
import text_match as tm
import understand_cut as uc


def fmt(t):
    return f'{int(t) // 60}:{int(t) % 60:02d}'


def f(text, x0, y0, x1, y1, conf=0.9):
    return {'text': text, 'conf': conf, 'box': (x0, y0, x1, y1)}


WHITE = np.full((240, 1610, 3), 255, np.uint8)


def test_sort_lines_speech_headline_and_noise():
    # 12-17 5번 기사 실제 자리: 이름표 + 두 줄 = 인터뷰
    got = cap.sort_lines([f('김수민', 175, 0, 283, 41), f('입주예정자', 322, 0, 498, 42), f('8', 0, 38, 102, 164),
                          f('(시공 불가한) 근거 자료를', 178, 117, 1411, 190), f('계약 해지에 대해서는', 186, 56, 938, 128),
                          f('NEWS', 2, 175, 105, 215)], WHITE)
    assert got['kind'] == 'speech' and got['name'] == '김수민 입주예정자'
    assert got['text'] == '계약 해지에 대해서는 (시공 불가한) 근거 자료를'
    assert cap.sort_lines([f("동의없는 '무단 시공' 논란", 159, 54, 1504, 195)], WHITE)['kind'] == 'headline'
    assert cap.sort_lines([f('서구 화정동, 광주 센테니얼', 174, 132, 807, 195)], WHITE) is None      # 장소
    assert cap.sort_lines([f('영상취재', 1192, 144, 1328, 192)], WHITE) is None
    dark = np.full_like(WHITE, 130)
    assert cap.sort_lines([f('현장 화면 속 간판 글자', 178, 117, 911, 190)], dark) is None
    paper = [f('귀하께서 이 사건 계약', 200, 20 + 50 * i, 900, 72 + 50 * i) for i in range(4)]
    assert cap.sort_lines(paper, WHITE) is None                                                    # 서류


def test_group_joins_same_caption_and_keeps_clearest():
    def c(text, conf, name=''):
        return {'kind': 'speech', 'text': text, 'conf': conf, 'name': name}
    out = cap.group([(10, c('연락이 되지 않앗면 상황', 0.2)), (11, c('연락이 되지 않았던 상황', 0.8, '김수민')), (12, None),
                     (13, c('다른 사람이 한 전혀 새로운 말', 0.5))])
    assert [(x['start_sec'], x['end_sec']) for x in out] == [(10, 12), (13, 14)]
    assert out[0]['text'] == '연락이 되지 않았던 상황' and out[0]['name'] == '김수민'


def test_compare_marks_missing_and_forgives_ocr_slips():
    caps = [{'kind': 'speech', 'start_sec': 10, 'end_sec': 14, 'name': '', 'conf': .5, 'text': '(시공 불가한) 근거 자료흘 제출해달라고 햇는데'},
            {'kind': 'speech', 'start_sec': 50, 'end_sec': 55, 'name': '영암군수', 'conf': .7, 'text': '재정 분담을 어떻게 할 것인지'},
            {'kind': 'headline', 'start_sec': 60, 'end_sec': 65, 'name': '', 'conf': .7, 'text': '제목'}]
    tr = [{'start_sec': 9, 'end_sec': 14, 'text': '근거 자료를 제출해달라고 했는데'},
          {'start_sec': 60, 'end_sec': 66, 'text': '군수들은 필요하다고 말했습니다'}]
    rows = cap.compare(caps, tr)
    assert [r['verdict'] for r in rows] == ['same', 'missing']
    assert cap.count_text(rows, 0, 100) == '자막 2개: 없음 1'
    assert '영암군수' in '\n'.join(cap.report_lines(rows, fmt))


def test_topic_is_the_common_reading():
    topics = [[0, '화정 아이파크 무단 시공 논란'], [5, '화정 아이파크 무단 시공 노란'], [10, '화정 아이파크 무단 시공 논란'],
              [15, '길가 간판에 적힌 글자'], [40, '현장에서 한 번 보인 글자']]
    assert cap.topic_of(topics, 0, 30) == '화정 아이파크 무단 시공 논란'
    assert cap.topic_of(topics, 30, 60) == ''


def test_word_diffs():
    assert tm.word_diffs("이번에는 '무단' 시공 논란에", '이번에는 무당 시공 논란에') == [('무당', '무단')]
    assert tm.word_diffs('광주 눈썰매장 개장', '광주 눈썹 매장 개장') == [('눈썹 매장', '눈썰매장')]
    assert tm.word_diffs('같은 말입니다.', '같은 말입니다') == []


SCRIPT = '''@@@@@@
화정아이파크가 이번에는 무단 시공 논란에 휩싸였습니다. 허재희 기자의 보도입니다.
@@@@@@@@
2
@@@@@@
전남 고흥이 우주산업 중심지로 도약할 기반이 마련되고 있습니다.
@@@@@@
방송에 나오지 않은 예비 기사 원고입니다. 내일 다시 전해 드리겠습니다.
'''
HEARD = [{'start_sec': 100, 'end_sec': 106, 'text': '화정아이파크가 이번에는 무당 시공 논란에 휩싸였습니다.'},
         {'start_sec': 106, 'end_sec': 108, 'text': '허재희 기자의 보도입니다.'},
         {'start_sec': 108, 'end_sec': 150, 'text': '입주를 앞둔 김 씨는 내용증명 한 통을 받았습니다. KBC 허재희입니다.'},
         {'start_sec': 150, 'end_sec': 156, 'text': '전남 고흥이 우주산업 중심지로 도약할 기반이 마련되고 있습니다.'}]


@pytest.mark.parametrize('enc', ['utf-8', 'utf-8-sig', 'cp949', 'utf-16'])
def test_script_split_and_match(tmp_path, enc):
    p = tmp_path / 's.txt'
    p.write_bytes(SCRIPT.replace('\n', '\r\n').encode(enc))
    script = sc.stories(sc.read_text(p))
    assert len(script) == 3                      # 번호만 있는 조각은 기사가 아님
    two = [{'item_no': 1, 'start_sec': 99.5, 'end_sec': 150}, {'item_no': 2, 'start_sec': 150, 'end_sec': 200}]
    rows = sc.match(script, HEARD, two)
    assert [r['verdict'] for r in rows] == ['start', 'start', 'absent']
    assert abs(rows[1]['start_sec'] - 150) < 0.5
    assert rows[0]['diffs'] == [('무당', '무단')]
    one = [{'item_no': 1, 'start_sec': 99.5, 'end_sec': 200}]     # 두 기사가 한 클립에 붙은 경우
    rows = sc.match(script, HEARD, one)
    assert [r['verdict'] for r in rows] == ['start', 'inside', 'absent']
    assert '두 기사가 붙었는지' in '\n'.join(sc.report_lines(rows, one, fmt))


def test_review_has_reference_columns_and_fixes_still_read(tmp_path):
    spans = [{'span_id': 's1', 'start_sec': 100.0, 'end_sec': 150.0}, {'span_id': 's2', 'start_sec': 150.0, 'end_sec': 200.0}]
    decs = [{'decision': 'new_item', 'confidence': 0.9}, {'decision': 'same_item', 'confidence': 1.0, 'by': 'human', 'note': 'x'}]
    caps = cap.compare([{'kind': 'speech', 'start_sec': 110, 'end_sec': 113, 'name': '', 'conf': .5, 'text': '음성에 없는 인터뷰 자막'}], HEARD)
    captions = {'doc': {'topics': [[100, '화정 아이파크 논란'], [105, '화정 아이파크 논란']], 'captions': []}, 'rows': caps}
    rows = sc.match(sc.stories(SCRIPT), HEARD, [{'item_no': 1, 'start_sec': 100, 'end_sec': 200}])
    path = tmp_path / 'review.csv'
    uc.write_review(path, spans, decs, 0.6, [], uc.review_refs(spans, captions, rows))
    with path.open(encoding='utf-8-sig', newline='') as fh:
        a, b = list(csv.DictReader(fh))
    assert a['화면 제목'] == '화정 아이파크 논란' and a['자막 비교'] == '자막 1개: 없음 1' and '맞음' in a['원고 비교']
    assert '중간에서' in b['원고 비교']
    assert uc.read_review_fixes(path) == {150.0: ('same_item', 'x')}


def test_read_captions_reads_each_caption_once_and_caches(tmp_path):
    if not shutil.which('ffmpeg'):
        pytest.skip('ffmpeg 없음')
    media = tmp_path / 'b.mp4'
    # 2~6초에만 아래 흰 자막 상자
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'color=c=gray:size=1920x1080:rate=5:d=8',
                    '-vf', "drawbox=x=190:y=850:w=1500:h=160:color=white:t=fill:enable='between(t,1.9,5.9)'",
                    '-c:v', 'libx264', '-preset', 'ultrafast', str(media)], check=True)

    class Fake:
        gpu, calls = False, 0

        def read(self, image):
            if image.shape[0] < 100:
                return []
            self.calls += 1
            return [f('이름', 175, 0, 283, 41), f('읽은 인터뷰 말 자막', 178, 117, 900, 190)]

    config = {'tools': {'ffmpeg': 'ffmpeg'}}
    reader = Fake()
    doc = cap.read_captions(config, {'local_media': str(media)}, tmp_path, 0.0, 8.0, reader)
    assert reader.calls == 1
    assert [(c['start_sec'], c['end_sec']) for c in doc['captions']] == [(2.0, 6.0)]
    assert cap.read_captions(config, {'local_media': str(media)}, tmp_path, 0.0, 8.0, None) == doc
