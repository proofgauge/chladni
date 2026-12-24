from __future__ import annotations

from chladni.lyrics import cue_at, parse_lrc, parse_srt


def test_parse_lrc():
    text = """
    [00:00.00] First line
    [00:01.50] Second line
    [00:03.00] Third line
    """
    cues = parse_lrc(text)
    assert len(cues) == 3
    assert cues[0].text == "First line"
    assert cues[1].start == 1.5
    assert cue_at(cues, 1.6).text == "Second line"


def test_parse_srt():
    text = """
1
00:00:00,000 --> 00:00:01,200
Hello world

2
00:00:01,200 --> 00:00:02,500
Second card
"""
    cues = parse_srt(text)
    assert len(cues) == 2
    assert cues[0].text == "Hello world"
    assert cues[1].end == 2.5
    assert cue_at(cues, 2.0).text == "Second card"
