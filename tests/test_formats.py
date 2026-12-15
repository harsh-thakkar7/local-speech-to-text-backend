from app.types import Segment, to_srt, to_vtt, timestamp


def test_timestamp_formats():
    assert timestamp(0) == "00:00:00,000"
    assert timestamp(1.2345) == "00:00:01,234"
    assert timestamp(61.5) == "00:01:01,500"
    assert timestamp(3661.25) == "01:01:01,250"
    assert timestamp(0.5, ".") == "00:00:00.500"
    assert timestamp(-3) == "00:00:00,000"


def test_srt_blocks():
    segments = [
        Segment(id=0, start=0.0, end=1.2, text="hello world"),
        Segment(id=1, start=1.2, end=2.75, text="second line"),
    ]
    assert to_srt(segments) == (
        "1\n00:00:00,000 --> 00:00:01,200\nhello world\n\n"
        "2\n00:00:01,200 --> 00:00:02,750\nsecond line\n"
    )


def test_vtt_header_and_empty():
    assert to_vtt([]) == "WEBVTT\n"
    body = to_vtt([Segment(id=0, start=0.0, end=1.2, text="hello")])
    assert body.startswith("WEBVTT\n\n")
    assert "00:00:00.000 --> 00:00:01.200\nhello" in body
