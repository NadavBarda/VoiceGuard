"""Tests for speaker-turn parsing and tag-invariant preprocessing."""

from scam_mil.data.preprocessing import format_dialogue, format_turns, parse_turns


SAMPLE_DIALOGUE = (
    "caller: Hello, is this John? "
    "receiver: Yes, speaking. Who is calling? "
    "caller: This is Officer Johnson from Social Security Administration. "
    "receiver: What happened to my account?"
)


def test_parse_turns_inline_speakers():
    turns = parse_turns(SAMPLE_DIALOGUE)
    assert len(turns) == 4
    assert [t.speaker for t in turns] == ["caller", "receiver", "caller", "receiver"]
    assert turns[0].words == ("Hello,", "is", "this", "John?")


def test_parse_turns_raw_undiarized():
    raw = "Please verify your social security number right away to avoid suspension."
    turns = parse_turns(raw)
    assert len(turns) == 1
    assert turns[0].speaker is None
    assert len(turns[0].words) == 11


def test_spoken_word_count_invariant_to_tag_dropout():
    turns = parse_turns(SAMPLE_DIALOGUE)
    kept = format_turns(turns, speaker_mode="keep", drop_tags=False)
    dropped = format_turns(turns, speaker_mode="keep", drop_tags=True)
    stripped = format_turns(turns, speaker_mode="strip", drop_tags=False)

    assert kept.num_words == dropped.num_words == stripped.num_words
    assert "caller:" in kept.rendered_text
    assert "receiver:" in kept.rendered_text
    assert "caller:" not in dropped.rendered_text
    assert "caller:" not in stripped.rendered_text

    # Every word_char_span slices the exact spoken word in rendered_text.
    for sw, (c0, c1) in zip(kept.words, kept.word_char_spans):
        assert kept.rendered_text[c0:c1] == sw.word
    for sw, (c0, c1) in zip(dropped.words, dropped.word_char_spans):
        assert dropped.rendered_text[c0:c1] == sw.word


def test_caller_only_mode():
    formatted = format_dialogue(SAMPLE_DIALOGUE, speaker_mode="caller_only")
    assert all(w.speaker == "caller" for w in formatted.words)
    assert formatted.num_words == 12
    assert "speaking." not in formatted.rendered_text
