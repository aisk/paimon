import pytest

from paimon.serve.markup import length, split, to_html


@pytest.mark.parametrize("markdown, expected", [
    ("a **b** c", "a <b>b</b> c"),
    ("__b__ and _i_ and *i*", "<b>b</b> and <i>i</i> and <i>i</i>"),
    ("~~gone~~", "<s>gone</s>"),
    ("snake_case_name 2 * 3 * 4", "snake_case_name 2 * 3 * 4"),
    ("## Title **x**", "<b>Title x</b>"),
    ("- one\n  * two", "• one\n  • two"),
    ("> a\n> b\nc", "<blockquote>a\nb</blockquote>\nc"),
    ("a < b & c", "a &lt; b &amp; c"),
    ("`x < **y**`", "<code>x &lt; **y**</code>"),
    ("```py\na_b < **c**\n```", '<pre><code class="language-py">a_b &lt; **c**</code></pre>'),
    ("[a_b](https://e.x/c_d_e?f=1&g=2)", '<a href="https://e.x/c_d_e?f=1&amp;g=2">a_b</a>'),
    ("[x](javascript:alert)", "[x](javascript:alert)"),
])
def test_to_html(markdown, expected):
    assert to_html(markdown) == expected


def test_short_text_is_one_piece_and_blank_text_none():
    assert split(" hi \n") == ["hi"]
    assert split("\n ") == []


def test_split_prefers_paragraphs_and_loses_nothing():
    text = "\n\n".join(f"paragraph {n} " + "word " * 30 for n in range(20))
    pieces = split(text, 500)
    assert all(length(piece) <= 500 for piece in pieces)
    assert all(piece.startswith("paragraph") for piece in pieces)
    assert "".join(pieces).split() == text.split() or " ".join(pieces).split() == text.split()


def test_length_is_counted_in_utf16_units():
    pieces = split("😀" * 300, 100)
    assert all(length(piece) <= 100 for piece in pieces)
    assert "".join(pieces) == "😀" * 300


def test_a_code_block_that_is_cut_is_closed_and_reopened():
    code = "\n".join(f"line {n}" for n in range(100))
    pieces = split(f"look:\n```py\n{code}\n```\ndone", 200)
    assert len(pieces) > 3
    assert all(piece.count("```") % 2 == 0 and length(piece) <= 200 for piece in pieces)
    assert all(piece.startswith("```py\n") for piece in pieces[1:])
    assert [line for piece in pieces for line in piece.split("\n") if line.startswith("line")] == code.split("\n")
