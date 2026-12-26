"""Markdown as the model writes it, cut and converted for a Telegram message."""

import html
import re

_FENCE = re.compile(r"^\s*```(.*)$")


def length(text: str) -> int:
    """Length in UTF-16 units, which is what Telegram counts."""
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def _fitting(text: str, limit: int) -> int:
    """How many characters of ``text`` fit in ``limit`` units."""
    units = 0
    for index, char in enumerate(text):
        units += 2 if ord(char) > 0xFFFF else 1
        if units > limit:
            return index
    return len(text)


def _open_fence(text: str) -> str | None:
    """The opening line of a code block ``text`` ends inside of, else None."""
    fence = None
    for line in text.split("\n"):
        if match := _FENCE.match(line):
            fence = f"```{match[1].strip()}" if fence is None else None
    return fence


def split(text: str, limit: int = 4000) -> list[str]:
    """``text`` in pieces of at most ``limit`` units, cut where it reads best.

    A code block that has to be cut is closed and opened again, so each piece
    formats on its own.
    """
    text = text.strip()
    pieces = []
    while length(text) > limit:
        room = _fitting(text, limit - 4)  # for the closing fence
        for separator in ("\n\n", "\n", " "):
            cut = text.rfind(separator, room // 2, room)
            if cut > 0:
                break
        else:
            cut = room
        piece, text = text[:cut].rstrip(), text[cut:].lstrip("\n")
        fence = _open_fence(piece)
        # A fence line too long to repeat would never let the text get shorter.
        if fence is not None and len(fence) <= 30:
            piece += "\n```"
            text = f"{fence}\n{text}"
        else:
            text = text.lstrip()
        pieces.append(piece)
    if text:
        pieces.append(text)
    return pieces


_LINK = re.compile(r"\[([^\]\n]+)\]\((https?://[^\s)]+)\)")

# In this order: a bold marker is two italic ones.
_INLINE = (
    (re.compile(r"\*\*(?=\S)([^\n]+?)(?<=\S)\*\*"), r"<b>\1</b>"),
    (re.compile(r"(?<!\w)__(?=\S)([^\n]+?)(?<=\S)__(?!\w)"), r"<b>\1</b>"),
    (re.compile(r"~~(?=\S)([^\n]+?)(?<=\S)~~"), r"<s>\1</s>"),
    (re.compile(r"(?<![\w*])\*(?=[^\s*])([^*\n]+?)(?<=\S)\*(?![\w*])"), r"<i>\1</i>"),
    (re.compile(r"(?<![\w/])_(?=[^\s_])([^_\n]+?)(?<=\S)_(?![\w/])"), r"<i>\1</i>"),
)


def to_html(text: str) -> str:
    """The subset of HTML Telegram accepts, for the Markdown models write.

    Best effort: Telegram refuses markup it cannot parse, and the sender then
    falls back to the plain text.
    """
    kept: list[str] = []

    def keep(rendered: str) -> str:
        # Out of reach of the replacements below.
        kept.append(rendered)
        return f"\x00{len(kept) - 1}\x00"

    def block(match: re.Match) -> str:
        code = html.escape(match[2].rstrip("\n"), quote=False)
        language = html.escape(match[1].strip())
        if language:
            return keep(f'<pre><code class="language-{language}">{code}</code></pre>')
        return keep(f"<pre>{code}</pre>")

    text = text.replace("\x00", "")
    text = re.sub(r"^[ \t]*```([^\n`]*)\n(.*?)^[ \t]*```[ \t]*$", block, text, flags=re.S | re.M)
    text = re.sub(r"`([^`\n]+)`", lambda m: keep(f"<code>{html.escape(m[1], quote=False)}</code>"), text)
    text = html.escape(text, quote=True)
    text = re.sub(r"^#{1,6}[ \t]+(.+?)[ \t#]*$",
                  lambda m: f"<b>{m[1].replace('**', '')}</b>", text, flags=re.M)
    text = re.sub(r"^([ \t]*)[-*+][ \t]+", r"\1• ", text, flags=re.M)
    text = re.sub(r"(?:^&gt;[^\n]*(?:\n|\Z))+",
                  lambda m: "<blockquote>" + re.sub(r"^&gt; ?", "", m[0].rstrip("\n"), flags=re.M)
                  + "</blockquote>\n", text, flags=re.M).rstrip("\n")
    # Kept, so an underscore in a URL stays one.
    text = _LINK.sub(lambda m: keep(f'<a href="{m[2]}">') + m[1] + keep("</a>"), text)
    for pattern, replacement in _INLINE:
        text = pattern.sub(replacement, text)
    return re.sub(r"\x00(\d+)\x00", lambda m: kept[int(m[1])], text)
