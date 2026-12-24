"""Which images of a conversation a question speaks of, as far as its words say so (English and Chinese).

"In the second screenshot, what is the total?" after three screenshots, "compare both images", "第一张图里写了什么": a model that
reads images again for a question has to know which ones to read. ``mentions(text)`` knows the wordings that leave little
doubt. A mention names an *image of the conversation*: "the second chart on the page", "图2所示", "哪个图标" are things inside
an image. Where the words may mean one image or more, the answer is SEVERAL: reading an image too many costs a little, an
image too few the answer.
"""
import re
from typing import List, Sequence, Union

SEVERAL = "several"   # more than one image, or an earlier one without saying exactly which
LATEST = "latest"     # the last one, said in so many words
MOST = 1000           # characters: of a longer text (a pasted log) the first and the last half of this are looked at

_ORDINALS = {w: i // 2 + 1 for i, w in enumerate(
    "first 1st second 2nd third 3rd fourth 4th fifth 5th sixth 6th seventh 7th eighth 8th ninth 9th tenth 10th".split())}
_CARDINALS = {w: i + 1 for i, w in enumerate("one two three four five six seven eight nine ten".split())}
_ONE = r"(?:image|picture|pic|photo|photograph|screenshot|screen shot)"
_MANY = r"(?:images|pictures|pics|photos|photographs|screenshots|screen shots)"
_COUNT = r"(?:two|three|four|five|six|seven|eight|nine|ten|few|couple|several|\d+)"
_WORD = rf"(?:(?!{_COUNT}\b|and\b|or\b)[\w-]+\s+)?"   # "the second attached picture"
_ORDINAL = rf"(?:{'|'.join(_ORDINALS)}|\d+(?:st|nd|rd|th))"
_AND = r"(?:\s*,\s*(?:and\s+|or\s+)?|\s*&\s*|\s+(?:and|or)\s+)(?:the\s+)?"
_EN_LIST = re.compile(rf"\b({_ORDINAL}(?:{_AND}{_ORDINAL})+)\s+{_WORD}(?:{_ONE}|{_MANY})\b"          # "the first and third images"
                      rf"|\b(?:{_ONE}|{_MANY})\s+(\d{{1,2}}(?:{_AND}\d{{1,2}})+)\b(?!\s*[%x×]|\.\d)")   # "images 1, 2 and 4"
_EN_NAMED = (rf"(?:({_ORDINAL})\s+{_WORD}{_ONE}\b"
             rf"|{_ONE}\s*(?:number\s*|no\.?\s*|#\s*)?(\d{{1,2}}|{'|'.join(_CARDINALS)})\b(?!\s*[%x×]|\.\d))")
_EN = re.compile(rf"\b{_EN_NAMED}")
_EN_LATEST = re.compile(rf"\b(?:last|latest|newest|most recent|current)\s+{_WORD}{_ONE}\b")
_EN_SEVERAL = re.compile(
    rf"\b{_MANY}\b|\b(?:which|each|every|other|another|earlier|previous|prior|preceding|original|initial|older|old)\s+"
    rf"(?:[\w-]+\s+)?{_ONE}\b|\b{_ONE}\b[^.?!\n]*\b(?:before|earlier|previously|a while ago|at the (?:start|beginning))\b"
    rf"|\b(?:one|ones)\s+(?:before|earlier)\b|\bboth of them\b")
# one image named and a word that sets it against another: the latest, or whichever was meant
_EN_AGAINST = re.compile(
    rf"\b(?:since|than|vs\.?|versus|as)\s+(?:(?:that|the one|it was)\s+)?(?:in\s+|on\s+)?(?:the\s+)?{_EN_NAMED}"
    rf"|\b(?:compar\w*|differ\w*|chang\w*|same|similar\w*|match\w*|like)\b[^.?!\n]*?\b(?:with|to|from|and|like)\s+(?:the\s+)?{_EN_NAMED}"
    rf"|\b(?:than|and|with|to|as|from|vs\.?|versus)\s+(?:this|the\s+(?:current|latest|last|newest|new|other))\s+(?:one|{_ONE})\b"
    rf"|\bthe others\b")

_ZH_DIGITS = {c: i + 1 for i, c in enumerate("一二三四五六七八九十")} | {"两": 2}
_ZH_IMAGE = r"(?:图片|截图|截屏|照片|图像|图(?![标表例案形层纸书解谱]))"
_ZH_ONE = r"[张幅](?![表纸卡桌单票床脸椅])"
_ZH_SOME = r"[两三四五六七八九十几\d]"
_ZH_NAMED = (rf"第\s*([一二两三四五六七八九十]|\d{{1,2}})\s*(?:[张幅个]\s*的?\s*{_ZH_IMAGE}|{_ZH_ONE}|{_ZH_IMAGE})")
_ZH = re.compile(_ZH_NAMED)
_ZH_LATEST = re.compile(rf"(?:最后|最新|最近|当前|末尾)\s*的?\s*[那这]?\s*一?\s*(?:[张幅个]\s*的?\s*{_ZH_IMAGE}|{_ZH_ONE}|{_ZH_IMAGE})")
_ZH_SEVERAL = re.compile(
    rf"(?:前面|之前|刚才|刚刚|上面|先前|早先|最初|最早|一开始|开头|原来|上一|前一|上次|其他|其它|其余|另一|另外|所有|全部|每一?|各)\s*"
    rf"(?:[那这]?\s*[一二两三四五六七八九十几\d]*\s*[张幅个])?\s*(?:我?(?:发|给|传|上传)(?:你|过)?的?|的)?\s*"
    rf"(?:[那这]\s*[一二两三四五六七八九十几\d]*\s*[张幅个])?\s*{_ZH_IMAGE}"
    rf"|(?:{_ZH_SOME}|这些|那些)\s*[张幅]?\s*{_ZH_IMAGE}|(?:前|后|最后|这|那){_ZH_SOME}+\s*[张幅]|哪\s*(?:一|几|两)?\s*[张幅]"
    rf"|[上前]一[张幅]|(?:和|跟|与|比)\s*(?:之前|前面|刚才|上一|上次)|{_ZH_IMAGE}\s*(?:之间|相比)")
_ZH_AGAINST = re.compile(rf"(?:和|跟|与|同|比|较|到)\s*{_ZH_NAMED}|{_ZH_NAMED}[^。？！，,?!\n]{{0,6}}(?:和|跟|与|同|比|到)\s*(?:这|现在|当前|最新|最后|另|其)")

_RESULT = re.compile(r"<tool_response>.*?(?:</tool_response>|$)|(?:^|\n)function output(?: \([^)\n]*\))?:.*", re.S)   # not the user's words


def _number(word: str) -> int:
    return _ORDINALS.get(word) or _CARDINALS.get(word) or _ZH_DIGITS.get(word) or int(re.match(r"\d+", word)[0])


def mentions(text: str) -> Union[List[int], str, None]:
    """The images `text` speaks of: the list of their numbers (from 1, in the order of the conversation: "the first
    image", "第3张图"), ``LATEST``, ``SEVERAL``, or None when it does not say. Results of functions in it do not count."""
    text = _RESULT.sub("\n", text.lower())
    if len(text) > MOST:
        text = text[:MOST // 2] + "\n" + text[-(MOST // 2):]
    text = "\n".join(" ".join(line.split()) for line in text.split("\n"))
    numbers = {_number(next(filter(None, m.groups()))) for pattern in (_EN, _ZH) for m in pattern.finditer(text)}
    numbers |= {_number(w) for m in _EN_LIST.finditer(text) for w in re.findall(rf"{_ORDINAL}|\d+", m[1] or m[2])}
    numbers = sorted(numbers)
    latest = _EN_LATEST.search(text) or _ZH_LATEST.search(text)
    rest = _ZH.sub(" ", _EN_LIST.sub(" ", text))   # "第2张截图" is not "2 张截图", nor "images 1 and 2" any images
    if _EN_SEVERAL.search(rest) or _ZH_SEVERAL.search(rest) or numbers and latest \
            or len(numbers) == 1 and (_EN_AGAINST.search(text) or _ZH_AGAINST.search(text)):
        return SEVERAL
    return numbers or (LATEST if latest else None)


def spoken_of(texts: Sequence[str]) -> Union[List[int], str, None]:
    """``mentions`` of the latest of these user messages (oldest first) that says which images it is about: "And the
    tax?" after "In the first screenshot, what is the total?" is about the first one too. None when none does, but
    ``LATEST`` when the last of them is only what a function returned: an agent goes on from the screen as it is."""
    named = next((m for m in map(mentions, reversed(texts)) if m is not None), None)
    last = texts[-1].lower() if texts else ""
    if named is None and _RESULT.search(last) and not _RESULT.sub("", last).strip():
        return LATEST
    return named
