"""
Nepali text normalisation for speech: numbers, times, money and percentages
written as digits become Nepali words, because the model reads digits poorly.

    >>> normalize("बफ मम रु. २५० हो, 9:30 बजे खुल्छ")
    'बफ मम दुई सय पचास रुपैयाँ हो, नौ बजेर तीस मिनेट बजे खुल्छ'

Handles Devanagari (०-९) and ASCII (0-9) digits, thousands separators
(1,250 / १,२५०), decimals (2.5), times (9:30, 21:00), "रु."/"Rs"/"NPR"
amounts, percentages, and long digit strings such as phone numbers
(read digit by digit).
"""
import re

ONES = [
    "शून्य", "एक", "दुई", "तीन", "चार", "पाँच", "छ", "सात", "आठ", "नौ",
    "दश", "एघार", "बाह्र", "तेह्र", "चौध", "पन्ध्र", "सोह्र", "सत्र", "अठार", "उन्नाइस",
    "बीस", "एक्काइस", "बाइस", "तेइस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताइस", "अठ्ठाइस", "उनन्तीस",
    "तीस", "एकतीस", "बत्तीस", "तेत्तीस", "चौँतीस", "पैँतीस", "छत्तीस", "सैँतीस", "अठतीस", "उनन्चालीस",
    "चालीस", "एकचालीस", "बयालीस", "त्रिचालीस", "चवालीस", "पैँतालीस", "छयालीस", "सतचालीस", "अठचालीस", "उनन्चास",
    "पचास", "एकाउन्न", "बाउन्न", "त्रिपन्न", "चउन्न", "पचपन्न", "छपन्न", "सन्ताउन्न", "अन्ठाउन्न", "उनन्साठी",
    "साठी", "एकसट्ठी", "बयसट्ठी", "त्रिसट्ठी", "चौसट्ठी", "पैँसट्ठी", "छयसट्ठी", "सतसट्ठी", "अठसट्ठी", "उनन्सत्तरी",
    "सत्तरी", "एकहत्तर", "बहत्तर", "त्रिहत्तर", "चौहत्तर", "पचहत्तर", "छयहत्तर", "सतहत्तर", "अठहत्तर", "उनासी",
    "असी", "एकासी", "बयासी", "त्रियासी", "चौरासी", "पचासी", "छयासी", "सतासी", "अठासी", "उनान्नब्बे",
    "नब्बे", "एकान्नब्बे", "बयान्नब्बे", "त्रियान्नब्बे", "चौरान्नब्बे", "पन्चान्नब्बे", "छयान्नब्बे", "सन्तान्नब्बे", "अन्ठान्नब्बे", "उनान्सय",
]

# Nepali groups numbers as हजार (10^3), लाख (10^5), करोड (10^7), अर्ब (10^9), खर्ब (10^11).
SCALES = [(10**11, "खर्ब"), (10**9, "अर्ब"), (10**7, "करोड"), (10**5, "लाख"), (10**3, "हजार"), (100, "सय")]

DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
DIGIT = r"[0-9०-९]"


def number_to_words(n: int) -> str:
    if n < 100:
        return ONES[n]
    parts = []
    for value, name in SCALES:
        if n >= value:
            count, n = divmod(n, value)
            parts.append(f"{number_to_words(count)} {name}")
    if n:
        parts.append(ONES[n])
    return " ".join(parts)


def digits_one_by_one(s: str) -> str:
    return " ".join(ONES[int(d)] for d in s)


def _int(s: str) -> int:
    return int(s.translate(DEVANAGARI_DIGITS).replace(",", ""))


def _number(match: re.Match) -> str:
    raw = match.group(0)
    whole, _, frac = raw.translate(DEVANAGARI_DIGITS).replace(",", "").partition(".")
    if not frac and len(whole) >= 7 and "," not in raw:
        return digits_one_by_one(whole)            # phone numbers, codes
    words = number_to_words(int(whole))
    if frac:
        words += " दशमलव " + digits_one_by_one(frac)
    return words


def _time(match: re.Match) -> str:
    hour, minute = _int(match.group(1)), _int(match.group(2))
    if hour > 12:
        hour -= 12                                  # 21:00 -> नौ बजे (spoken 12-hour)
    spoken = f"{number_to_words(hour)} बजे"
    if minute:
        spoken = f"{number_to_words(hour)} बजेर {number_to_words(minute)} मिनेट"
    return spoken


NUMBER = rf"{DIGIT}{{1,3}}(?:,{DIGIT}{{2,3}})+(?:\.{DIGIT}+)?|{DIGIT}+(?:\.{DIGIT}+)?"


def normalize(text: str) -> str:
    # Times first (9:30, २१:००), so the colon isn't read as two numbers.
    text = re.sub(rf"\b({DIGIT}{{1,2}}):({DIGIT}{{2}})\b", _time, text)
    # Money: "रु. २५०", "Rs 250", "NPR 1,000" -> "दुई सय पचास रुपैयाँ".
    text = re.sub(rf"(?:रु\.?|Rs\.?|NPR)\s*({NUMBER})", lambda m: _number(re.match(NUMBER, m.group(1))) + " रुपैयाँ", text)
    # Percentages.
    text = re.sub(rf"({NUMBER})\s*%", lambda m: _number(re.match(NUMBER, m.group(1))) + " प्रतिशत", text)
    # Everything else.
    text = re.sub(NUMBER, _number, text)
    return re.sub(r"\s{2,}", " ", text)


if __name__ == "__main__":
    for sample in ["एक प्लेट बफ मम २५० रुपैयाँ हुन्छ।", "हामी ९ बजेसम्म खुला छौं।", "Closing time: 21:00 today", "रु. १,२५० तिर्नुहोस्",
                   "फोन ९८४१२३४५६७ मा गर्नुहोस्", "२.५ किलो", "१५% छुट", "सन् २०२६", "१०० र 1,00,000"]:
        print(sample, "->", normalize(sample))
