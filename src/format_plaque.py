import re


LETTRES_PLAQUE = "أبدهوطيكلمنصرفس"
LETTRES_OCR = LETTRES_PLAQUE + "إآا"
CODE_REGION_MIN = 1
CODE_REGION_MAX = 89


def formater_plaque(numero, lettre, code):
    return f"{numero or '?'} | {lettre or '?'} | {code or '?'}"


def verifier_coherence(numero, lettre, code):
    return (
        bool(re.fullmatch(r"[0-9]{1,5}", numero or ""))
        and len(lettre or "") == 1
        and lettre in LETTRES_PLAQUE
        and bool(re.fullmatch(r"[0-9]{1,2}", code or ""))
        and code[0] != "0"
        and CODE_REGION_MIN <= int(code) <= CODE_REGION_MAX
    )
