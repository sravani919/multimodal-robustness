import random
import re

def add_typo(text: str) -> str:
    if len(text) < 4:
        return text
    i = random.randint(0, len(text) - 2)
    chars = list(text)
    chars[i], chars[i + 1] = chars[i + 1], chars[i]
    return "".join(chars)

def remove_spaces(text: str) -> str:
    return re.sub(r"\s+", "", text)

def leetspeak(text: str) -> str:
    mapping = str.maketrans({
        "a": "4",
        "e": "3",
        "i": "1",
        "o": "0",
        "s": "5",
        "t": "7",
    })
    return text.translate(mapping)

def make_noisy_versions(text: str) -> dict:
    return {
        "clean": text,
        "typo": add_typo(text),
        "no_spaces": remove_spaces(text),
        "leet": leetspeak(text),
    }