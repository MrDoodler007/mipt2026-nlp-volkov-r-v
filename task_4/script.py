import re
import difflib
from math import log
from pathlib import Path
import numpy as np
from collections import Counter


def read_and_split(path: str):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    return list(text)


chars = read_and_split("task_4/мальчики_gt.txt")                # список символов
alphabet = set(chars)                                           # алфавит
duograms = ["".join(chars[i:i+2]) for i in range(len(chars)-1)] # список диграмм
trigrams = ["".join(chars[i:i+3]) for i in range(len(chars)-2)] # список триграмм
trigram_counts = Counter(trigrams)                              # словарь триграмм с их частотой
bigram_counts = Counter(duograms)                               # словарь биграмм с их частотой
unigram_counts = Counter(chars)                                 # словарь символов с их частотой
# print(trigram_counts.most_common(5))


def p_next(c1, c2, c3, eps=1e-6):
    tri = trigram_counts[c1 + c2 + c3]
    if tri:
        return tri / bigram_counts[c1 + c2]
    bi = bigram_counts[c2 + c3]
    if bi:
        return bi / unigram_counts[c2]
    return eps


# Модель ошибок из выравнивания gt <-> ocr
ocr_chars = read_and_split("task_4/мальчики_ocr.txt")            # список распознанных символов
opcodes = difflib.SequenceMatcher(None, chars, ocr_chars, autojunk=False).get_opcodes() # сравнение последовательностей
table_of_pairs = Counter()                                       # таблица пар (истина, наблюдение)
for tag, i1, i2, j1, j2 in opcodes:
    if tag == "equal":
        for c in chars[i1:i2]:
            table_of_pairs[c + c] += 1
    elif tag == "replace":
        for t, o in zip(chars[i1:i2], ocr_chars[j1:j2]):
            table_of_pairs[t + o] += 1


def p_obs(true, obs, eps=1e-7):
    c = table_of_pairs[true + obs]
    if c:
        return c / unigram_counts[true]
    return eps


# Витерби
sources = {}                                                     # наблюдение -> возможные истины
for k in table_of_pairs:
    sources.setdefault(k[1], set()).add(k[0])
sources = {o: sorted(t) for o, t in sources.items()}


def viterbi(observed):
    V = {("^", "^"): 0.0}                                        # лог-вероятности состояний (пара символов)
    backpointers = []
    for o in observed:
        newV, bp = {}, {}
        for (c1, c2), s in V.items():
            for c3 in sources.get(o, [o]):
                sc = s + log(p_next(c1, c2, c3)) + log(p_obs(c3, o))
                if sc > newV.get((c2, c3), float("-inf")):
                    newV[(c2, c3)] = sc
                    bp[(c2, c3)] = (c1, c2)
        V = newV
        backpointers.append(bp)
    state = max(V, key=V.get)
    path = []
    for bp in reversed(backpointers):
        path.append(state[1])
        state = bp[state]
    path.reverse()
    return path


corrected = viterbi(ocr_chars)                                   # исправленный поток символов
fixes = [i for i, (a, b) in enumerate(zip(ocr_chars, corrected)) if a != b]
print(f"Изменено символов: {len(fixes)}")
i = fixes[0]
print("Фрагмент до исправления:    ", "".join(ocr_chars[max(0, i-30):i+30]))
print("Фрагмент после исправления: ", "".join(corrected[max(0, i-30):i+30]))


def count_errors(a, b):                                          # подсчет ошибок между последовательностями
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return sum(max(i2-i1, j2-j1) for t, i1, i2, j1, j2 in sm.get_opcodes() if t != "equal")


print(f"Ошибок было: {count_errors(chars, ocr_chars)}")
print(f"Ошибок стало: {count_errors(chars, corrected)}")


# Оценка качества
def accuracy(a, b):                                              # точность = 1 - доля ошибок по выравниванию
    return 1 - count_errors(a, b) / len(a)

print(f"Посимвольная точность: {accuracy(chars, ocr_chars):.3f} -> {accuracy(chars, corrected):.3f}")

# Количество ложных и верных замен
true_at = {}                                                     # индекс в ocr -> истинный символ
for tag, i1, i2, j1, j2 in opcodes:
    if tag == "equal":
        for j in range(j1, j2):
            true_at[j] = ocr_chars[j]                            # распознан верно
    elif tag == "replace" and i2 - i1 == j2 - j1:
        for k in range(i2 - i1):
            true_at[j1 + k] = chars[i1 + k]                      # замена (истина, наблюдение)

good = bad = unknown = 0
for i in fixes:
    t = true_at.get(i)
    if t is None:
        unknown += 1
    elif corrected[i] == t:
        good += 1
    else:
        bad += 1
print(f"Замен: {len(fixes)}. Из них: верных {good}, ложных {bad}, вне выравнивания {unknown}")
