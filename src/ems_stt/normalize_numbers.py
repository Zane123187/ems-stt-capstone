"""Conservative English cardinal/decimal normalization for supplemental WER.

Input must already use the project's punctuation normalization. No contextual
shorthand, synonym, contraction or medical-unit inference is performed.
"""
import re

SMALL = dict(zip(('zero one two three four five six seven eight nine ten eleven '
                  'twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen').split(), range(20)))
TENS = dict(zip('twenty thirty forty fifty sixty seventy eighty ninety'.split(), range(20, 100, 10)))
SCALES = {'thousand': 1000, 'million': 1000000, 'billion': 1000000000}


def _under_hundred(words, start):
    if start >= len(words):
        return None
    word = words[start]
    if word in SMALL:
        return SMALL[word], start + 1
    if word in TENS:
        value, end = TENS[word], start + 1
        if end < len(words) and 1 <= SMALL.get(words[end], -1) <= 9:
            value += SMALL[words[end]]
            end += 1
        return value, end
    return None


def _under_thousand(words, start):
    result = _under_hundred(words, start)
    if result is None:
        return None
    value, end = result
    if 1 <= value <= 9 and end < len(words) and words[end] == 'hundred':
        value *= 100
        end += 1
        candidate = end + 1 if end < len(words) and words[end] == 'and' else end
        rest = _under_hundred(words, candidate)
        if rest is not None:
            part, end = rest
            value += part
    return value, end


def _cardinal(words, start):
    result = _under_thousand(words, start)
    if result is None:
        return None
    value, end = result
    total, last_scale = 0, float('inf')
    while end < len(words) and words[end] in SCALES:
        scale = SCALES[words[end]]
        if scale >= last_scale or value == 0:
            break
        total += value * scale
        last_scale = scale
        end += 1
        candidate = end + 1 if end < len(words) and words[end] == 'and' else end
        rest = _under_thousand(words, candidate)
        if rest is None:
            return total, end
        next_value, next_end = rest
        if next_end < len(words) and SCALES.get(words[next_end], 0) >= last_scale:
            return total, end
        value, end = next_value, next_end
    return total + value, end


def _literal(token):
    """Preserve signs and identifier-like leading zeros; canonicalize decimals."""
    if re.fullmatch(r'[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?', token):
        token = token.replace(',', '')
    match = re.fullmatch(r'([+-]?)(\d*)(?:\.(\d+))?', token)
    if match is None or not (match[2] or match[3]):
        return None
    sign, whole, fraction = match.groups()
    whole = whole or '0'
    fraction = (fraction or '').rstrip('0')
    return sign + whole + ('.' + fraction if fraction else '')


def _spoken(words, start):
    end, sign = start, ''
    if words[end] in ('minus', 'negative', 'plus'):
        sign = '+' if words[end] == 'plus' else '-'
        end += 1
        if end == len(words):
            return None
    result = _cardinal(words, end)
    if result is None:
        if words[end] != 'point':
            return None
        whole = 0
    else:
        whole, end = result
    if end < len(words) and words[end] == 'point':
        cursor, digits = end + 1, []
        while cursor < len(words):
            word = words[cursor]
            if word in SMALL and 0 <= SMALL[word] <= 9:
                digits.append(str(SMALL[word]))
            elif len(word) == 1 and word.isascii() and word.isdigit():
                digits.append(word)
            else:
                break
            cursor += 1
        if digits:
            return _literal(sign + str(whole) + '.' + ''.join(digits)), cursor
        if result is None:
            return None
    return sign + str(whole), end


def normalize_numbers_with_changes(text):
    words = text.split()
    output, changes = [], []
    start = 0
    while start < len(words):
        token = words[start]
        parsed = _spoken(words, start)
        if parsed is not None:
            replacement, end = parsed
        elif token == '%':
            replacement, end = 'percent', start + 1
        elif token.endswith('%') and _literal(token[:-1]) is not None:
            replacement, end = _literal(token[:-1]) + ' percent', start + 1
        else:
            replacement, end = _literal(token), start + 1
            if replacement is None:
                replacement = token
        before = ' '.join(words[start:end])
        output.append(replacement)
        if before != replacement:
            changes.append(dict(input_token_start=start, input_token_end=end,
                                before=before, after=replacement))
        start = end
    return ' '.join(output), changes


def normalize_numbers(text):
    return normalize_numbers_with_changes(text)[0]
