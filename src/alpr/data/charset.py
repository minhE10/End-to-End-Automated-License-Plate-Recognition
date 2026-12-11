"""Pinned vocabulary shared by preparation and CRNN; independent of filename parsing."""
from __future__ import annotations

import hashlib
import json
import unicodedata

PROVINCES = tuple('皖 沪 津 渝 冀 晋 蒙 辽 吉 黑 苏 浙 京 闽 赣 鲁 豫 鄂 湘 粤 桂 琼 川 贵 云 藏 陕 甘 青 宁 新 警 学'.split())
LETTERS = tuple('ABCDEFGHJKLMNPQRSTUVWXYZ')
DIGITS = tuple('0123456789')
TOKENS = ('<CTC_BLANK>',) + PROVINCES + LETTERS + DIGITS


def canonical_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True,
                       separators=(',', ':'), allow_nan=False) + '\n').encode('utf-8')


def charset_record() -> dict:
    return {
        'contract_version': 'alpr-contract-v1', 'charset_version': 'ccpd67-v1',
        'normalization': 'NFC', 'blank_index': 0, 'tokens': list(TOKENS),
        'tokens_sha256': hashlib.sha256(canonical_bytes(list(TOKENS))).hexdigest(),
        'allowed_lengths': [7],
    }


def encode_text(text: str) -> list[int]:
    text = unicodedata.normalize('NFC', text)
    if len(text) != 7:
        raise ValueError('unsupported_length: baseline requires seven characters')
    lookup = {token: i for i, token in enumerate(TOKENS)}
    try:
        return [lookup[char] for char in text]
    except KeyError as exc:
        raise ValueError(f'unsupported_token: {exc.args[0]}') from exc


def validate_ctc_target(target: list[int], timesteps: int = 40) -> None:
    if not target or any(not isinstance(i, int) or not 0 < i < len(TOKENS) for i in target):
        raise ValueError('CTC targets must contain vocabulary indices without blank')
    repeats = sum(a == b for a, b in zip(target, target[1:]))
    if timesteps < len(target) + repeats:
        raise ValueError('CTC alignment requires T >= L + adjacent repeats')
