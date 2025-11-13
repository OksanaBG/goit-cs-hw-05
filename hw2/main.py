
from __future__ import annotations

import argparse
import concurrent.futures as cf
import logging
import re
import sys
from collections import Counter, defaultdict
from itertools import islice
from typing import Dict, Iterable, Iterator, List, Sequence, Tuple

import matplotlib.pyplot as plt
import requests


# ----------------------------- Логування -----------------------------
LOGGER = logging.getLogger("mapreduce_words")
_handler = logging.StreamHandler(sys.stdout)
_handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
LOGGER.addHandler(_handler)
LOGGER.setLevel(logging.INFO)


# ----------------------------- Завантаження -----------------------------
def fetch_text(url: str, timeout: int = 20) -> str:
    """Завантажує текст за URL з базовою обробкою помилок."""
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    # Декодуємо як є: requests підбере кодування автоматично (encoding or apparent_encoding)
    return resp.text


# ----------------------------- Токенізація -----------------------------
WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿҐґІіЇїЄєA-Яа-я']+")


def tokenize(text: str, min_len: int = 2) -> List[str]:
    """Виділяє слова (латиниця/кирилиця, апостроф), зводить до lower, фільтрує короткі."""
    tokens = [w.lower() for w in WORD_RE.findall(text)]
    if min_len > 1:
        tokens = [w for w in tokens if len(w) >= min_len]
    return tokens


# ----------------------------- MapReduce -----------------------------
def map_word(word: str) -> Tuple[str, int]:
    """Map: перетворює слово на пару (слово, 1)."""
    return word, 1


def shuffle(pairs: Iterable[Tuple[str, int]]) -> Iterator[Tuple[str, List[int]]]:
    """
    Shuffle: групує значення (1) за однаковими словами.
    Повертає ітератор (слово, [1,1,1,...]).
    """
    grouped: Dict[str, List[int]] = defaultdict(list)
    for key, val in pairs:
        grouped[key].append(val)
    return grouped.items()


def reduce_item(item: Tuple[str, List[int]]) -> Tuple[str, int]:
    """Reduce: підсумовує список одиниць для слова."""
    key, values = item
    return key, sum(values)


def chunked(seq: Sequence, size: int) -> Iterator[Sequence]:
    """Розбиває послідовність на шматки фіксованого розміру."""
    it = iter(seq)
    while True:
        chunk = list(islice(it, size))
        if not chunk:
            break
        yield chunk


def map_reduce_count(words: List[str], workers: int = 8, reduce_parallel: bool = True) -> Dict[str, int]:
    """
    Запускає MapReduce-рахунок:
      - Map виконується паралельно в пулі потоків
      - Shuffle — групування у памʼяті
      - Reduce — паралельно по чанках (опційно)
    """
    LOGGER.info("Map (паралельно) для %d слів ...", len(words))
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        mapped = list(pool.map(map_word, words))

    LOGGER.info("Shuffle (групування пар ключ-значення) ...")
    shuffled = list(shuffle(mapped))  # (слово, [1,1,...])

    LOGGER.info("Reduce (%s) ...", "паралельно" if reduce_parallel else "послідовно")
    if reduce_parallel:
        # Щоб зменшити накладні витрати, редюсимо чанками
        results: List[Tuple[str, int]] = []
        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            for chunk in chunked(shuffled, 10_000):
                results.extend(pool.map(reduce_item, chunk))
    else:
        results = list(map(reduce_item, shuffled))

    return dict(results)


# ----------------------------- Візуалізація -----------------------------
def visualize_top_words(freqs: Dict[str, int], top_n: int = 10, title: str | None = None, save: str | None = None) -> None:
    """
    Будує горизонтальну гістограму ТОП-N слів.
    Якщо save вказано — зберігає графік у файл, інакше показує вікно.
    """
    if not freqs:
        LOGGER.warning("Порожній словник частот — нічого візуалізувати.")
        return

    counter = Counter(freqs)
    top_items = counter.most_common(top_n)
    words, counts = zip(*top_items)

    plt.figure(figsize=(10, 6))
    plt.barh(words, counts, alpha=0.7)
    plt.gca().invert_yaxis()  # найчастіші зверху
    plt.xlabel("Частота")
    plt.ylabel("Слова")
    plt.title(title or f"Top {top_n} найчастіших слів")
    plt.tight_layout()

    if save:
        plt.savefig(save, dpi=150)
        LOGGER.info("Збережено графік: %s", save)
    else:
        plt.show()


# ----------------------------- CLI -----------------------------
DEFAULT_STOPWORDS = {
    # Англ. стоп-слова (мінімальний набір). За потреби розширюй.
    "the", "of", "and", "a", "to", "in", "is", "it", "that", "i", "for", "on", "you", "with", "as", "was", "are",
    "be", "at", "by", "this", "not", "or", "from", "but", "have", "an", "they", "which", "we", "his", "her",
}

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Аналіз частоти слів через MapReduce + візуалізація")
    p.add_argument("--url", required=True, help="URL-адреса тексту")
    p.add_argument("--top", type=int, default=10, help="Скільки топ-слів показати (за замовчуванням 10)")
    p.add_argument("--workers", type=int, default=8, help="Кількість потоків для Map/Reduce (за замовчуванням 8)")
    p.add_argument("--min-len", type=int, default=2, help="Мінімальна довжина слова для врахування")
    p.add_argument("--no-stopwords", action="store_true", help="Не фільтрувати стоп-слова")
    p.add_argument("--save", help="Зберегти графік у файл (PNG, SVG тощо)")
    p.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO",
                   help="Рівень логування (за замовчуванням INFO)")
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    LOGGER.setLevel(getattr(logging, args.log_level, logging.INFO))

    try:
        LOGGER.info("Завантаження тексту: %s", args.url)
        text = fetch_text(args.url)
        LOGGER.info("Завантажено %d символів", len(text))
    except Exception as e:
        LOGGER.error("Не вдалося завантажити текст: %s", e)
        sys.exit(1)

    # Токенізація
    words = tokenize(text, min_len=args.min_len)

    # Стоп-слова (опційно)
    if not args.no_stopwords:
        words = [w for w in words if w not in DEFAULT_STOPWORDS]

    if not words:
        LOGGER.error("Після токенізації/фільтрації не залишилось слів.")
        sys.exit(1)

    # MapReduce підрахунок
    freqs = map_reduce_count(words, workers=args.workers, reduce_parallel=True)

    # Візуалізація
    visualize_top_words(freqs, top_n=args.top, title="Top найчастіших слів", save=args.save)


if __name__ == "__main__":
    main()