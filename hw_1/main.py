#!/usr/bin/env python3

"""
Асинхронне сортування файлів (stdlib only)
-----------------------------------------
Скрипт рекурсивно читає всі файли з вихідної папки (--src)
і асинхронно копіює їх у підпапки цільової директорії (--dst),
сортування відбувається на основі розширення файлів.

Асинхронність реалізовано через asyncio — блокувальні операції
(створення папок і копіювання файлів) виконуються у ThreadPoolExecutor.

python async_sorter_stdlib.py --src "/path/to/source" --dst "/path/to/output" --concurrency 64 --log-level INFO
"""

import argparse
import asyncio
import logging
import shutil
import sys
from pathlib import Path
from typing import Iterable


# ----------------------- Налаштування логування -----------------------
LOGGER = logging.getLogger("async_sorter")
_handler = logging.StreamHandler(sys.stdout)
_handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
LOGGER.addHandler(_handler)
LOGGER.setLevel(logging.INFO)


# -------------------------- Допоміжні функції --------------------------
def normalize_ext(name: str) -> str:
    """
    Отримує розширення файлу без крапки та у нижньому регістрі.
    Якщо розширення відсутнє або файл прихований — повертає 'no_ext'.
    """
    p = Path(name)
    ext = (p.suffix or "").lstrip(".").lower()
    return ext if ext else "no_ext"


def unique_target_path(base_dir: Path, target_name: str) -> Path:
    """
    Уникає колізій назв файлів у цільовій папці.
    Якщо файл з таким іменем вже існує, додає суфікс (1), (2), ...
    """
    candidate = base_dir / target_name
    if not candidate.exists():
        return candidate

    p = Path(target_name)
    stem, suffix = p.stem, p.suffix
    i = 1
    while True:
        new_name = f"{stem} ({i}){suffix}"
        candidate = base_dir / new_name
        if not candidate.exists():
            return candidate
        i += 1


def iter_files_recursively(root: Path) -> Iterable[Path]:
    """
    Рекурсивно перебирає всі файли у директорії root.
    """
    for p in root.rglob("*"):
        if p.is_file():
            yield p


# ----------------------- Основні асинхронні функції -----------------------
async def copy_file(loop: asyncio.AbstractEventLoop, sem: asyncio.Semaphore, src: Path, dst_root: Path) -> None:
    """
    Асинхронно копіює один файл у підпапку цільової директорії
    відповідно до його розширення.
    Використовує семафор для контролю рівня паралельності.
    """
    async with sem:
        try:
            # Визначаємо підпапку за розширенням
            ext = normalize_ext(src.name)
            target_dir = dst_root / ext

            # Створюємо підпапку (у пулі потоків)
            await loop.run_in_executor(None, target_dir.mkdir, True, True)  # parents=True, exist_ok=True

            # Формуємо унікальний шлях до файлу (щоб уникнути дублювання)
            target_path = await loop.run_in_executor(None, unique_target_path, target_dir, src.name)

            # Копіюємо файл (збереження дати/метаданих)
            await loop.run_in_executor(None, shutil.copy2, src, target_path)

            LOGGER.info("OK  -> %s  ==>  %s", src, target_path)
        except Exception as e:
            LOGGER.error("FAIL -> %s: %s", src, e)


async def read_folder(src_root: Path, dst_root: Path, concurrency: int = 64) -> None:
    """
    Рекурсивно читає всі файли у вихідній папці src_root
    і асинхронно копіює їх у підпапки директорії призначення dst_root.
    """
    # Перевіряємо існування вихідної папки
    if not src_root.exists():
        raise FileNotFoundError(f"Вихідна папка не існує: {src_root}")
    if not src_root.is_dir():
        raise NotADirectoryError(f"Очікувалась папка, отримано файл: {src_root}")

    loop = asyncio.get_running_loop()

    # Якщо цільова папка вже існує — не створюємо повторно
    if not dst_root.exists():
        await loop.run_in_executor(None, dst_root.mkdir, True, True)

    # Збираємо список файлів
    files = list(iter_files_recursively(src_root))
    if not files:
        LOGGER.info("Файлів не знайдено у: %s", src_root)
        return

    LOGGER.info("Знайдено %d файлів. Паралельність: %d", len(files), concurrency)

    # Обмежуємо кількість одночасних копіювань
    sem = asyncio.Semaphore(concurrency)

    # Створюємо асинхронні задачі копіювання
    tasks = [asyncio.create_task(copy_file(loop, sem, f, dst_root)) for f in files]

    # Очікуємо завершення всіх задач
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Додаткове логування помилок
    for r in results:
        if isinstance(r, Exception):
            LOGGER.error("Під час виконання виникла помилка: %s", r)


# ----------------------- Аргументи командного рядка -----------------------
def build_parser() -> argparse.ArgumentParser:
    """
    Створює парсер для обробки аргументів командного рядка.
    """
    p = argparse.ArgumentParser(description="Асинхронне сортування файлів (stdlib only)")
    p.add_argument("--src", required=True, help="Вихідна папка (source folder)")
    p.add_argument("--dst", required=True, help="Цільова папка (output folder)")
    p.add_argument("--concurrency", type=int, default=64, help="Паралельність копіювань (за замовчуванням: 64)")
    p.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO",
                   help="Рівень логування (за замовчуванням: INFO)")
    return p


def configure_logging(level: str) -> None:
    """
    Встановлює рівень деталізації логування.
    """
    LOGGER.setLevel(getattr(logging, level, logging.INFO))


# ------------------------------ Точка входу ------------------------------
def main() -> None:
    """
    Основна функція запуску програми.
    Обробляє аргументи, налаштовує логування
    і запускає асинхронну функцію read_folder().
    """
    parser = build_parser()
    args = parser.parse_args()

    configure_logging(args.log_level)

    src_root = Path(args.src).resolve()
    dst_root = Path(args.dst).resolve()

    try:
        asyncio.run(read_folder(src_root, dst_root, concurrency=args.concurrency))
    except Exception as e:
        LOGGER.error("Фатальна помилка: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
