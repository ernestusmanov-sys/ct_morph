"""Сборка пакета ct_morph для коллег (решение владельца 26.11: разработчикам, словарь — весь).

Что входит: код разборщика (analyzer, grammar, sentence, syntax, generate, orth, cyrlat, latcyr, irregular),
данные для разбора (словарь, модели, частоты слов, правила), тесты, проверочные наборы и README_share.md.
Чего нет: полных текстов корпуса (sentences.txt, индексы примеров, пары переводов — права источников не позволяют
раздавать тексты), переводчика (нужен ключ API) и модулей, которые без текстов не работают (tm, corpus_choice,
translator, grammar_index).

  python build/package.py   →  dist/ct_morph-<версия>/ (папка), dist/ct_morph-<версия>.zip, dist/*.whl
Проверка: в чистом окружении pip install dist/*.whl и python -m pytest из распакованной папки.
"""
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if "--root" in sys.argv:          # модели из копии build/share_models.py (только материалы Сейрана оджа)
    ROOT = Path(sys.argv[sys.argv.index("--root") + 1])
VER = re.search(r'version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8")).group(1)
OUT = ROOT / "dist" / f"ct_morph-{VER}"
MODULES = ["__init__", "__main__", "analyzer", "grammar", "sentence", "syntax", "generate", "orth", "cyrlat",
           "latcyr", "irregular", "server"]
DATA = ["lexicon.json", "model.json", "context.json", "trigrams.json", "syncope.json", "rounding.json",
        "pos.json", "first_sense.json", "corpus.tsv", "nonstandard.tsv", "names.tsv", "toponyms.tsv",
        "extra_lemmas.tsv", "cyrlat_dict.tsv"]
EVAL = ["evaluate.py", "gold.tsv", "context_eval.py", "context_dev.tsv", "syntax_eval.py", "syntax_gold.tsv",
        "syntax_heldout.tsv", "syntax_roles.tsv"]
SKIP_TESTS = ("translator", "tm", "corpus_choice", "grammar_index")   # тесты модулей, которых нет в пакете


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    pkg = OUT / "ct_morph"
    (pkg / "data").mkdir(parents=True)
    for m in MODULES:
        shutil.copy(ROOT / "ct_morph" / f"{m}.py", pkg)
    missing = []
    for d in DATA:
        p = ROOT / "data" / d
        if p.exists():
            shutil.copy(p, pkg / "data")
        else:
            missing.append(d)
    if (ROOT / "data" / "grammar").is_dir():
        shutil.copytree(ROOT / "data" / "grammar", pkg / "data" / "grammar",
                        ignore=shutil.ignore_patterns("*.md", "*.txt"))
    (OUT / "eval").mkdir()
    for e in EVAL:
        shutil.copy(ROOT / "eval" / e, OUT / "eval")
    (OUT / "tests").mkdir()
    skipped = []
    for t in sorted((ROOT / "tests").glob("*.py")):
        src = t.read_text(encoding="utf-8")
        if any(re.search(rf"\b{s}\b", src) for s in SKIP_TESTS):
            skipped.append(t.name)
            continue
        shutil.copy(t, OUT / "tests")
    for f in ("pyproject.toml", "README_share.md"):
        shutil.copy(ROOT / f, OUT)
    (OUT / "README.md").write_text((ROOT / "README_share.md").read_text(encoding="utf-8"), encoding="utf-8")
    z = OUT.parent / f"{OUT.name}.zip"   # with_suffix срезал бы «.0» у 0.10.0
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in OUT.rglob("*"):
            if "__pycache__" not in p.parts:
                zf.write(p, p.relative_to(OUT.parent))
    r = subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "-q", "-w", str(ROOT / "dist"), str(OUT)],
                       capture_output=True, text=True)
    print("папка:", OUT)
    print("архив:", z, round(z.stat().st_size / 1e6, 1), "МБ")
    print("wheel:", "собран" if r.returncode == 0 else "ошибка: " + r.stderr[-500:])
    if missing:
        print("нет файлов данных:", missing)
    print("тесты не вошли (модули вне пакета):", skipped)


if __name__ == "__main__":
    main()
