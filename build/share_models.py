"""Модели разборщика для пакета коллегам — только на материалах Сейрана оджа (решение владельца 26.11:
основной корпус наружу не отдаём, ни текстами, ни статистикой).

Делает отдельную копию проекта (git worktree D:/Claude/ct_morph_share, ветка share), чтобы не трогать рабочие
модели, и в ней:
  1) словарь без статей только из словарей kirimakademiyasi (Керимов, Риза Фазыл);
  2) корпус: crh_open 5M коллеги (build/crhopen_share.py, с 28.11), phase0 (детская литература, уроки, культура речи, фразеология), блоки уроков курса,
     «Сейран оджанынъ дерслери», архив документов Сейрана оджа (CT_MORPH_ONLY_SEYRAN=1 в build/corpus.py);
  3) переобучение: частоты разборов, выпадение гласного, тройки букв, соседние слова, огубление, части речи;
  4) проверки: pytest, eval/evaluate.py, eval/context_eval.py.
Потом:  python build/package.py --root D:/Claude/ct_morph_share

  python build/share_models.py
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHARE = Path("D:/Claude/ct_morph_share")
PY = sys.executable
PHASE0 = "D:/новая темка/phase0/parsed"
DROP_SRC = {"kerimov", "rizafazyl"}
CRH_OPEN = Path("D:/Claude/ct_mt/sources/crh_open/crh_open_5M.jsonl")


def run(*args):
    print("===", " ".join(args), flush=True)
    env = dict(os.environ, CT_MORPH_ONLY_SEYRAN="1", PYTHONIOENCODING="utf-8")
    subprocess.run(list(args), cwd=SHARE, env=env, check=True)


def main():
    if not SHARE.exists():
        subprocess.run(["git", "worktree", "add", "-f", "-B", "share", str(SHARE), "HEAD"], cwd=ROOT, check=True)
    else:   # свежая копия текущего кода (рабочие модели берутся из коммита)
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        subprocess.run(["git", "reset", "--hard", head], cwd=SHARE, check=True)
    raw = SHARE / "data" / "raw"
    (raw / "books").mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "data" / "raw" / "content.lesson_blocks.sql", raw)
    shutil.copytree(ROOT / "data" / "raw" / "books" / "seyran_dersleri", raw / "books" / "seyran_dersleri",
                    dirs_exist_ok=True)
    # корпус crh_open 5M коллеги (латиница → кириллица; модели пакета учатся и на нём — решение владельца 28.11)
    subprocess.run([PY, "build/crhopen_share.py", str(CRH_OPEN), str(raw / "books" / "latin" / "crhopen5m.txt")],
                   cwd=SHARE, env=dict(os.environ, PYTHONIOENCODING="utf-8"), check=True)
    lex_p = SHARE / "data" / "lexicon.json"
    lex = json.load(open(lex_p, encoding="utf-8"))
    kept = [e for e in lex if not (set(e.get("src") or ()) and set(e.get("src")) <= DROP_SRC)]
    json.dump(kept, open(lex_p, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"словарь: {len(lex)} → {len(kept)} статей", flush=True)
    run(PY, "build/corpus.py", PHASE0, "data/raw/content.lesson_blocks.sql")
    run(PY, "build/build_trigrams.py")
    run(PY, "build/train.py", "2")
    run(PY, "build/syncope.py")
    run(PY, "build/train_context.py", "3", "0.5")
    run(PY, "build/rounding.py")
    run(PY, "build/build_pos.py")
    for args in ([PY, "-m", "pytest", "-q"], [PY, "eval/evaluate.py"], [PY, "eval/context_eval.py"]):
        print("===", " ".join(args[1:]), flush=True)
        subprocess.run(args, cwd=SHARE, env=dict(os.environ, PYTHONIOENCODING="utf-8"))


if __name__ == "__main__":
    main()
