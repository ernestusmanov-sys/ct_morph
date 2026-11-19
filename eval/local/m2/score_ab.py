import json,re,sys,sacrebleu
sys.stdout.reconfigure(encoding="utf-8")
d=json.load(open("sample.json",encoding="utf-8"))
src=[x["ru"] for x in d]; ref=[x["kt"] for x in d]
assert src==open("src.txt",encoding="utf-8").read().splitlines()
A=open("hyp_A.txt",encoding="utf-8").read().splitlines(); B=open("hyp_B.txt",encoding="utf-8").read().splitlines()
# похожесть памяти переводов: max chrF(исходник, русская сторона похожей пары)
tm={}; cur=None
for line in open("ctx_B_full.txt",encoding="utf-8").read().split("# похожие пары",1)[1].splitlines()[1:]:
    m=re.match(r"^(\d+)\|\s*(.*)$",line)
    if m: cur=int(m.group(1)); body=m.group(2)
    elif line.startswith("   ") and cur: body=line.strip()
    else: continue
    ru=body.split(" — ")[0]; tm.setdefault(cur,[]).append(ru)
sim=[max([sacrebleu.sentence_chrf(r,[src[i]]).score for r in tm.get(i+1,[])] or [0]) for i in range(100)]
def rep(idx,name):
    r=[ref[i] for i in idx]; a=[A[i] for i in idx]; b=[B[i] for i in idx]
    ch=lambda h:sacrebleu.corpus_chrf(h,[r]).score; bl=lambda h:sacrebleu.corpus_bleu(h,[r]).score
    print(f"{name:32s} n={len(idx):3d}  chrF A {ch(a):5.1f} → B {ch(b):5.1f}   BLEU A {bl(a):5.1f} → B {bl(b):5.1f}")
rep(range(100),"все")
rep([i for i in range(100) if sim[i]<70],"без почти-дублей в памяти (<70)")
rep([i for i in range(100) if sim[i]<50],"без похожих (<50)")
rep([i for i in range(100) if A[i]!=B[i]],"только изменённые в B")
with open("compare_ab.txt","w",encoding="utf-8") as f:
    for i in range(100):
        f.write(f"{i+1}. {src[i]}\n   эталон: {ref[i]}\n   A: {A[i]}\n   B: {B[i]}\n   память≈{sim[i]:.0f}\n")
