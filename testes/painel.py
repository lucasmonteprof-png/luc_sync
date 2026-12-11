"""Roda o painel sem interação (comparar e, opcionalmente, exportar) e mostra o que aparece na tela.
    python3 testes/painel.py ORIGINAL PORTUGUES [PORTUGUES2 ...] [--exportar SAIDA.fcpxml]"""
import os, sys, time
from pathlib import Path
os.environ["NOVELA_SEM_HISTORICO"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unittest import mock
import app, resolve_bridge
args = [x for x in sys.argv[1:] if not x.startswith("--")]
out = None
if "--exportar" in sys.argv:
    out = sys.argv[sys.argv.index("--exportar") + 1]
    args = [x for x in args if x != out]
A, Bs = args[0], args[1:]
w = app.App(); w.path_a.set(A); w.path_b.set(Bs[0])
for b in Bs[1:]:
    w._add_pt_row(b)
w._start()
def pump(cond, lim=1800):
    t0 = time.time()
    while time.time() - t0 < lim and not cond():
        w.update(); time.sleep(0.05)
pump(lambda: (w.report is not None and str(w.btn_run["state"]) == "normal") or w.status.get().startswith("Erro"))
print("STATUS:", w.status.get())
print("RESUMO:", w.summary.get())
for i in w.tree.get_children():
    print("  LINHA:", w.tree.item(i)["values"])
print("  MAPA:"); [print("    ", w.log.get(k)) for k in range(w.log.size())]
if out:
    msgs = []
    with mock.patch.object(app.filedialog, "asksaveasfilename", return_value=out), \
         mock.patch.object(resolve_bridge, "available", return_value=False), \
         mock.patch.object(app.messagebox, "showinfo", side_effect=lambda t, m: msgs.append(m)), \
         mock.patch.object(app.messagebox, "showerror", side_effect=lambda t, m: msgs.append("ERRO: " + m)):
        w._export(); pump(lambda: bool(msgs))
    print("EXPORT:", w.status.get()); print(w.sync_text.get())
w.destroy()
