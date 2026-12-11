#!/usr/bin/env python3
"""
luc_sync — painel visual.

Escolha o vídeo ORIGINAL e o vídeo em PORTUGUÊS e clique em Comparar. O
painel mostra só os pontos onde as imagens deixam de bater, com prévia lado a
lado. Se o original junta dois capítulos, "+ Outro vídeo" acrescenta o vídeo
em português que vem DEPOIS (a comparação segue nele quando o 1º acaba; os
arquivos não são emendados).

FILA: "+ Adicionar à fila" guarda os vídeos escolhidos (com as opções marcadas
naquele momento) e limpa os campos para o próximo; "▶ Comparar a fila" roda
um por vez — cada um é comparado e EXPORTADO sozinho (timeline, marcadores,
resumo e relatório na pasta do vídeo original). No fim, uma pergunta só para
criar todas as timelines no Resolve.

    python3 app.py [original portugues [portugues2 ...] [--run]]
"""
from __future__ import annotations

import json
import queue
import re
import threading
import tkinter as tk
from dataclasses import asdict
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

import novela_sync
import sequencia
from novela_sync import tc
from sync_engine import Cancelled, Engine, preview_frames

VIDEO_TYPES = [("Vídeos", "*.mp4 *.mkv *.mov *.avi *.ts *.m4v *.wmv *.mpg *.mpeg *.webm"),
               ("Todos os arquivos", "*")]
PREV = (256, 144)


def _tamanho(b):
    return f"{b / 1e9:.1f} GB".replace(".", ",") if b >= 1e9 else f"{max(1, round(b / 1e6))} MB"


def natural_key(path):
    """Ordem "humana" dos nomes: 9.mkv antes de 10.mkv."""
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", Path(path).name)]


def summary_for(r):
    """Texto do resumo de uma comparação (a linha grande do painel) e se bate tudo."""
    speed = ""
    if abs(r.speed - 1) > 0.0005:
        pct = (1 / r.speed - 1) * 100
        speed = f"   (o português passa {abs(pct):.2f}% {'mais rápido' if pct > 0 else 'mais devagar'})"
    converted = (f"\n✓ {len(r.fps_conversions)} cópia(s) lossless do português convertida(s) "
                 "para o fps do original; os originais foram mantidos."
                 if r.fps_conversions else "")
    # com vários vídeos em português: algum deles não bate com nada?
    ps = r.pt_parts()
    aviso = ""
    if len(ps) > 1:
        used = {sequencia.locate(ps, s["v"] * (s["a0"] + s["a1"]) / 2 + s["c"])[0] for s in r.segments}
        nao = [f"{k + 1}º vídeo em português ({p['name']})" for k, p in enumerate(ps) if k not in used]
        if len(nao) == 1:
            aviso = f"\n⚠ O {nao[0]} não bate com nenhum trecho deste original — confira se é o arquivo certo"
        elif nao:
            aviso = (f"\n⚠ Estes vídeos não batem com nenhum trecho deste original: {'; '.join(nao)} — "
                     f"confira se são os arquivos certos")
    if r.problems:
        n = len(r.problems)
        ok_s = sum(max(0.0, s["a1"] - s["a0"]) for s in r.segments)
        return (f"✗ {n} ponto{'s' if n > 1 else ''} onde as imagens não batem{speed}{converted}\n"
                f"{ok_s / max(1e-6, r.dur_a) * 100:.0f}% do original bate com o português"
                + (f" ({len(ps)} vídeos)" if len(ps) > 1 else "") + ", em "
                f"{len(r.segments)} trecho(s) — o mapa abaixo mostra onde cada um está no português" + aviso), False
    return f"✓ As imagens batem do início ao fim{speed}{converted}" + aviso, True


def write_report(r, summary, p):
    """Relatório em texto (e .json ao lado) de uma comparação."""
    ps = r.pt_parts()
    lines = [f"Original:  {r.a}"]
    lines += ([f"Português: {r.b}"] if len(ps) == 1 else
              [f"Português ({len(ps)} vídeos, em sequência):"] + [f"   {k + 1}º vídeo: {q['path']}" for k, q in enumerate(ps)])
    lines += [f"Velocidade do português em relação ao original: {r.speed:.5f}",
              f"Enquadramento: {r.geometry}", ""]
    for item in r.fps_conversions:
        lines.append(f"Cópia convertida lossless ({item['target_fps']:.3f} fps): {item['output']}")
        lines.append(f"   Original preservado: {item['source']}")
    if r.fps_conversions:
        lines.append("")
    lines += [summary, ""]
    for n, pr in enumerate(r.problems, 1):
        lines.append(f"{n}. {pr.kind}")
        lines.append(f"   Original:  {tc(pr.a_start)} → {tc(pr.a_end)}")
        lines.append(f"   Português: {r.tcb(pr.b_start)} → {r.tcb(pr.b_end)}")
        lines.append(f"   {pr.desc}")
    lines += ["", "Mapa (onde cada trecho do original está no português):"]
    lines += [txt for txt, _ in App._map_rows(r)]
    Path(p).write_text("\n".join(lines), encoding="utf-8")
    Path(p).with_suffix(".json").write_text(json.dumps(r.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


def export_name(r):
    """Nome padrão da timeline: "<original> x <português> [+ <português 2>...]"."""
    return f"{Path(r.a).stem} x " + " + ".join(
        Path(q.get("name", q["path"])).stem for q in r.pt_parts())


def run_job(job, put, cancel):
    """Uma comparação da fila: compara, exporta a timeline (com as opções do
    item) e grava resumo e relatório na pasta do vídeo original. put(evento)
    manda o andamento para o painel. Retorna (relatório, motor, (fcpxml, edl, st) ou None)."""
    import timeline_export
    a, bs, o = job["a"], job["bs"], job["opts"]
    tag = job.get("tag", "")
    prog = lambda f, m: put(("progress", f, f"{tag}{m}"))                    # noqa: E731
    faltam = [x for x in [a] + list(bs) if not Path(x).is_file()]
    if faltam:
        raise RuntimeError("não encontrei " + ", ".join(Path(x).name for x in faltam) + " (foi movido ou apagado?)")
    eng = Engine(a, bs if len(bs) > 1 else bs[0], 5, on_progress=prog,
                 on_checkpoint=lambda c: put(("checkpoint", c)), on_problem=lambda p: put(("problem", p)),
                 cancel=cancel)
    eng.normalize_pt_fps = bool(o.get("fps_convert"))
    put(("qengine", job["id"], eng))
    r = eng.run()
    put(("qcompared", job["id"], r))
    if not r.segments:                                  # nada bate: não há timeline para montar
        write_report(r, summary_for(r)[0], Path(a).parent / (export_name(r) + "_relatorio.txt"))
        return r, eng, None
    job["state"] = "exportando"
    put(("qstate", job["id"]))
    eng.on_problem = lambda pr: None
    eng.measure_map(on_progress=prog)
    if not o["old"]:
        eng.conform(on_progress=prog)
    tags = (["old"] if o["old"] else []) + (["som"] if o["som"] else [])      # (a mesma comparação com outras
    out = Path(a).parent / (export_name(r) + (f" ({', '.join(tags)})" if tags else "") + ".fcpxml")   # opções não sobrescreve)
    fx, edl, st = timeline_export.export(r, out, log=lambda m: put(("progress", None, f"{tag}{m}")),
                                         audio_sync=o["som"], flac=o["flac"], old=o["old"], progress=prog,
                                         cancel=eng._check_cancel)
    fx.with_name(fx.stem + "_sincronia.txt").write_text(st["summary"], encoding="utf-8")
    write_report(r, summary_for(r)[0], fx.with_name(fx.stem + "_relatorio.txt"))
    return r, eng, (fx, edl, st)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("luc_sync")
        self.geometry("1440x820")
        self.minsize(1000, 640)
        self.events: queue.Queue = queue.Queue()
        self.cancel = threading.Event()
        self.worker: threading.Thread | None = None
        self.report = None
        self.engine = None
        self.problems = []
        self._photos = []
        self.busy = False                                  # comparação/exportação avulsa rodando
        self.jobs = []                                     # fila: dict(id, a, bs, opts, state, ...)
        self.qlock = threading.Lock()
        self.queue_running = False
        self._qid = 0
        self._qrun = 0
        self._qf_shown = False
        self._build()
        self.after(100, self._poll)

    # ------------------------------------------------------------ layout
    def _build(self):
        pad = dict(padx=10, pady=6)
        top = ttk.Frame(self)
        top.pack(fill="x", **pad)
        self.top = top
        self.path_a = tk.StringVar()
        self.path_b = tk.StringVar()                       # 1º vídeo em português
        self.pt_rows = []                                  # vídeos em português seguintes: (var, widgets...)
        for row, (label, var, cmd) in enumerate((
                ("1. Vídeo original (imagem original)", self.path_a, lambda: self._choose(self.path_a)),
                ("2. Vídeo em português", self.path_b, self._choose_pt))):
            ttk.Label(top, text=label, width=32).grid(row=row, column=0, sticky="w", pady=3)
            ttk.Entry(top, textvariable=var).grid(row=row, column=1, sticky="ew", padx=6)
            ttk.Button(top, text="Escolher…", command=cmd).grid(row=row, column=2)
        ttk.Button(top, text="+ Outro vídeo", command=self._add_pt_click).grid(row=1, column=3, padx=(6, 0))
        top.columnconfigure(1, weight=1)

        opts = ttk.Frame(self)
        opts.pack(fill="x", **pad)
        self.interval = tk.StringVar(value="5")            # (a comparação é sempre completa)
        self.btn_run = ttk.Button(opts, text="▶  Comparar", command=self._start)
        self.btn_run.pack(side="left", padx=(0, 6))
        self.btn_qadd = ttk.Button(opts, text="+ Adicionar à fila", command=self._queue_add)
        self.btn_qadd.pack(side="left", padx=(0, 12))
        self.btn_cancel = ttk.Button(opts, text="Cancelar", command=self._cancel, state="disabled")
        self.btn_cancel.pack(side="left")
        self.btn_cache = ttk.Button(opts, text="Apagar cache…", command=self._ask_clear_cache)
        self.btn_cache.pack(side="left", padx=(18, 0))
        self.btn_save = ttk.Button(opts, text="Salvar relatório…", command=self._save, state="disabled")
        self.btn_save.pack(side="right")
        self.btn_export = ttk.Button(opts, text="Exportar timeline (Resolve)…", command=self._export,
                                     state="disabled")
        self.btn_export.pack(side="right", padx=6)
        # caixas da exportação (todas desmarcadas = timeline quadro a quadro, som dos clipes):
        #   sincronia do SOM: primeiro a imagem, depois o som -> camada de áudio editada
        #   FLAC: o mesmo som também num arquivo (só com a sincronia do som)
        #   (old): a timeline do jeito anterior, um clipe por trecho (bem menos cortes)
        # (numa linha própria, embaixo dos botões: tudo cabe na largura da janela)
        opts2 = ttk.Frame(self)
        opts2.pack(fill="x", padx=10, pady=(0, 4))
        self.audio_sync = tk.BooleanVar(value=False)
        self.audio_flac = tk.BooleanVar(value=False)
        self.old_tl = tk.BooleanVar(value=False)
        self.chk_flac = ttk.Checkbutton(opts2, text="Gerar FLAC do som", variable=self.audio_flac, state="disabled")
        self.chk_flac.pack(side="right", padx=(8, 0))
        ttk.Checkbutton(opts2, text="Sincronizar o áudio também", variable=self.audio_sync,
                        command=lambda: self.chk_flac.configure(
                            state="normal" if self.audio_sync.get() else "disabled")).pack(side="right", padx=(12, 0))
        ttk.Checkbutton(opts2, text="Timeline do jeito anterior, menos cortes (old)",
                        variable=self.old_tl).pack(side="right", padx=(12, 0))
        ttk.Label(opts2, text="Na exportação (e em cada item que entra na fila):", foreground="#555").pack(side="right")

        # --- fila (aparece quando há algo nela)
        self.qf = ttk.Frame(self)
        qtop = ttk.Frame(self.qf)
        qtop.pack(fill="x")
        self.qtitle = tk.StringVar(value="Fila")
        ttk.Label(qtop, textvariable=self.qtitle, font=("Helvetica", 13, "bold")).pack(side="left")
        self.btn_qrun = ttk.Button(qtop, text="▶  Comparar a fila", command=self._queue_run)
        self.btn_qrun.pack(side="left", padx=(12, 6))
        self.btn_qdel = ttk.Button(qtop, text="Tirar da fila", command=self._queue_remove)
        self.btn_qdel.pack(side="left")
        self.btn_qclr = ttk.Button(qtop, text="Limpar a fila", command=self._queue_clear)
        self.btn_qclr.pack(side="left", padx=6)
        ttk.Label(qtop, foreground="#555", text="cada uma é comparada e exportada na pasta do vídeo original · "
                  "duplo clique numa pronta mostra o resultado").pack(side="left", padx=(10, 0))
        qlist = ttk.Frame(self.qf)
        qlist.pack(fill="x", pady=(4, 0))
        qcols = ("n", "orig", "pt", "opts", "estado")
        self.qtree = ttk.Treeview(qlist, columns=qcols, show="headings", height=4, selectmode="extended")
        for c, title, w, stretch in (("n", "#", 32, False), ("orig", "Original", 330, False),
                                     ("pt", "Português", 330, False), ("opts", "Opções", 160, False),
                                     ("estado", "Andamento", 420, True)):
            self.qtree.heading(c, text=title)
            self.qtree.column(c, width=w, anchor="center" if c == "n" else "w", stretch=stretch)
        for tag, color in (("pronto", "#1a7f37"), ("erro", "#c0392b"), ("comparando", "#2563eb"),
                           ("exportando", "#2563eb")):
            self.qtree.tag_configure(tag, foreground=color)
        qsb = ttk.Scrollbar(qlist, orient="vertical", command=self.qtree.yview)
        self.qtree.configure(yscrollcommand=qsb.set)
        self.qtree.pack(side="left", fill="x", expand=True)
        qsb.pack(side="right", fill="y")
        self.qtree.bind("<Double-1>", self._queue_open)
        self.qtree.bind("<Delete>", lambda e: self._queue_remove())
        self.qtree.bind("<BackSpace>", lambda e: self._queue_remove())

        prog = ttk.Frame(self)
        prog.pack(fill="x", **pad)
        self.prog_frame = prog
        self.progress = ttk.Progressbar(prog, mode="determinate", maximum=1000)
        self.progress.pack(fill="x")
        self.status = tk.StringVar(value="Escolha os dois vídeos e clique em Comparar.")
        ttk.Label(prog, textvariable=self.status).pack(anchor="w", pady=(4, 0))

        self.summary = tk.StringVar(value="")
        self.summary_lbl = tk.Label(self, textvariable=self.summary, font=("Helvetica", 17, "bold"),
                                    anchor="w", justify="left")
        self.summary_lbl.pack(fill="x", padx=10, pady=(4, 2))
        self.sync_text = tk.StringVar(value="")            # qualidade da sincronia (após exportar)
        ttk.Label(self, textvariable=self.sync_text, wraplength=1380, justify="left").pack(fill="x", padx=10)

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)

        # --- esquerda: pontos onde não bate + checkpoints
        left = ttk.Frame(body)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        ttk.Label(left, text="Pontos onde as imagens NÃO batem", font=("Helvetica", 13, "bold")).pack(anchor="w")
        cols = ("n", "tipo", "para", "volta", "pt", "dur")
        self.tree = ttk.Treeview(left, columns=cols, show="headings", height=9, selectmode="browse")
        for c, title, w, anchor in (("n", "#", 32, "center"), ("tipo", "O que aconteceu", 230, "w"),
                                    ("para", "Para de bater (original)", 160, "center"),
                                    ("volta", "Volta a bater (original)", 160, "center"),
                                    ("pt", "No português", 290, "center"), ("dur", "Duração", 70, "center")):
            self.tree.heading(c, text=title)
            self.tree.column(c, width=w, anchor=anchor, stretch=(c == "tipo"))
        self.tree.pack(fill="both", expand=True, pady=(4, 4))
        self.tree.bind("<<TreeviewSelect>>", self._on_select)
        self.detail = tk.StringVar(value="")
        ttk.Label(left, textvariable=self.detail, wraplength=700, justify="left").pack(anchor="w", pady=(0, 8))

        ttk.Label(left, text="Mapa — onde cada trecho do original está no português (em ordem)",
                  font=("Helvetica", 12, "bold")).pack(anchor="w")
        mapf = ttk.Frame(left)
        mapf.pack(fill="both", expand=False)
        self.log = tk.Listbox(mapf, height=11, font=("Menlo", 11), activestyle="none")
        sb = ttk.Scrollbar(mapf, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        self.log.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        # --- direita: prévia
        right = ttk.Frame(body)
        right.grid(row=0, column=1, sticky="n")
        ttk.Label(right, text="Prévia (clique num ponto da lista)", font=("Helvetica", 13, "bold")).pack(anchor="w")
        self.prev_labels = {}
        self._blank = ImageTk.PhotoImage(Image.new("RGB", PREV, (40, 40, 40)))
        for key, title in (("ok", "Logo antes — ainda bate"), ("bad", "Logo depois — já não bate")):
            box = ttk.LabelFrame(right, text=title)
            box.pack(fill="x", pady=6)
            for col, who in enumerate(("Original", "Português")):
                f = ttk.Frame(box)
                f.grid(row=0, column=col, padx=6, pady=4)
                img = tk.Label(f, image=self._blank, bd=0)
                img.pack()
                cap = ttk.Label(f, text=who)
                cap.pack()
                self.prev_labels[(key, col)] = (img, cap)

    # ----------------------------------------------------------- actions
    def _choose(self, var):
        p = filedialog.askopenfilename(title="Escolher vídeo", filetypes=VIDEO_TYPES)
        if p:
            var.set(p)

    # --- vídeos em português: o 1º e, se o original junta capítulos, os seguintes
    def _choose_pt(self):
        """1º vídeo em português. Escolhendo VÁRIOS de uma vez (⌘-clique), eles
        entram todos, em ordem de nome, substituindo os que estavam."""
        ps = filedialog.askopenfilenames(title="Escolher vídeo(s) em português — vários = em sequência",
                                         filetypes=VIDEO_TYPES)
        ps = sorted(ps, key=natural_key) if ps else []
        if not ps:
            return
        self.path_b.set(ps[0])
        if len(ps) > 1:
            while self.pt_rows:
                self._remove_pt_row(self.pt_rows[-1][0])
            for p in ps[1:]:
                self._add_pt_row(p)

    def _add_pt_click(self):
        ps = filedialog.askopenfilenames(title="Vídeo em português que vem DEPOIS", filetypes=VIDEO_TYPES)
        for p in sorted(ps, key=natural_key) if ps else []:
            if not self.path_b.get().strip():
                self.path_b.set(p)
            else:
                self._add_pt_row(p)

    def _add_pt_row(self, path=""):
        var = tk.StringVar(value=path)
        lbl = ttk.Label(self.top, width=-32)               # (largura mínima: o texto não é cortado)
        ent = ttk.Entry(self.top, textvariable=var)
        btn = ttk.Button(self.top, text="Escolher…", command=lambda: self._choose(var))
        rm = ttk.Button(self.top, text="✕", width=3, command=lambda: self._remove_pt_row(var))
        self.pt_rows.append((var, lbl, ent, btn, rm))
        self._regrid_pt()

    def _remove_pt_row(self, var):
        for row in self.pt_rows:
            if row[0] is var:
                for w in row[1:]:
                    w.destroy()
                self.pt_rows.remove(row)
                break
        self._regrid_pt()

    def _regrid_pt(self):
        for i, (var, lbl, ent, btn, rm) in enumerate(self.pt_rows):
            lbl.configure(text=f"   ↳ depois, o {i + 2}º vídeo em português")
            lbl.grid(row=2 + i, column=0, sticky="w", pady=3)
            ent.grid(row=2 + i, column=1, sticky="ew", padx=6)
            btn.grid(row=2 + i, column=2)
            rm.grid(row=2 + i, column=3, sticky="w", padx=(6, 0))

    def _pt_paths(self):
        """Vídeos em português, na ordem (linhas extras vazias são ignoradas)."""
        return [p for p in [self.path_b.get().strip()] + [r[0].get().strip() for r in self.pt_rows] if p]

    def _fps_conversion_decision(self, a, bs):
        info_a = novela_sync.probe(a)
        info_bs = [(path, novela_sync.probe(path)) for path in bs]
        target = info_a["fps"]
        differences = [(path, info["fps"], max(target, info["fps"]) / min(target, info["fps"]) - 1)
                       for path, info in info_bs
                       if max(target, info["fps"]) / min(target, info["fps"]) >= 1.20]
        if not differences:
            return False

        dlg = tk.Toplevel(self)
        dlg.title("Diferença grande de fps")
        dlg.transient(self)
        dlg.resizable(False, False)
        rows = "\n".join(f"• {Path(path).name}: {source_fps:.3f} fps "
                         f"({difference * 100:.1f}% diferente)"
                         for path, source_fps, difference in differences)
        ttk.Label(dlg, wraplength=560, justify="left", text=(
            f"O original tem {target:.3f} fps e o vídeo em português tem uma diferença grande:\n\n{rows}\n\n"
            "Quer gerar cópias em Matroska/FFV1 lossless na cadência do original e usá-las na análise "
            "e na timeline? As cópias ficam ao lado dos originais e podem ocupar bastante espaço. "
            "O FFV1 preserva os pixels; a conversão ajusta a cadência, não cria detalhe novo. "
            "Os arquivos originais não serão alterados."
        )).pack(padx=20, pady=(18, 12))

        choice = {"convert": None}
        buttons = ttk.Frame(dlg)
        buttons.pack(padx=16, pady=(0, 14))
        ttk.Button(buttons, text="Converter cópia", command=lambda: (choice.update(convert=True), dlg.destroy())
                   ).pack(side="left", padx=4)
        ttk.Button(buttons, text="Seguir sem converter", command=lambda: (choice.update(convert=False), dlg.destroy())
                   ).pack(side="left", padx=4)
        ttk.Button(buttons, text="Cancelar", command=dlg.destroy).pack(side="left", padx=4)
        dlg.protocol("WM_DELETE_WINDOW", dlg.destroy)
        dlg.grab_set()
        self.wait_window(dlg)
        return choice["convert"]

    def _start(self):
        a, bs = self.path_a.get().strip(), self._pt_paths()
        if not (Path(a).is_file() and bs and all(Path(b).is_file() for b in bs)):
            faltam = [b for b in bs if not Path(b).is_file()]
            messagebox.showwarning("Faltam vídeos", "Escolha o vídeo original e o vídeo em português."
                                   + (f"\n\nNão encontrei: {', '.join(faltam)}" if faltam else ""))
            return
        if len({str(Path(b).resolve()) for b in bs}) < len(bs):
            messagebox.showwarning("Vídeo repetido", "O mesmo vídeo em português foi escolhido mais de uma vez.")
            return
        b = bs if len(bs) > 1 else bs[0]
        try:
            interval = float(self.interval.get().replace(",", "."))
            assert interval > 0
        except Exception:
            messagebox.showwarning("Intervalo inválido", "Informe o intervalo em minutos (ex.: 5).")
            return
        try:
            convert_fps = self._fps_conversion_decision(a, bs)
        except Exception as e:
            messagebox.showerror("Não consegui ler o fps", str(e))
            return
        if convert_fps is None:
            return
        self.tree.delete(*self.tree.get_children())
        self.log.delete(0, "end")
        self.problems.clear()
        self.report = None
        self.summary.set("")
        self.sync_text.set("")
        self.detail.set("")
        self.progress["value"] = 0
        self.cancel.clear()
        self.busy = True
        self.btn_run["state"] = self.btn_cache["state"] = self.btn_qrun["state"] = "disabled"
        self.btn_cancel["state"] = "normal"
        self.btn_save["state"] = "disabled"
        self.btn_export["state"] = "disabled"
        self.engine = None

        def work():
            try:
                eng = Engine(a, b, interval,
                             on_progress=lambda f, m: self.events.put(("progress", f, m)),
                             on_checkpoint=lambda c: self.events.put(("checkpoint", c)),
                             on_problem=lambda p: self.events.put(("problem", p)),
                             cancel=self.cancel)
                eng.normalize_pt_fps = convert_fps
                self.engine = eng
                self.events.put(("done", eng.run()))
            except Cancelled:
                self.events.put(("cancelled",))
            except Exception as e:                       # mostra o erro no painel
                self.events.put(("error", str(e)))

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def _cancel(self):
        self.cancel.set()
        self.status.set("Cancelando…")

    def _export(self):
        if not (self.report and self.engine):
            return
        stem = export_name(self.report)
        p = filedialog.asksaveasfilename(title="Exportar timeline", defaultextension=".fcpxml",
                                         initialdir=str(Path(self.report.a).parent),
                                         initialfile=f"{stem}.fcpxml", filetypes=[("FCPXML", "*.fcpxml")])
        if not p:
            return
        self.btn_export["state"] = self.btn_run["state"] = self.btn_cache["state"] = "disabled"
        self.btn_qrun["state"] = "disabled"
        self.busy = True
        self.cancel.clear()
        self.btn_cancel["state"] = "normal"
        som = bool(self.audio_sync.get())
        flac = som and bool(self.audio_flac.get())
        old = bool(self.old_tl.get())

        def work():
            try:
                import timeline_export
                self.engine.cancel = self.cancel
                self.engine.on_problem = lambda pr: None
                self.engine.on_checkpoint = lambda c: self.events.put(("checkpoint", c))
                if not any("map" in sg for sg in self.report.segments):      # mede só uma vez
                    self.engine.measure_map(on_progress=lambda f, m: self.events.put(("progress", f, m)))
                if not old and not any("pieces" in sg for sg in self.report.segments):   # quadro a quadro, só uma vez
                    self.engine.conform(on_progress=lambda f, m: self.events.put(("progress", f, m)))
                fx, edl, st = timeline_export.export(
                    self.report, p, log=lambda m: self.events.put(("progress", None, m)), audio_sync=som, flac=flac,
                    old=old, progress=lambda f, m: self.events.put(("progress", f, m)), cancel=self.engine._check_cancel)
                self.events.put(("exported", fx, edl, st))
            except Cancelled:
                self.events.put(("cancelled",))
            except Exception as e:
                self.events.put(("error", str(e)))
        threading.Thread(target=work, daemon=True).start()

    def _save(self):
        if not self.report:
            return
        p = filedialog.asksaveasfilename(title="Salvar relatório", defaultextension=".txt",
                                         initialfile="relatorio_comparacao.txt",
                                         filetypes=[("Texto", "*.txt")])
        if not p:
            return
        write_report(self.report, self.summary.get(), p)
        self.status.set(f"Relatório salvo em {p} (e .json ao lado)")

    # ------------------------------------------------------------- fila
    @staticmethod
    def _opts_text(o):
        t = ["(old)" if o["old"] else "quadro a quadro"]
        if o.get("fps_convert"):
            t.append("converter fps")
        if o["som"]:
            t.append("som")
        if o["flac"]:
            t.append("FLAC")
        return ", ".join(t)

    @staticmethod
    def _job_msg(j):
        st = j["state"]
        if st == "esperando":
            return "cancelado — continua na fila" if j.get("cancelled") else "esperando"
        if st == "comparando":
            return "comparando…"
        if st == "exportando":
            return "exportando a timeline…"
        if st == "erro":
            return "erro: " + j.get("err", "")
        return j.get("done", "pronto")

    def _job(self, jid):
        return next((j for j in self.jobs if j["id"] == jid), None)

    def _queue_add(self):
        """Põe os vídeos escolhidos (com as opções marcadas agora) na fila e limpa os campos."""
        a, bs = self.path_a.get().strip(), self._pt_paths()
        if not (Path(a).is_file() and bs and all(Path(b).is_file() for b in bs)):
            faltam = [b for b in [a] + bs if b and not Path(b).is_file()]
            messagebox.showwarning("Faltam vídeos", "Escolha o vídeo original e o vídeo em português antes de pôr na fila."
                                   + (f"\n\nNão encontrei: {', '.join(faltam)}" if faltam else ""))
            return
        if len({str(Path(b).resolve()) for b in bs}) < len(bs):
            messagebox.showwarning("Vídeo repetido", "O mesmo vídeo em português foi escolhido mais de uma vez.")
            return
        key = (str(Path(a).resolve()), tuple(str(Path(b).resolve()) for b in bs))
        som = bool(self.audio_sync.get())
        opts = dict(som=som, flac=som and bool(self.audio_flac.get()), old=bool(self.old_tl.get()),
                    fps_convert=False)
        with self.qlock:
            same_options = lambda existing: all(existing["opts"].get(k) == v
                                                 for k, v in opts.items() if k != "fps_convert")
            if any(j["key"] == key and same_options(j) and j["state"] != "erro" for j in self.jobs):
                messagebox.showinfo("Já está na fila", "Essa comparação, com essas opções, já está na fila.")
                return
            self._qid += 1
            self.jobs.append(dict(id=self._qid, key=key, a=a, bs=bs, opts=opts, state="esperando"))
        self.path_a.set("")
        self.path_b.set("")
        while self.pt_rows:
            self._remove_pt_row(self.pt_rows[-1][0])
        self._queue_refresh()
        n = sum(j["state"] == "esperando" for j in self.jobs)
        self.status.set(f"Na fila: {n} esperando. Escolha os próximos vídeos e adicione, ou clique em ▶ Comparar a fila.")

    def _queue_refresh(self):
        if self.jobs and not self._qf_shown:
            self.qf.pack(fill="x", padx=10, pady=(0, 4), before=self.prog_frame)
            self._qf_shown = True
        elif not self.jobs and self._qf_shown:
            self.qf.pack_forget()
            self._qf_shown = False
        sel = set(self.qtree.selection())
        self.qtree.delete(*self.qtree.get_children())
        for n, j in enumerate(self.jobs, 1):
            self.qtree.insert("", "end", iid=str(j["id"]), tags=(j["state"],), values=(
                n, Path(j["a"]).name, " + ".join(Path(b).name for b in j["bs"]), self._opts_text(j["opts"]),
                self._job_msg(j)))
        keep = [i for i in sel if self.qtree.exists(i)]
        if keep:
            self.qtree.selection_set(keep)
        wait = sum(j["state"] == "esperando" for j in self.jobs)
        done = sum(j["state"] == "pronto" for j in self.jobs)
        self.qtitle.set(f"Fila: {wait} esperando" + (f" · {done} pronta(s)" if done else ""))
        self.btn_qrun["state"] = "normal" if wait and not (self.queue_running or self.busy) else "disabled"
        self.btn_qdel["state"] = self.btn_qclr["state"] = "normal" if self.jobs else "disabled"

    def _queue_remove(self):
        ids = {int(i) for i in self.qtree.selection()}
        if not ids:
            return
        with self.qlock:                                # (a que está rodando não sai)
            self.jobs = [j for j in self.jobs if j["id"] not in ids or j["state"] in ("comparando", "exportando")]
        self._queue_refresh()

    def _queue_clear(self):
        pend = sum(j["state"] == "esperando" for j in self.jobs)
        if pend and not messagebox.askyesno("Limpar a fila",
                                            f"Tirar tudo da fila? ({pend} comparação(ões) ainda esperando.)"):
            return
        with self.qlock:
            self.jobs = [j for j in self.jobs if j["state"] in ("comparando", "exportando")]
        self._queue_refresh()

    def _queue_run(self):
        if self.queue_running or self.busy:
            return
        with self.qlock:
            pending = [j for j in self.jobs if j["state"] == "esperando"]
            if not pending:
                return
        for job in pending:
            try:
                convert_fps = self._fps_conversion_decision(job["a"], job["bs"])
            except Exception as e:
                messagebox.showerror("Não consegui ler o fps", str(e))
                return
            if convert_fps is None:
                return
            job["opts"]["fps_convert"] = convert_fps
        self._queue_refresh()
        self.queue_running = True
        self._qrun += 1
        self.cancel.clear()
        for b in (self.btn_run, self.btn_cache, self.btn_export, self.btn_save, self.btn_qrun):
            b["state"] = "disabled"
        self.btn_cancel["state"] = "normal"
        threading.Thread(target=self._queue_work, args=(self._qrun,), daemon=True).start()

    def _queue_work(self, run):
        """Roda a fila, uma comparação por vez (o que entrar na fila enquanto ela
        roda também é feito). Erro numa não para as outras; Cancelar para tudo."""
        put = self.events.put
        while not self.cancel.is_set():
            with self.qlock:
                pend = [j for j in self.jobs if j["state"] == "esperando"]
                if not pend:
                    break
                job = pend[0]
                pos = sum(1 for j in self.jobs if j.get("run") == run) + 1
                job.update(state="comparando", run=run, tag=f"[fila {pos}/{pos + len(pend) - 1}] ")
                job.pop("cancelled", None)
                for j in self.jobs:
                    if j is not job:
                        j["engine"] = None              # só o motor da última fica na memória
            put(("qstart", job["id"]))
            try:
                r, eng, res = run_job(job, put, self.cancel)
                n = len(r.problems)
                pts = f"{n} ponto(s) que não batem" if n else "batem do início ao fim"
                converted = (f" · {len(r.fps_conversions)} cópia(s) fps lossless"
                             if r.fps_conversions else "")
                if res:
                    fx, _edl, st = res
                    done = (f"pronto ✓ — {pts} · {st['chunks']} clipes"
                            + converted
                            + (" · som sincronizado" if st.get("audio_layer") else "")
                            + (" · FLAC" if st.get("flac") else "") + f" · {fx.name}")
                else:
                    done = f"pronto — {pts}{converted}; nada bate, sem timeline (relatório salvo)"
                job.update(report=r, engine=eng, result=res, done=done, state="pronto")
                put(("qdone", job["id"]))
            except Cancelled:
                job.update(state="esperando", cancelled=True, run=None)
                put(("qstate", job["id"]))
                break
            except Exception as e:                       # noqa: BLE001 — segue para a próxima
                job.update(state="erro", err=str(e))
                put(("qstate", job["id"]))
        put(("qend", run))

    def _queue_open(self, _e=None):
        """Duplo clique numa comparação pronta: mostra o resultado dela no painel."""
        if self.queue_running or self.busy:
            return
        sel = self.qtree.selection()
        j = self._job(int(sel[0])) if sel else None
        if not j or not j.get("report"):
            return
        self.engine = j.get("engine")
        self._finish(j["report"])
        self.sync_text.set(j["result"][2]["summary"] if j.get("result") else "")
        self.status.set(f"Resultado da fila: {Path(j['a']).name} — {j.get('done', '')}")

    def _queue_finished(self, run):
        ok = [j for j in self.jobs if j.get("run") == run and j["state"] == "pronto"]
        bad = [j for j in self.jobs if j.get("run") == run and j["state"] == "erro"]
        parou = self.cancel.is_set()
        if not ok and not bad:
            self.status.set("Fila parada (Cancelar): o que faltou continua nela." if parou else "Fila: nada para comparar.")
            return
        lines = [f"{len(ok)} comparação(ões) pronta(s)" + (f", {len(bad)} com erro" if bad else "")
                 + (" — a fila foi parada (Cancelar); o que faltou continua nela" if parou else "") + "."]
        lines += [f"✓ {Path(j['a']).name}: {j['done']}" for j in ok]
        lines += [f"✗ {Path(j['a']).name}: {j['err']}" for j in bad]
        self.status.set(lines[0])
        tl = [j for j in ok if j.get("result")]
        import resolve_bridge
        if tl and resolve_bridge.available() and messagebox.askyesno(
                "Fila concluída", "\n".join(lines) + f"\n\nO DaVinci Resolve está aberto. Criar agora as {len(tl)} "
                f"timeline(s) no projeto que está aberto nele, já com os marcadores coloridos?"):
            def go(items=tuple(j["result"] for j in tl)):
                msgs = []
                for fx, _edl, st in items:
                    good, msg = resolve_bridge.send(fx, st["marker_list"], fx.stem, audio_layer=st.get("audio_layer"),
                                                    fps=st.get("fps"), pt_paths=st.get("pt_paths", ()))
                    msgs.append(("✓ " if good else "✗ ") + msg)
                self.events.put(("qresolve", "\n\n".join(msgs)))
            threading.Thread(target=go, daemon=True).start()
            return
        messagebox.showinfo("Fila concluída", "\n".join(lines) + "\n\nOs arquivos de cada uma (timeline .fcpxml, "
                            "_marcadores.edl, _sincronia.txt e _relatorio.txt) estão na pasta do vídeo original dela.")

    # ------------------------------------------------------------ events
    def _tcb(self, t):
        """Tempo do português para mostrar: com vários vídeos, diz qual."""
        if self.report is not None:
            return self.report.tcb(t)
        B = getattr(getattr(self, "engine", None), "B", None)
        return B.tc(t) if B is not None else tc(t)

    def _real_b(self, b0, b1):
        """Segundos de português de verdade em [b0, b1] (sem o vazio entre dois vídeos)."""
        if self.report is not None:
            ps = self.report.pt_parts()
        else:
            B = getattr(getattr(self, "engine", None), "B", None)
            ps = B.parts if B is not None else []
        if len(ps) <= 1:
            return b1 - b0
        return sum(max(0.0, min(b1, p["start"] + p["dur"]) - max(b0, p["start"])) for p in ps)

    def _cp_text(self, c):
        mark = "✓ bate    " if c.ok else "✗ não bate"
        b = self._tcb(c.t_b) if c.t_b is not None else "      —     "
        q = f"nota {c.score:.2f}" if c.score is not None else ""
        return f"{mark}  original {tc(c.t_a)}  ↔  português {b}   {q}  {c.note}"

    @staticmethod
    def _map_rows(r):
        """Linhas do mapa: cada trecho do original, em ordem, com a posição no
        português (✓) ou o motivo de não ter par (✗), e as observações."""
        rows = []
        tc_b = r.tcb
        segs = sorted(r.segments, key=lambda s: s["a0"])

        def gap(a0, a1):
            kinds = [p.kind for p in r.problems if p.a_start < a1 - 0.05 and p.a_end > a0 + 0.05]
            why = f"   ({kinds[0]})" if kinds else ""
            rows.append((f"✗  original {tc(a0)} → {tc(a1)}   não existe no português{why}", "#c0392b"))
        cur = 0.0
        for s in segs:
            if s["a0"] - cur > 0.3:
                gap(cur, s["a0"])
            b0, b1 = s["v"] * s["a0"] + s["c"], s["v"] * s["a1"] + s["c"]
            weak = s.get("weak")
            rows.append((f"✓  original {tc(s['a0'])} → {tc(s['a1'])}   =   português {tc_b(b0)} → {tc_b(b1)}"
                         + ("   (bate em parte: letreiros diferentes)" if weak else ""),
                         "#0e7490" if weak else "#1a7f37"))
            cur = max(cur, s["a1"])
        if r.dur_a - cur > 0.3:
            gap(cur, r.dur_a)
        for c in r.checkpoints:
            if c.note and not c.note.startswith("não bate"):
                troca = c.note.startswith("aqui o original passa")
                rows.append((f"{'↪' if troca else '·'}  {tc(c.t_a)}   {c.note}", "#7c3aed" if troca else "#2563eb"))
        return rows

    def _add_problem(self, p):
        self.problems.append(p)
        self.problems.sort(key=lambda x: x.a_start)
        self.tree.delete(*self.tree.get_children())
        for n, pr in enumerate(self.problems, 1):
            da, db = pr.a_end - pr.a_start, pr.b_end - pr.b_start
            jump = pr.kind in ("Fora de ordem", "Montagem / fora de ordem")
            if jump:
                dur = f"{da:.1f} s" if da >= 0.3 else "pulo"
                pt = f"pula de {self._tcb(pr.b_start)} p/ {self._tcb(pr.b_end)}"
            else:
                db = self._real_b(pr.b_start, pr.b_end)          # (o vazio entre vídeos não conta)
                dur = f"{(db if pr.kind.startswith('Trecho extra') else max(da, db)):.1f} s"
                pt = f"{self._tcb(pr.b_start)} → {self._tcb(pr.b_end)}"
            self.tree.insert("", "end", iid=str(n - 1), values=(n, pr.kind, tc(pr.a_start), tc(pr.a_end), pt, dur))

    def _poll(self):
        try:
            while True:
                ev = self.events.get_nowait()
                kind = ev[0]
                if kind == "progress":
                    _, f, m = ev
                    if f is not None:
                        self.progress["value"] = f * 1000
                    self.status.set(m)
                elif kind == "checkpoint":
                    c = ev[1]
                    self.log.insert("end", self._cp_text(c))
                    self.log.itemconfig("end", foreground="#1a7f37" if c.ok else "#c0392b")
                    self.log.see("end")
                elif kind == "problem":
                    self._add_problem(ev[1])
                elif kind == "done":
                    self._finish(ev[1])
                elif kind == "cancelled":
                    self.status.set("Cancelado.")
                    self._idle()
                elif kind == "error":
                    self.status.set("Erro: " + ev[1])
                    messagebox.showerror("Erro", ev[1])
                    self._idle()
                elif kind == "resolve":
                    _, ok, msg = ev
                    self.status.set(msg)
                    (messagebox.showinfo if ok else messagebox.showwarning)("DaVinci Resolve", msg)
                elif kind == "exported":
                    _, fx, edl, st = ev
                    self._finish(self.report)
                    q = st.get("quadro")
                    sinc = (f"quadro a quadro: {(1 - q['wrong'] / q['decisive']) * 100:.1f}% dos frames no frame exato"
                            if q and q["decisive"] else
                            f"sincronia: {st['sync']['within1']:.0f}% dentro de 1 frame, {st['sync']['within2']:.0f}% dentro de 2")
                    self.status.set(f"Timeline exportada: {fx.name}  ({st['chunks']} clipes do português, "
                                    f"{st['markers']} marcadores)  ·  {sinc}"
                                    + ("  ·  som sincronizado (camada de áudio)" if st.get("audio_layer") else "")
                                    + ("  ·  FLAC" if st.get("flac") else "") + ("  ·  (old)" if st.get("old") else ""))
                    v2 = ("um clipe por trecho (timeline do jeito anterior)" if st.get("old") else
                          "cortado onde a sincronia muda (cada pedaço no frame certo)")
                    faixas = (f"V1/A1 = original intacto · V2/A2 = português, {v2} · camada de áudio extra "
                              f"(clipes só de áudio) = o som do português sincronizado pelo som, cortado só onde o som "
                              f"muda e no lugar exato.\n"
                              if st.get("audio_layer") else f"V1/A1 = original intacto · V2/A2 = português, {v2}.\n")
                    self.sync_text.set(st["summary"])
                    fx.with_name(fx.stem + "_sincronia.txt").write_text(st["summary"], encoding="utf-8")
                    import resolve_bridge
                    if resolve_bridge.available() and messagebox.askyesno(
                            "Abrir no DaVinci Resolve?",
                            f"Arquivos criados em:\n{fx.parent}\n\n"
                            + st["summary"] + "\n\n"
                            "O DaVinci Resolve está aberto. Criar a timeline agora no projeto que está aberto nele, "
                            "já com os marcadores coloridos?\n\n"
                            + faixas +
                            "Verde = bate (faixa) · Ciano = bate em parte (letreiros diferentes) · Azul = sincronia: salto ou faixa fora (o valor está no marcador) · Areia = conferir de ouvido · Lavanda = entra o vídeo seguinte do português · "
                            "Vermelho = falta no português · Amarelo = português tem trecho extra · "
                            "Rosa = imagem diferente · Roxo = repetição"):
                        def go(fx=fx, st=st):
                            self.events.put(("resolve", *resolve_bridge.send(
                                fx, st["marker_list"], fx.stem, audio_layer=st.get("audio_layer"),
                                fps=st.get("fps"), pt_paths=st.get("pt_paths", ()))))
                        threading.Thread(target=go, daemon=True).start()
                        continue
                    messagebox.showinfo(
                        "Timeline exportada",
                        f"Arquivos criados em:\n{fx.parent}\n\n• {fx.name}\n• {edl.name}\n"
                        + (f"• {st['flac'].name}\n" if st.get("flac") else "") + "\n" + st["summary"] + "\n\n"
                        "No DaVinci Resolve:\n"
                        "1. Arquivo > Importar > Linha de Tempo… e escolha o .fcpxml\n"
                        "2. Marcadores coloridos: no Pool de Mídia, botão direito na timeline importada > "
                        "Linhas de Tempo > Importar > Marcadores da Linha de Tempo de EDL… "
                        "e escolha o _marcadores.edl\n"
                        + ("3. Ficam três camadas de áudio: o original, o som dos clipes do português (com os cortes) "
                           "e a camada extra só de áudio, com o som do português sincronizado pelo som; deixe tocando "
                           "só a que quiser\n" if st.get("audio_layer") else "")
                        + "\n" + faixas +
                        "Verde = bate (faixa) · Ciano = bate em parte (letreiros diferentes) · Azul = sincronia: salto ou faixa fora (o valor está no marcador) · Areia = conferir de ouvido · Lavanda = entra o vídeo seguinte do português · "
                        "Vermelho = falta no português · Amarelo = português tem trecho extra (fora da timeline) · "
                        "Rosa = imagem diferente · Roxo = repetição")
                elif kind == "preview":
                    self._show_preview(*ev[1:])
                # --- fila
                elif kind == "qstart":
                    self.tree.delete(*self.tree.get_children())
                    self.log.delete(0, "end")
                    self.problems.clear()
                    self.report = None
                    self.summary.set("")
                    self.sync_text.set("")
                    self.detail.set("")
                    self.progress["value"] = 0
                    self._queue_refresh()
                elif kind == "qengine":
                    self.engine = ev[2]
                elif kind == "qcompared":
                    self._finish(ev[2])
                    self._queue_refresh()
                elif kind in ("qstate", "qdone"):
                    j = self._job(ev[1])
                    if kind == "qdone" and j and j.get("result"):
                        self.sync_text.set(j["result"][2]["summary"])
                    self._queue_refresh()
                elif kind == "qend":
                    self.queue_running = False
                    self._idle()
                    if self.report is not None:
                        self.btn_save["state"] = "normal"
                        self.btn_export["state"] = ("normal" if self.report.segments and self.engine is not None
                                                    else "disabled")
                    self._queue_finished(ev[1])
                elif kind == "qresolve":
                    self.status.set("Timelines da fila criadas no DaVinci Resolve.")
                    messagebox.showinfo("DaVinci Resolve", ev[1])
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def _idle(self):
        if self.queue_running:                          # a fila segue: botões continuam travados
            return
        self.busy = False
        self.btn_run["state"] = self.btn_cache["state"] = "normal"
        self.btn_cancel["state"] = "disabled"
        self._queue_refresh()

    # --- cache: só é apagado quando você aperta o botão e confirma
    def _ask_clear_cache(self):
        n, size = novela_sync.cache_usage()
        if n == 0:
            messagebox.showinfo("Apagar cache", "O cache já está vazio.")
            return
        dlg = tk.Toplevel(self)
        self._cache_dlg = dlg
        dlg.title("Apagar cache")
        dlg.transient(self)
        dlg.resizable(False, False)
        ttk.Label(dlg, wraplength=460, justify="left", text=(
            "O cache guarda as miniaturas de cada vídeo já lido, para a próxima comparação do mesmo "
            f"vídeo ser rápida. Agora: {n} arquivo{'s' if n > 1 else ''}, {_tamanho(size)}.\n\n"
            "Apagando, cada vídeo é lido do zero na próxima comparação (demora mais um pouco). "
            "Vídeos, timelines e relatórios não são tocados.")).pack(padx=20, pady=(18, 14))
        row = ttk.Frame(dlg)
        row.pack(fill="x", padx=20, pady=(0, 16))
        pode = bool(self.path_a.get().strip() and self._pt_paths())

        def go(rerun):
            dlg.destroy()
            self._clear_cache(rerun)
        cancel = ttk.Button(row, text="Cancelar", command=dlg.destroy)
        cancel.pack(side="right")
        ttk.Button(row, text="Só apagar", command=lambda: go(False)).pack(side="right", padx=6)
        ttk.Button(row, text="Apagar e comparar de novo", command=lambda: go(True),
                   state="normal" if pode else "disabled").pack(side="right")
        dlg.bind("<Escape>", lambda e: dlg.destroy())
        dlg.grab_set()
        cancel.focus_set()
        self.wait_window(dlg)

    def _clear_cache(self, rerun=False):
        n, size = novela_sync.clear_cache()
        self.status.set(f"Cache apagado: {n} arquivo{'s' if n != 1 else ''}, {_tamanho(size)} liberados."
                        + (" Comparando de novo, lendo os vídeos do zero…" if rerun else ""))
        if rerun:
            self._start()

    def _finish(self, r):
        self.report = r
        self.problems = []
        for p in r.problems:
            self._add_problem(p)
        rows = self._map_rows(r)
        self.log.delete(0, "end")
        for txt, color in rows:
            self.log.insert("end", txt)
            self.log.itemconfig("end", foreground=color)
        text, ok = summary_for(r)
        self.summary.set(text)
        self.summary_lbl.configure(fg="#1a7f37" if ok else "#c0392b")
        if r.problems:
            self.tree.selection_set("0")
        self.status.set(f"Concluído em {r.elapsed:.1f} s.   Enquadramento: {r.geometry}.")
        self.progress["value"] = 1000
        if not self.queue_running:
            self.btn_save["state"] = "normal"
            self.btn_export["state"] = "normal" if (r.segments and self.engine is not None) else "disabled"
        self._idle()

    def _on_select(self, _):
        sel = self.tree.selection()
        if not sel:
            return
        p = self.problems[int(sel[0])]
        self.detail.set(f"{p.kind}: {p.desc}.")
        r = self.report
        a = r.a if r is not None else self.path_a.get()

        def where(tb):                                       # (arquivo do português, tempo nele)
            return r.locate_b(tb) if r is not None else (self.path_b.get(), tb)

        def load():
            out = {}
            for key, pt in (("ok", p.preview_ok), ("bad", p.preview_bad)):
                if pt:
                    pb, lb = where(pt[1])
                    out[key] = (preview_frames(a, pb, pt[0], lb, PREV), pt)
            self.events.put(("preview", out))
        threading.Thread(target=load, daemon=True).start()

    def _show_preview(self, out):
        self._photos = []
        for key in ("ok", "bad"):
            if key not in out:
                continue
            (fa, fb), (ta, tb) = out[key]
            for col, (arr, t, who) in enumerate(((fa, ta, "Original"), (fb, tb, "Português"))):
                ph = ImageTk.PhotoImage(Image.fromarray(arr))
                self._photos.append(ph)
                img, cap = self.prev_labels[(key, col)]
                img.configure(image=ph, width=PREV[0], height=PREV[1])
                cap.configure(text=f"{who}  {tc(t) if col == 0 else self._tcb(t)}")


if __name__ == "__main__":
    import sys
    app = App()
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    if len(args) >= 2:                       # python3 app.py original.mp4 portugues.mp4 [portugues2.mp4 ...] [--run]
        app.path_a.set(args[0])
        app.path_b.set(args[1])
        for extra in args[2:]:
            app._add_pt_row(extra)
        if "--run" in sys.argv:
            app.after(300, app._start)
    app.mainloop()
