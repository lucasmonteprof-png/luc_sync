"""
resolve_bridge — manda a timeline exportada direto para o DaVinci Resolve aberto,
com os marcadores coloridos (via API de scripting do Resolve Studio).

Requer: Resolve aberto, com Preferências > Sistema > Geral >
"Scripting externo usando" = Local.
"""
from __future__ import annotations

import importlib.util
import os
import sys

API = "/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting"
LIB = "/Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/Libraries/Fusion/fusionscript.so"


def _connect():
    os.environ.setdefault("RESOLVE_SCRIPT_API", API)
    os.environ.setdefault("RESOLVE_SCRIPT_LIB", LIB)
    mod_dir = os.path.join(os.environ["RESOLVE_SCRIPT_API"], "Modules")
    if mod_dir not in sys.path:
        sys.path.append(mod_dir)
    if importlib.util.find_spec("DaVinciResolveScript") is None:
        return None
    import DaVinciResolveScript as dvr
    try:
        return dvr.scriptapp("Resolve")
    except Exception:
        return None


def available() -> bool:
    return _connect() is not None


def free_name(project, name: str) -> str:
    """Nome de timeline que ainda não existe no projeto: o Resolve NÃO importa
    uma timeline com o nome de outra que já está lá (a importação fica presa e
    nunca termina). Exportar a mesma comparação de novo vira "nome (2)"."""
    try:
        n = int(project.GetTimelineCount() or 0)
        names = {project.GetTimelineByIndex(i).GetName() for i in range(1, n + 1)}
    except Exception:                                  # noqa: BLE001
        return name
    if name not in names:
        return name
    k = 2
    while f"{name} ({k})" in names:
        k += 1
    return f"{name} ({k})"


def _audio_layer(tl, layer, pt_paths, fps):
    """Camada de áudio do som sincronizado (clipes só de áudio dos arquivos do
    português): acha a faixa dela, dá nome a ela e à faixa com o som dos clipes
    de V2 (as duas ficam ligadas, junto com a do original) e CONFERE no próprio
    Resolve se cada clipe ficou com o ponto de entrada exato (fração de frame).
    Retorna o texto do resultado."""
    real = lambda x: os.path.realpath(str(x))          # noqa: E731
    pts = {real(x) for x in pt_paths}
    exp = sorted(layer, key=lambda c: c["o"])
    try:
        t0 = float(tl.GetStartFrame() or 0)
        n = int(tl.GetTrackCount("audio") or 0)
    except Exception:                                  # noqa: BLE001
        return " Não consegui ler as faixas de áudio da timeline pelo script."
    found = {}
    for i in range(1, n + 1):
        try:
            rows = []
            for it in tl.GetItemListInTrack("audio", i) or []:
                mp = it.GetMediaPoolItem()
                fp = mp.GetClipProperty("File Path") if mp else None
                rows.append((it, real(fp) if fp else None))
        except Exception:                              # noqa: BLE001
            continue
        if not rows or not all(fp in pts for _, fp in rows):
            continue                                   # faixa do original (ou outra coisa): não mexe
        starts = [float(it.GetStart()) - t0 for it, _ in rows]
        hit = sum(any(abs(s_ - c["o"]) <= 1 for s_ in starts) for c in exp)
        found[i] = (rows, hit)
    if not found:
        return " Não achei a camada de áudio do português na timeline — confira as faixas de áudio."
    li = max(found, key=lambda i: found[i][1])
    if found[li][1] < max(1, len(exp) // 2):
        return " Não achei a camada de áudio do português na timeline — confira as faixas de áudio."
    cl = [i for i in found if i != li]
    try:
        for i in cl:                                   # som dos clipes de V2 (com os cortes): fica, só ganha nome
            tl.SetTrackName("audio", i, "PT clipes (com cortes)")
        tl.SetTrackName("audio", li, "PT som sincronizado")
    except Exception:                                  # noqa: BLE001
        pass
    msg = (f" Camadas de áudio: o original, " + (f"A{', A'.join(map(str, cl))} = som dos clipes do português (com os "
                                                 f"cortes), " if cl else "")
           + f"A{li} = som do português sincronizado pelo som ({len(found[li][0])} clipe(s)) — todas ligadas; deixe "
             f"tocando só a que quiser")
    # conferência: ponto de entrada de cada clipe da camada, como o Resolve guardou
    worst = None
    try:
        for it, _ in found[li][0]:
            st_ = float(it.GetStart(True)) - t0
            c = min(exp, key=lambda c: abs(c["o"] - st_))
            got = float(it.GetLeftOffset(True)) / fps         # segundos do arquivo no começo do clipe
            want = c["src"] + (st_ - c["o"]) / fps
            d = abs(got - want)
            worst = d if worst is None else max(worst, d)
    except Exception:                                  # noqa: BLE001
        worst = None
    if worst is None or worst > 1.0:
        return msg + ". (Não deu para conferir pelo script a posição exata dos clipes de áudio.)"
    if worst <= 0.0005:
        return msg + f". Conferido no Resolve: todos no ponto exato (diferença máxima {worst * 1000:.2f} ms)."
    return (msg + f". ATENÇÃO: o Resolve arredondou a camada de áudio — até {worst * 1000:.0f} ms fora do ponto exato. "
            f"Para o som exato, exporte de novo com \"Gerar FLAC do som\" e use o FLAC.")


def send(fcpxml, markers, timeline_name: str, audio_layer=None, fps=None, pt_paths=()):
    """Importa o FCPXML no projeto ABERTO e cria os marcadores coloridos.
    markers: [(frame, duração, cor, título, nota)] em frames da timeline.
    audio_layer: clipes da camada de áudio sincronizada (caixa marcada) — as
    faixas ganham nome e a posição exata de cada clipe da camada é conferida no
    Resolve. Retorna (ok, mensagem)."""
    r = _connect()
    if r is None:
        return False, ("Não consegui falar com o DaVinci Resolve. Ele precisa estar aberto e com "
                       "Preferências > Sistema > Geral > \"Scripting externo usando\" em Local.")
    project = r.GetProjectManager().GetCurrentProject()
    if project is None:
        return False, "Abra um projeto no DaVinci Resolve antes."
    name = free_name(project, timeline_name)
    tl = project.GetMediaPool().ImportTimelineFromFile(
        str(fcpxml), {"timelineName": name, "importSourceClips": True})
    if not tl:
        return False, ("O Resolve não terminou a importação. Veja se ficou alguma janela aberta no Resolve "
                       "esperando resposta; se não, use Arquivo > Importar > Linha de Tempo… "
                       f"com o arquivo {fcpxml}.")
    project.SetCurrentTimeline(tl)
    used, ok = set(), 0
    for frame, dur, color, title, note in markers:
        while frame in used:                         # um marcador por frame
            frame += 1
        used.add(frame)
        ok += bool(tl.AddMarker(int(frame), color, title, note[:1000], max(1, int(dur))))
    som = _audio_layer(tl, audio_layer, pt_paths, float(fps or 30.0)) if audio_layer else ""
    r.OpenPage("edit")
    return True, (f"Timeline \"{tl.GetName()}\" criada no projeto \"{project.GetName()}\" "
                  f"com {ok} de {len(markers)} marcadores coloridos." + som)
