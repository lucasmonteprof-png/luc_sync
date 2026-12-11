#!/usr/bin/env python3
"""
framecmp — comparação de frames de imagem com pouco uso de RAM.

Ideia: nunca manter a imagem em resolução cheia na memória. Cada frame é
decodificado já reduzido (JPEG via draft()), convertido para YCbCr e
encolhido para uma "resolução de trabalho" pequena (padrão 384 px no lado
maior). Sobre isso rodam várias verificações complementares:

  1. SHA-256 do arquivo (streaming)      -> arquivos byte a byte idênticos
  2. dHash 64 bits                         -> rejeição rápida de frames diferentes
  3. SSIM global na luminância (Y)         -> estrutura / nitidez / bordas
  4. SSIM do PIOR bloco (grade 8x8)        -> pega mudanças pequenas e locais
                                              (texto, cursor, um objeto) que o
                                              SSIM global "dilui"
  5. Diferença de cor (Cb/Cr)              -> pega mudança de cor com mesmo brilho
  6. % de pixels alterados                 -> quanto da imagem mudou

O veredito só é "EXTREMAMENTE PARECIDO" se TODAS as métricas concordarem.

Uso:
  python framecmp.py a.png b.png                 # compara dois frames
  python framecmp.py ref.png pasta/*.jpg         # 1 referência contra vários
  python framecmp.py --video clip.mp4            # frames consecutivos de um vídeo
  python framecmp.py a.png b.png --json          # saída em JSON
"""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from PIL import Image

# --------------------------------------------------------------------------
# Limiares (ajuste aqui se quiser ser mais ou menos rigoroso)
# --------------------------------------------------------------------------
WORK_SIZE = 384          # lado maior da resolução de trabalho
GRID = 8                 # grade de blocos para o "pior bloco"
PIXEL_TOL = 8            # diferença (0-255) a partir da qual um pixel "mudou"

EXTREME = dict(ssim=0.985, worst_block=0.95, color=2.0, changed=0.5, dhash=4)
SIMILAR = dict(ssim=0.90, worst_block=0.70, color=6.0, changed=10.0, dhash=12)


# --------------------------------------------------------------------------
# Carregamento econômico
# --------------------------------------------------------------------------
@dataclass
class Frame:
    y: np.ndarray        # luminância float32, resolução de trabalho
    cbcr: np.ndarray     # croma uint8 (2, h/4, w/4) — cor em baixa resolução
    dhash: int
    aspect: float
    size: tuple[int, int]


def _prepare(img: Image.Image, work: int) -> Frame:
    orig = img.size
    # reduce() é inteiro e barato; reduzir ANTES de converter evita uma cópia
    # em resolução cheia. Depois, resize fino até o tamanho de trabalho.
    factor = max(1, max(img.size) // (work * 2))
    if factor > 1 and img.mode in ("RGB", "RGBA", "L", "LA", "RGBX"):
        img = img.reduce(factor)
        factor = 1
    img = img.convert("RGB")
    if factor > 1:
        img = img.reduce(factor)
    scale = work / max(img.size)
    w, h = max(8, round(img.width * scale)), max(8, round(img.height * scale))
    img = img.resize((w, h), Image.LANCZOS).convert("YCbCr")

    y_img, cb_img, cr_img = img.split()
    y = np.asarray(y_img, dtype=np.float32)
    small = (max(4, w // 4), max(4, h // 4))
    cbcr = np.stack([np.asarray(cb_img.resize(small, Image.BOX)),
                     np.asarray(cr_img.resize(small, Image.BOX))])

    # dHash: compara pixels vizinhos numa miniatura 9x8
    tiny = np.asarray(y_img.resize((9, 8), Image.BOX), dtype=np.int16)
    bits = (tiny[:, 1:] > tiny[:, :-1]).flatten()
    dh = int("".join("1" if b else "0" for b in bits), 2)

    return Frame(y, cbcr, dh, orig[0] / orig[1], orig)


def load_image(path: str | Path, work: int = WORK_SIZE) -> Frame:
    with Image.open(path) as img:
        # Para JPEG, decodifica direto em escala reduzida (1/2, 1/4, 1/8):
        # é aqui que se economiza a maior parte da RAM.
        img.draft("RGB", (work * 2, work * 2))
        return _prepare(img, work)


def load_array_bgr(arr: np.ndarray, work: int = WORK_SIZE) -> Frame:
    """Frame vindo do OpenCV (BGR)."""
    return _prepare(Image.fromarray(arr[:, :, ::-1]), work)


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Métricas
# --------------------------------------------------------------------------
def _box(a: np.ndarray, r: int) -> np.ndarray:
    """Média em janela (2r+1)^2 via imagem integral — O(N), sem SciPy."""
    k = 2 * r + 1
    p = np.pad(a, r + 1, mode="reflect").astype(np.float64)
    c = p.cumsum(0).cumsum(1)
    s = c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    return (s / (k * k)).astype(np.float32)[: a.shape[0], : a.shape[1]]


def ssim_map(a: np.ndarray, b: np.ndarray, r: int = 3) -> np.ndarray:
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = _box(a, r), _box(b, r)
    va = _box(a * a, r) - mu_a * mu_a
    vb = _box(b * b, r) - mu_b * mu_b
    cov = _box(a * b, r) - mu_a * mu_b
    num = (2 * mu_a * mu_b + C1) * (2 * cov + C2)
    den = (mu_a ** 2 + mu_b ** 2 + C1) * (va + vb + C2)
    return num / den


def worst_block(smap: np.ndarray, grid: int = GRID) -> float:
    h, w = smap.shape
    bh, bw = max(1, h // grid), max(1, w // grid)
    s = smap[: bh * grid, : bw * grid].reshape(grid, bh, grid, bw).mean((1, 3))
    return float(s.min())


@dataclass
class Result:
    verdict: str
    confidence: float      # 0-100: quão certo estamos do veredito
    similarity: float      # 0-100: nota geral de semelhança
    ssim: float
    worst_block: float
    color_diff: float
    changed_pct: float
    dhash_dist: int
    note: str = ""


def compare(fa: Frame, fb: Frame) -> Result:
    if abs(fa.aspect - fb.aspect) > 0.02:
        return Result("DIFERENTE", 99.0, 0.0, 0, 0, 255, 100, 64,
                      f"proporções diferentes {fa.size} vs {fb.size}")

    if fa.y.shape != fb.y.shape:                       # mesma proporção, tamanhos ≠
        img = Image.fromarray(fb.y.astype(np.uint8)).resize(fa.y.shape[::-1], Image.LANCZOS)
        fb.y = np.asarray(img, dtype=np.float32)
        fb.cbcr = np.stack([np.asarray(Image.fromarray(c).resize(fa.cbcr.shape[2:0:-1], Image.BOX))
                            for c in fb.cbcr])

    dh = bin(fa.dhash ^ fb.dhash).count("1")
    diff = np.abs(fa.y - fb.y)
    changed = float((diff > PIXEL_TOL).mean() * 100)
    color = float(np.abs(fa.cbcr.astype(np.int16) - fb.cbcr.astype(np.int16)).mean())

    if diff.max() == 0 and color == 0:
        return Result("IDÊNTICO", 99.9, 100.0, 1.0, 1.0, 0.0, 0.0, 0,
                      "pixels iguais na resolução de trabalho")

    smap = ssim_map(fa.y, fb.y)
    s, wb = float(smap.mean()), worst_block(smap)

    m = dict(ssim=s, worst_block=wb, color=color, changed=changed, dhash=dh)

    def passes(t):  # quantas métricas passam no limiar t, e quais falham
        ok = {"ssim": s >= t["ssim"], "worst_block": wb >= t["worst_block"],
              "color": color <= t["color"], "changed": changed <= t["changed"],
              "dhash": dh <= t["dhash"]}
        return sum(ok.values()), [k for k, v in ok.items() if not v]

    n_ext, fail_ext = passes(EXTREME)
    n_sim, fail_sim = passes(SIMILAR)

    # nota geral: média ponderada de cada métrica normalizada para 0-1
    score = (0.35 * max(0, s) + 0.30 * max(0, wb)
             + 0.15 * max(0, 1 - color / 20) + 0.10 * max(0, 1 - changed / 50)
             + 0.10 * max(0, 1 - dh / 32))
    similarity = round(score * 100, 2)

    if n_ext == 5:
        verdict = "EXTREMAMENTE PARECIDO"
        # margem: quão longe dos limiares estamos -> confiança
        margin = min((s - EXTREME["ssim"]) / (1 - EXTREME["ssim"]),
                     (wb - EXTREME["worst_block"]) / (1 - EXTREME["worst_block"]))
        conf, note = 90 + 9.5 * max(0.0, min(1.0, margin)), ""
    elif n_sim == 5:
        verdict = "PARECIDO"
        conf, note = 75 + 4 * n_ext, "falhou no rigor máximo em: " + ", ".join(fail_ext)
    else:
        verdict = "DIFERENTE"
        conf, note = 70 + 6 * (5 - n_sim), "falhou em: " + ", ".join(fail_sim)

    return Result(verdict, round(min(conf, 99.9), 1), similarity,
                  round(s, 5), round(wb, 5), round(color, 3), round(changed, 3), dh, note)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def peak_ram_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024


def show(label: str, res: Result, as_json: bool) -> None:
    if as_json:
        print(json.dumps({"pair": label, **asdict(res)}, ensure_ascii=False))
        return
    print(f"\n{label}")
    print(f"  Veredito:       {res.verdict}  (confiança {res.confidence}%)")
    print(f"  Semelhança:     {res.similarity}%")
    print(f"  SSIM global:    {res.ssim}   | pior bloco: {res.worst_block}")
    print(f"  Dif. de cor:    {res.color_diff}  | pixels alterados: {res.changed_pct}%")
    print(f"  dHash dist.:    {res.dhash_dist}/64")
    if res.note:
        print(f"  Obs.:           {res.note}")


def run_images(ref: str, others: list[str], args) -> None:
    fa = load_image(ref, args.size)
    sha_a = file_sha256(ref) if not args.no_sha else None
    for other in others:
        if sha_a and file_sha256(other) == sha_a:
            res = Result("IDÊNTICO", 100.0, 100.0, 1, 1, 0, 0, 0, "arquivos byte a byte iguais")
        else:
            res = compare(fa, load_image(other, args.size))
        show(f"{ref}  ×  {other}", res, args.json)
        # 'fb' sai de escopo a cada volta: só a referência fica na memória


def run_video(path: str, args) -> None:
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"não consegui abrir {path}")
    prev, idx, counts = None, 0, {}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cur = load_array_bgr(frame, args.size)
        del frame                                    # libera o frame cheio na hora
        if prev is not None:
            res = compare(prev, cur)
            counts[res.verdict] = counts.get(res.verdict, 0) + 1
            if args.json or res.verdict != "EXTREMAMENTE PARECIDO" or args.all:
                show(f"frame {idx - 1} → {idx}", res, args.json)
        prev, idx = cur, idx + 1
    cap.release()
    if not args.json:
        print(f"\n{idx} frames lidos. Resumo: {counts}")


def main() -> None:
    p = argparse.ArgumentParser(description="Compara frames de imagem com pouco uso de RAM.")
    p.add_argument("files", nargs="*", help="referência seguida de uma ou mais imagens")
    p.add_argument("--video", help="compara frames consecutivos de um vídeo")
    p.add_argument("--all", action="store_true", help="no modo vídeo, mostra todos os pares")
    p.add_argument("--size", type=int, default=WORK_SIZE, help="resolução de trabalho (padrão 384)")
    p.add_argument("--json", action="store_true", help="saída em JSON (uma linha por par)")
    p.add_argument("--no-sha", action="store_true", help="pula a checagem de hash do arquivo")
    p.add_argument("--mem", action="store_true", help="mostra o pico de RAM no final")
    args = p.parse_args()

    if args.video:
        run_video(args.video, args)
    elif len(args.files) >= 2:
        run_images(args.files[0], args.files[1:], args)
    else:
        p.error("informe duas ou mais imagens, ou --video arquivo")

    if args.mem:
        print(f"\nPico de RAM do processo: {peak_ram_mb():.1f} MB", file=sys.stderr)


if __name__ == "__main__":
    main()


# nome público para uso por outros módulos (ex.: novela_sync.py)
prepare = _prepare
