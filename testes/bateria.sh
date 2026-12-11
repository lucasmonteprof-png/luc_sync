#!/bin/bash
# Bateria de verificação: roda o comparador em vários pares e confere tudo
# contra os frames reais (e, nos pares exportados, também a timeline: cada
# clipe do português no frame exato, as pontas de cada clipe no frame certo,
# sem ajuste de velocidade).
# Uso: bash testes/bateria.sh PASTA_DOS_SINTETICOS [PT_CURTO]
# (pares que não existem mais no disco são pulados; os sintéticos saem de
#  python3 testes/gerar_sinteticos.py PASTA_DOS_SINTETICOS)
cd "$(dirname "$0")/.."
S="$1"; C="$2"
X="$(mktemp -d)"
V="python3 testes/verificar.py"
run() {   # run [nome-para-exportar] ORIGINAL PORTUGUES [PORTUGUES2 ...]   (nome "-" = não exporta)
  local nome="$1"; shift
  for f in "$@"; do [ -f "$f" ] || return; done
  if [ "$nome" != "-" ]; then $V "$@" --exportar "$X/$nome" 2>/dev/null | grep -v extraindo
  else $V "$@" 2>/dev/null | grep -v extraindo; fi
}
AU=~/Desktop/AU
ep() { ls "$AU"/Imperio.S01E0$1.*.mkv "$AU"/prontos/Imperio.S01E0$1.*.mkv 2>/dev/null | grep -v " x " | head -1; }
run 04 "$AU/04_esp.mp4" "$AU/04pt+5.mkv"
run 04x03 "$AU/04_esp.mp4" "$(ep 03)"
run 04x02 "$AU/04_esp.mp4" "$(ep 02)"
run 06x05 "$(ep 06)" "$(ep 05)"
run 07x06 "$(ep 07)" "$(ep 06)"
run 08x07 "$(ep 08)" "$(ep 07)"
run - ~/Desktop/Ambição/"7-8.mp4" ~/Desktop/Ambição/"Cópia de Cópia de Ambição 004 27.10.2022.mp4"
run - ~/Desktop/Ambição/"9-10.mp4" ~/Desktop/Ambição/"Cópia de Cópia de Ambição 005 28.10.2022.mp4"
[ -n "$C" ] && run - ~/Desktop/Ambição/"7-8.mp4" "$C"
run curto "$S/curto/A.mp4" "$S/curto/B.mp4"
run medio "$S/medio/A.mp4" "$S/medio/B.mp4"
run - "$S/medio/A.mp4" "$S/medio/A.mp4"
run capitulos "$S/capitulos/A.mp4" "$S/capitulos/B1.mkv" "$S/capitulos/B2.mkv"
run divisa "$S/divisa/A.mp4" "$S/divisa/B1.mkv" "$S/divisa/B2.mkv"
run quadro "$S/quadro/A.mp4" "$S/quadro/B.mkv"
run cadencia "$S/cadencia/A.mp4" "$S/cadencia/B.mkv"
[ -f "$S/som/A.mp4" ] && $V "$S/som/A.mp4" "$S/som/B1.mkv" "$S/som/B2.mkv" --exportar "$X/som" --audio 2>/dev/null | grep -v extraindo
[ -f "$S/som/A.mp4" ] && $V "$S/som/A.mp4" "$S/som/B1.mkv" "$S/som/B2.mkv" --exportar "$X/som_old" --audio --old 2>/dev/null | grep -v extraindo
[ -f "$S/quadro/A.mp4" ] && $V "$S/quadro/A.mp4" "$S/quadro/B.mkv" --exportar "$X/quadro_old" --old 2>/dev/null | grep -v extraindo
rm -rf "$X"
echo "GABARITO sintéticos: curto = extra no início 8,0 s; cena cortada A[60,027; 75,008); v=0,96154 | medio = extra 6,0 s em 7:10,000; final cortado 11:40,000 | A×A = nada"
echo "  capitulos (2 vídeos) = troca em 3:09,989 (frame 5694), 2º vídeo entra em 0:13,013; extra 5,0 s no início, 10,0 + 13,0 s na passagem, 5,0 s no final | divisa (2 vídeos) = troca em 1:44,071, 2º entra em 0:00:00, nenhum problema"
echo "  quadro (mesmo fps, frames perdidos/repetidos) = clipes 0→900 (+0), 900→1801 (−1), 1801→2402 (+0), 2402→fim (−2), QUADRO A QUADRO ~100%"
echo "  cadencia (30 x 25 fps) = corte em ~40,0 s e ~44,0 s (trecho +1/30 s), QUADRO A QUADRO ~100%"
echo "  som (2 vídeos, com --audio) = camada de áudio: +6144,00 ms; de ~0:40,0 a ~1:00,0 +6102,00 ms (deslocado); 2º vídeo -96920,00 ms o tempo todo (\"dois sons\" de ~2:10 a ~2:30); CAMADA e FLAC × original 100% em 0 ms; com --old: os mesmos 4 clipes de som e só 2 clipes de imagem"
echo "  quadro --old = 1 clipe só (timeline do jeito anterior), sem QUADRO A QUADRO"
