# luc_sync

Aplicativo desktop para comparar um vídeo original com uma ou mais versões em
português, localizar trechos correspondentes e gerar uma timeline de
sincronização.

## Recursos

- Busca visual de correspondências ao longo dos vídeos, inclusive trechos curtos
  e fora de ordem.
- Ajuste de velocidade e opção de normalizar diferenças de FPS.
- Exportação de timeline FCPXML, marcadores EDL e relatório de sincronização.
- Integração opcional com DaVinci Resolve.

## Requisitos

- Python 3.10 ou superior.
- `ffmpeg` e `ffprobe` disponíveis no `PATH`.
- Tkinter.
- Bibliotecas Python: NumPy, OpenCV e Pillow.

Instale as bibliotecas Python, se necessário:

```bash
python3 -m pip install numpy opencv-python Pillow
```

## Executar

Na pasta do projeto:

```bash
python3 app.py
```

Escolha o vídeo original e a versão em português na interface. Para comparar
com várias partes em português, adicione os vídeos na ordem desejada.

## Testes

```bash
python3 -m unittest discover -s testes
```

## Configuração da validação recente

A validação foi feita para conferir se o programa encontrava os trechos visuais,
inclusive os curtos e fora de ordem, e se a timeline exportada mantinha esses
trechos na posição correta. O comando usado foi:

```bash
python3 testes/verificar.py ORIGINAL.mkv PORTUGUES.mkv \
  --exportar /tmp/luc_sync-validacao.fcpxml
```

O ambiente usado foi **macOS**. Isso registra onde esse teste foi executado; não
significa que o aplicativo funcione somente nesse sistema.

### O que significam as opções

- `--exportar`: além de analisar os vídeos, gera uma timeline FCPXML para
  inspeção/importação e os arquivos associados, como marcadores EDL.
- `--converter-fps` não foi usado: essa opção converte a cadência do vídeo em
  português para a do original. Os dois vídeos já tinham aproximadamente
  29,97 FPS, então a conversão não era necessária.
- `--audio` não foi usado: ativa a análise e a sincronização de áudio. Essa
  validação foi focada na correspondência visual.
- `--old` não foi usado: selecionaria o fluxo antigo de exportação. Foi testado
  o fluxo atual.
- `--sem-quadro` não foi usado: pularia a etapa de conformação/conferência
  quadro a quadro. Para essa exportação, a etapa ficou ativa.

### Modo preferido: GUI + old

Para usar a interface gráfica no modo antigo:

1. Execute `python3 app.py`.
2. Selecione o vídeo original e o(s) vídeo(s) em português.
3. Marque **“Timeline do jeito anterior, menos cortes (old)”** antes de
   exportar.

O modo `old` altera a **forma da timeline exportada**, não a busca visual: gera
um clipe do português por trecho correspondente e não faz os cortes adicionais
quadro a quadro. Isso deixa a timeline com menos cortes, mas não aplica aquelas
correções finas de conformação quadro a quadro.

### Parâmetros do mecanismo

- **Velocidade `1.00000`**: o programa não detectou que uma versão estivesse
  acelerada ou desacelerada em relação à outra.
- **Mesmo enquadramento**: a imagem útil dos vídeos foi classificada como
  equivalente, sem precisar tratar um deles como recorte/zoom variável.
- **5 amostras por segundo**: frequência da busca ampla por possíveis
  correspondências. Depois dessa busca, os trechos encontrados passam por
  verificações mais detalhadas com frames reais.
- **Limiar fino `0,75`**: referência de similaridade visual usada pelo motor nas
  verificações precisas; outras validações de sequência também participam da
  decisão.
- **Busca relaxada (`0,80`, até 8 candidatos, mínimo de 2 amostras)**: segunda
  tentativa aplicada somente aos intervalos curtos que a primeira validação não
  confirmou. Serve para recuperar correspondências difíceis sem alterar a busca
  principal.

### Resultado e limitações

Os números abaixo são da validação anterior, executada pelo verificador em modo
atual (sem `--old`), não de uma exportação GUI em modo `old`. A timeline teve
**74 clipes**. Na medição do alinhamento, 85,7% do tempo ficou dentro de 1 frame
e 90,1% dentro de 2 frames. A auditoria quadro a quadro contou 91,3% dos frames
com movimento no frame exato. A 29,97 FPS, cada frame tem cerca de 33 ms.

Esses números ajudam a avaliar o resultado, mas não significam sincronização
perfeita. A auditoria ainda apontou um erro de ponta de 1 frame perto de 46:02
e um salto suspeito perto de 46:25.

## Cache

As miniaturas usadas para acelerar comparações são armazenadas no cache do
usuário, fora desta pasta do projeto. O aplicativo oferece uma opção para
limpar esse cache.
