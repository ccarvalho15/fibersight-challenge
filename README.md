# Desafio FiberSight

Análise de um cubo de dados de sensoriamento distribuído por fibra (frequência $\times$ tempo $\times$ posição) registado durante 48 horas, juntamente com um sensor elétrico (do tipo temperatura).

**Resultado principal.** Na zona 522-1024 m os espectros sofrem um shift de +36 bins entre os instantes mais frio e mais quente. Só esta zona tem uma resposta coerente; as verificações que comparam o shift com o sensor e que triam as restantes bandas estão em [O que faria a seguir](#o-que-faria-a-seguir).

## 1. Como executar

**Requisitos:** Python 3.13 com `h5py`, `numpy`, `scipy`, `pandas` e `matplotlib`.

**Dados:** colocar `challenge_main.hdf5` em `data/` (está excluído pelo `.gitignore`).

**Comandos** (a partir da raiz do repositório):

```
py -3 scripts/01_understand_data.py
py -3 scripts/02_what_fiber_doing.py --recompute        # primeira execução: cria os resultados
py -3 scripts/02_what_fiber_doing.py                    # execuções seguintes: usa a cache
py -3 scripts/02_what_fiber_doing.py --full --recompute # fibra completa: cria os resultados
py -3 scripts/02_what_fiber_doing.py --full             # execuções seguintes: usa a cache completa
```

| Script                   | Tarefa | O que faz                                                                                                                                            |
| ------------------------ | ------ | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `01_understand_data.py`  | Tarefa 1 | Imprime o inventário do ficheiro e as verificações por eixo. Guarda `axis_time.png`, `axis_position.png` e `axis_frequency_heatmap.png` em `figures/`.               |
| `02_what_fiber_doing.py` | Tarefa 2 | Calcula ou carrega o shift, imprime as etapas 2 a 5 e guarda `figures/temperature_map.png`. Com `--full`, rastreia todas as posições válidas (criando ou carregando `results/shift_full.npz`) e depois executa as etapas 2 a 5 na boa zona. |

**Estrutura**

```
data/       ficheiro HDF5 em bruto (não versionado)
scripts/    01_understand_data.py, 02_what_fiber_doing.py, config.py
            axis/ (módulos da Tarefa 1), fiber/ (módulos da Tarefa 2)
figures/    figuras geradas
results/    arrays gerados (não versionados)
```

---

## 2. Tarefa 1: compreender os dados

### 2.1 Estrutura do ficheiro

O grupo raiz **não tem atributos**, pelo que o ficheiro não fornece metadados ao nível do ficheiro (unidades, frequência de amostragem, hora de início, calibração, configuração de aquisição). Os únicos metadados são um atributo `status` em três dos quatro datasets.

| Dataset                 | Forma               | Tipo      | Chunks          | Compressão | Estado      | Conteúdo                                                                          |
| ----------------------- | ------------------- | --------- | --------------- | ----------- | ----------- | -------------------------------------------------------------------------------- |
| `Electrical/Electrical` | `(1, 3041)`         | `float32` | `(1, 1024)`     | Nenhuma     | Nenhum      | Um valor por instante; muito provavelmente temperatura em °C <ins>(unidades inferidas)</ins> |
| `Electrical/Timestamps` | `(1, 3041)`         | `float64` | `(1, 1024)`     | Nenhuma     | `streaming` | Um timestamp por instante                                                        |
| `Trace/POINTS_380:2264` | `(502, 3041, 1884)` | `float32` | `(16, 32, 157)` | Nenhuma     | `completed` | Cubo de dados com 3 eixos (ver [secção 2.2](#22-eixos-do-cubo-de-dados))                  |
| `Trace/Timestamps`      | `(1, 3041)`         | `float64` | `(1, 1024)`     | Nenhuma     | `completed` | Um timestamp por instante; mesma base temporal que `Electrical/Timestamps`             |

O `Electrical/Timestamps` está marcado com o estado `streaming`, pelo que a aquisição ainda podia estar a decorrer quando o ficheiro foi escrito. A série está, no entanto, completa: 3041 valores, sem NaNs, entre 18.57 e 25.43, consistente com °C. A sua base temporal é idêntica à de `Trace/Timestamps` ([secção 2.2.2](#222-eixo-1-tempo)).

O _canto_ é um pequeno bloco lido do início de cada dimensão (até 5 valores por eixo), uma pré-visualização rápida dos valores e da organização.

| Dataset                 | Primeiros 5 elementos                                                                         | Interpretação                                                                                |
| ----------------------- | ---------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| `Electrical/Electrical` | `22.45`, `22.45`, `22.49`, `22.66`, `22.35`                                              | Consistente com temperatura em °C (<ins>inferido</ins>)                                       |
| `Trace/POINTS_380:2264` | `71.5`, `72.25`, `71.0`, `71.75`, `71.0`                                                 | Nível aproximadamente constante (~71) com pouco ruído; unidades não guardadas. É um canto, não é representativo |
| `*/Timestamps`          | `1.78968603e+09`, `1.78968608e+09`, `1.78968614e+09`, `1.78968620e+09`, `1.78968626e+09` | Segundos desde a época Unix                                                                            |

Os valores de `Timestamps` são números `float64` da ordem de `1.79e9`, interpretados como tempo Unix epoch em **segundos**. São convertidos com `pandas` e apresentados em hora de `Europe/Lisbon` (apenas para visualização):

```python
import pandas as pd

if name.endswith("Timestamps"):
    flat = np.ravel(sample)
    dates = pd.to_datetime(flat, unit="s", utc=True).tz_convert("Europe/Lisbon")
    print("  corner:", dates.strftime("%Y-%m-%d %H:%M:%S").tolist())
```

| Amostra | Época Unix       | Data e hora (Europe/Lisbon) |
| ------- | ---------------- | --------------------------- |
| 1       | `1.78968603e+09` | `2026-09-18 00:00:27`       |
| 2       | `1.78968608e+09` | `2026-09-18 00:01:24`       |
| 3       | `1.78968614e+09` | `2026-09-18 00:02:21`       |
| 4       | `1.78968620e+09` | `2026-09-18 00:03:18`       |
| 5       | `1.78968626e+09` | `2026-09-18 00:04:15`       |

---

### 2.2 Eixos do cubo de dados

| Eixo | Tamanho | Significado                                    | Estado                                                                     |
| ---- | ------- | ---------------------------------------------- | -------------------------------------------------------------------------- |
| 0    | 502     | Frequência (bins espectrais)                   | Inferido por eliminação; confirmado na boa zona ([secção 2.2.1](#221-eixo-0-frequência))        |
| 1    | 3041    | Tempo                                          | Verificado: mesmo comprimento que ambos os vetores `Timestamps`                         |
| 2    | 1884    | Posição, 380-2263 m                            | Intervalo verificado a partir do nome do dataset; o passo de 1 m é inferido             |

#### 2.2.1 Eixo 0: frequência

Cada posição tem um espectro de 502 amostras, e o espectro desloca-se ao longo deste eixo quando o ambiente muda. Para medir o shift, o espectro quente de cada posição (2026-09-19 18:39, 25.43 °C) foi correlacionado com o seu próprio espectro frio (2026-09-19 07:15, 18.57 °C). A janela de procura é $\pm$ 75 bins. Um shift positivo significa que as características quentes ficam em bins mais altos.

<p align="center">
    <img src="figures/axis_frequency_heatmap.png" alt="Superfície de correlação frio-quente; cume em +36 bins na zona 522-1024 m" width="900" />
</p>
<p align="center"><em>Figura 1 — Superfície de correlação cruzada frio-quente.</em></p>

**Resultado.** Em 522-1024 m o shift mediano é **+36 bins**, e as posições concordam entre si: 64% estão dentro de $\pm$ 5 bins da mediana. Dois controlos sustentam isto:

- A correlação com shift zero é próxima de zero (−0.010).
- Correlacionar uma posição com o espectro quente de uma posição *diferente* dá 0.150, contra 0.298 para o pico real.

Assim, a correspondência vem do movimento do padrão espectral de cada posição, não de uma semelhança geral frio/quente.

As restantes zonas não dão um shift utilizável:

- **Campo próximo (380-419 m):** o espectro é quase plano, 12.5% das estimativas do par frio/quente ficam no limite de $\pm$ 75 e o sinal é oposto ao da boa zona. Não é usada.
- **Campo afastado (a partir de 1025 m):** a correlação no melhor shift (0.173) é igual à do controlo (0.175), pelo que o melhor lag é essencialmente aleatório. Não é interpretado.

**Unidades.** Não está guardada qualquer calibração de frequência, pelo que os shifts estão em bins, não em Hz. O par frio/quente dá $$36 \: \text{bins} \: / \: 6.86 \text{°C} = 5.25 \: \text{bins/°C}$$
A Tarefa 2 estima 5.33 bins/°C na boa zona (valor preliminar; ver [O que faria a seguir](#o-que-faria-a-seguir)).

#### 2.2.2 Eixo 1: tempo

A saída de `axis_time` mostra que os timestamps são estritamente crescentes e não têm duplicados (3041 valores únicos em 3041). Não há NaNs em `Trace/Timestamps` nem em `Electrical/Timestamps`, e as duas bases temporais são idênticas. O comprimento do eixo 1 do cubo é igual ao número de timestamps, e não há gaps (nenhum intervalo superior a 1.5 vezes a mediana de 57 s).

| Intervalo mín. | Intervalo mediano | Intervalo médio | Intervalo máx. | Desvio padrão | Início (Europe/Lisbon)       | Fim (Europe/Lisbon)          | Duração |
| -------------- | ----------------- | --------------- | -------------- | ------------- | ---------------------------- | ---------------------------- | ------- |
| 54 s           | 57 s              | 56.83 s         | 60 s           | 0.48 s        | 2026-09-18 00:00:27          | 2026-09-19 23:59:45          | 47.99 h |

<p align="center">
    <img src="figures/axis_time.png" alt="Histograma dos intervalos de amostragem; mediana de 57 s, sem gaps" />
</p>
<p align="center">
    <em>Figura 2 - Eixo temporal. Distribuição dos intervalos entre timestamps consecutivos.</em>
</p>

**Conclusão:** o eixo 1 é o tempo, com aproximadamente uma aquisição por minuto ao longo de 48 horas e sem gaps. A amostragem é quase regular, mas não perfeitamente uniforme (54-60 s).

---

#### 2.2.3 Eixo 2: posição

Uma posição é inválida se for constante ou saturada (mais de 99% dos seus bins no máximo) no instante frio.

| Categoria          | Contagem     | Intervalo de índices | Posição (m)  |
| ------------------ | ------------ | -------------------- | ------------ |
| Constante (morta)  | 100          | 42-141               | 422-521      |
| Saturada           | 102          | 40-141               | 420-521      |
| **Total inválido** | 102          | 40-141               | **420-521**  |
| Válida             | 1782 de 1884 | -                    | -            |

No instante quente o bloco saturado reduz-se a 420-501 m. Usa-se a máscara fria porque o espectro frio é a referência. O maior segmento válido é 522-2263 m. A causa da saturação é desconhecida.

**Posições vizinhas.** A correlação entre posições é 0.40 com 1 ponto, 0.19 com 2 pontos e cerca de zero a partir de 5 pontos. Posições vizinhas partilham alguma informação, pelo que as 503 posições da boa zona não são 503 medições independentes.

<p align="center">
    <img src="figures/axis_position.png" alt="Qualidade das posições: nível médio, contraste espectral e indicador de saturação ao longo da fibra" />
</p>
<p align="center"><em>Figura 3 — Eixo das posições no instante frio.</em></p>

### 2.3 Zonas de análise

| Métrica                    | 380-419 m<br>campo próximo | 420-521 m<br>inválida | 522-1024 m<br>**boa zona** | 1025-2263 m<br>campo afastado |
| ------------------------- | ----------------------: | -------------------: | --------------------------: | -----------------------: |
| Posições válidas           |                      40 |                    - |                     **503** |                     1239 |
| Shift mediano (bins)       |                   −66.5 |                    - |                   **+36.0** |                    −35.0 |
| Dentro de ±5 bins da mediana  |                   32.5% |                    - |                   **64.4%** |                    10.4% |
| Correlação no melhor shift |                   0.318 |                    - |                   **0.298** |                    0.173 |
| Correlação com shift zero  |                  −0.099 |                    - |                  **−0.010** |                   +0.002 |
| Controlo (posição errada)  |                   0.163 |                    - |                   **0.150** |                    0.175 |
| Fixadas em ±75 bins        |                   12.5% |                    - |                    **0.0%** |                     4.6% |

"Dentro de $\pm$ 5 bins" mede a concordância entre estimativas, não a exatidão. "Fixada" significa que o verdadeiro pico pode estar fora da janela de procura. As frações fixadas aqui são para o par frio/quente; as frações de todos os instantes estão em [O que faria a seguir](#o-que-faria-a-seguir). Só a boa zona passa nos três testes: a sua correlação é cerca do dobro do controlo, é próxima de zero com shift zero, e as suas estimativas concordam muito mais do que ao acaso.

### 2.4 O que uso e quanto confio nisso

| Item           | O que uso                      | Confiança                           |
| -------------- | ------------------------------- | ------------------------------------ |
| Eixo temporal  | 3041 amostras, ~57 s, 48 h      | Alta                                 |
| Eixo das posições | 380-2263 m, passo de 1 m     | Média (passo inferido)               |
| Bloco inválido | 420-521 m excluídos             | Alta                                 |
| Campo próximo  | 380-419 m não usados            | Alta (não utilizável)                |
| Boa zona       | 522-1024 m, +36 bins            | Alta                                 |
| Campo afastado | 1025-2263 m, não interpretado   | Baixa                                |
| Temperatura    | Sensor elétrico, °C             | Média (unidades inferidas)           |
| Unidade do shift | Bins                         | Sem calibração de frequência guardada |

---

## 3. Tarefa 2: o que está a fibra a fazer?

A Tarefa 2 estima o shift de cada posição da boa zona em cada instante e converte-o numa temperatura inferida.

### 3.1 Método

Para 522-1024 m e cada um dos 3041 instantes, o espectro é correlacionado com o espectro frio da mesma posição, usando uma FFT e uma janela de $\pm$ 75 bins. O lag do máximo é `shift(t, z)`, e a correlação nesse lag é `r(t, z)`.

Uma estimativa só é usada se `r >= 0.3` e o shift não estiver fixado em $\pm$ 75. O limiar é heurístico, não um teste de significância. A execução da boa zona escreve `results/shift.npz`; o rastreio da fibra completa escreve `results/shift_full.npz`.

**Verificação de sanidade.** O instante frio dá 0 bins (r = 1.000). O instante quente dá +36.0 bins (r mediano = 0.298), coincidindo com a Tarefa 1. 86.0% das estimativas da boa zona são utilizáveis, e uma mediana de 465 de 503 posições por instante.

### 3.2 Temperatura inferida

A boa zona move-se como um bloco. Nas duas tardes quentes o shift mediano atinge +36 bins (cerca de +6.8 °C) e os dois ciclos diários repetem-se com a mesma forma. A mediana do bloco é coerente; as posições individuais são ruidosas, sobretudo nas extremidades.

<p align="center">
    <img src="figures/temperature_map.png" alt="Temperatura inferida ao longo da boa zona durante 48 h" width="950" />
</p>
<p align="center"><em>Figura 4 - Sensor elétrico (referência) e temperatura inferida.</em></p>

**Limite do modelo.** A correlação no melhor shift é 1.0 na referência e 0.30 no máximo quente (par frio/quente). Deslocar o espectro frio reproduz bem a *posição* das características espectrais, mas apenas parte da sua *forma*. A máscara `r >= 0.3` não determina o resultado: no máximo quente só 49% das posições passam, mas o shift mediano continua a ser +36 bins. A escala absoluta do mapa usa os 5.33 bins/°C da comparação com o sensor e é indicativa até existir uma referência independente.

**Âmbito.** O resultado principal desta entrega é o shift da boa zona; o mapa de temperatura (3.2) é uma leitura indicativa desse shift. A comparação com o sensor, a análise por blocos de 50 m, a triagem da fibra completa e as hipóteses para as diferenças entre zonas são verificações de apoio; os valores preliminares e a priorização dos testes estão em [O que faria a seguir](#o-que-faria-a-seguir).

---

## Limites e como os testaria

O sensor elétrico é um único ponto. Pode validar a tendência temporal, a ordem de grandeza da resposta e a repetibilidade dos dois dias. Não consegue validar a distribuição espacial de temperatura, a calibração absoluta, nem a separação entre temperatura e deformação. Os valores da Tarefa 2 citados nesta tabela vêm da execução preliminar descrita em [O que faria a seguir](#o-que-faria-a-seguir).

| Limite                                                                                     | Como o testaria                                                       |
| ----------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| O passo de 1 m é inferido a partir do nome do dataset                                     | Traço OTDR; comparar com o comprimento conhecido da fibra                  |
| A causa da saturação em 420-521 m é desconhecida                                          | Histograma do ADC em bruto; atenuador conhecido; inspecionar o conetor     |
| Sem calibração de frequência: os shifts estão em bins, não em Hz                          | Calibração do interrogador; degrau de temperatura controlado              |
| O limiar `r ≥ 0.3` é heurístico; só 49% das posições da boa zona passam no pico quente      | Distribuição nula por baralhamento; varrer o limiar; bootstrap da mediana   |
| O lag de +48 min é aparente, não uma constante de tempo térmica                            | Degrau de aquecimento controlado com sensor e fibra lado a lado           |
| Os 5.33 bins/°C vêm de um único registo de 48 h e de um sensor pontual                       | Referência independente (várias sondas); repetir noutro dia               |
| Temperatura e deformação deslocam ambas o espectro                                         | Fibra de referência sem deformação; medição independente de deformação     |
| O modelo de shift puro perde a mudança de forma (r cai para 0.30 no pico quente)             | Ajustar um modelo com alargamento e mudanças de amplitude                 |
| Os blocos de 50 m e a fronteira 1024/1025 m são escolhas                                     | Teste de ponto de mudança no campo da fibra completa existente            |
| O par frio/quente está separado por 11.4 h, não é um degrau controlado                       | Degrau controlado; vários sensores                                         |

## O que faria a seguir

Estas verificações testariam até que ponto o resultado da boa zona generaliza. Nenhuma é necessária para sustentar o resultado de +36 bins; visam as suposições que continuam a ser escolhas.

| Prioridade | Verificação | Dados / esforço | Decisão que mudaria |
|---|---|---|---|
| 1 | Comparação formal entre o shift da boa zona e o sensor elétrico, incluindo a repetibilidade dos dois dias | `results/shift.npz`; horas | Se o shift pode ser usado como leitura de temperatura validada |
| 2 | Ponto de mudança no campo da fibra completa, com varrimento do limiar, nulo baralhado, bootstrap por blocos e amplitude vs posição | `results/shift_full.npz` existente; horas | Se 1024/1025 m é uma fronteira real, e se a máscara `r ≥ 0.3` determina a conclusão |
| 3 | Degrau de temperatura controlado | laboratório; dias | Separa temperatura e lag; com fibra de referência e medição independente de deformação, separa também deformação; dá uma calibração real em bins/°C |
| 4 | OTDR, inspeção do conetor e do lançamento, histograma do ADC em bruto e atenuador conhecido | campo; dias | Confirma o passo de 1 m, a causa da saturação em 420-521 m e a transição em 1024/1025 m |
| 5 | Sondas de temperatura independentes ao longo da fibra | campo; dias-semanas | Testa se um sensor pontual representa o mapa espacial |
| 6 | Repetir a aquisição de 48 h | campo; semanas | Testa repetibilidade, deriva e efeitos de instalação |

Começaria pela comparação com o sensor e pelo ponto de mudança, porque usam dados que já tenho e podem alterar a interpretação. O degrau controlado e o OTDR vêm a seguir, porque resolvem a ambiguidade física. Sondas independentes são a única forma de validar o mapa espacial. Uma nova aquisição é a opção mais cara e ficaria para o fim.

Não converteria bins em Hz sem uma calibração de frequência, não estenderia o mapa de temperatura ao campo afastado, nem afirmaria uma separação temperatura/deformação sem uma medição independente de deformação. As 503 posições também não são 503 amostras independentes.

A calibração do interrogador, a fibra de referência sem deformação e o modelo com alargamento/amplitude continuam em aberto na tabela de limites.

**Informação preliminar para planear os testes.** O que se segue são valores de execuções preliminares e hipóteses; não são resultados validados.

### Comparação com o sensor

Para consolidar a boa zona como leitura de temperatura, compararia formalmente o shift mediano com o sensor elétrico e quantificaria a repetibilidade dos dois dias. As métricas a reportar são a correlação, a sensibilidade em bins/°C, o lag aparente e o r mediano no pico quente.

Numa execução preliminar, os valores foram:

| Medida                  | Valor                                       |
| ------------------------ | ------------------------------------------- |
| Correlação (n = 3041)   | **r = 0.966**                               |
| Sensibilidade            | **5.33 bins/°C** (par frio/quente: 5.25)    |
| Lag aparente             | **+48 min** (o shift atrasa-se em relação ao sensor) |
| r mediano no pico quente | 0.30                                        |

Os dois dias sobrepõem-se, pelo que a repetibilidade é visível; falta quantificá-la com uma métrica própria. Estes valores usam o sensor elétrico como referência e ainda não foram confirmados por uma referência independente. O lag pode significar que a fibra responde mais lentamente, ou que o sensor está mais próximo da fonte de calor; os dados atuais não permitem distinguir.

### Diferenças ao longo da fibra

Analisaria cada bloco de 50 m (r mediano, sensibilidade e lag), a estabilidade do bloco central 672-921 m e o efeito de bordo nas últimas três posições (1022-1024 m). Numa execução preliminar, cada bloco de 50 m tem um r mediano com a temperatura de 0.94-0.97, uma sensibilidade de 4.3-6.0 bins/°C e um lag de 44-61 min; o bloco central é o mais estável (5.3-5.7 bins/°C). As últimas três posições (1022-1024 m) são um efeito de bordo e devem ser ignoradas na interpretação.

Estas diferenças são descritivas: os blocos de 50 m foram escolhidos para visualização e os valores por posição oscilam numa escala de 10-20 m. Os dados preliminares sugerem **uma zona contínua** com uma resposta ligeiramente irregular, não segmentos separados.

**Triagem da fibra completa (preliminar).** O mesmo estimador foi executado em todas as 1782 posições válidas. `Utilizável` é a fração de estimativas posição-tempo que passam a máscara; `Utilizável no pico quente` é a fração de posições utilizáveis no pico quente, e `Shift mediano no pico quente` é o shift mediano entre essas posições. `r_peak mediano` é a mediana de `r_peak` sobre todas as estimativas utilizáveis, não apenas o pico quente. `r(T), por posição` é a mediana do r de Pearson de cada posição contra o sensor nos seus instantes utilizáveis, usando apenas posições com pelo menos 50 instantes utilizáveis (38 das 40 posições do campo próximo; todas as outras qualificam-se); `r(T), mediana da banda` correlaciona o shift mediano da banda com o sensor. Os dois diferem quando a máscara censura a metade quente.

| Banda (m) | Posições | Utilizável | Utilizável no pico quente | Shift mediano no pico quente (bins) | r_peak mediano | r(T), por posição | r(T), mediana da banda |
|---|---:|---:|---:|---:|---:|---:|---:|
| 380-419 | 40 | 59.9% | 72.5% | −64.0 | 0.747 | −0.788 | −0.800 |
| 522-1024 | 503 | 86.0% | 48.7% | **+36.0** | 0.457 | 0.957 | 0.966 |
| 1025-1099 | 75 | 51.5% | 8.0% | +41.0 | 0.485 | 0.829 | 0.517 |
| 1100-1199 | 100 | 33.6% | 2.0% | −40.0 | 0.447 | 0.885 | 0.132 |
| 1200-2263 | 1064 | 34.2% | 0.9% | −39.5 | 0.443 | 0.851 | −0.517 |

As frações no limite, por ordem das bandas, são 21.6%, 0.02%, 2.35%, 2.50% e 3.07%. Nesta execução preliminar, só a boa zona tem um shift mediano de banda que acompanha o sensor (r = 0.966). A banda 1025-1099 m é de transição: metade das estimativas são utilizáveis, mas apenas 8.0% no pico quente, e a correlação da mediana da banda é 0.52. Acima de 1100 m a mediana da banda não acompanha o sensor (r = 0.13 e −0.52), e o shift mediano no pico quente é −40.0 e −39.5 bins, oposto ao da boa zona. O r(T) elevado por posição no campo afastado é um efeito de seleção: é calculado apenas sobre as estimativas que sobrevivem à máscara, e quase nenhuma sobrevive no pico quente. A fronteira em 1024/1025 m é, portanto, um corte conservador numa transição gradual, não uma zona coerente escondida. Esta leitura é uma hipótese a testar com um teste de ponto de mudança.

### Porque é que as zonas diferem

Estas são hipóteses para explicar os padrões observados; os valores são preliminares.

| Zona        | O que os dados mostram                                                                               | Razão provável                                                        |
| ----------- | ---------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| 380-419 m   | Espectro plano; shift no limite da procura; r(T) por posição = −0.79; 21.6% em ±75                                 | Região de lançamento ou conetor, ou uma secção diferente da fibra      |
| 420-521 m   | Saturada a frio; reduz-se a 420-501 m a quente                                                        | Reflexão forte ou secção coberta a levar o ADC ao limite               |
| 522-1024 m  | Contraste elevado; +36 bins; r(T) da banda = 0.966; 86.0% utilizável                                               | Secção de sensoriamento uniforme e bem acoplada                        |
| 1025-2263 m | 1025-1099: 51.5% utilizável, r(T) da banda = 0.52; >1100: r(T) da banda = 0.13/−0.52, mediana quente +41 / −40/−39.5 bins | Perda gradual de SNR, emendas/curvaturas, ou uma resposta que não se traduz |

Os testes que distinguem estas hipóteses estão na tabela de prioridades: ponto de mudança (2), degrau controlado (3), OTDR, inspeção do conetor e histograma do ADC (4), e sondas independentes (5).

O campo próximo e o bloco inválido podem ser uma única característica física vista de duas formas. As zonas diferem sobretudo na **qualidade do sinal**, não necessariamente na temperatura. Só a boa zona suporta uma leitura de temperatura. A banda 1025-1099 m é uma transição e não é usada quantitativamente; acima de 1100 m a mediana da banda não acompanha o sensor, pelo que o campo afastado não é "frio" — é não medido. Esta conclusão continua a ser uma hipótese.

## Como usei ferramentas de IA

Usei IA para estruturar a análise, escrever o código de visualização e rever este README. Também a usei para desafiar a minha interpretação (sensibilidade da janela de procura, o artefacto do campo próximo, o controlo do campo afastado), não para gerar resultados. Todos os números aqui apresentados foram produzidos pelos scripts deste repositório e reexecutados contra o HDF5. Verifiquei independentemente os instantes frio/quente, o bloco inválido, a tabela por zona, a correlação espacial e as etiquetas do eixo temporal.
