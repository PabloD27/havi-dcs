# Benchmarks de Rendimiento, Paridad Numérica y Memoria (`havi-dcs`)

Este documento consolida la evaluación experimental de **DCS Global** y **L-DCS sin costuras (*seamless*)** en `havi-dcs`, comparando ejecución en **CPU (NumPy)** frente a aceleración opcional en **GPU (PyTorch/CUDA)**, además del perfilado de memoria RAM y VRAM desde 4 MP hasta ortomosaicos de 100 MP en disco (*out-of-core*).

Los datos crudos de DCS global se almacenan en [`bench_cuda_results.csv`](bench_cuda_results.csv) y son reproducibles mediante [`bench_cuda_colab.py`](bench_cuda_colab.py) y [`bench_ldcs_memory.py`](bench_ldcs_memory.py).

---

## 1. Entornos de Prueba y Validación

* **Entorno GPU (Google Colab):**
  * GPU: **NVIDIA Tesla T4** (14.6 GB VRAM útiles / 15,360 MiB)
  * Software: Python 3.13.18 | NumPy 2.4.6 | OpenCV 4.14.0 | PyTorch 2.14.1+cu130 | CUDA 13.0
  * Metodología: mediana de 3 corridas tras *warm-up* CUDA y sincronización explícita (`torch.cuda.synchronize()`).
* **Entorno CPU local de referencia (Windows):**
  * Python 3.11.18 (entorno Conda `havi-dcs`, sin PyTorch/CUDA).
* **Validación de integridad y paridad:**
  * Suite automatizada: **`79 passed`** en Google Colab (Tesla T4, `8.65 s`) y **`64 passed, 15 skipped`** en entorno CPU liviano sin `torch`.
  * Linter estático (`ruff check src tests app benchmarks`): sin advertencias.

> **Nota metodológica sobre la línea base CPU:** en Google Colab las instancias T4 disponen de 2 vCPUs Xeon, por lo que los factores de aceleración (*speedup*) reflejan ese contraste de hardware. En procesadores modernos de escritorio o portátil de 6–8 núcleos la brecha absoluta en `RGB`/`YCbCr` se acorta, mientras que la ventaja en `CIE LAB` y `L-DCS` de alta resolución sigue siendo amplia.

---

## 2. Paridad Numérica CPU ↔ GPU y Hallazgo en `CIE LAB`

Durante el contraste inicial CPU vs. GPU se detectó que `cv2.cvtColor(..., COLOR_RGB2Lab)` utiliza tablas aproximadas que introducían un error de *roundtrip* de hasta `0.5067` niveles en `uint8` y divergencias visibles frente a la implementación analítica en GPU (`Err Mat ~ 1.2e-01`, `Diff u8 = 42` al ser amplificadas por matrices de realce con norma $\approx 11.7$).

Al unificar ambos backends sobre la **conversión analítica IEC 61966-2-1 (sRGB D65)** en `float32`/`float64` (`src/havi_dcs/core/colorspaces.py` y `backend_torch.py`), se logró paridad numérica completa:

| Métrica de verificación (`CIE LAB`) | CPU (Analítico) | GPU (PyTorch CUDA) | Contraste CPU vs. GPU |
| :--- | :---: | :---: | :---: |
| Error `RGB -> LAB` (`max` / `mean`) | — | — | `8.94e-05` / `7.80e-06` |
| Error *roundtrip* `RGB -> LAB -> RGB` (`uint8`) | `0.0001` (`mean 2e-5`) | `0.0001` (`mean 2e-5`) | Idénticos |
| Error máximo de matriz `Err Mat` (4–45 MP) | — | — | `2.9e-06` – `4.3e-06` |
| Diferencia máxima en salida `uint8` (`Diff u8`) | — | — | **1 nivel** (`p99 = 0.00`, `mean = 0.0002`) |

**Trade-off asumido:** reemplazar las tablas rápidas de OpenCV por la fórmula analítica en `CIE LAB` incrementa el tiempo de `apply_stretch` en CPU (~2x), a cambio de garantizar reproducibilidad científica exacta entre equipos con y sin GPU y eliminar sesgos de redondeo en los manifiestos JSON `v1.0`.

---

## 3. DCS Global: Curva *Break-Even* y Arquitectura Híbrida (4 MP – 45 MP)

Se compararon tres modos sobre `RGB`, `YCbCr` y `CIE LAB`:
1. **CPU:** `fit_stretch` (submuestreo previo a conversión de color, `max_samples=100_000`) + `apply_stretch` en NumPy.
2. **Híbrido (arquitectura implementada en `havi-dcs`):** `fit_stretch` en CPU (`QR-SVD` determinista) + `apply_stretch` en PyTorch/CUDA con *chunking* automático por filas (`chunk_rows=1024`) a partir de 20 MP.
3. **Todo GPU (referencia superior):** `fit` + `apply` en CUDA.

| Res | Espacio | CPU fit (ms) | CPU apply (ms) | CPU E2E (ms) | H2D (ms) | GPU fit (ms) | GPU apply (ms) | D2H (ms) | Híbrido E2E (ms) | GPU E2E (ms) | Spd Comp | Spd Híbrido | Spd GPU E2E | VRAM (MB) | Err Mat | Diff u8 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4 MP** | `rgb` | 11.7 | 246.9 | 258.7 | 3.5 | 1.5 | 6.3 | 2.8 | 24.3 | 14.1 | **33.2x** | **10.63x** | **18.36x** | 159 | `4.8e-06` | 1 |
| **4 MP** | `ycbcr` | 9.3 | 335.9 | 345.3 | 3.5 | 1.5 | 14.4 | 7.8 | 35.0 | 27.2 | **21.8x** | **9.85x** | **12.70x** | 285 | `2.3e-05` | 1 |
| **4 MP** | `lab` | 22.1 | 923.6 | 945.7 | 3.7 | 2.1 | 26.6 | 9.4 | 61.8 | 41.8 | **32.9x** | **15.29x** | **22.63x** | 527 | `2.9e-06` | 1 |
| **12 MP** | `rgb` | 11.7 | 687.9 | 699.6 | 10.8 | 1.5 | 18.8 | 9.9 | 51.2 | 41.0 | **34.4x** | **13.66x** | **17.04x** | 457 | `2.9e-06` | 1 |
| **12 MP** | `ycbcr` | 9.8 | 954.9 | 964.7 | 10.6 | 1.7 | 42.9 | 9.9 | 73.2 | 65.2 | **21.6x** | **13.17x** | **14.80x** | 837 | `1.5e-05` | 1 |
| **12 MP** | `lab` | 20.6 | 2,855.1 | 2,875.7 | 11.8 | 2.0 | 75.2 | 25.5 | 133.1 | 114.4 | **37.3x** | **21.61x** | **25.13x** | 1,561 | `2.9e-06` | 1 |
| **24 MP** | `rgb` | 13.3 | 1,306.6 | 1,320.0 | 21.1 | 1.7 | 36.3 | 62.6 | 133.2 | 121.6 | **34.7x** | **9.91x** | **10.85x** | 634 | `5.2e-06` | 1 |
| **24 MP** | `ycbcr` | 10.3 | 1,840.2 | 1,850.6 | 20.2 | 1.2 | 49.2 | 51.5 | 131.3 | 122.2 | **36.7x** | **14.10x** | **15.15x** | 774 | `2.1e-06` | 1 |
| **24 MP** | `lab` | 18.7 | 4,963.0 | 4,981.7 | 20.2 | 1.7 | 148.8 | 51.5 | 239.2 | 222.2 | **33.1x** | **20.83x** | **22.42x** | 1,144 | `2.9e-06` | 1 |
| **45 MP** | `rgb` | 11.9 | 2,605.9 | 2,617.8 | 37.0 | 1.4 | 49.6 | 92.8 | 191.2 | 180.7 | **51.4x** | **13.69x** | **14.49x** | 1,036 | `1.0e-05` | 1 |
| **45 MP** | `ycbcr` | 9.8 | 3,397.2 | 3,407.0 | 37.6 | 1.2 | 98.9 | 94.8 | 241.1 | 232.5 | **34.0x** | **14.13x** | **14.65x** | 1,228 | `1.1e-05` | 1 |
| **45 MP** | `lab` | 17.6 | 9,484.0 | 9,501.5 | 37.9 | 1.7 | 280.2 | 96.2 | 431.9 | 416.0 | **33.7x** | **22.00x** | **22.84x** | 1,734 | `4.3e-06` | 1 |

### Escenario de Transferencia Amortizada (6 presets reales en 24 MP, 1 sola subida `H2D`)

| Modo (6 presets sobre 24 MP) | Tiempo total (ms) | Speedup vs. CPU | Retención vs. Todo GPU |
| :--- | :---: | :---: | :---: |
| CPU (NumPy) | 15,930.4 | 1.00x | — |
| **Híbrido (`1 H2D + 6 CPU fit + 6 GPU apply + 6 D2H`)** | **917.0** | **17.37x** | **82.5%** |
| Todo GPU (`1 H2D + 6 GPU fit + 6 GPU apply + 6 D2H`) | 756.9 | **21.05x** | 100.0% |

### Conclusiones de DCS Global (Ley de Amdahl, PCIe y VRAM)

1. **Justificación de la arquitectura híbrida:** gracias al submuestreo previo a la conversión de color, `CPU fit` permanece constante entre **`9.3` y `22.1 ms`** incluso a 45 MP. En resoluciones de fotografía arqueológica estándar (24–45 MP), el enfoque híbrido retiene entre **`91.3%` y `96.4%`** del rendimiento de "Todo GPU", evitando duplicar el solver `QR-SVD` y garantizando idénticas matrices 3×3 en el manifiesto JSON `v1.0`.
2. **Cuello de botella PCIe (Ley de Amdahl):** aunque el cómputo puro en GPU acelera entre **`21.6x` y `51.4x`**, en `RGB` y `YCbCr` de 24–45 MP las transferencias `H2D + D2H` representan entre **`56.9%` y `71.8%`** del tiempo total E2E. En `CIE LAB`, donde la carga aritmética no lineal es mayor, el peso de PCIe cae a **`32.2%`** y el speedup híbrido alcanza **`20.8x` – `22.0x`**.
3. **Control estricto de VRAM por *chunking*:** activar `chunk_rows=1024` a partir de 20 MP reduce el pico de `24 MP LAB` a **`1,144 MB`** (inferior al pico de `12 MP LAB` sin *chunking*, `1,561 MB`) y mantiene `45 MP LAB` en **`1,734 MB`**, habilitando el backend CUDA incluso en GPUs modestas de 4–6 GB.

---

## 4. L-DCS sin Costuras (*Seamless*) y Ortomosaicos *Out-of-Core* (12 MP – 100 MP)

Para paneles con sombras o iluminación irregular se implementó **L-DCS sin costuras** (`src/havi_dcs/core/local_stretch.py`): cada celda de la grilla estima una transformación afín regularizada (`global_blend`, `equalize_mean`, `max_gain`) sobre ventanas solapadas (`window_scale=1.5`) e interpola bilinealmente el campo afín $(M_{ij}, b_{ij})$ por mosaicos 2D (`tile_size=1024`). Para ortomosaicos TIFF pesados se integró lectura/escritura directa en disco vía `tifffile.memmap` (`--out-of-core`).

### A. Perfilado en Google Colab (Tesla T4 vs. CPU Colab, `YCbCr`, `tile_size=1024`)

| Escenario | Modo | Fit (ms) | Apply (ms) | Total (ms) | Speedup CUDA (E2E / Apply) | RAM pico aux (MB) | VRAM pico (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **12 MP** | DCS Global (CPU f32) | 99.4 | 1,848.7 | 1,948.1 | — | 824.0 | — |
| **12 MP** | L-DCS `8×8` (CPU mosaico) | 286.4 | 1,985.2 | 2,271.6 | 1.00x | 92.0 | — |
| **12 MP** | **L-DCS `8×8` (CUDA mosaico)** | 286.4 | **125.1** | **411.5** | **5.52x** (`15.87x`) | **6.8** | 265 |
| **24 MP** | DCS Global (CPU f32) | 93.4 | 2,109.4 | 2,202.9 | — | 1,648.0 | — |
| **24 MP** | L-DCS `8×8` (CPU mosaico) | 175.8 | 2,654.5 | 2,830.3 | 1.00x | 108.4 | — |
| **24 MP** | **L-DCS `8×8` (CUDA mosaico)** | 175.8 | **233.9** | **409.6** | **6.91x** (`11.35x`) | **6.8** | 266 |
| **45 MP** | DCS Global (CPU f32) | 156.7 | 3,594.9 | 3,751.5 | — | 3,084.0 | — |
| **45 MP** | L-DCS `8×8` (CPU mosaico) | 109.2 | 3,780.3 | 3,889.6 | 1.00x | 108.4 | — |
| **45 MP** | **L-DCS `8×8` (CUDA mosaico)** | 109.2 | **455.5** | **564.8** | **6.89x** (`8.30x`) | **6.8** | 265 |
| **100 MP (disco)** | **L-DCS `16×16` (CUDA *out-of-core*)** | 436.1 | **1,645.8** | **2,552.5**\* | **4.39x** (`6.43x`)\*\* | **6.9** | ~265 |

*\*En 100 MP en disco (`10000×10000`, 300 MB), los `470.6 ms` adicionales sobre `fit + apply` corresponden a la creación, sincronización y cierre del archivo `tifffile.memmap` (rendimiento efectivo: **39.2 MP/s**).*  
*\*\*Speedup de 100 MP calculado frente a la ejecución CPU local en Windows (`11,216.4 ms` total, `10,575.8 ms` apply, `99.1 MB` RAM).*

### B. Perfilado CPU local (Windows, sin GPU) e Impacto de la Optimización de Mosaicos

Al sustituir la interpolación explícita de tensores temporales de 12 canales `(1024, 1024, 12)` por aplicación afín vectorizada por tramos contiguos de celda en CPU (`_apply_local_stretch_cpu_to_buffer`), se logró reducir simultáneamente la memoria auxiliar y el tiempo de cómputo en **~3x**:

| Escenario (`YCbCr`, `tile=1024`) | L-DCS CPU inicial (Apply / RAM) | L-DCS CPU optimizado (Fit / Apply / Total / RAM) | Mejora Apply | Reducción RAM vs. DCS Global f32 |
| :--- | :---: | :---: | :---: | :---: |
| **12 MP (`8×8`)** | 3,694.1 ms / 240.4 MB | 107.9 / **1,253.8** / 1,361.7 ms / **92.0 MB** | **2.95x** | **9.0x** (`824.0 → 92.0 MB`) |
| **24 MP (`8×8`)** | 7,175.9 ms / 240.4 MB | 125.9 / **2,484.9** / 2,610.8 ms / **108.4 MB** | **2.89x** | **15.2x** (`1,648.0 → 108.4 MB`) |
| **45 MP (`8×8`)** | 14,622.5 ms / 240.4 MB | 109.9 / **4,658.7** / 4,768.6 ms / **108.4 MB** | **3.14x** | **28.5x** (`3,084.0 → 108.4 MB`) |
| **100 MP disco (`16×16`)** | 32,388.4 ms / 240.9 MB | 415.6 / **10,575.8** / 11,216.4 ms / **99.1 MB** | **3.06x** | $O(1)$ *out-of-core* |

### C. Referencia Micro-Benchmark L-DCS por Bloques Duros (24 MP, `YCbCr`, T4)

| Grilla (tiles) | CPU E2E (ms) | GPU Comp (ms) | GPU E2E con H2D+D2H (ms) | Spd Comp | Spd E2E | Diff u8 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `8×8` (64 tiles) | 3,374.3 | 233.9 | 301.9 | **14.4x** | **11.18x** | 1 |
| `16×16` (256 tiles) | 3,434.0 | 188.9 | 258.6 | **18.2x** | **13.28x** | 1 |

### Hallazgo Clave de Memoria ($O(1)$)

Mientras el procesamiento global en `float32` escala linealmente en memoria auxiliar (`824 MB` a 12 MP → `1,648 MB` a 24 MP → `3,084 MB` a 45 MP), el motor por mosaicos de L-DCS mantiene un consumo **estrictamente constante ($O(1)$)**: **`~92–108 MB`** en CPU y **`~6.8–6.9 MB` de RAM + `~265 MB` de VRAM** en CUDA, independientemente de si se procesa una fotografía de 12 MP o un ortomosaico de 100 MP directamente sobre disco.

---

## 5. Reproducción de Benchmarks y Trabajo Futuro en Hardware

```bash
# 1. Validar suite completa (incluye 15 tests de paridad CUDA cuando PyTorch/CUDA está presente)
pytest -v

# 2. Perfilador de memoria RAM/VRAM y tiempos de L-DCS (12 MP a 100 MP out-of-core)
python benchmarks/bench_ldcs_memory.py

# 3. Benchmark DCS Global CPU vs. CUDA (entorno con GPU NVIDIA)
python benchmarks/bench_cuda_colab.py