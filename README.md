# havi-dcs — Realce de color por decorrelación para Proyecto HAVI

Herramienta de código abierto en Python para el estiramiento por decorrelación (*decorrelation stretch*), diseñada como alternativa reproducible, numéricamente estable y auditable a DStretch para imágenes arqueológicas de baja visibilidad (geoglifos, arte rupestre y cerámica de Arica).

Desarrollada en el marco de la Práctica Profesional II (`EL5115`) en **ShapeVision Lab (DCC – FCFM, Universidad de Chile)** en colaboración con el equipo de arqueología del proyecto HAVI.

## Alcance técnico
- **Núcleo estable en Python:** Espacios de color `RGB`, `LAB` y `YCbCr`, sobre covarianza o correlación, con descomposición `SVD`/`QR`, selección de zona, escala y muestreo de píxeles.
- **Reproducibilidad:** Manifiesto `.json` automático junto a cada salida (parámetros, matriz 3×3 y versión de código) y presets reutilizables.
- **CLI y usabilidad:** Procesamiento por lotes (`RAW` y `TIFF 16-bit`) y generación de grillas comparativas (*contact sheets*) para evaluación visual con arqueólogas.
- **Escalamiento local:** Realce local por ventanas solapadas con mezcla suave (L-DCS) y procesamiento por mosaicos para ortomosaicos.
- **Uso en terreno:** Exportación de tablas de color 3D (`.cube`) y visor web offline minimalista en WebGL2.

## Instalación para desarrollo
```bash
pip install -e ".[dev]"
pytest