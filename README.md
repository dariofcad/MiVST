# MiVST

Plugins de audio para macOS hechos con JUCE 9 (VST3 y AU).

## Analog Delay

Delay con carácter analógico (cinta / bucket-brigade):

- **Tiempo** (10–1500 ms) con interpolación Catmull-Rom para modulación sin artefactos.
- **Realimentación** con filtro paso alto (65 Hz), paso bajo de tono (800 Hz–16 kHz) y un ligero *head bump* (~105 Hz), de modo que cada repetición se oscurece gradualmente como en una cinta.
- **Calor**: saturación suave asimétrica en la entrada y compresión suave dentro del bucle de realimentación.
- **Wow / Flutter**: LFOs slow (~0,43 Hz) y rápido (~6,7 Hz) más deriva lenta aleatoria de velocidad.
- **Ruido cinta**: ruido filtrado de nivel muy bajo dentro del bucle.
- **Ping-Pong estéreo**: realimentación cruzada entre canales.
- **Mezcla** equal-power y **Salida** en dB.

## MiniEQ

Procesador multipropósito de 5 bandas con compresión por banda (proyecto original).

## Compilar

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
```

Los `.vst3` y `.component` se generan en `build/AnalogDelay_artefacts/Release/` y `build/MiniEQ_artefacts/Release/`.
El workflow de GitHub Actions compila ambos y publica los zips en cada release.
