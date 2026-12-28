# MLX-Abhaengigkeit

MLX 0.34.0 wurde wiederhergestellt, weil der vorherige Quellordner entfernt war.
Verwendeter Commit: 488232059ffcc71314262d5f87c24e1db30f3618.

Der Ordner mlx/ enthaelt unveraenderten Drittanbieter-Code und ist nicht zur Bearbeitung des Phenex-Modells gedacht.
Er ist lokal vom Git-Tracking ausgenommen. Nach einem frischen Checkout so wiederherstellen:

```bash
git clone https://github.com/ml-explore/mlx.git External/mlx
git -C External/mlx checkout 488232059ffcc71314262d5f87c24e1db30f3618
```

Danach CMake aus dem PhenexAi-Hauptordner konfigurieren.
