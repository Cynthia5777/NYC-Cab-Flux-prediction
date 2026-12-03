# NYC Cab Flux Prediction

IEOR 4525 project: forecast next-hour pickups (`log1p`) for each of the 263 NYC taxi zones,
then (optionally) use the forecasts to reposition vehicles with a linear program.

* `scripts/` – data download and preparation (see `data/README.md`)
* `data/processed/` – hourly zone panels for yellow, green, FHV and high-volume FHV (Uber/Lyft) trips,
  2023–2024, plus weather, holiday calendar, zone metadata and zone adjacency
