# Weather inputs used in the unified study

The exact pre-feature input is [weather_hourly_borough.csv](../../../data/processed/weather_hourly_borough.csv): 105,264 rows, six representative borough/EWR points, 2023–2024.

- Source: [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api).
- Acquisition code: [fetch_weather_borough.py](../../../scripts/fetch_weather_borough.py).
- Exact snapshot/hash: [weather_provenance.json](weather_provenance.json).
- Variables include temperature, precipitation, snowfall, wind, humidity and WMO weather code.
- The CSV is the team script’s saved API-derived table, not the untouched JSON API response. It is historical reanalysis/model data, not direct station observations.
- Timestamps are already America/New_York local labels. All forecast weather features use prior hours; temperature, precipitation and weather_type remain separate inputs.

The former standalone NOAA/Central Park implementation is superseded and is not used for any unified result. The current notebook and report use only the root `nyc_flux` weather definitions.
