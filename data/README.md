
# F1 Historical Dataset

## Data Source

Data provided by the Jolpica-F1 project.

- Repository: https://github.com/jolpica/jolpica-f1
- API: https://api.jolpi.ca/ergast/f1
- Terms: https://github.com/jolpica/jolpica-f1/blob/main/TERMS.md

## Dataset Overview

- Seasons: 2018–2026
- Records: 3,964
- Columns: 21
- Races: 196
- Drivers: 46
- Constructors: 18
- Circuits: 33
- Latest race date: 2026-12-06

## Data Processing

The original API responses were transformed through
a custom Python ETL pipeline involving:

- JSON extraction and flattening
- Race and qualifying data integration
- Qualifying time conversion
- Data quality validation
- Duplicate record validation

## Data License

Source data is provided by the Jolpica-F1 project.

Terms of use:
https://github.com/jolpica/jolpica-f1/blob/main/TERMS.md

Redistribution permissions for this project's
professional portfolio use are pending confirmation.

The processed dataset is currently maintained
locally and is not distributed through this repository.

This project is intended for educational,
research, and portfolio demonstration purposes.

## Reproducibility

The processed dataset is maintained as a fixed
snapshot to support reproducible testing and
container builds.

Dataset metadata and SHA-256 checksums are
documented in data_manifest.json.

## Disclaimer

This is an unofficial project and is not affiliated
with Formula 1, FIA, or Jolpica-F1.
