from src.ingest import flatten_races


def test_flatten_races_extracts_driver_and_race_fields():
    sample = [
        {
            "season": "2024",
            "round": "1",
            "raceName": "Bahrain Grand Prix",
            "date": "2024-03-02",
            "Circuit": {
                "circuitId": "bahrain",
                "circuitName": "Bahrain International Circuit",
                "Location": {"country": "Bahrain"},
            },
            "Results": [
                {
                    "position": "1",
                    "grid": "1",
                    "points": "25",
                    "status": "Finished",
                    "laps": "57",
                    "Driver": {
                        "driverId": "verstappen",
                        "givenName": "Max",
                        "familyName": "Verstappen",
                    },
                    "Constructor": {"constructorId": "red_bull", "name": "Red Bull"},
                }
            ],
        }
    ]

    rows = flatten_races(sample, 2024, "Results")

    assert len(rows) == 1
    assert rows[0]["driver_name"] == "Max Verstappen"
    assert rows[0]["race_name"] == "Bahrain Grand Prix"
    assert rows[0]["position"] == "1"
