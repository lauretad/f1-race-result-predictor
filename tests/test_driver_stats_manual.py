
from src.driver_stats import get_driver_names, get_driver_stats


drivers = get_driver_names()

print("\nAVAILABLE DRIVERS:")
print(f"Total drivers: {len(drivers)}")
print(drivers)

driver = "Max Verstappen"

stats = get_driver_stats(driver)

print(f"\nHISTORICAL STATISTICS: {driver}")

for feature, value in stats.items():
    print(f"{feature}: {value:.4f}")
