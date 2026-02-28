#!/usr/bin/env python3
import csv

with open('livecam_details.csv', 'r', encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    locations = sorted(set(row['Location'].strip() for row in reader if row.get('Location', '').strip()))

print(f"# Total: {len(locations)} unique locations")
print("KNOWN_LOCATIONS: Set[str] = {")
for loc in locations:
    print(f"    {repr(loc)},")
print("}")
