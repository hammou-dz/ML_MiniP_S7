# Spatial group decision

## Evidence
- 30 sensor IDs, 5 field zones, one observation per timestamp.
- Each sensor ID appears in **5-5 different zones** (see sensor_zone_cross_tab.csv):
  a sensor ID is **not** attached to one zone.
- Coordinates of a single sensor vary by up to 2.40° latitude and 1.80° longitude
  (median std = 0.690°): a sensor ID does **not** map to a stable physical location.
- Zones overlap geographically: every zone spans almost the full lat/lon box
  (lat 10.80-13.20, lon 78.50-80.30).
- Class distribution vs zone: chi² p = 0.492; vs sensor: chi² p = 0.673.

## Decision
- `sensor_node_id` and `field_zone` are **labels, not reliable independent physical groups**.
- GroupKFold by sensor_node_id and by field_zone is still **run as requested by the workflow (Step 11.1)**
  but interpreted only as "unseen ID / unseen zone label" validation, **not** as true generalization to
  new physical locations. This limitation is stated in the report.
- Rounded coordinates are not used to build groups (they vary randomly within a sensor).
