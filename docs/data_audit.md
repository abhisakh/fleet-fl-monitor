# C-MAPSS data audit (numbers only)

## FD001
- Train: 100 engines, 20631 rows; cycles per engine: min 128, median 199, max 362
- Test: 100 engines, 13096 rows; observed cycles per engine: min 31, median 133.5, max 303
- Test RUL values: min 7, median 86, max 145
- Test full life (observed + RUL): min 141, median 199, max 341
- Distinct operating conditions: train 1, test 1
- Constant columns in train: setting_3, sensor_1, sensor_5, sensor_10, sensor_16, sensor_18, sensor_19
- Duplicate (unit, cycle) rows: 0

Train condition combinations (setting_1, setting_2, setting_3): rows
  - (0.0, 0.0, 100.0): 20631

## FD002
- Train: 260 engines, 53759 rows; cycles per engine: min 128, median 199, max 378
- Test: 259 engines, 33991 rows; observed cycles per engine: min 21, median 132, max 367
- Test RUL values: min 6, median 80, max 194
- Test full life (observed + RUL): min 126, median 204, max 378
- Distinct operating conditions: train 6, test 6
- Constant columns in train: none
- Duplicate (unit, cycle) rows: 0

Train condition combinations (setting_1, setting_2, setting_3): rows
  - (0.0, 0.0, 100.0): 8044
  - (10.0, 0.25, 100.0): 8096
  - (20.0, 0.7, 100.0): 8122
  - (25.0, 0.62, 60.0): 8002
  - (35.0, 0.84, 100.0): 8037
  - (42.0, 0.84, 100.0): 13458

## FD003
- Train: 100 engines, 24720 rows; cycles per engine: min 145, median 220.5, max 525
- Test: 100 engines, 16596 rows; observed cycles per engine: min 38, median 148, max 475
- Test RUL values: min 6, median 77.5, max 145
- Test full life (observed + RUL): min 137, median 222.5, max 484
- Distinct operating conditions: train 1, test 1
- Constant columns in train: setting_3, sensor_1, sensor_5, sensor_16, sensor_18, sensor_19
- Duplicate (unit, cycle) rows: 0

Train condition combinations (setting_1, setting_2, setting_3): rows
  - (0.0, 0.0, 100.0): 24720

## FD004
- Train: 249 engines, 61249 rows; cycles per engine: min 128, median 234, max 543
- Test: 248 engines, 41214 rows; observed cycles per engine: min 19, median 153.5, max 486
- Test RUL values: min 6, median 88, max 195
- Test full life (observed + RUL): min 126, median 235, max 554
- Distinct operating conditions: train 6, test 6
- Constant columns in train: none
- Duplicate (unit, cycle) rows: 0

Train condition combinations (setting_1, setting_2, setting_3): rows
  - (0.0, 0.0, 100.0): 9238
  - (10.0, 0.25, 100.0): 9224
  - (20.0, 0.7, 100.0): 9091
  - (25.0, 0.62, 60.0): 9139
  - (35.0, 0.84, 100.0): 9162
  - (42.0, 0.84, 100.0): 15395

