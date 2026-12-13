Fold 1: 177 test rows from 1044 to 1299 with median force under 300; 7240 rows outside 1000 to 1349.

| Median per recording | Odd rows | Other test rows | Training rows |
|---|--:|--:|--:|
| Length, steps | 180 | 43 | 43 |
| Steps in contact | 31 | 36 | 36 |
| Step-to-step change in contact, front accelerometer | 4951 | 1547 | 1490 |
| Step-to-step change in contact, rear accelerometer | 771 | 533 | 482 |
| Step-to-step change in contact, gyroscope | 347 | 211 | 191 |
| Step-to-step change in contact, magnetometer | 3 | 2 | 2 |

0.56% of training recordings have a front accelerometer at least as rough as the odd rows' median.

| Input, 5 saved models | Odd rows single / vote % | 604 other rows single / vote % |
|---|--:|--:|
| As recorded | 26.3 / 33.9 | 72.9 / 74.7 |
| Cropped to contact, 10 steps each side | 35.5 / 44.6 | 72.9 / 74.7 |
| Cropped, 30 steps each side | 26.0 / 34.5 | 72.9 / 74.7 |
| Accelerometers averaged over 5 steps | 25.3 / 29.9 | 72.9 / 76.8 |
| Cropped and averaged | 38.5 / 42.9 | 72.9 / 76.8 |
| Force channel set to the training median | 6.3 / 6.2 | 46.3 / 51.7 |

The 120 rows after the odd rows, as recorded: 76.0 / 80.8.
