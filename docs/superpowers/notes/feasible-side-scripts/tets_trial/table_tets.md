Folded cells by test, input and each arm (cells of the 6-tet test below 0.01 | cells with a corner Jacobian <= 0 | voxels the usual check flags | whole-cell test: folded = at a corner + only inside, undecided in brackets)

| Artefact | cells | input | arm 6 | arm 14 | arm 32 |
|---|---|---|---|---|---|
| slice090 | 324 | 61 / 63 / 20 / 63 + 0 | 0 / 34 / 5 / 34 + 0 | 0 / 0 / 0 / 0 + 6 | 0 / 0 / 0 / 0 + 0 |
| slice200 | 324 | 30 / 31 / 12 / 31 + 0 | 0 / 11 / 2 / 11 + 2 | 0 / 0 / 0 / 0 + 3 | 0 / 0 / 0 / 0 + 0 |
| slice350 | 324 | 70 / 71 / 22 / 71 + 0 | 0 / 28 / 4 / 28 + 3 | 0 / 0 / 0 / 0 + 7 | 0 / 0 / 0 / 0 + 0 |
| sub20 | 6,859 | 686 / 429 / 138 / 429 + 6 | 0 / 264 / 32 / 264 + 16 | 0 / 0 / 0 / 0 + 37 | 0 / 0 / 0 / 0 + 0 |
| sliver | 12,167 | 1094 / 239 / 51 / 239 + 7 | 0 / 162 / 14 / 162 + 4 | 0 / 0 / 0 / 0 + 6 | 0 / 0 / 0 / 0 + 0 |
| twist | 12,167 | 403 / 337 / 152 / 337 + 0 | 0 / 129 / 21 / 129 + 26 | 0 / 0 / 0 / 0 + 37 | 0 / 0 / 0 / 0 + 0 |
| moderate | 12,167 | 1217 / 1178 / 376 / 1178 + 2 | 0 / 697 / 68 / 697 + 40 | 0 / 0 / 0 / 0 + 112 | 0 / 0 / 0 / 0 + 0 |
| cluster | 12,167 | 3038 / 2507 / 1076 / 2507 + 11 | 0 / 1265 / 166 / 1265 + 81 | 0 / 0 / 0 / 0 + 212 | 0 / 0 / 0 / 0 + 0 |
| B0304_moderate | 12,167 | 1217 / 1115 / 462 / 1115 + 9 | 0 / 347 / 68 / 347 + 42 | 0 / 0 / 0 / 0 + 105 | 0 / 0 / 0 / 0 + 1 |
| B0032_moderate | 12,167 | 1217 / 1263 / 352 / 1263 + 5 | 0 / 828 / 110 / 828 + 35 | 0 / 0 / 0 / 0 + 161 | 0 / 0 / 0 / 0 + 0 |
| B0049_moderate | 12,167 | 1217 / 1182 / 268 / 1182 + 10 | 0 / 310 / 26 / 310 + 60 | 0 / 0 / 0 / 0 + 75 | 0 / 0 / 0 / 0 + 0 |
| B0053_moderate | 12,167 | 1217 / 1150 / 258 / 1150 + 5 | 0 / 263 / 21 / 263 + 79 | 0 / 0 / 0 / 0 + 69 | 0 / 0 / 0 / 0 + 0 |
| B0200_moderate | 12,167 | 1216 / 1154 / 320 / 1154 + 4 | 0 / 420 / 26 / 420 + 52 | 0 / 0 / 0 / 0 + 78 | 0 / 0 / 0 / 0 + 0 |
| B0213_moderate | 12,167 | 1217 / 1084 / 341 / 1084 + 4 | 0 / 504 / 34 / 504 + 34 | 0 / 0 / 0 / 0 + 55 | 0 / 0 / 0 / 0 + 0 |
| **all 14** | 129,501 | 13900 / 11803 / 3848 / 11803 + 63 | 0 / 5262 / 597 / 5262 + 474 | 0 / 0 / 0 / 0 + 963 | 0 / 0 / 0 / 0 + 1 |

Cells with one of the 27 coefficients <= 0 (not proven at once), all artefacts: in: 11,894, 6: 6,281, 14: 1,695, 32: 62

Distance and work (L2 to the input; moved = voxels moved by more than 0.5 px; steps = Newton steps; wall in seconds; ratios to the first arm)

| Artefact | arm 6: L2 / moved / steps / wall | arm 14: L2 / moved / steps / wall | arm 32: L2 / moved / steps / wall | 14: L2, steps, wall ratio | 32: L2, steps, wall ratio |
|---|---|---|---|---|---|
| slice090 | 6.64 / 3.80 % / 29 / 0.9 | 7.03 / 4.60 % / 28 / 0.9 | 7.51 / 5.20 % / 41 / 1.3 | 1.058, 0.97, 1.03 | 1.130, 1.41, 1.53 |
| slice200 | 4.91 / 2.00 % / 38 / 0.6 | 4.90 / 3.00 % / 32 / 0.8 | 5.14 / 3.80 % / 36 / 0.8 | 0.997, 0.84, 1.26 | 1.047, 0.95, 1.24 |
| slice350 | 10.18 / 5.00 % / 37 / 0.6 | 10.28 / 6.20 % / 40 / 0.8 | 10.60 / 7.40 % / 43 / 1.2 | 1.010, 1.08, 1.22 | 1.041, 1.16, 1.81 |
| sub20 | 16.14 / 1.90 % / 39 / 1.8 | 18.71 / 2.31 % / 45 / 3.2 | 19.52 / 2.46 % / 45 / 5.7 | 1.159, 1.15, 1.81 | 1.210, 1.15, 3.25 |
| sliver | 12.12 / 0.37 % / 32 / 1.7 | 13.73 / 0.46 % / 32 / 3.3 | 14.00 / 0.50 % / 31 / 6.6 | 1.133, 1.00, 1.95 | 1.155, 0.97, 3.85 |
| twist | 18.70 / 0.90 % / 75 / 4.7 | 20.53 / 0.99 % / 70 / 6.4 | 21.58 / 1.14 % / 65 / 10.4 | 1.098, 0.93, 1.37 | 1.154, 0.87, 2.20 |
| moderate | 40.94 / 3.77 % / 56 / 6.4 | 44.10 / 4.25 % / 56 / 10.3 | 45.48 / 4.48 % / 54 / 17.1 | 1.077, 1.00, 1.62 | 1.111, 0.96, 2.69 |
| cluster | 46.82 / 7.17 % / 81 / 22.6 | 55.54 / 8.88 % / 65 / 24.3 | 57.92 / 9.35 % / 67 / 55.7 | 1.186, 0.80, 1.07 | 1.237, 0.83, 2.46 |
| B0304_moderate | 23.44 / 1.89 % / 68 / 11.2 | 32.32 / 2.27 % / 73 / 28.1 | 34.53 / 2.80 % / 85 / 52.3 | 1.379, 1.07, 2.50 | 1.473, 1.25, 4.65 |
| B0032_moderate | 29.87 / 2.67 % / 63 / 7.0 | 38.76 / 3.77 % / 59 / 11.3 | 40.69 / 4.21 % / 51 / 15.6 | 1.298, 0.94, 1.61 | 1.362, 0.81, 2.23 |
| B0049_moderate | 21.79 / 1.94 % / 44 / 3.3 | 23.71 / 2.20 % / 41 / 4.9 | 25.01 / 2.60 % / 41 / 9.5 | 1.088, 0.93, 1.48 | 1.148, 0.93, 2.85 |
| B0053_moderate | 32.78 / 2.74 % / 49 / 3.1 | 36.08 / 2.86 % / 51 / 4.7 | 37.08 / 2.97 % / 49 / 7.9 | 1.100, 1.04, 1.50 | 1.131, 1.00, 2.52 |
| B0200_moderate | 30.48 / 3.13 % / 70 / 7.8 | 33.13 / 3.40 % / 59 / 10.1 | 34.78 / 3.62 % / 69 / 19.7 | 1.087, 0.84, 1.29 | 1.141, 0.99, 2.52 |
| B0213_moderate | 25.43 / 2.52 % / 60 / 5.4 | 28.48 / 2.90 % / 51 / 8.0 | 29.54 / 3.01 % / 49 / 14.9 | 1.120, 0.85, 1.47 | 1.162, 0.82, 2.74 |

arm 14 against arm 6 over 14 artefacts: L2 ratio median 1.099 (min 0.997, max 1.379); step ratio median 0.95 (max 1.15); wall ratio median 1.48 (max 2.50)
arm 32 against arm 6 over 14 artefacts: L2 ratio median 1.151 (min 1.041, max 1.473); step ratio median 0.97 (max 1.41); wall ratio median 2.52 (max 4.65)

Checks on every output (own count of each tetrahedron set: cells with a tetrahedron below 0.01, and the smallest volume)

| Artefact | arm 6: t6 / t14 / t32 below 0.01; min of its own set; exits | arm 14: t6 / t14 / t32 below 0.01; min of its own set; exits | arm 32: t6 / t14 / t32 below 0.01; min of its own set; exits |
|---|---|---|---|
| slice090 | 0 / 61 / 85; +0.01012; retired,retired,retired,retired | 0 / 0 / 56; +0.01012; retired,retired,retired,retired | 0 / 0 / 0; +0.01011; retired,retired,retired,retired |
| slice200 | 0 / 23 / 30; +0.01013; retired,retired,retired,retired | 0 / 0 / 22; +0.01011; retired,retired,retired,retired | 0 / 0 / 0; +0.01011; retired,retired,retired,retired |
| slice350 | 0 / 50 / 79; +0.01012; retired,retired,retired,retired | 0 / 0 / 59; +0.01012; retired,retired,retired,retired | 0 / 0 / 0; +0.01012; retired,retired,retired,retired |
| sub20 | 0 / 456 / 626; +0.01011; retired,retired,retired,retired | 0 / 0 / 399; +0.01010; retired,retired,retired,retired | 0 / 0 / 0; +0.01011; retired,retired,retired,retired |
| sliver | 0 / 488 / 680; +0.01012; retired,retired,retired,retired | 0 / 0 / 240; +0.01011; retired,retired,retired,retired | 0 / 0 / 0; +0.01011; retired,retired,retired,retired |
| twist | 0 / 338 / 455; +0.01011; retired,retired,retired,retired | 0 / 0 / 290; +0.01010; retired,retired,retired,retired | 0 / 0 / 0; +0.01010; retired,retired,retired,retired |
| moderate | 0 / 1198 / 1555; +0.01011; retired,retired,retired,retired | 0 / 0 / 1109; +0.01010; retired,retired,retired,retired | 0 / 0 / 0; +0.01010; retired,retired,retired,retired |
| cluster | 0 / 2617 / 3518; +0.01010; retired,retired,retired,retired | 0 / 0 / 2730; +0.01010; retired,retired,retired,retired | 0 / 0 / 0; +0.01010; retired,retired,retired,nothing moves |
| B0304_moderate | 0 / 714 / 1042; +0.01011; retired,retired,retired,retired | 0 / 0 / 767; +0.01010; retired,retired,retired,retired | 0 / 0 / 0; +0.01010; cap,retired,retired,retired |
| B0032_moderate | 0 / 1114 / 1499; +0.01010; retired,retired,retired,retired | 0 / 0 / 1225; +0.01010; retired,retired,retired,retired | 0 / 0 / 0; +0.01010; retired,retired,retired,retired |
| B0049_moderate | 0 / 847 / 1146; +0.01010; retired,retired,retired,retired | 0 / 0 / 711; +0.01010; retired,retired,retired,retired | 0 / 0 / 0; +0.01011; retired,retired,retired,retired |
| B0053_moderate | 0 / 883 / 1179; +0.01010; retired,retired,retired,retired | 0 / 0 / 799; +0.01010; retired,retired,retired,nothing moves | 0 / 0 / 0; +0.01010; retired,retired,retired,retired |
| B0200_moderate | 0 / 948 / 1312; +0.01011; retired,retired,retired,retired | 0 / 0 / 924; +0.01011; retired,retired,retired,retired | 0 / 0 / 0; +0.01011; retired,retired,retired,retired |
| B0213_moderate | 0 / 959 / 1282; +0.01010; retired,retired,retired,retired | 0 / 0 / 952; +0.01011; retired,retired,retired,retired | 0 / 0 / 0; +0.01011; retired,retired,retired,retired |
