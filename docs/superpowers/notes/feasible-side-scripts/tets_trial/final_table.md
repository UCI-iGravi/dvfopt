All 14 crops (129,501 cells): sums over the crops; an arm is listed when it ran on all of them

| Arm | enforces | conditions a cell | cells failing the 6-tet test | cells failing any of the ten (central alone) | voxels the usual check flags | whole-cell test: folded at a corner + only inside | L2 against arm 6: median (min to max) | Newton steps against arm 6: median (max) | wall against arm 6: median (max) |
|---|---|---|---|---|---|---|---|---|---|
| in | the input | - | 13,900 | 12,403 (7,216) | 3,848 | 11,803 + 63 | - | - | - |
| 6 | the six tetrahedra (today) | 6 | 0 | 8,040 (3,966) | 597 | 5,262 + 474 | - | - | - |
| 14 | six + 8 corner tetrahedra | 14 | 0 | 3,555 (3,555) | 0 | 0 + 963 | 1.099 (0.997 to 1.379) | 0.95 (1.15) | 1.48 (2.50) |
| 16 | six + the ten (8 corner + 2 central) | 16 | 0 | 0 (0) | 0 | 0 + 814 | 1.126 (1.023 to 1.450) | 0.93 (1.12) | 1.64 (2.34) |
| 32 | six + 8 corner + 18 more tetrahedra | 32 | 0 | 3,019 (3,019) | 0 | 0 + 1 | 1.151 (1.041 to 1.473) | 0.97 (1.41) | 2.52 (4.65) |
| c33 | whole cell + six | 33 | 0 | 3,299 (3,299) | 0 | 0 + 0 | 1.114 (1.007 to 1.409) | 0.93 (1.13) | not read (NumPy path) |

The six lighter crops (32,165 cells)

| Arm | enforces | conditions a cell | cells failing the 6-tet test | cells failing any of the ten (central alone) | voxels the usual check flags | whole-cell test: folded at a corner + only inside | L2 against arm 6: median (min to max) | Newton steps against arm 6: median (max) | wall against arm 6: median (max) |
|---|---|---|---|---|---|---|---|---|---|
| in | the input | - | 2,344 | 1,448 (887) | 395 | 1,170 + 13 | - | - | - |
| 6 | the six tetrahedra (today) | 6 | 0 | 1,112 (608) | 78 | 628 + 51 | - | - | - |
| 14 | six + 8 corner tetrahedra | 14 | 0 | 537 (537) | 0 | 0 + 96 | 1.078 (0.997 to 1.159) | 0.98 (1.15) | 1.32 (1.95) |
| 16 | six + the ten (8 corner + 2 central) | 16 | 0 | 0 (0) | 0 | 0 + 77 | 1.096 (1.023 to 1.191) | 0.95 (1.06) | 1.59 (2.14) |
| 32 | six + 8 corner + 18 more tetrahedra | 32 | 0 | 456 (456) | 0 | 0 + 0 | 1.142 (1.041 to 1.210) | 1.06 (1.41) | 2.01 (3.85) |
| c27 | whole cell (27 coefficients) | 27 | 698 | 545 (545) | 0 | 0 + 0 | 1.086 (0.978 to 1.156) | 0.94 (1.13) | not read (NumPy path) |
| c33 | whole cell + six | 33 | 0 | 483 (483) | 0 | 0 + 0 | 1.096 (1.007 to 1.184) | 0.95 (1.13) | not read (NumPy path) |
| c35 | whole cell + six + central pair | 35 | 0 | 0 (0) | 0 | 0 + 0 | 1.112 (1.030 to 1.202) | 0.95 (1.03) | not read (NumPy path) |
| c64 | all 64 edge determinants | 64 | 0 | 440 (440) | 0 | 0 + 0 | 1.175 (1.069 to 1.233) | 0.92 (1.38) | not read (NumPy path) |

The six lighter crops and moderate (44,332 cells)

| Arm | enforces | conditions a cell | cells failing the 6-tet test | cells failing any of the ten (central alone) | voxels the usual check flags | whole-cell test: folded at a corner + only inside | L2 against arm 6: median (min to max) | Newton steps against arm 6: median (max) | wall against arm 6: median (max) |
|---|---|---|---|---|---|---|---|---|---|
| in | the input | - | 3,561 | 2,666 (1,541) | 771 | 2,348 + 15 | - | - | - |
| 6 | the six tetrahedra (today) | 6 | 0 | 2,036 (962) | 146 | 1,325 + 91 | - | - | - |
| 14 | six + 8 corner tetrahedra | 14 | 0 | 831 (831) | 0 | 0 + 208 | 1.077 (0.997 to 1.159) | 1.00 (1.15) | 1.37 (1.95) |
| 16 | six + the ten (8 corner + 2 central) | 16 | 0 | 0 (0) | 0 | 0 + 167 | 1.090 (1.023 to 1.191) | 0.97 (1.06) | 1.34 (2.14) |
| 32 | six + 8 corner + 18 more tetrahedra | 32 | 0 | 674 (674) | 0 | 0 + 0 | 1.130 (1.041 to 1.210) | 0.97 (1.41) | 2.20 (3.85) |
| c33 | whole cell + six | 33 | 0 | 732 (732) | 0 | 0 + 0 | 1.089 (1.007 to 1.184) | 0.93 (1.13) | not read (NumPy path) |
| c35 | whole cell + six + central pair | 35 | 0 | 0 (0) | 0 | 0 + 0 | 1.098 (1.030 to 1.202) | 0.95 (1.03) | not read (NumPy path) |

L2 to the input, every arm (ratio to arm 6 in brackets)

| Crop | 6 | 14 | 16 | 32 | c27 | c33 | c35 | c64 |
|---|---|---|---|---|---|---|---|---|
| slice090 | 6.645 | 7.029 (1.058) | 7.108 (1.070) | 7.507 (1.130) | 7.068 (1.064) | 7.145 (1.075) | 7.217 (1.086) | 7.831 (1.179) |
| slice200 | 4.913 | 4.897 (0.997) | 5.098 (1.038) | 5.142 (1.047) | 4.804 (0.978) | 4.945 (1.007) | 5.136 (1.046) | 5.254 (1.069) |
| slice350 | 10.178 | 10.282 (1.010) | 10.416 (1.023) | 10.595 (1.041) | 10.295 (1.011) | 10.383 (1.020) | 10.480 (1.030) | 11.017 (1.082) |
| sub20 | 16.137 | 18.706 (1.159) | 19.220 (1.191) | 19.518 (1.210) | 18.649 (1.156) | 19.106 (1.184) | 19.395 (1.202) | 19.894 (1.233) |
| sliver | 12.119 | 13.728 (1.133) | 14.157 (1.168) | 14.003 (1.155) | 13.693 (1.130) | 13.845 (1.142) | 14.241 (1.175) | 14.306 (1.180) |
| twist | 18.702 | 20.526 (1.098) | 20.972 (1.121) | 21.582 (1.154) | 20.730 (1.108) | 20.882 (1.117) | 21.279 (1.138) | 21.912 (1.172) |
| moderate | 40.944 | 44.103 (1.077) | 44.610 (1.090) | 45.481 (1.111) | - | 44.586 (1.089) | 44.977 (1.098) | - |
| cluster | 46.821 | 55.539 (1.186) | 56.962 (1.217) | 57.916 (1.237) | - | 56.563 (1.208) | - | - |
| B0304_moderate | 23.442 | 32.320 (1.379) | 33.981 (1.450) | 34.527 (1.473) | - | 33.034 (1.409) | - | - |
| B0032_moderate | 29.865 | 38.756 (1.298) | 39.710 (1.330) | 40.686 (1.362) | - | 39.576 (1.325) | - | - |
| B0049_moderate | 21.789 | 23.705 (1.088) | 24.702 (1.134) | 25.010 (1.148) | - | 24.229 (1.112) | - | - |
| B0053_moderate | 32.783 | 36.075 (1.100) | 36.498 (1.113) | 37.078 (1.131) | - | 36.417 (1.111) | - | - |
| B0200_moderate | 30.478 | 33.133 (1.087) | 33.922 (1.113) | 34.785 (1.141) | - | 33.705 (1.106) | - | - |
| B0213_moderate | 25.432 | 28.483 (1.120) | 28.732 (1.130) | 29.543 (1.162) | - | 28.875 (1.135) | - | - |
