# RVL-CDIP Subset & OCR Data Profile

- **Generated at (UTC)**: `2026-12-07T22:49:02.495814+00:00`
- **Source dataset**: `chainyo/rvl-cdip`
- **Documents profiled**: `4,000` (`train`: `3,200`, `test`: `800`)
- **Classes**: `16`
- **Near-empty threshold**: `< 20` characters

## 1. Documents per Class and Split

| Class | Train | Test | Total |
|---|---:|---:|---:|
| `advertisement` | 200 | 50 | 250 |
| `budget` | 200 | 50 | 250 |
| `email` | 200 | 50 | 250 |
| `file_folder` | 200 | 50 | 250 |
| `form` | 200 | 50 | 250 |
| `handwritten` | 200 | 50 | 250 |
| `invoice` | 200 | 50 | 250 |
| `letter` | 200 | 50 | 250 |
| `memo` | 200 | 50 | 250 |
| `news_article` | 200 | 50 | 250 |
| `presentation` | 200 | 50 | 250 |
| `questionnaire` | 200 | 50 | 250 |
| `resume` | 200 | 50 | 250 |
| `scientific_publication` | 200 | 50 | 250 |
| `scientific_report` | 200 | 50 | 250 |
| `specification` | 200 | 50 | 250 |
| **Total** | **3,200** | **800** | **4,000** |

## 2. OCR Extraction Timing

| Metric | Value |
|---|---:|
| Total per-page OCR CPU time | 1,730.63 s (28.84 min) |
| Mean per page | 0.433 s |
| Median per page | 0.364 s |
| P95 per page | 0.972 s |
| Max per page | 2.243 s |

## 3. Character Count Distribution, Near-Empty Rate & Mean OCR Confidence

| Class | Docs | Min | P25 | Median | P75 | P95 | Max | Mean Chars | Near-Empty (<20) | Near-Empty % | Mean Conf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `advertisement` | 250 | 0 | 26 | 110 | 333 | 1,224 | 4,763 | 290.4 | 57 | 22.80% | 57.25 |
| `budget` | 250 | 0 | 324 | 580 | 868 | 1,435 | 2,663 | 636.8 | 8 | 3.20% | 55.15 |
| `email` | 250 | 0 | 253 | 415 | 876 | 2,168 | 4,100 | 695.4 | 1 | 0.40% | 77.98 |
| `file_folder` | 250 | 0 | 7 | 19 | 45 | 85 | 405 | 32.2 | 127 | 50.80% | 56.12 |
| `form` | 250 | 9 | 406 | 752 | 1,187 | 1,815 | 2,972 | 837.7 | 5 | 2.00% | 62.34 |
| `handwritten` | 250 | 0 | 76 | 200 | 406 | 964 | 1,859 | 302.7 | 36 | 14.40% | 37.70 |
| `invoice` | 250 | 0 | 319 | 561 | 750 | 1,269 | 1,824 | 575.2 | 5 | 2.00% | 54.60 |
| `letter` | 250 | 0 | 666 | 1,050 | 1,496 | 2,305 | 3,658 | 1,116.1 | 3 | 1.20% | 79.53 |
| `memo` | 250 | 28 | 620 | 1,078 | 1,598 | 2,273 | 2,758 | 1,133.6 | 0 | 0.00% | 78.28 |
| `news_article` | 250 | 0 | 390 | 1,640 | 2,912 | 5,034 | 7,034 | 1,901.1 | 4 | 1.60% | 57.97 |
| `presentation` | 250 | 0 | 137 | 534 | 1,347 | 2,282 | 3,103 | 817.4 | 8 | 3.20% | 71.03 |
| `questionnaire` | 250 | 0 | 656 | 1,135 | 1,504 | 2,034 | 3,397 | 1,087.5 | 9 | 3.60% | 67.90 |
| `resume` | 250 | 8 | 1,435 | 2,208 | 2,878 | 4,008 | 4,737 | 2,189.4 | 3 | 1.20% | 80.18 |
| `scientific_publication` | 250 | 0 | 2,296 | 3,443 | 4,704 | 6,259 | 7,491 | 3,369.5 | 6 | 2.40% | 64.25 |
| `scientific_report` | 250 | 0 | 342 | 684 | 1,530 | 2,555 | 3,860 | 985.2 | 6 | 2.40% | 70.69 |
| `specification` | 250 | 0 | 768 | 1,080 | 1,378 | 1,896 | 4,018 | 1,091.1 | 2 | 0.80% | 60.36 |
| **Overall** | **4,000** | **0** | **238** | **721** | **1,451** | **3,471** | **7,491** | **1,066.3** | **280** | **7.00%** | **64.79** |
