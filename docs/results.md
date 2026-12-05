| task | trained on | in-embodiment | zero-shot on other robot |
|---|---|---|---|
| Stack cubes | DK-1 | 0% (0/10) on DK-1 | 0% (0/10) on SO-101 |
| Stack cubes | SO-101 | 10% (1/10) on SO-101 | 0% (0/10) on DK-1 |
| Bar lift | DK-1 | 70% (7/10) on DK-1 | 0% (0/10) on SO-101 |
| Bar lift | SO-101 | 50% (5/10) on SO-101 | 40% (4/10) on DK-1 |
| Peg insertion | DK-1 | 10% (1/10) on DK-1 | 0% (0/10) on SO-101 |
| Peg insertion | SO-101 | 0% (0/10) on SO-101 | 0% (0/10) on DK-1 |
| **mean** | | **23%** | **7%** |

**Ablation, bar lift: all 3 cameras vs head camera only** (success, in-embodiment / zero-shot):

| trained on | cameras | in-embodiment | zero-shot |
|---|---|---|---|
| DK-1 | head + 2 wrists | 70% | 0% |
| DK-1 | head only | 80% | 30% |
| SO-101 | head + 2 wrists | 50% | 40% |
| SO-101 | head only | 60% | 40% |


**Stage-wise progress** (share of test scenes in which a stage was reached; in → zero-shot):

| task | trained on | stage | in-embodiment | zero-shot |
|---|---|---|---|---|
| Stack cubes | DK-1 | A_lifted | 60% | 0% |
| Stack cubes | DK-1 | B_lifted | 30% | 0% |
| Stack cubes | DK-1 | A_at_spot | 10% | 0% |
| Stack cubes | DK-1 | success | 0% | 0% |
| Stack cubes | SO-101 | A_lifted | 60% | 0% |
| Stack cubes | SO-101 | B_lifted | 20% | 0% |
| Stack cubes | SO-101 | A_at_spot | 30% | 0% |
| Stack cubes | SO-101 | success | 10% | 0% |
| Bar lift | DK-1 | lifted_2cm | 70% | 0% |
| Bar lift | DK-1 | lifted_4cm | 70% | 0% |
| Bar lift | DK-1 | success | 70% | 0% |
| Bar lift | SO-101 | lifted_2cm | 80% | 60% |
| Bar lift | SO-101 | lifted_4cm | 70% | 40% |
| Bar lift | SO-101 | success | 50% | 40% |
| Peg insertion | DK-1 | socket_lifted | 20% | 10% |
| Peg insertion | DK-1 | peg_lifted | 40% | 10% |
| Peg insertion | DK-1 | tip_at_mouth | 10% | 0% |
| Peg insertion | DK-1 | success | 10% | 0% |
| Peg insertion | SO-101 | socket_lifted | 40% | 0% |
| Peg insertion | SO-101 | peg_lifted | 40% | 0% |
| Peg insertion | SO-101 | tip_at_mouth | 10% | 0% |
| Peg insertion | SO-101 | success | 0% | 0% |


Median per-step latency in the eval loop (embomask + ACT, 3 cameras): 63 ms (embomask 58 ms, ACT 5.6 ms).
