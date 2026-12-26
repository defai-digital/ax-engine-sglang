I'll read the pilot packet and score A and B only from that material.

| ID | A status | B status | A_BETTER/B_BETTER/TIE/INCONCLUSIVE | Short concrete reason |
|---|---|---|---|---|
| Q01 | PASS | PASS | TIE | Identical two-sentence weather vs climate distinction; both are accurate. |
| Q02 | INCOMPLETE | INCOMPLETE | TIE | Both stop at “Calculation: $” after a correct 2/3 setup; the unharvested count (20) is never reached. |
| Q03 | INCOMPLETE | INCOMPLETE | TIE | Both give only meal planning, then stop at “###”; two of the three required ways are missing because of the cap. |
| Q04 | INCOMPLETE | INCOMPLETE | TIE | Same orchard setup as Q02, truncated at the same point, with no total. |
| Q05 | INCOMPLETE | INCOMPLETE | TIE | Both correctly get 17×20=340, then stop at “17×3”; 391 is not stated. |
| Q06 | PASS | PASS | TIE | Both are two accurate Traditional Chinese sentences on Earth blocking sunlight to the Moon. |
| Q07 | PASS | PASS | TIE | Both show 17×20=340, 17×3=51, and 340+51=391. |
| Q08 | PASS | PASS | TIE | Identical correct two-sentence Traditional Chinese lunar-eclipse explanations. |
| Q09 | PASS | PASS | TIE | Identical loops return the max of a nonempty list. |
| Q10 | INCOMPLETE | INCOMPLETE | TIE | Both convert 90 minutes to 1.5 hours, then stop inside the speed formula; 80 km/h is absent. |
| Q11 | PASS | PASS | TIE | Identical `sorted([a, b, c])[1]` returns the median of three integers. |
| Q12 | INCOMPLETE | INCOMPLETE | TIE | Both stop after the correct 1.5-hour conversion, before any speed value. |
| Q13 | PASS | PASS | TIE | Identical full distributive calculation ending at 391. |
| Q14 | PASS | PASS | TIE | Both state the essential reason (lists are mutable; keys must be hashable) before the cap cuts the hash-table section. |
| Q15 | PASS | PASS | TIE | Both give 17×20=340, 17×3=51, and 391. |
| Q16 | INCOMPLETE | INCOMPLETE | B_BETTER | Neither reaches three ways. B fully states FIFO and starts a second way; A only finishes meal planning. |
| Q17 | PASS | PASS | TIE | Identical correct median-of-three implementation. |
| Q18 | PASS | PASS | TIE | Both use two accurate sentences: short-term weather versus a ≥30-year climate average. |
| Q19 | PASS | PASS | TIE | Identical correct `return max(lst)` for a nonempty list. |
| Q20 | PASS | PASS | TIE | Both give the mutability/hashable reason before the cap cuts the hash-stability sentence. |

- Capped arithmetic and list prompts (orchard, short 17×23, train speed, “three ways”) repeatedly stop with the same correct setup and no final result, so both lanes are INCOMPLETE together.
- Finished answers agree on 391, the lunar-eclipse wording, and the two Python tasks; extra length or a different implementation did not change correctness.
- Dictionary answers were scored PASS from the correct opening sentence even though the hash-stability paragraph is cut off. Q06’s extra alignment and red-Moon detail was treated as equal coverage, not a winner.
