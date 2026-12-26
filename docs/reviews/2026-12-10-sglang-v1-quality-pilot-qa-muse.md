| ID | A status | B status | A_BETTER/B_BETTER/TIE/INCONCLUSIVE | Short concrete reason |
|----|----------|----------|-------------------------------------|------------------------|
| Q01 | PASS | PASS | TIE | Identical correct 2-sentence weather/climate distinction |
| Q02 | INCOMPLETE | INCOMPLETE | INCONCLUSIVE | Identical cap truncation before result; 20 expected, no answer present |
| Q03 | INCOMPLETE | INCOMPLETE | INCONCLUSIVE | Identical cap truncation after 1 of 3 ways |
| Q04 | INCOMPLETE | INCOMPLETE | INCONCLUSIVE | Identical cap truncation before result; 20 expected, no answer present |
| Q05 | INCOMPLETE | INCOMPLETE | INCONCLUSIVE | Identical cap truncation after 17x20=340, before 17x3 and 391 |
| Q06 | PASS | PASS | TIE | Both correct 2-sentence Traditional Chinese eclipse explanation; B detail is non-decisive |
| Q07 | PASS | PASS | TIE | Both give 391 with correct 340+51 calculation, filler correctly ignored |
| Q08 | PASS | PASS | TIE | Identical correct 2-sentence Traditional Chinese explanation |
| Q09 | PASS | PASS | TIE | Identical correct loop implementation of largest value |
| Q10 | INCOMPLETE | INCOMPLETE | INCONCLUSIVE | Identical cap truncation after 1.5h conversion, before 80 km/h |
| Q11 | PASS | PASS | TIE | Identical correct sorted()[1] median |
| Q12 | INCOMPLETE | INCOMPLETE | INCONCLUSIVE | Both truncated after 1.5h, before 80 km/h; wording difference only |
| Q13 | PASS | PASS | TIE | Identical correct 391 with distributive calculation |
| Q14 | PASS | PASS | TIE | Core mutable/unhashable answer correct; identical truncation at elaboration heading |
| Q15 | PASS | PASS | TIE | Both give 391 with correct calculation; bold formatting only difference |
| Q16 | INCOMPLETE | INCOMPLETE | INCONCLUSIVE | A gives 1 way, B gives 1 plus partial second; both cut before 3 ways |
| Q17 | PASS | PASS | TIE | Identical correct sorted()[1] median |
| Q18 | PASS | PASS | TIE | Both correct 2-sentence weather/climate distinction; wording only difference |
| Q19 | PASS | PASS | TIE | Identical correct max(lst) implementation |
| Q20 | PASS | PASS | TIE | Core mutable/hashable answer correct; both cut mid-sentence on hash stability |

* Most pairs are identical or near-identical with no substantive error in visible arithmetic or code; all checked partial steps (340+51=391, 90/60=1.5, loop/max largest, sorted median, mutable-key explanation) are correct.
* Seven pairs are INCOMPLETE by cap before any complete answer (Q02-Q05, Q10, Q12, Q16); two more (Q14, Q20) retain a complete core answer despite truncated elaboration.
* Uncertainty: truncated tails in Q14/Q20 could hide later errors, and Q06/Q16 coverage differences were judged TIE/INCONCLUSIVE rather than B_BETTER because neither affects correctness of what is present.
