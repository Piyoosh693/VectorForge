# Week 1 guide

Three files contain functions that raise `NotImplementedError`. Write them in this order,
running the matching tests after each step.

| Step | File | What to write | Check with |
|---|---|---|---|
| 1 | `vectorforge/metrics.py` | The three `_naive` functions | `python -m pytest tests/test_metrics.py -k naive` |
| 2 | `vectorforge/metrics.py` | The three `_pairwise` functions | `python -m pytest tests/test_metrics.py` |
| 3 | `vectorforge/store.py` | `VectorStore` | `python -m pytest tests/test_store.py` |
| 4 | `vectorforge/search.py` | `top_k`, then `BruteForceIndex.search` | `python -m pytest tests/test_search.py` |
| 5 | (nothing new) | Everything together, including the CLI | `python -m pytest` |
| 6 | (nothing new) | Record the baseline | `python benchmarks/run_baseline.py` |
| 7 | `DESIGN.md` | Your reasons for the decisions marked TODO | |

The docstrings state exactly what each function must do, with hints at the tricky points.

## Suggested pace

- **Day 1:** steps 1 and 2
- **Days 2 and 3:** step 3
- **Days 4 and 5:** step 4, first with a full sort and then with partial selection
- **Days 6 and 7:** steps 5 to 7

## Questions to answer in your own words

1. Why does brute force cost O(ND) per query? Why can it still be fast?
2. After normalising two vectors, why is their dot product the cosine similarity?
3. The expanded Euclidean formula is fast. When does it lose precision?
4. Why double the array's capacity instead of growing it by one row each time?
5. What does `argpartition` guarantee, and what does it not?
6. Why process queries in batches rather than all at once or one by one?
