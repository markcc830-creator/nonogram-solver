# Nonogram solver

Exact nonogram solver: no dependencies, Node 22, deterministic.

## Approach

1. **Line solving (exact).** Each row/column is solved by a forward/backward
   dynamic program over its block clues: it finds every cell that all
   placements consistent with the current grid agree on, or reports a
   contradiction. Lines are re-solved only when dirty, to a fixpoint.
2. **Probing (medium puzzles).** At the root, every unknown cell is tried
   both ways with line solving; a value that contradicts is ruled out, and
   cells both trials agree on are set. Bounded by a fixed trial count.
3. **Depth-first search.** Branches on the most constrained line — among the
   eight lines with the fewest unknown cells, the one with the fewest
   placements — trying each placement in turn (or a single cell, filled
   first, when a line has too many placements). Propagation runs at every
   node; a fixed node budget per puzzle bounds the search.

## Determinism and budgets

All budgets are fixed counts of work (search nodes, probe trials), sized by
puzzle area, never the wall clock; there is no randomness. An unsolved puzzle
still gets a valid-format answer (its partial grid, unknowns written `.`),
so every instance counts as answered.

Practice set (2026-12-03): solves i001–i006, including i005 via probing;
the 60–70-cell puzzles (i007–i010) resist line solving and probing almost
entirely and are left to the capped search. Total local wall time is about
15 s of the 60 s budget (grade-local, process driver, both executions).
