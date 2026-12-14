# SZ-Tetris with Dynamic Programming and Reinforcement Learning

Project for the course *Dynamic Programming and Reinforcement Learning*
(University of Siena).

**▶ [Watch the policies play, and see every result, in the browser](https://edoardocaproni.github.io/sz-tetris/)**

SZ-Tetris is Tetris played with only the S and Z pieces. Szita and Szepesvári
(2010) proposed it as a benchmark for reinforcement learning: it keeps the
difficulty of Tetris and every game is doomed. An alternating sequence of S
and Z pieces always ends the game on boards whose width is twice an odd
number, such as 6 and 10 (Burgiel, 1997), so with random pieces the
question is how long the best player survives.

The project does three things:

1. **Exact solution.** On boards of width 6 and height 3 to 6 (up to 1.6
   million boards) the game is solved by value iteration.
2. **Reinforcement learning against the exact answer.** The tabular methods
   of the course learn the same boards by playing. Every learned policy is
   then scored **exactly** against the optimum, by policy evaluation on the
   table of all boards.
3. **Beyond tables.** Linear function approximation and REINFORCE work on
   board features, so they also run on 10×20, where no table is possible.

## Formulation

A board has M rows and N columns. Boards are named as in the Tetris
literature, columns × rows: 6×4 has N = 6 columns and M = 4 rows (a 4×6
matrix below); 10×20 has N = 10 and M = 20. Time t = 0, 1, 2, … counts
the pieces.

| Element | In SZ-Tetris |
|---|---|
| state | $`x_t = (b_t, p_t) \in B \times \{S, Z\}`$, plus a terminal state, game over: $`b_t`$ is the board when piece t appears, $`p_t`$ the piece to place. |
| input | $`u_t = (o, c) \in U`$, a placement: orientation o and leftmost column c. |
| uncertainty | $`w_t = p_{t+1}`$: S or Z with probability 1/2 each, independent of the past. |
| dynamics | $`b_{t+1} = f(b_t, p_t, u_t)`$: drop the piece, then clear the full rows; game over if the piece sticks out above row M. |
| reward | $`r(b_t, p_t, u_t) \in \{0, 1, 2\}`$ = rows cleared; 0 when the placement ends the game. |
| termination | game over is absorbing and gives no reward. |
| objective | maximise the expected total reward until game over, no discount: $`\max_\mu E\big[\sum_{t=0}^{T-1} r(b_t, p_t, \mu(b_t, p_t))\big]`$, with $`\mu`$ the policy (state to placement) and T the random number of pieces placed before game over. |

**The board b.** A binary matrix $`b \in \{0,1\}^{M \times N}`$:
$`b_{r,c} = 1`$ if the cell in row r (counted from the bottom, as in
the picture below, r = 1, …, M) and column c (from the left,
c = 1, …, N) is full, 0 if it is empty. The empty board is the zero matrix. Example on 6×4, after an
S with u = (flat, 1) and a Z with u = (upright, 5):

```math
\begin{array}{c|cccccc}
   4 & \cdot & \cdot & \cdot & \cdot & \cdot & \cdot
\\ 3 & \cdot & \cdot & \cdot & \cdot & \cdot & \#
\\ 2 & \cdot & \# & \# & \cdot & \# & \#
\\ 1 & \# & \# & \cdot & \cdot & \# & \cdot
\\ \hline
   r \,/\, c & 1 & 2 & 3 & 4 & 5 & 6
\end{array}
\qquad\longleftrightarrow\qquad
b = \begin{pmatrix}
   0 & 0 & 0 & 0 & 0 & 0
\\ 0 & 0 & 0 & 0 & 0 & 1
\\ 0 & 1 & 1 & 0 & 1 & 1
\\ 1 & 1 & 0 & 0 & 1 & 0
\end{pmatrix}
```

The column heights are 1, 2, 2, 0, 2, 3, and there are two holes (empty
cells under a full one), in row 1 of columns 3 and 6. An S or a Z
dropped on a flat floor always leaves a hole.

The set of boards $`B`$ is not all of $`\{0,1\}^{M \times N}`$. Full
rows are cleared at once, so no board has one, and the table keeps only
the boards reachable from the empty one by playing (breadth-first
search, [`dp.build_table`](src/dp.py)):

| Board | Boards in B | All binary matrices |
|---|---:|---:|
| 6×3 | 330 | 2¹⁸ ≈ 2.6·10⁵ |
| 6×4 | 6,349 | 2²⁴ ≈ 1.7·10⁷ |
| 6×5 | 91,658 | 2³⁰ ≈ 1.1·10⁹ |
| 6×6 | 1,577,685 | 2³⁶ ≈ 6.9·10¹⁰ |
| 10×20 | not enumerable | 2²⁰⁰ |

In the code a board is stored as an integer with one bit per cell: the
cell in row r and column c is bit N(r − 1) + (c − 1). The empty board is
0, and the board above is 19 + 54·2⁶ + 32·2¹² = 134,547 (each row read
as a binary number, column 1 as the lowest bit). B is the sorted array
of these integers.

**The piece p and the placement u.** $`p \in \{S, Z\}`$ (0 and 1 in the
code). Each piece has two orientations, flat and upright; turning it by
180° gives the same shape again. The four shapes, with the leftmost
column of each marked by c:

```text
S flat    S upright    Z flat    Z upright
. # #     # .          # # .     . #
# # .     # #          . # #     # #
          . #                    # .
c         c            c         c
```

A placement is $`u = (o, c)`$, with o the orientation and c the column of
the leftmost cell. A flat piece is 3 columns wide and an upright one 2,
so

```math
U = \{(\text{flat}, c) : c = 1, \dots, N-2\} \;\cup\; \{(\text{upright}, c) : c = 1, \dots, N-1\},
\qquad |U| = 2N - 3,
```

9 placements on 6 columns and 17 on 10. U is the same for S and Z
(the shape placed depends on p) and every placement is always allowed,
also those that end the game. The player chooses no row: the piece
falls. In the code a placement is an index from 0 to 2N − 4: first the
flat ones by column, then the upright ones.

**The dynamics f.** Given b, p and u = (o, c):

1. the piece p in orientation o, with its leftmost cell in column c,
   comes down from above the board and stops on the first full cell or
   on the floor; it does not slide sideways under an overhang;
2. if one of its cells is above row M, the next state is game over
   (checked before clearing, so a piece that completes a row but sticks
   out still ends the game);
3. otherwise its four cells are set to 1, every full row is removed, the
   rows above it move down by one, and empty rows enter at the top.

The reward is the number of rows removed in step 3. It is at most 2:
a flat piece spans two rows, and an upright one spans three but cannot complete
its top row. That row has the piece in one column only; in the other
column its cell lies directly above a cell of the piece, so it was empty
when the piece fell through it.

**State and afterstate.** The piece is part of the state because the
placement is chosen after seeing it. Each move has two moments. Before it, the
player sees the board and the piece: the state $`(b_t, p_t)`$. After the
drop, before the next piece is drawn, there is only the board
$`b_{t+1} = f(b_t, p_t, u_t)`$: the afterstate, or post-decision state.
Afterstates are boards of $`B`$ (or game over), so there are two optimal
value functions:

- $`V^\ast(b, p)`$: the state value, the expected rows still to clear
  from board b with piece p in hand, under optimal play;
- $`W^\ast(b)`$: the afterstate value, the same expectation from board b
  before the next piece is known; $`W^\ast(\text{game over}) = 0`$.

They are linked by

```math
V^\ast(b,p) = \max_{u}\big[r(b,p,u) + W^\ast\big(f(b,p,u)\big)\big],
\qquad
W^\ast(b) = \tfrac{1}{2}\big[V^\ast(b,S) + V^\ast(b,Z)\big],
```

and substituting the first into the second gives a Bellman equation in
$`W^\ast`$ alone:

```math
W^\ast(b) = \frac{1}{2}\sum_{p\in\{S,Z\}}\max_{u}\Big[r(b,p,u) + W^\ast\big(f(b,p,u)\big)\Big].
```

Value iteration solves this equation, and TD(0) on afterstates samples
it; their estimates of $`W^\ast`$ are written W.

**Why value iteration converges without a discount.** There is no fixed
horizon: a game could in principle go on forever, and then its total
reward could be infinite. The total-reward setting of the course needs two
assumptions: game over is absorbing and gives no reward (true by the
rules), and it is reached with probability 1 under every policy, from
every board. Every policy, because value iteration maximises over all of
them: if a single policy could survive forever while clearing rows, the
optimal value would be infinite.

The code checks the second assumption directly instead of relying on
Burgiel's theorem ([`dp.safe_set`](src/dp.py)). It looks for safe boards,
from which the player can survive forever whatever pieces come. Starting
from all boards, it repeatedly removes every board that has a piece for
which each placement ends the game or leads to a board already removed. On
every board size solved (6×3 to 6×6) all boards are removed, after
2M − 1 rounds (5, 7, 9 and 11): no board is safe.

A board removed at round k has a hostile choice of at most k pieces, each
chosen after seeing the board, that ends the game whatever the player
does. Each piece is the hostile one with probability 1/2, whatever the
player did before, so under every policy and from every board

```math
P(\text{game over within } 2M-1 \text{ pieces}) \;\ge\; 2^{-(2M-1)}.
```

A game therefore lasts more than n(2M − 1) pieces with probability at most
$`(1 - 2^{-(2M-1)})^n`$, which goes to 0: every policy ends with
probability 1, and the expected numbers of pieces and of rows are finite.
Then $`W^\ast`$ is the only solution of the Bellman equation and value
iteration reaches it from any start: every 2M − 1 sweeps shrink the error
at least by the factor $`1 - 2^{-(2M-1)}`$. The bound is loose; in practice
9 to 169 sweeps are enough.

## Methods

| Method | Course topic (RLI: Sutton and Barto) | Code |
|---|---|---|
| Value iteration on afterstates, termination check | infinite horizon, total cost; RLI 4.4, 6.8 | [`dp.py`](src/dp.py) |
| Exact policy evaluation, expected visits (absorbing chain) | RLI 4.1; Markov chains | [`dp.py`](src/dp.py) |
| Greedy (most rows now) and random baselines | stochastic DP, greedy policy | [`dp.py`](src/dp.py), [`simulate.py`](src/simulate.py) |
| Heuristic: one-step look-ahead with a hand-made $`\tilde J`$ | approximation in value space | [`tetris.py`](src/tetris.py) |
| Monte Carlo estimates with 95% confidence intervals | simulation tools | [`simulate.py`](src/simulate.py) |
| On-policy Monte Carlo control (ε-soft) | RLI 5.4 | [`tabular.py`](src/tabular.py) |
| Sarsa, Q-learning, Expected Sarsa (ε-greedy, optimistic initial values) | RLI 2.6, 6.4–6.6 | [`tabular.py`](src/tabular.py) |
| TD(0) on afterstates | RLI 6.1, 6.8 | [`tabular.py`](src/tabular.py) |
| The same five on 10×20, with a hash table of the boards met | RLI 9.1: why generalisation is needed | [`tabular_hash.py`](src/tabular_hash.py) |
| Linear semi-gradient TD(0) on afterstates | RLI 9.3–9.4 | [`linear.py`](src/linear.py) |
| REINFORCE with baseline, softmax-linear policy | RLI 13.3–13.4 | [`linear.py`](src/linear.py) |

The linear methods use the Bertsekas–Tsitsiklis features: column heights,
differences of neighbouring heights, maximum height, holes, and a constant.

Four of the policies use the same rule, one-step look-ahead with an
approximation $`\tilde J`$ of the afterstate value:

```math
\mu(b,p) = \arg\max_{u}\Big[r(b,p,u) + \tilde J\big(f(b,p,u)\big)\Big],
\qquad \tilde J(\text{game over}) = 0.
```

They differ only in $`\tilde J`$:

- greedy: $`\tilde J = 0`$;
- heuristic: with $`h_c`$ the height of column c (c = 1, …, N),

  ```math
  \tilde J(b) = 2MN - \Big(\text{holes} + \tfrac{1}{2}\sum_{c=1}^{N-1}\lvert h_c - h_{c+1}\rvert + 0.1\sum_{c=1}^{N} h_c\Big).
  ```

  The constant 2MN is larger than any penalty, so every board is worth
  more than game over. The weights are fixed in advance, not tuned;
- linear TD: $`\tilde J(b) = \theta^\top \phi(b)`$, with $`\phi(b)`$ the
  features above and the weights $`\theta`$ learned;
- value iteration: $`\tilde J = W^\ast`$, exact.

The cross-entropy method (Szita and Lőrincz, 2006), the usual strong baseline
on Tetris, and deep Q-networks are outside the course and are not
implemented.

## Results

Expected rows cleared from the empty board, mean over 5 seeds (% of the
optimum in brackets).

- **6×M:** exact.
- **10×20:** Monte Carlo, 2,000 games per seed (random, greedy and
  heuristic: 100,000 games); ± is the 95% confidence interval of the
  estimate (for a learned method, of one seed).
- **Tabular methods:** 10⁷ episodes each, with the best setting of a grid on 6×5;
  on 10×20, 10⁷ pieces each with a hash table of the boards met.

| Policy | 6×4 | 6×5 | 6×6 | 10×20 |
|---|---:|---:|---:|---:|
| Optimal (value iteration) | **4.33** | **7.43** | **11.38** | – |
| Greedy: most rows now | 0.50 (12%) | 0.53 (7.1%) | 0.60 (5.3%) | 0.14 |
| Random placement | 0.03 (0.7%) | 0.04 (0.6%) | 0.06 (0.5%) | 0.01 |
| Heuristic: holes, steps, height | 2.08 (48%) | 3.12 (42%) | 4.14 (36%) | 10.82 ± 0.03 |
| Monte Carlo control | 4.15 (96%) | 6.93 (93%) | 8.72 (77%) | 1.81 |
| Sarsa | 4.10 (95%) | 6.48 (87%) | 9.52 (84%) | 2.33 |
| Q-learning | 4.01 (93%) | 6.59 (89%) | 10.04 (88%) | 2.40 |
| Expected Sarsa | 4.02 (93%) | 6.47 (87%) | 9.32 (82%) | 2.43 |
| TD(0) on afterstates | 4.18 (97%) | 7.26 (98%) | 10.88 (96%) | 7.32 |
| Linear TD(0) on afterstates | – | 4.97 (67%) | 6.17 (54%) | 89.7 ± 1.6 |
| REINFORCE with baseline | – | 6.63 (89%) | 9.43 (83%) | 42.5 ± 1.1 |

What the numbers say:

- **Exact solution.** On 6×3, not in the table, the optimum is 2.30
  rows. Value iteration converges in 9 to 169 sweeps. The greedy policy (best
  immediate reward) gets 5–12% of the optimum. The immediate reward is
  almost always 0, so a one-step look-ahead plays almost at random: the
  value of a board lies in the future.
- **Afterstates are what scales.** TD(0) on afterstates stays at 96–98%
  of the optimum on every board size. The four methods that learn Q(b, p, u)
  drop from 93–96% on 6×4 to 77–88% on 6×6 with the same 10⁷ episodes.
  W has one entry per board, while Q has one per piece and placement,
  2(2N − 3) = 18 per board on 6 columns. Also, each update of W uses
  the known effect of the placement instead of learning it.
- **No learner reaches 100%, even on 6×4.** Exploration never stops
  (constant ε). The TD methods also use a constant step size, which
  breaks the conditions Σα = ∞, Σα² < ∞, so their estimates keep moving.
  The learning curves on the page show the plateau.
- **Features cost a lot on small boards.** Linear TD with 14 features
  reaches only 67% / 54% of the optimum on 6×5 / 6×6. REINFORCE with the
  same features reaches 89% / 83%. A likely reason: acting greedily on
  approximate values can pick poor placements even when the values are
  roughly right, while the policy gradient improves the policy directly.
- **Tables do not carry over to 10×20.** With a hash table of the boards
  met, the tabular methods clear 1.8–2.4 rows (Q methods) and 7.3 (TD on
  afterstates) after 10⁷ pieces: above greedy, below the heuristic.
  More than half of the pieces played in training (0.61–0.69)
  lead to a board never seen before, and the boards of the test games
  that are in the table (45–55%) are mostly the first, nearly empty ones.
  A table learns a board only from visits to that same board; features
  carry what is learned to similar boards.
- **10×20.** After 2.5·10⁸ pieces, linear TD clears 90 rows (seeds from
  87 to 92) and REINFORCE 42 (39 to 44). The two curves differ in shape. TD reaches about 90–100 rows within the
  first 10⁷ pieces and then moves between 70 and 105 with no trend: with
  a constant step size the weights never settle, and the greedy policy
  changes with them. REINFORCE climbs slowly and steadily and levels off
  near 42. TD learns from every piece; REINFORCE waits for the end of
  each game, and its returns get noisier as games get longer.
- **Step sizes.** Every setting is the best of a small grid, chosen by
  mean over seeds. For REINFORCE on 6×5 and 6×6 the largest step tried
  (0.1) is still the best, but the gain from 0.03 to 0.1 is only 0.7% and
  1.4% of the optimum. With step 0.01 on 10×20, 2 of 5 REINFORCE seeds
  collapsed after about 10⁸ pieces to a policy that clears no rows.
- **When to stop (10×20).** The budget is fixed in advance and then
  checked: for each seed, the mean of the last three checkpoints
  (1.2–2.5·10⁸ pieces) minus the mean of the three before (4.4–8.8·10⁷);
  a setting is still improving if the 95% interval of that difference
  over the seeds is above 0. REINFORCE at step 0.1 has levelled off
  (+0.6 ± 0.7 rows); smaller steps are still climbing from below and might
  end higher with a longer budget. Linear TD at step 0.001 comes out
  "still improving" (+4.7 ± 2.5), but its curve was already at 90–100
  rows after 10⁷ pieces: this is the drift described above, not
  learning. A first budget of 5·10⁷ pieces gave 88 and 36 rows.

## Repository

| Path | Content |
|---|---|
| [`src/tetris.py`](src/tetris.py) | rules: pieces, placements, drop, features |
| [`src/dp.py`](src/dp.py) | table of boards, value iteration, termination check, policy evaluation |
| [`src/tabular.py`](src/tabular.py) | MC control, Sarsa, Q-learning, Expected Sarsa, TD(0) on afterstates |
| [`src/linear.py`](src/linear.py) | linear TD(0), REINFORCE with baseline |
| [`src/simulate.py`](src/simulate.py) | playing games on any board, Monte Carlo estimates |
| [`experiments/`](experiments) | one script per experiment, results in `results/` |
| [`tests/`](tests) | rules (also against an independent implementation and the JavaScript engine), DP, learners |
| [`viewer/`](viewer) | the web page: the game in JavaScript and the results |

Setup and reproduction (Windows; Python 3.11):

```
py -3.11 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pytest tests
.venv\Scripts\python experiments\exp_dp.py          # exact solution, about 1 min
.venv\Scripts\python experiments\exp_tabular.py     # grid + final runs, about 25 min
.venv\Scripts\python experiments\exp_linear.py      # linear methods, about 3 h (10×20: 2 h on 20 processes)
.venv\Scripts\python experiments\export_viewer.py   # data of the page
```

## References

- I. Szita, C. Szepesvári, *SZ-Tetris as a benchmark for studying key problems
  of reinforcement learning*, ICML 2010 workshop on machine learning and games.
- H. Burgiel, *How to lose at Tetris*, The Mathematical Gazette 81 (1997).
- D. P. Bertsekas, J. N. Tsitsiklis, *Neuro-Dynamic Programming*, Athena
  Scientific (1996): the Tetris features.
- I. Szita, A. Lőrincz, *Learning Tetris using the noisy cross-entropy
  method*, Neural Computation 18 (2006).
- R. S. Sutton, A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed.
- D. P. Bertsekas, *Reinforcement Learning and Optimal Control*.
