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
| state | xₜ = (bₜ, pₜ) ∈ B × {S, Z}, plus a terminal state, game over: bₜ is the board when piece t appears, pₜ the piece to place. |
| input | uₜ = (o, c) ∈ U, a placement: orientation o and leftmost column c. |
| uncertainty | wₜ = pₜ₊₁: S or Z with probability 1/2 each, independent of the past. |
| dynamics | bₜ₊₁ = f(bₜ, pₜ, uₜ): drop the piece, then clear the full rows; game over if the piece sticks out above row M. |
| reward | r(bₜ, pₜ, uₜ) ∈ {0, 1, 2} = rows cleared; 0 when the placement ends the game. |
| termination | game over is absorbing and gives no reward. |
| objective | maximise the expected total reward until game over, no discount (below). |

```math
\max_\mu \; E\Big[\sum_{t=0}^{T-1} r\big(b_t, p_t, \mu(b_t, p_t)\big)\Big]
```

with μ the policy (from state to placement) and T the random number of
pieces placed before game over.

**The board b.** A binary matrix with M rows and N columns,
b ∈ {0, 1}ᴹˣᴺ. The entry in row r (counted from the bottom, as in the
picture below, r = 1, …, M) and column c (from the left, c = 1, …, N) is 1
if that cell is full, 0 if it is empty. The empty board is the zero
matrix. Example on 6×4, after an S with u = (flat, 1) and a Z with
u = (upright, 5):

```math
\begin{array}{c|cccccc}
   4 & \cdot & \cdot & \cdot & \cdot & \cdot & \cdot
\\ 3 & \cdot & \cdot & \cdot & \cdot & \cdot & \#
\\ 2 & \cdot & \# & \# & \cdot & \# & \#
\\ 1 & \# & \# & \cdot & \cdot & \# & \cdot
\\ r / c & 1 & 2 & 3 & 4 & 5 & 6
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

The set of boards B is not all of {0, 1}ᴹˣᴺ. Full rows are cleared at
once, so no board has one, and the table keeps only the boards reachable
from the empty one by playing (breadth-first search,
[`dp.build_table`](src/dp.py)):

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

**The piece p and the placement u.** p ∈ {S, Z} (0 and 1 in the code).
Each piece has two orientations, flat and upright; turning it by 180°
gives the same shape again. The four shapes, with the leftmost column of
each marked by c:

```text
S flat    S upright    Z flat    Z upright
. # #     # .          # # .     . #
# # .     # #          . # #     # #
          . #                    # .
c         c            c         c
```

A placement is u = (o, c), with o the orientation and c the column of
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

The reward is the number of rows removed in step 3. It is at most 2: a
flat piece spans two rows, and an upright one spans three but cannot
complete its top row. That row has the piece in one column only; in the
other column its cell lies directly above a cell of the piece, so it was
empty when the piece fell through it.

**State and afterstate.** The piece is part of the state because the
placement is chosen after seeing it. Each move has two moments. Before
it, the player sees the board and the piece: the state (bₜ, pₜ). After
the drop, before the next piece is drawn, there is only the board
bₜ₊₁ = f(bₜ, pₜ, uₜ): the afterstate, or post-decision state.
Afterstates are boards of B (or game over), so there are two optimal
value functions:

- V\*(b, p), the state value: the expected rows still to clear from
  board b with piece p in hand, under optimal play;
- W\*(b), the afterstate value: the same expectation from board b before
  the next piece is known; W\*(game over) = 0.

They are linked by

```math
V^\ast(b,p) = \max_{u}\big[r(b,p,u) + W^\ast\big(f(b,p,u)\big)\big],
\qquad
W^\ast(b) = \tfrac{1}{2}\big[V^\ast(b,S) + V^\ast(b,Z)\big],
```

and substituting the first into the second gives a Bellman equation in
W\* alone:

```math
W^\ast(b) = \frac{1}{2}\sum_{p\in\{S,Z\}}\max_{u}\Big[r(b,p,u) + W^\ast\big(f(b,p,u)\big)\Big].
```

Value iteration solves this equation, and TD(0) on afterstates samples
it; their estimates of W\* are written W.

**Why value iteration converges without a discount.** There is no fixed
horizon and no discount: the total-cost setting of the course, whose
assumptions hold here.

- A1, bounded stage reward: at most 2 rows per piece.
- A2, an absorbing termination state with no reward: game over.
- A3, the termination state is reached with positive probability under
  every policy, from every state. The code checks this instead of relying
  on Burgiel's theorem ([`dp.safe_set`](src/dp.py)): it looks for boards
  from which some policy survives forever whatever pieces come, and finds
  none on any board size solved. So under every policy some finite
  sequence of pieces ends the game, and that sequence has positive
  probability.

## Methods

| Method | Course topic (RLI: Sutton and Barto) | Code |
|---|---|---|
| Value iteration on afterstates, termination check | infinite horizon, total cost; RLI 4.4, 6.8 | [`dp.py`](src/dp.py) |
| Exact policy evaluation, expected visits (absorbing chain) | RLI 4.1; Markov chains | [`dp.py`](src/dp.py) |
| Greedy (most rows now) and random baselines | stochastic DP, greedy policy | [`dp.py`](src/dp.py), [`simulate.py`](src/simulate.py) |
| Heuristic: one-step look-ahead with a hand-made J̃ | approximation in value space | [`tetris.py`](src/tetris.py) |
| Monte Carlo estimates with 95% confidence intervals | simulation tools | [`simulate.py`](src/simulate.py) |
| On-policy Monte Carlo control (ε-soft) | RLI 5.4 | [`tabular.py`](src/tabular.py) |
| Sarsa, Q-learning, Expected Sarsa (ε-greedy, optimistic initial values) | RLI 2.6, 6.4–6.6 | [`tabular.py`](src/tabular.py) |
| TD(0) on afterstates | RLI 6.1, 6.8 | [`tabular.py`](src/tabular.py) |
| The same five on 10×20, with values kept only for the boards met in training | RLI 9.1: why generalisation is needed | [`tabular_hash.py`](src/tabular_hash.py) |
| Linear semi-gradient TD(0) on afterstates | RLI 9.3–9.4 | [`linear.py`](src/linear.py) |
| REINFORCE with baseline, softmax-linear policy | RLI 13.3–13.4 | [`linear.py`](src/linear.py) |

The linear methods use the Bertsekas–Tsitsiklis features: column heights,
differences of neighbouring heights, maximum height, holes, and a constant.

Four of the policies use the same rule, one-step look-ahead with an
approximation J̃ of the afterstate value:

```math
\mu(b,p) = \arg\max_{u}\Big[r(b,p,u) + \tilde J\big(f(b,p,u)\big)\Big],
\qquad \tilde J(\text{game over}) = 0.
```

They differ only in J̃:

- greedy: J̃ = 0;
- heuristic: a hand-made J̃, below;
- linear TD: J̃(b) = θ·φ(b), with φ(b) the features above and the
  weights θ learned;
- value iteration: J̃ = W\*, exact.

The heuristic penalises holes, steps between neighbouring columns and
height, with weights fixed in advance (not tuned). With h(c) the height
of column c,

```math
\tilde J(b) = 2MN - \Big(\text{holes} + \frac{1}{2}\sum_{c=1}^{N-1}\big\lvert h(c) - h(c+1)\big\rvert + 0.1\sum_{c=1}^{N} h(c)\Big).
```

The constant 2MN is larger than any penalty, so every board is worth
more than game over.

## Results

Expected rows cleared from the empty board (% of the optimum in brackets).

- **6 columns:** exact, by policy evaluation on the table of all boards.
- **10×20:** Monte Carlo, 2,000 games per training seed (random, greedy
  and heuristic: 100,000 games).
- **±:** for a learned method, the 95% confidence interval of the mean
  over its 5 training seeds, that is, how much the result changes from
  one training run to the next. For a fixed policy on 10×20, the 95%
  confidence interval of the Monte Carlo estimate. Exact numbers have none.
- **Learned methods:** 10⁷ episodes each for the tabular ones, with the
  best setting of a grid on 6×5 (on 10×20, 10⁷ pieces); – means not run.

| Policy | 6×3 | 6×4 | 6×5 | 6×6 | 10×20 |
|---|---:|---:|---:|---:|---:|
| Optimal (value iteration) | **2.30** | **4.33** | **7.43** | **11.38** | – |
| Greedy: most rows now | 0.45 (19%) | 0.50 (12%) | 0.53 (7.1%) | 0.60 (5.3%) | 0.143 ± 0.002 |
| Random placement | 0.03 (1.1%) | 0.03 (0.7%) | 0.04 (0.6%) | 0.06 (0.5%) | 0.011 ± 0.001 |
| Heuristic: holes, steps, height | 1.19 (52%) | 2.08 (48%) | 3.12 (42%) | 4.14 (36%) | 10.82 ± 0.03 |
| Monte Carlo control | – | 4.15 ± 0.13 (96%) | 6.93 ± 0.66 (93%) | 8.72 ± 1.30 (77%) | 1.81 ± 0.25 |
| Sarsa | – | 4.10 ± 0.14 (95%) | 6.48 ± 0.57 (87%) | 9.52 ± 0.48 (84%) | 2.33 ± 0.24 |
| Q-learning | – | 4.01 ± 0.13 (93%) | 6.59 ± 0.38 (89%) | 10.04 ± 0.36 (88%) | 2.40 ± 0.44 |
| Expected Sarsa | – | 4.02 ± 0.07 (93%) | 6.47 ± 0.31 (87%) | 9.32 ± 1.10 (82%) | 2.43 ± 0.29 |
| TD(0) on afterstates | – | 4.18 ± 0.10 (97%) | 7.26 ± 0.03 (98%) | 10.88 ± 0.25 (96%) | 7.3 ± 3.4 |
| Linear TD(0) on afterstates | – | – | 4.97 ± 0.45 (67%) | 6.17 ± 0.20 (54%) | 89.7 ± 2.2 |
| REINFORCE with baseline | – | – | 6.63 ± 0.02 (89%) | 9.43 ± 0.06 (83%) | 42.5 ± 2.3 |

What the table says:

- **Exact solution.** The greedy policy (best immediate reward) gets
  5–19% of the optimum. The immediate reward is almost always 0, so a
  one-step look-ahead plays almost at random: the value of a board lies
  in the future.
- **Afterstates are what scales.** TD(0) on afterstates stays at 96–98%
  of the optimum on every board size. The four methods that learn
  Q(b, p, u) drop from 93–96% on 6×4 to 77–88% on 6×6 with the same 10⁷
  episodes. W has one entry per board, while Q has one per piece and
  placement, 2(2N − 3) = 18 per board on 6 columns. Also, each update of W
  uses the known effect of the placement instead of learning it.
- **The order of the Q methods is not significant.** On 6×6 their
  intervals overlap: with 5 seeds, Q-learning is not shown to beat Sarsa
  or Expected Sarsa. TD(0) on afterstates is ahead of all of them.
- **No learner reaches 100%, even on 6×4.** Exploration never stops
  (constant ε). The TD methods also use a constant step size α, as in the
  algorithms of the course: while the policy improves, the values to
  learn keep changing, and a constant α keeps following them. The price
  is that the conditions Σα = ∞, Σα² < ∞ fail, so the estimates keep
  moving instead of converging.
- **Features cost a lot on small boards.** Linear TD with 14 features
  reaches only 67% / 54% of the optimum on 6×5 / 6×6. REINFORCE with the
  same features reaches 89% / 83%. A likely reason: acting greedily on
  approximate values can pick poor placements even when the values are
  roughly right, while the policy gradient improves the policy directly.
- **Tables do not carry over to 10×20.** There the table of all boards
  cannot be built in advance, so each tabular method keeps values only
  for the boards it meets while training: a board gets an entry the first
  time it appears, and a board never met keeps its initial value. The
  tabular methods then clear 1.8–2.4 rows (Q methods) and 7.3 (TD on
  afterstates, with a wide spread over the seeds): above greedy, below
  the heuristic. A table learns the value of a board only from visits to
  that same board, and on 10×20 boards rarely come back (the page
  measures how rarely).
- **Features carry what is learned to similar boards.** On 10×20 linear
  TD clears 90 rows and REINFORCE 42, against 10.8 for the heuristic:
  features of the same kind, with learned instead of hand-made weights.

The [page](https://edoardocaproni.github.io/sz-tetris/) has the rest,
each figure with its reading: the convergence of value iteration, the
learning curves, the error of the learned afterstate values, the
step-size grids, the curves on 10×20 and the check of when to stop.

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
- R. S. Sutton, A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed.
- D. P. Bertsekas, *Reinforcement Learning and Optimal Control*.
