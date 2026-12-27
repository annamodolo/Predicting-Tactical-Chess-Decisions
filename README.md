# Can Machine Learning Find the Best Move? Predicting Tactical Chess Decisions

This project asks whether a machine-learning model can find the correct move in a
tactical chess position from the board and the candidate move alone, and whether it
beats simple chess heuristics. It ranks all legal moves of 5,000 Lichess puzzles with
a random baseline, a checks-and-captures heuristic, a logistic regression and a small
neural network, and analyses where the best model fails.

Paper: `paper.pdf`. Presentation: [recording file or link, e.g. `recording.mp4` or URL].

## Setup

Python 3.12 is required: the package versions in `requirements.txt` are not
available for older interpreters (for example Python 3.9). No API keys are needed.

## How to run (in this order)

1. `01_get_data.ipynb` samples 5,000 puzzles from the Lichess database and writes
   `data/puzzles_sample.csv`. If this file exists the download is skipped. The committed
   file is the sample used in the paper; a new download gives a different sample
   because Lichess updates its database.
2. `02_build_candidates.ipynb` builds the 152,713 candidate moves and writes
   `data/candidates.csv` (also committed; the notebook regenerates it).
3. `03_models.ipynb` fits and evaluates the models, the feature ablation (on a
   validation set), the five-split comparison and the error analysis. Writes `results/`.
4. `04_figures_tables.ipynb` produces every figure (`figures/`) and table
   (`results/*.tex`) of the paper.

Each notebook runs from top to bottom in a fresh kernel. Shared code is in
`src/chess_features.py`. Random seeds are fixed.

## Running time and resources

The four notebooks together take about 1 minute on an Apple M1 laptop
(without the download in step 1). A download from scratch depends on the network and
takes several minutes. No resource beyond a standard laptop or the course workspace
is needed. I re-ran the whole pipeline from a fresh clone of the repository, in a clean
Python 3.12 environment installed from `requirements.txt`, on an Apple M1 laptop
(about 1 minute in total). I did not run it on Nuvolos.

## Data

Lichess puzzle database, https://database.lichess.org/#puzzles, released under the
CC0 licence. The 5,000-puzzle sample and the derived candidate file are included.
Cleaning steps are described in the paper (Section 4).

## Tools and sources

Generative AI (Claude, Anthropic) and course material were used; see Appendix A of
the paper. Course material is identified by comments in the code where it is used.

Paper: `paper.pdf`. Presentation: <https://drive.google.com/file/d/18yFCL8-SSQB2j2fv3VdbIjMllZ9Ad8ed/view?usp=sharing> (about 15 minutes; no login required).