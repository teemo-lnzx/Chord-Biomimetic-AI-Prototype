# Chord: Biomimetic AI Prototype

A biomimetic AI prototype driven by a pure **experience graph**: a crab in a 2D world learns to **find and eat food when hungry, and carry food back to its nest when full**, while avoiding poison.

It is the 4th prototype in the "Chord" biomimetic AI series (Paramecium → Trilobite → Krill → Crab), built on a validated pure-graph kernel that upgrades the task to **multi-step navigation with delayed reward**.

---

## Highlights

### 1. Reward & Punishment

- Learning is driven purely by outcomes: **+1 for eating / placing food in the nest, −1 for touching poison**.
- No supervisory labels. The **actual outcome − the expected value of the traversed edge = error**, and edge weights are updated multiplicatively from that error. Only numbers change — no extra rules are added.
- A teacher demonstration phase (using only the crab's own perception: colour centroid, smell direction, touch) starts the process; after that, the autonomous phase learns only from real reward and punishment. A small amount of random exploration prevents getting stuck.

### 2. Short-Term Memory

- The graph cleans itself as it grows. Every 2000 ticks, a frame node is deleted if ALL five conditions hold: it has not appeared for more than 10000 ticks, it was noticed / walked fewer than 3 times, it is linked to neither reward nor pain, all its edge weights are still near 1 (it was never taught anything), and it is not a "single-plank bridge".
- When a node is deleted, its edges, indexes, log entries and group registrations are cleaned up together.
- Result: the graph stays small and alive. In a 6-seed comparison, nodes drop **1439 → 733** and edges **27714 → 17981**, with behaviour essentially preserved.

### 3. The Network

- **Only nodes and edges.** Nodes: perception (vision / smell / touch / body state), actions, reward, pain, frames ("the experience of this instant"), and source groups (a bundle of perceptions from the same source).
- Every directed edge carries a **weight** `w ∈ [0.05, 8]` (default 1), from which an expected outcome is derived: `expected = (w − 1) / (w + 1)` — `w = 1` means no information, `w > 1` leans toward reward, `w < 1` leans toward pain.
- **Perception is fixed and does not learn** (about 50 innate nodes): a 16×9 3D view goes through fixed convolution + pooling into 32 visual nodes; smell is 2 channels (nest / poison) × 5 direction bins; touch 3; body state 3.
- **Frames** record each instant: the most salient perception nodes (up to 6) are bound into one frame node, in three layers (situation → mid/K1 goal keys → high/K2). Similar scenes reuse an old frame, and adjacent frames are linked so the temporal order ("walk there → clamp → carry back") stays in the graph.
- **Source groups** (on by default): multiple perception nodes from the same source are first packed into a group node, then the group links to the frame — fewer links and a more compact structure.

### 4. LLM-like Sequence Routing

- Think of a language model predicting the next word: the currently lit nodes are the **context**, and the walk continues step by step through the graph until an action node is reached.
- **Emotion first**: a lit reward node boosts its neighbours (×1.25); a lit pain node blocks its neighbours for this round.
- **Step-by-step roll-out**: each step's score = previous score × decay × edge weight, keeping the best 6 routes at a time (beam search); at an action node the edge's expected outcome fine-tunes the whole score (`×(1 + 0.3 · expected)`).
- **Learning**: during the training phase a "teacher" demonstrates on the same frame (teacher's action boosted, others penalised); during the autonomous phase only real eating / placing (+), poison (−) adjust the "frame → action" edge.

---

## Quick Start

Requirements: Python 3.10+ (standard library only, no third-party dependencies; the UI needs tkinter, which ships with the official Windows Python).

```bash
cd code
python run_crab.py          # live UI (Chinese; starts in train mode, switchable to autonomous)
python run_crab_en.py       # live UI (English)
python exp_crab.py sgp      # 6-seed comparison (24000 teaching ticks → 16000 autonomous ticks)
python conv_probe.py        # convolution + pooling position-generalisation probe
```

UI keys: `Space` pause/resume, `R` reset, `T` train/auto, `+`/`-` speed (1x / 8x / Max, or `1`/`2`/`3`),
short-term memory checkbox, "Show experience" layered graph window.

See [RUNNING.md](RUNNING.md) for the running guide and [DESIGN_EN.md](DESIGN_EN.md) for the English design notes (Chinese: [当前设计.txt](当前设计.txt)).

## Repository Layout

```
code/
  framework.py    graph kernel: pure-graph memory, edge-weight training, source groups, short-term memory cleanup
  crab.py         perception (vision/smell/touch/state), attention, frame building, routing, learning, observable teacher
  world.py        2D world: nest, food, poison spikes, satiety, reward/punishment checks
  run_crab.py     tkinter UI (Chinese)
  run_crab_en.py  tkinter UI (English)
  exp_crab.py     multi-seed comparison experiments
  conv_probe.py   view convolution constants / position-generalisation probe
当前设计.txt       design notes, Chinese (AI architecture + game mechanics)
DESIGN_EN.md      design notes, English
RUNNING.md        running guide (environment, launch, keys, experiments, FAQ)
```

## Game Mechanics

- Arena 900×640 with toroidal borders; six actions: L / R / F / B / G (open/close claws) / W (wait).
- Satiety 0~1, empties in about 2 minutes; below 0.35 counts as hungry.
- **Hungry**: touching green food eats it directly, +1, satiety +0.22.
- **Full**: cannot eat directly — close the claws with G, approach to grasp, carry it back to the nest (auto-release) for +1 (delayed reward).
- Poison spikes (red / cyan / blue): −1, with 5 bins of directional poison smell.
- Respawn: food refills by 1 when fewer than 5, poison spikes by 1 when fewer than 3.

## Experiment Configurations (`exp_crab.py`)

| Config | Meaning |
|---|---|
| `obs3o5` | Baseline (source groups off, short-term memory off) |
| `sg` | Source groups only (SRC_GROUP) |
| `obs3o5p` | Short-term memory only |
| `sgp` | Source groups + short-term memory (smallest: 733 nodes / 17981 edges) |

Seeds: 7, 11, 23, 31, 41, 43; 24000 teaching ticks → 16000 autonomous ticks.

## Design Constraints

- No hard-coded semantics, no hard-coded turning rules; all experience lives only in the graph's edges and their weights.
- The teacher decides using only the crab's own perception; it never reads world coordinates.

## License

MIT
