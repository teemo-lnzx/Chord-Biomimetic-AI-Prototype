# Crab · Current Design

In one sentence: a self-growing "experience graph" with short-term memory, rewards and punishments, and continuous learning.

============================================================
I. AI Design (three highlights)
============================================================

## 1. Building the graph: how experiences become a graph

- **Only nodes and edges**, no extra rules.
  - Nodes: perception (vision / smell / touch / body state), actions, reward, pain, frames ("the experience of this instant"), groups (a bundle of perceptions from one source).
  - Edges: who appeared together with whom, who followed whom, what was done after an experience.
  - Every edge has a **weight** (default 1): > 1 means "taking this path often ends well", < 1 means "often ends badly".
    Actual result − the weight's expected value = error; weights are updated multiplicatively by that error. No new rules, only numbers change.

- **Perception is fixed and does not learn** (about 50 nodes):
  - Vision: a 16×9 front 3D view → fixed convolution + pooling → 32 nodes (4 colour features, 5 left/right segments × 4, 2 top/bottom bands × 4).
  - Smell: nest smell and poison smell each have 1 total intensity + 5 directions (back-left / front-left / straight-ahead / front-right / back-right); there is no food smell, food is seen only.
  - Touch: 3 nodes (front / left / right); body state: 3 nodes (claws closed, carrying something, hungry).

- **Frames = recording "this instant"**: each tick picks the most salient perception nodes (up to 6) and binds them into one frame node.
  Three layers: situation (current scene) → mid (where is the target, hungry?, previous action, ...) → high (light / dark).
  Similar scenes reuse an old frame (similarity ≥ 60%); frames of two adjacent ticks are linked, so the order "walk there → clamp → carry back" stays in the graph.

- **Source-group nodes** (on by default): several perception nodes from the same source (e.g. the 5 colour segments of the view) are first packed into a "group", then the group links to the frame. Only combinations that keep recurring get packed. Benefit: frames have fewer links and the structure is more compact
  (6-seed comparison: edges 27714 → 17981, nodes 1439 → 733). Groups nobody attaches to are recycled periodically and reverted to direct links.

## 2. Short-term memory: keep what is active, forget what is useless

- Every node records two things: **the tick when it last appeared**; **how many times it was noticed / walked through**.
- Every 2000 ticks a cleanup runs; a frame is deleted only if it satisfies all 5 conditions at once:
  1. more than 10000 ticks since its last appearance;
  2. noticed / walked fewer than 3 times;
  3. linked to neither reward nor pain (no outcome information);
  4. all its edge weights are still near 1 (it was never taught anything);
  5. it is not a "single-plank bridge" (deleting it would isolate another node).
- On deletion, everything related is cleaned up too (edges, indexes, logs, group registrations, ...).
- Effect: the graph stays small and alive instead of growing ever more bloated. In experiments it is off by default to keep old comparisons valid; in the UI it is on by default.

## 3. LLM-like routing: "writing the next step word by word" inside the graph

- Like a language model predicting the next word: the currently lit nodes are the "context"; the walk continues step by step through the graph until an action node is reached.
- **Emotion first**: a lit reward node boosts its neighbours (×1.25); a lit pain node blocks its neighbours (not chosen this round).
- **Then look ahead**: starting from the current node, each step's score = previous score × decay × edge weight; keep the best 6 routes at a time (beam search), ties prefer action nodes. When an action is reached, the "expected outcome" of that edge weight slightly adjusts the whole score (×(1 + 0.3 · expected)).
- **Take the highest-scoring action**. Every visited node records "last seen at this tick".
- **How it learns**:
  - In the training phase there is a "teacher demonstration": the teacher uses only the crab's own perception (colour centroid, smell direction, touch) to act; on the same frame the teacher's action is boosted and the others are penalised.
  - In the autonomous phase there is no teacher: the "frame → action" edge is adjusted only when food is really eaten / food is really carried into the nest (reward) or poison is touched (penalty).
  - A small random exploration remains, to avoid getting stuck.
- (Multi-lane parallel routing, whole-chain credit assignment, motion perception and other mechanisms stay in the code but are off by default.)

============================================================
II. Game mechanics
============================================================

- **Arena**: 900×640 with toroidal borders (leaving on the left returns on the right). The crab is a disc of r=10, drawn as a shell + legs + two claws.
- **Actions**: L/R turn, F forward, B backward, G open/close claws, W wait.
- **Nest**: a 220×140 rectangle in the centre of the arena, visible, with nest smell (stronger when closer, with a direction).
- **Satiety**: 0~1, starts at 0.55, drops to empty in about 2 minutes; below 0.35 counts as hungry.
- **Tasks**:
  - Hungry: touching a green food item eats it directly, +1 reward, satiety +0.22.
  - Full: cannot eat directly; must first close the claws with G, approach to grasp the food, and carry it back to the nest where it is released automatically — only then +1 (delayed reward);
    if the claws open midway, the food drops in front of the crab.
- **Poison spikes**: red / cyan / blue, touching gives −1; 5 direction bins of poison smell.
- **Respawn**: when fewer than 5 food items, add 1; when fewer than 3 poison spikes, add 1.
- **UI**: real-time drawing of the world + the 16×9 view; shows frame/edge counts, eat / nest / poison counters, short-term memory deletions;
  Space pauses, R resets, T switches train/autonomous, +/- changes speed, short-term memory toggle, layered experience viewer.
