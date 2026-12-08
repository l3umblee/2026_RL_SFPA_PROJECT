# Design notes

## Environment
- `sfpa/envs.py`: dm_control suite, 84×84 RGB from camera 0, action repeat (reward summed), stack of 3 frames → obs `(9,84,84)` uint8. DMC has no terminal states; `done` is the 1000-physics-step time limit, so TD targets always bootstrap.
- Shifts (`third_party/dmcgb/shifts.py`) are ported from DMC-GB (MIT, commit ff9c0aa) because the original vendors a 2020 dm_control fork that cannot run on python 3.11 / mujoco 4. Behavior is kept the same: the same 100 color settings per color mode, the same green-screen HSV thresholds, and the same videos. Differences: XML is edited with `xml.etree`, the green screen is vectorized, and each episode draws a random video from the shift RNG (the original cycles through them in order).
- Rendering: on this server the user is not in the `video`/`render` groups, so the default EGL vendor fell back to Mesa llvmpipe (CPU, ~25 steps/s). Forcing the NVIDIA vendor via `__EGL_VENDOR_LIBRARY_FILENAMES` gives GPU EGL (~190 env steps/s for walker with action repeat 4). EGL device ids are physical GPU ids, so `MUJOCO_EGL_DEVICE_ID` is set from `CUDA_VISIBLE_DEVICES`.

## Replay buffer
Each slot stores one frame, the action and reward that produced it, and the frame's step index within its episode. Stacks are rebuilt at sample time by clamping to the episode start, which matches what `FrameStack` produces at reset. Storage is a torch tensor on the GPU: 100k × 3×84×84 uint8 = 2.1 GB of VRAM per run instead of host RAM, because only about 35 GB of RAM is free on this server. `tests/test_components.py::test_buffer_stacking_matches_env_stacking` checks the stacks against ground truth, including wrap-around.

## Agent (SAC + DrQ + IDM)
- Encoder: 4 × [conv3×3, 32 ch (stride 2, then 1) → **norm** → ReLU] → Linear(39200→50) → LayerNorm → tanh. This is the DrQ encoder with a norm layer added after each conv.
- Actor and critic: MLPs with 2×1024 hidden units. The actor sees detached features, so only critic gradients (and IDM gradients) train the encoder, as in SAC-AE/DrQ. Double Q with a target encoder and target critic.
- Augmentation: random shift of ±4 px (replicate pad and random crop, integer translations), applied independently to obs and next_obs.
- IDM head: MLP(z_t ‖ z_{t+1}) → tanh → â_t with MSE loss, trained jointly every 2 steps through the encoder (as in PAD). Every adaptation method shares this one source policy; only PAD uses the IDM head at test time.

### Why BatchNorm in the conv stack (`norm: bn`)
The plan compares adaptation methods that act on normalization layers:
- **AdaBN / norm-statistics adaptation** needs *running statistics*, which only BN has. GroupNorm and LayerNorm normalize each sample on its own and keep no source statistics to replace.
- **TENT** updates norm affine parameters (γ, β). BN, GN and LN all have these.
- **Norm-only update ablation** (H3) needs a well-defined, small parameter set. `Encoder.norms` (a `ModuleList`) exposes exactly these layers.

So BN is the only choice under which every planned method is defined. The cost is that BN in off-policy RL is delicate: training uses batch statistics from augmented replay batches, while acting uses running statistics. We keep this consistent as follows:
- All forward passes inside `update()` (online and target encoder) use batch statistics.
- `act()` uses running statistics (eval mode).
- The target encoder's parameters are EMA'd and its BN buffers are copied from the online encoder.

The projection keeps DrQ's LayerNorm: it is per-sample, has no statistics, and is part of the "last layer" adaptation scope. `norm: gn | none` are available as a fallback if BN turns out to hurt source learning; with those, AdaBN is not applicable.

## Adaptation (`sfpa/adapt.py`)
The online loop gives the adapter only (o_t, a_t, o_{t+1}); rewards are logged for evaluation but never passed to it. Every method uses the same eval seed, so all methods see the same target episodes (colors, videos and initial states).

| method | per-step update | params | BN mode when acting |
|---|---|---|---|
| none | — | — | source running stats |
| pad | IDM loss on 32 random-shift crops of the current transition, 1 Adam step | encoder (`--scope all`; IDM head frozen) | source running stats |
| bn_stats | forward 32 crops of o_t in train mode → running stats updated with momentum | none (stats only) | adapted running stats |
| tent | as bn_stats, plus 1 Adam step on −entropy = mean log π(a\|o) | BN γ, β (`--scope norm`) | adapted running stats |

Defaults: lr 1e-4, batch 32, BN momentum 0.05, and 10 continual episodes per run followed by 3 source-env episodes to measure forgetting. These defaults are untuned starting points; lr, steps and scope are ablation axes in the plan.

## Hyperparameters
| key | value | source |
|---|---|---|
| frames | 500k | DMC-GB / PAD protocol |
| action_repeat | 4 (cartpole 8) | DMC-GB (DrQ uses 2 for walker; 4 halves wall time and matches the benchmark protocol) |
| frame_stack | 3 | DrQ, DMC-GB |
| batch_size | 128 | DMC-GB, PAD (DrQ: 512) |
| lr (actor/critic/encoder) | 1e-3 | DrQ, DMC-GB |
| alpha lr / beta1 | 1e-4 / 0.5 | DMC-GB |
| init temperature | 0.1 | DrQ, DMC-GB |
| discount | 0.99 | DrQ |
| critic τ / encoder τ | 0.01 / 0.05 | DrQ, DMC-GB |
| actor & target update freq | 2 | DrQ, DMC-GB |
| IDM update freq / lr | 2 / 1e-3 | PAD |
| feature dim / hidden | 50 / 1024 | DrQ |
| replay capacity | 100k steps | DrQ |
| init random steps | 1000 | DrQ, DMC-GB |
| eval | every 10k frames, 10 episodes, deterministic (tanh μ) | DrQ |

## PAD-architecture source agent (`arch: pad`, `sfpa/pad_agent.py`)
This agent was added for a faithful PAD reproduction. With our DrQ+BN encoder, PAD at the original lr (1e-3) collapses the policy within one episode, so the PAD result there is a reproduction of the algorithm under a different network. We re-implemented the PAD network from the paper and the authors' default arguments; no code was copied.
- 100×100 renders. Training uses a random 84 crop; acting uses the center crop. Shifts are applied at 100×100, as in DMC-GB.
- 11 conv layers (32 ch, 3×3, first layer stride 2), no normalization. The first 8 layers are shared by the critic, the actor (detached, SAC-AE convention) and the IDM branch. The critic and the IDM branch each have their own last 3 conv layers and fc(100) → LayerNorm → tanh.
- The IDM head is an MLP(200 → 1024 → 1024 → A) without tanh, with MSE loss, trained every 2 steps at lr 1e-3. Everything else follows the DMC-GB/PAD defaults in `configs/walker_walk_pad.yaml`.
- PAD at test time (original protocol): a fresh Adam (the original checkpoint loader restores weights only, not optimizer state) on the IDM branch (8 shared + 3 own conv layers + fc) and the IDM head, lr 1e-3, batch of 32 random crops per step, policy reset each episode. This is `sfpa.adapt --scope all --pad_head 1 --resume_opt 0 --lr 1e-3 --reset`.
- Since the network has no BN, AdaBN and TENT are not defined for this agent. It is used only for the PAD reproduction and its no-adaptation baseline.
