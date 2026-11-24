# Trackmania seed 2 policy diagnostic

Two frozen-policy attempts used the unchanged reward, nine actions, and a 2,500-step evaluation limit. Neither finished a lap. Both ended early.

The policy selected only center_gas and right_coast in these traces. No left steering or braking occurred. Lidar inputs changed and were finite; offline replay of the inputs reproduced every recorded action.

The best checkpoint was selected at 125,087 training steps (generation 52), although the training population continued to 251,564 steps. Later training did not replace this best-validation checkpoint.

The tanh action scores are saturated: the top two outputs differ by less than 0.000001 on every recorded decision. Small score differences determine whether the agent accelerates straight or coasts right. This is a numerical robustness concern, not proof of the sole cause of collisions.

The installed reward function ends attempts after more than 10 consecutive no-progress steps once past the first 70 steps (roughly 0.55 seconds at 20 Hz). That limits recovery from impacts. We did not change it.

These observations support inspecting action-output scaling and testing a fresh NEAT configuration before further extending the same population. A future experiment could use unsquashed output scores while retaining hidden-node nonlinearities, with a separate run and documented algorithm settings. Do not alter the saved benchmark policy. Any reward or action changes require a shared comparison protocol for all algorithms.

No direct collision sensor or video was captured. Speed drops and the user's visual observations support the wall-impact interpretation but are not a measured collision count. Detailed traces and analysis.json accompany this note.
