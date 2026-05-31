from gym.envs.registration import register
import tool.data_conversion.diffusion_policy.env.pusht

register(
    id='pusht-keypoints-v0',
    entry_point='envs.pusht.pusht_keypoints_env:PushTKeypointsEnv',
    max_episode_steps=200,
    reward_threshold=1.0
)