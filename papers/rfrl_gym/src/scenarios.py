"""The published single-agent scenarios (Rosen et al. 2024, Table III and Sec. IV) as scenario dicts in the authors'
JSON format, plus a single-agent version of the follow-up paper's fixed-hop jamming scenario (Vangaru et al.,
Scenario 2; authors' file scenarios/test_scenario_marl_8.json on branch marl-dev, one of the two jammers).

The authors' repository does not ship the single-agent paper's scenario files. Channels that the paper does not state
are our choice: S1 constant entity on channel 3; S3 / S4 hop order 3,6,8,1,4,2,5,7,0,9 (the order of the repository's
test scenario extended with channels 0 and 9). The Stochastic Hopper of S3 / S4 uses channels 0 and 9 with equal
weights, and the Agile entity of S4 starts on a uniformly drawn channel."""

ALL = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
HOP_ALL = [3, 6, 8, 1, 4, 2, 5, 7, 0, 9]     # "moving through all channels non-sequentially" (order is our choice)


def _env(obs, rew, target=None):
    return {"num_channels": 10, "max_steps": 100, "observation_mode": obs, "reward_mode": rew,
            "target_entity": target}


PUBLISHED = {
    "S1": {"environment": _env("classify", "jam", "constant_1"),
           "entities": {"constant_1": {"type": "ConstantFreq", "channels": [3], "onoff": [1, 1, 0]}}},
    "S2": {"environment": _env("classify", "jam", "hop_1"),
           "entities": {"hop_1": {"type": "FixedHopFreq", "channels": [4, 4, 5], "onoff": [1, 1, 0], "rand_hop": 0}}},
    "S3": {"environment": _env("detect", "dsa"),
           "entities": {"hop_1": {"type": "FixedHopFreq", "channels": HOP_ALL, "onoff": [1, 1, 0], "rand_hop": 0},
                        "constant_1": {"type": "ConstantFreq", "channels": [5], "onoff": [1, 1, 0]},
                        "stoch_1": {"type": "StochasticHopFreq", "channels": [0, 9], "onoff": [1, 1, 0],
                                    "channel_weights": [0.5, 0.5]}}},
    "S4": {"environment": _env("classify", "dsa"),
           "entities": {"hop_1": {"type": "FixedHopFreq", "channels": HOP_ALL, "onoff": [1, 1, 0], "rand_hop": 0},
                        "constant_1": {"type": "ConstantFreq", "channels": [5], "onoff": [1, 1, 0]},
                        "stoch_1": {"type": "StochasticHopFreq", "channels": [0, 9], "onoff": [1, 1, 0],
                                    "channel_weights": [0.5, 0.5]},
                        "agile_1": {"type": "AgileFreq", "channels": ALL, "onoff": [1, 1, 0]}}},
    # follow-up Scenario 2, single agent (one jammer of the linear hopper); classify like the follow-up's agent_2
    "MA2": {"environment": _env("classify", "jam", "fixed_hop_freq_1"),
            "entities": {"fixed_hop_freq_1": {"type": "FixedHopFreq", "channels": [1, 2, 3, 4, 5, 6, 7, 8],
                                              "onoff": [1, 1, 0], "rand_hop": 0}}},
}

# Scenario used only by the tests: it exercises every entity type and every on/off / start / stop path.
KITCHEN = {"environment": {"num_channels": 8, "max_steps": 60, "observation_mode": "classify", "reward_mode": "jam",
                           "target_entity": "jam_1"},
           "entities": {"hop_1": {"type": "FixedHopFreq", "channels": [1, 1, 6, 2], "onoff": [1, 3, 2], "rand_hop": 0,
                                  "start": 3, "stop": 50},
                        "const_1": {"type": "ConstantFreq", "channels": [5], "onoff": [0, 2, 3]},
                        "stoch_1": {"type": "StochasticHopFreq", "channels": [0, 2, 7], "onoff": [1, 4, 1],
                                    "channel_weights": [0.2, 0.5, 0.3]},
                        "sconst_1": {"type": "StochasticConstantFreq", "channels": [4], "percent_on": 0.6},
                        "agile_1": {"type": "AgileFreq", "channels": [0, 1, 2, 3], "onoff": [1, 5, 2]},
                        "jam_1": {"type": "SimpleJammer", "channels": [0], "onoff": [1, 1, 0],
                                  "avoid_repeats": False, "start": 2}}}
