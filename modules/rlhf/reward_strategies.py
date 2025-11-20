from modules.rdkit import validity_filter
from modules.utils import mprint

def get_stateful_rewarding_strategy(trainer_state, scoring_functions, config, scoring_function_state):

    def lexicographic_order_reward(completions, **kwargs):
        """ Sequential rewards with penalties """
        current_step = trainer_state[0].state.global_step
        rewards = []
        for c in completions:
            reward = 0.0
            validated_smiles = validity_filter(c)
            if validated_smiles is not None:
                    # Change reward function
                    if scoring_function_state["patience"] == 0:
                        scoring_function_state["patience"] = config.lex_patience
                        scoring_function_state["reward_idx"] = min(len(scoring_functions)-1, scoring_function_state["reward_idx"] + 1)
                        mprint(f"[+] Changing reward function, idx: {scoring_function_state['reward_idx']}")
                    # Compute score
                    # current task
                    property_score = scoring_functions[scoring_function_state["reward_idx"]]["rm"](validated_smiles)
                    property_name = scoring_functions[scoring_function_state['reward_idx']]['name']
                    reward += property_score
                    print(f"{property_name}={property_score:.2f} ; ", end='')
                    # prev tasks penalty
                    penalty = 0.0
                    for idx in range(scoring_function_state["reward_idx"]):
                        property_score = scoring_functions[idx]["rm"](validated_smiles)
                        property_name = scoring_functions[idx]['name']
                        min_penalty = max(0, config.lex_thresholds[idx][0] - property_score)
                        max_penalty = max(0, property_score - config.lex_thresholds[idx][1])
                        penalty += config.lex_penalty_weights[idx] * (min_penalty + max_penalty)
                        print(f"{property_name}={property_score:.2f} ; ", end='')
                    reward = reward - penalty
            rewards.append(reward)
        # Patience
        avg_reward = sum(rewards) / len(rewards)
        if avg_reward <= scoring_function_state["best_reward"]:
            scoring_function_state["patience"] -= 1
            mprint(f"[+] Updated patience = {scoring_function_state['patience']}")
        else:
            scoring_function_state["patience"] = config.lex_patience
            scoring_function_state["best_reward"] = avg_reward
            mprint(f"[+] Reset patience")
        return rewards

    def multi_reward(completions, **kwargs):
        """ Weighted average of scoring functions with diversity_reward as multiplying factor """
        current_step = trainer_state[0].state.global_step
        rewards = []
        for c in completions:
            reward = 0.0
            diversity_multiplier = 1.0  # Default to 1.0 (no effect)
            validated_smiles = validity_filter(c)

            if validated_smiles is not None:
                print(f"SMILES: {validated_smiles} ; ", end='')
                # First, calculate the sum of all non-diversity rewards
                for r in scoring_functions:
                    if r["name"] != "DiversityReward":
                        score = r["rm"](validated_smiles)
                        weighted_score = r["weight"] * score
                        reward += weighted_score
                        print(f"{r['name']}={score:.2f}*{r['weight']}={weighted_score:.2f} ; ", end='')

                # Then, calculate the diversity multiplier
                for r in scoring_functions:
                    if r["name"] == "DiversityReward":
                        score = r["rm"](validated_smiles)
                        diversity_multiplier = r["weight"] * score
                        print(f"{r['name']}={score:.2f} (multiplier) ; ", end='')
                        break # Stop after finding the diversity reward
                
                # Apply the diversity multiplier to the final additive reward
                reward *= diversity_multiplier
                print() # Newline for cleaner logging

            rewards.append(reward)
        return rewards

    def single_reward(completions, **kwargs):
        """ Single scoring function """
        current_step = trainer_state[0].state.global_step
        rewards = []
        for c in completions:
            reward = 0.0
            validated_smiles = validity_filter(c)
            if validated_smiles is not None:
                rm = [r["rm"] for r in scoring_functions if r["name"] == config.tasks[0]][0]
                reward = config.direction * rm(validated_smiles)
            rewards.append(reward)
        return rewards

    if config.strategy == "lexicographic":
        return lexicographic_order_reward
    
    elif config.strategy == "multi":
        return multi_reward
    
    elif config.strategy == "single":
        return single_reward

    raise ValueError(f"No valid rewarding strategy selected: {config.strategy}")

