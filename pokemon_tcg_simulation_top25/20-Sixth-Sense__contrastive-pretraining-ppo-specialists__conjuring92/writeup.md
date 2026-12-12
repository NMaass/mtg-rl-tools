# [20th Place] Learning to Play Pokémon TCG

Action-Dynamics Contrastive Pre-training, PPO Specialists and Deck Mutation

- Leaderboard placement in this archive: **20** (Sixth Sense)
- Article authors: Raja Biswas
- Kaggle source: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/20th-place-learning-to-play-pokmon-tcg
- Kaggle write-up license: not specified in API response

---

This has been one of the most enjoyable Kaggle competitions I've participated in and one of the richest learning experiences! Thank you Kaggle and the Pokemon TCG for organizing such a unique challenge!

## Summary

My final submission used a Hydrapple-Meganium deck driven by a Transformer based policy (25M Params). Policy training followed four stages:

- Action-dynamics contrastive pretraining: For each sampled game state, multiple possible actions were applied with the game engine. The model learned to match each (state, action) pair to its resulting successor state. Purpose was to encode a wide range of gameplay dynamics into the model weighs, before attempting to learn gameplay strategy with RL.
- General PPO: The contrastive-pretraining checkpoint initialized a general policy trained for ~20M games against diverse opponent league containing imitation policies, historical PPO checkpoints and self-play opponents. Used ~4k decks at this stage.
- PPO Specialization: Separate policies were trained for different deck clusters (32 clusters), all initialized from the general PPO checkpoint. Checkpoints from different training stages of these specialist runs were retained as fixed opponents for the final Hydrapple deck training.
- Final Hydrapple PPO: The general PPO checkpoint also initialized a focused Hydrapple policy, which trained for another ~18M games against self-play + specialist opponents from the above step.

![](graphics/01-simulation-20th-Place-Learning-to-Play-Pokémon-TCG/02-Inline-image.png)

Finally, I used an agent loop to mutate decks from the public gameplay episodes to arrive at the final deck used for the selected submission.

![](graphics/01-simulation-20th-Place-Learning-to-Play-Pokémon-TCG/03-Inline-image.png)

## Model Architecture

The game state, recent-turn memory and gameplay engine action options are converted into a sequence of tokens and processed by a Transformer encoder. The model has ~25M parameters, with 8 encoder layers of hidden dimension 512 and 8 attention heads.

A contextualized `[GLOBAL]` token state is passed through an MLP to predict the the state value `V(s)`. The policy head scores complete legal actions, each composed of one or more engine-provided options, as shown in the image below. For each action, the corresponding contextualized option-token states are gathered, passed through a shallow decision encoder, mean-pooled and projected to a single logit. A softmax over the logits of all legal actions produces the policy distribution.

![](graphics/01-simulation-20th-Place-Learning-to-Play-Pokémon-TCG/04-Inline-image.png)

### Tokens

An observation is converted into a token sequence for model input. Different token types contain information on the current context, player states, Pokémon, cards, retained memory, attack/skill definitions and current action options.

Each token is constructed from sparse categorical and numerical features. For a Pokémon token, the representation can be grouped as:
- Static features: Token type, card identity and reusable card mechanics (e.g. evolution stage, resistance)
- Dynamic features: Current HP, attached Energy and status conditions.
- Address features: Owner, board area and slot.

 `e_{Pokémon}= e_{static} + e_{dynamic} + e_{address}`

Cards occupying the same physical space share the same (owner, area, slot) address. A Pokémon, its attached Energy and decision options targeting it can therefore connect through attention using their shared address features.

The current observation may omit information that was publicly revealed during earlier turns. Public observations and gameplay logs from the most recent three turns are therefore retained as memory tokens. The following 2 memory-token types were used:
- Event tokens: Represent attacks, HP changes and card movements from previous turns.
- Known-hidden card tokens: Retain the identity and owner of a card that was previously revealed and later returned to a hidden area. When the previous location of a known card becomes unreliable, its area is omitted while its identity is retained.

## Contrastive Pretraining

Public gameplay is concentrated around a relatively small set of popular decks. Many cards therefore receive limited exposure during regular gameplay training, creating a risk when an opponent introduces a rare card or a new technical variation.

To improve card and mechanics coverage, the policy encoder was first trained to model how actions change the game state. Strategic action preferences were learned later through PPO.

At each sampled decision point, the game state and random state were cloned before applying multiple legal actions independently with the game engine. The root state and selected action formed a query, while the resulting successor state formed its corresponding key.  Each query embedding was trained to retrieve its matching successor from the a given batch (in-batch negative during training). Successors generated by alternative actions from the same root provided hard negatives, while successors from other states provided additional in-batch negatives.

![](graphics/01-simulation-20th-Place-Learning-to-Play-Pokémon-TCG/05-Inline-image.png)

![](graphics/01-simulation-20th-Place-Learning-to-Play-Pokémon-TCG/06-Inline-image.png)

## General PPO

The contrastive-pretraining checkpoint initialized a general policy, which then learned gameplay strategy using PPO. Training used terminal rewards of +1 for a win, -1 for a loss and 0 for a draw. GAE propagated the final outcome across earlier decisions, followed by a clipped PPO update with value regression (MSE loss) and an entropy bonus (regularization).  The main PPO hyperparameters were:

```
Discount factor: γ = 1.0
GAE: λ = 0.90
PPO clipping: ε = 0.20
Effective batch size: 8,192
Learning rate: 5e-5
Entropy coefficient: 0.01
PPO epochs per rollout: 1
```
1 PPO round = 2048 games

As an ablation, 2 comparisons were used to understand the effect of initialization. As shown below,
- Representation pretraining learned faster than training from scratch.
- Representation followed by imitation learning provided a much faster initial improvement.
- Representation-only PPO eventually caught up with the imitation-initialized run after roughly 16M games.

![](graphics/01-simulation-20th-Place-Learning-to-Play-Pokémon-TCG/07-Inline-image.png)

The general policy trained with ~4K decks (3k derived from the Kaggle LB gameplay episodes + 1k synthetic decks generated with an LLM agent). Each rollout paired the current learner and a sampled learner deck against an opponent policy with its associated deck population. The opponent league included the current policy, previously promoted checkpoints, the incumbent, imitation policies, PPO policies trained earlier in the competition. 

Candidate checkpoints were periodically evaluated against the incumbent (previous best checkpoint) and promoted only when they achieved a winning rate of at least 52%. The final general checkpoint: round 9,500 after ~20M games and 51 promotions.

## PPO Specialization

General PPO provided broad gameplay knowledge, while deck-specific strategies required more concentrated training. Promising decks were grouped into 32 strategy-focused clusters. Each specialist policy was initialized from the General PPO checkpoint and trained independently for each cluster.

During specialist training 70% of learner decks were sampled from the target cluster and 30% were sampled from the general deck population.

Promoted checkpoints from multiple stages of each specialist run were retained together with their associated deck populations. These checkpoints formed a diverse fixed-opponent population for the final Hydrapple PPO training.

## Hydrapple-Meganium

General PPO initialized the final focused  Hydrapple-Meganium policy used in the selected submission. The learner-deck mix, opponent mix and training changes are summarized below.

![](graphics/01-simulation-20th-Place-Learning-to-Play-Pokémon-TCG/08-Inline-image.png)

## Deck Optimization

Deck optimization was performed through a LLM agent mutation loop, as mentioned in the Summary section. Each generation started from the current 60-card incumbent deck together with previously tested mutations and their measured gameplay outcomes.

The agent had access to tools for:
- Searching and inspecting cards
- Finding related attack routes and evolution lines
- Finding support cards for Energy supply, evolution setup, card access, mobility and recovery
- Analysing and registering complete decks with the game engine
- Inspecting gameplay trajectories from evaluated candidates.

More details on the final Hydrapple-Meganium deck optimization: https://gistpreview.github.io/?378e97240e749accf0f9663bec580a99

## References
- simjeg. (2026). 2nd Place Solution for Orbit Wars. Kaggle. https://doi.org/10.34740/KAGGLE/W/101513
- IsaiahP. 1st Place Solution - Scaling Reinforcement Learning to the Stars. https://www.kaggle.com/competitions/orbit-wars/writeups/1st-place-solution-scaling-reinforcement-learnin. 2026. Kaggle
