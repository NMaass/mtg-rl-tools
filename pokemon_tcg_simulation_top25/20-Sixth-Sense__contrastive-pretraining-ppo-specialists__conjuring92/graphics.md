# Graphics index: Sixth Sense (rank 20)

Method context: Action-dynamics contrastive pretraining, general and specialist PPO, and deck mutation.

Source article: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/20th-place-learning-to-play-pokmon-tcg

### Cover image

- Original image: [01-Cover-image.png](graphics/01-simulation-20th-Place-Learning-to-Play-Pokémon-TCG/01-Cover-image.png)
- Caption / alt text: Cover image
- Kaggle description: Write-up cover image
- Original source URL: https://www.kaggle.com/competitions/116727/images/header

**OCR text (best effort):**

```text
: Bates
pas
case
d,
```

### Inline image

- Original image: [02-Inline-image.png](graphics/01-simulation-20th-Place-Learning-to-Play-Pokémon-TCG/02-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: Finally, I used an agent loop to mutate decks from the public gameplay episodes to arrive at the final deck used for the selected submission. ![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2125251%2F355a805d86a11cfd37fbf1ebe561804d%2Fs2.png?generation=1789377995433900&alt=media)
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2125251%2Ff7ffc710ae1b4c8e12602608f548c243%2Fs1.png?generation=1789376656851244&alt=media

**OCR text (best effort):**

```text
Learn action dynamics — train a general policy — train specialists in parallel — train the final agent
neuen ry een geen nnn
1) REPRESENTATION LEARNING 2 ) GENERAL PPO 3) PARALLEL PPO SPECIALIZATION ra) FINAL HYDRAPPLE PPO
Learn how actions change the game state Initialized from Representation General PPO fans out into Start from the General PPO checkpoint
independent deck-cluster runs
GENERAL PPO CHECKPOINT TRAINING MIX
>| SUCCESSOR A GENERAL PPO
Action A SELSIA Learner policy 60% 40%
‘Self-play Frozen specialists
ROOT J ction >| SUCCESSORB aw
State S State S'B pPo train bs a CLUSTERA| |CLUSTERB) |CLUSTERC| |CLUSTERN p : x
training e@ e@ e@ e@
Action C PPO A PPOB PPO C PPON ” Ls
> SUCCESSOR C 7
State S'C ‘ HYDRAPPLE PPO
‘
OPPONENT POLICIES ’ Learner policy
Imitation policies sample frozen qpponents rained on the final deck cluste
,
CONTRASTIVE LEARNING Earlier trained policies FROZEN SPECIALIST POOL [ia
Positive pair: (State + Action, Successor) Quacntendpeseat deck-specific opponent policies
© positive pair @ hard negatives
PARALLEL TRAINING oe olicy
REPRESENTATION CHECKPOINT CeO ECKPOIN
```

### Inline image

- Original image: [03-Inline-image.png](graphics/01-simulation-20th-Place-Learning-to-Play-Pokémon-TCG/03-Inline-image.png)
- Caption / alt text: No caption supplied
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2125251%2F355a805d86a11cfd37fbf1ebe561804d%2Fs2.png?generation=1789377995433900&alt=media

**OCR text (best effort):**

```text
vw REPEAT FOR N GENERATIONS
GENERATION n AVAILABLE TOOLS
AGENT
search cards register_deck
@ Incumbent deck
inspect_cards inspect_evaluated_deck
@ Memory tool call esult
search _attack_route_mutations read_current_memory
search _support_options inspect_trajectory
TOOLS .
analyze_deck record_generation_memory
GENERATION n+1
UPDATE MEMORY
YES
GAMEPLAY (8K GAMES) PROMOTE
8 MUTATED DECK VALIDATE CANDIDATE DECK 32 DIVERSE Score renee TRA
PROPOSALS Mechanics + engine legality ; ; Cvs] OPPONENTS WIN RATE INCUMBENT?
+ Driver PPO Policy
sampled policy + deck, RETAIN
NO
```

### Inline image

- Original image: [04-Inline-image.png](graphics/01-simulation-20th-Place-Learning-to-Play-Pokémon-TCG/04-Inline-image.png)
- Caption / alt text: No caption supplied
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2125251%2F7c82732d93e4836da924174f7b39670d%2Fs3.png?generation=1789378828793940&alt=media

**OCR text (best effort):**

```text
VALUE POLICY
logit @j
= =
m(ao) n(@:) m(az)
[ MEAN POOL |
MLP SOFTMAX :
DECISION ENCODER
ACTION SPACE | GATHER
[ scons | ao = [0, 1] ai = [0, 1, 3], a2 = [3, 51) ——
. 7 XX / | [oprron 2] |
ai = [0, 1, 3]
TRANSFORMER ENCODER
8 LAYERS - WIDTH 512-8 HEADS - FFN 1024
TOKEN EMBEDDINGS
INPUT TOKENS POKEMON CARDS MEMORY DEFINITIONS OPTIONS
S S ~ (ro (som | = ~ — (| ‘oma, - ‘oman
```

### Inline image

- Original image: [05-Inline-image.png](graphics/01-simulation-20th-Place-Learning-to-Play-Pokémon-TCG/05-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: ![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2125251%2F4a82c590a2c5c777f53aa381b4d66394%2Fs5.png?generation=1789383970790713&alt=media)
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2125251%2Fc95c99450c25787aafa894c80157c1d4%2Fs4.png?generation=1789383959464168&alt=media

**OCR text (best effort):**

```text
Query: root state + action Key: successor state
Root state S Successor state Si
( {eopau )( si ke \Oo ke ) ( {etopay )( ke ») © option tox )
Ct 1) (\ Statetokens _) (Option tokens _ ) ae ( ]__) (\ Statetokens _) (__ Option tokens
Shared Transformer Shared Transformer
Contextualized option-token states
Contextualized successor [GLOBAL] state
Decision Encoder
```

### Inline image

- Original image: [06-Inline-image.png](graphics/01-simulation-20th-Place-Learning-to-Play-Pokémon-TCG/06-Inline-image.png)
- Caption / alt text: No caption supplied
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2125251%2F4a82c590a2c5c777f53aa381b4d66394%2Fs5.png?generation=1789383970790713&alt=media

**OCR text (best effort):**

```text
Contrastive similarity matrix SUCCESSOR KEYS
ROOTS ROOT T
k(S‘0) k(S‘1) k(S'2) k(T'o0) K(T'1) k(T’2)
a(S,Ao) e HN HN N N N
STATE-ACTION a(S,A1) HN | 8 | HN N N N
QUERIES
a(S,A2) HN HN e N N N
q(T,Ao) N N N e HN HN
a(T,Az) N N N HN HN e
@e matching successor same-root hard negative other batch negative
Training data
Sample a trajectory position Enumerate available actions Apply each action Successor states
fg > ,SCS™F
ce Se telesies cncromenen
NX 7S NX SF
```

### Inline image

- Original image: [07-Inline-image.png](graphics/01-simulation-20th-Place-Learning-to-Play-Pokémon-TCG/07-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: The general policy trained with ~4K decks (3k derived from the Kaggle LB gameplay episodes + 1k synthetic decks generated with an LLM agent). Each rollout paired the current learner and a sampled learner deck against an opponent policy with its associated deck population. The opponent league included the current policy, previously promoted checkpoints, the incumbent, imitation policies, PPO policies trained earlier in the competition. Candidate checkpoints were periodically evaluated against the incumbent (previous best checkpoint) and promoted only when they achieved a winning rate of at least 52%. The final general checkpoint: round 9,500 after ~20M games and 51 promotions.
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2125251%2Ff4ee4240ab11cd498951c9fff23857c0%2Fs6.png?generation=1789384335032730&alt=media

**OCR text (best effort):**

```text
Representation vs Scratch Representation vs Imitation
—— Representation —— Scratch —— Representation —— Representation + Imitation

20% 75%
an na
2 15% 2
2 2

5 § 50%
a a
Qa Qa
° °
3 3
10% &
= =
8 $
2 a

£ B 25%
£ £
Ss 5% =

0% 0%

fe} 100 200 288 fe) 2,000 4,000 6,000 8,000
PPO training rounds PPO training rounds
```

### Inline image

- Original image: [08-Inline-image.png](graphics/01-simulation-20th-Place-Learning-to-Play-Pokémon-TCG/08-Inline-image.png)
- Caption / alt text: No caption supplied
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2125251%2F19d29e37404da641123dff3af91d4399%2Fs7.png?generation=1789385400980414&alt=media

**OCR text (best effort):**

```text
GENERAL PPO R9500 initialize
HYDRAPPLE PPO SPECIALIZATION
~20M games
LEARNER DECK MIX OPPONENT MIX
70% Hydrapple-focused decks 60% Current-line opponents
100 decks - includes final Hydrapple deck mirror - previous incumbents - incumbent
General deck region Spssiellist er TEAAIENES
| 30% aces 40% all specialist policies + paired decks
weakness matchups adaptively upsampled
TRAINING CHANGES FROM GENERAL PPO
Learning rate 5e-5 > 2e-5 Effective batch 8,192 — 12,288 Games per round 2,048 — 3,072
5,625 rounds - 17.3M new games - ~37.3M cumulative games
```

