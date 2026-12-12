# Graphics index: Azat Akhtyamov (rank 10)

Method context: Imitation learning followed by reinforcement learning on a Dragapult agent.

Source article: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787057147099

### Cover image

- Original image: [01-Cover-image.jpeg](graphics/01-strategy-10th-Place-From-Imitation-to-RL-with-Dragapult/01-Cover-image.jpeg)
- Caption / alt text: Cover image
- Kaggle description: Write-up cover image
- Original source URL: https://www.kaggle.com/writeup-links/195090/images/cropped

**OCR text (best effort):**

```text
Card relationships Legal options
Card tokens - 128D
Attachments, evolution, effects Request type + involved cards
Text-initialized embeddings
Printed properties + mechanics
Current state + active effects
Board encoder SS Option encoder
Card-link updates Cross-attention to board
Game + player tokens
LEY + board self-attention + option self-attention
Turn, restrictions, pending effects ro

1

i Context token Option tokens

1
pe | x
1 Identity head tt A 8g
H ya Autoregressive decoder ®
1 eect 3
1 Team + submission token q Value head - PPO only C I selfattenti 6
{ Imitation only « off in RL : _ a 3
f - ptions 2
Fe ee 128 > 1281 Masked option / STOP scores

Vis) « expected return Legal option or STOP
```

### Architecture

- Original image: [02-Architecture.jpeg](graphics/01-strategy-10th-Place-From-Imitation-to-RL-with-Dragapult/02-Architecture.jpeg)
- Caption / alt text: No caption supplied
- Original source URL: https://www.kaggle.com/writeup-links/195090/images/original

**OCR text (best effort):**

```text
Card relationships Legal options
Card tokens - 128D
Attachments, evolution, effects Request type + involved cards
Text-initialized embeddings
Printed properties + mechanics
Current state + active effects
Board encoder code Option encoder
Card-link updates Cross-attention to board
Game + player tokens
Play + board self-attention + option self-attention
Turn, restrictions, pending effects ;7e
I
I

nea ar .
Identity head r . §
io Autoregressive decoder w
L_! 3
i Team + submission > token 1 Value head - PPO only ; s
| ner : I Causal self-attention
Imitation only - off in RL | . : =
i | Cross-attention to options o
TO 128 > 128>1 Masked option / STOP scores

V(s) - expected return Legal option or STOP
```

### Validation

- Original image: [03-Validation.png](graphics/01-strategy-10th-Place-From-Imitation-to-RL-with-Dragapult/03-Validation.png)
- Caption / alt text: No caption supplied
- Original source URL: https://www.kaggle.com/writeup-links/195091/images/original

**OCR text (best effort):**

```text
Performance across the four training stages
Same fixed baseline and match schedule Step 4 - selected deck
90 -
=@— All 313 decks - 20,032 games/checkpoint 100 -
=@= Selected deck - 64 games/checkpoint 79.69% 26/32 25/32
80 - 81.25% 78.12%
_ 70.31% 734
& 70 -
& 60.94%
© : 50 -
c 60-
= 54.69%
= 57.73%
9 . ‘oO
50 - 56.57% 56.04% 25 -
47.40%
40 - 0-
Step 1 Step 2 Step 3 Step 4 Starts first Starts second
cycle 1,000 cycle 1,500 cycle 600 cycle 1,500
Sequential stages, not controlled ablations. Opponents: 16 conditioned versions of one frozen imitation model.
```

