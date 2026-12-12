# Graphics index: Majkel1337 (rank 12)

Method context: A 20M-parameter Transformer trained with PPO for 11B steps across nearly 5,000 decks, then fine-tuned on each submitted deck with a two-network method.

Source article: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788197347997

### Cover image

- Original image: [01-Cover-image.png](graphics/01-strategy-Self-Play-RL-for-the-Pokémon-TCG-12th-Place-Solution/01-Cover-image.png)
- Caption / alt text: Cover image
- Kaggle description: Write-up cover image
- Original source URL: https://www.kaggle.com/writeup-links/194896/images/cropped

**OCR text (best effort):**

```text
Token encoder (per card) Transformer + heads (all tokens)
Input: one card in one zone _
(card id + 59 static card features) Inputs: up to 517 tokens per decision
Card embedding my zones (160) opponent zones (160) CLS (1) scratch (4) options (=192)
shared table, d=512 | | | | |
Static features (59) l+(+) Transformer encoder
Linear > d=512 6 layers - 4 attention heads - d=512 - FF 1024 - =20M parameters
Zone embedding Outputs:
one per zone, d=512 ras L] OOOO.
+ h per option token |
token, d=512
Value head (Linear on hes) Policy head (pointer)
Vs) €[-1, ‘one logit per option + SUBMIT > softmax
Extra embeddings added on top
Pokemon in play: pre-evolutions, tool,
attached energy, damage counters
Ce [Ty state tokens (321): decks, hands, in-play pokemon, stadiums, discards + CLS
[[] learned tokens: CLS carries 19 game scalars, 4 scratch tokens are pure workspace
Output: one token per card, shape (512,) [[] eption tokens (<192): one per legal action the engine lists this turn
```

### NN Architecture

- Original image: [02-NN-Architecture.png](graphics/01-strategy-Self-Play-RL-for-the-Pokémon-TCG-12th-Place-Solution/02-NN-Architecture.png)
- Caption / alt text: No caption supplied
- Original source URL: https://www.kaggle.com/writeup-links/194896/images/original

**OCR text (best effort):**

```text
Token encoder (per card) Transformer + heads (all tokens)
Input: one card in one zone .
(card id + 59 static card features) Inputs: up to 517 tokens per decision
Card embedding my zones (160) opponent zones (160) CLS(1) — scratch (4) options (=192)
shared table, d=512 \ | | | | |
Static features (59) (+) Transformer encoder
Linear > d=512 6 layers - 4 attention heads - d=512 - FF 1024 - 20M parameters
Zone embedding / Outputs:
one per zone, d=512 has O OOOO -
t h per option token t
token, 522 | Value head (Linear on hes) Policy head (pointer)
V(s) € [-1, 1] one logit per option + SUBMIT > softmax
Extra embeddings added on top
Pokemon in play: pre-evolutions, tool,
attached energy, damage counters
Option tokens: source + target card, tate tok 321): decks, hands, in-pl kK tadi di di cls
attack / ability, option type, attributes oO state tokens ( ): decks, hands, in-play pokemon, stadiums, discards +
| learned tokens: CLS carries 19 game scalars, 4 scratch tokens are pure workspace
Output: one token per card, shape (512,) oO option tokens (=192): one per legal action the engine lists this turn
```

### Network architecture

- Original image: [03-Network-architecture.png](graphics/01-strategy-Self-Play-RL-for-the-Pokémon-TCG-12th-Place-Solution/03-Network-architecture.png)
- Caption / alt text: Network architecture
- Nearby article context: Each action in a turn is determined by one forward pass through a 20M parameter transformer model. A single card-embedding table is shared by every stream, so whatever the net learns about a card in one zone transfers to all the others. A nice property of transformers is that without positional embeddings they are order invariant, which is something we want in our model, since the order of cards, for example in hand or on bench, doesn't matter. The location of each card is determined entirely by the "zone" embedding. The value head reads the CLS token. The policy head scores the option tokens plus a `SUBMIT` logit to end the turn.
- Original source URL: https://raw.githubusercontent.com/Michal1337/pkmn-kaggle/main/nn_architecture.png

**OCR text (best effort):**

```text
Token encoder (per card) Transformer + heads (all tokens)
Input: one card in one zone .
(card id + 59 static card features) Inputs: up to 517 tokens per decision
Card embedding my zones (160) opponent zones (160) CLS(1) — scratch (4) options (=192)
shared table, d=512 \ | | | | |
Static features (59) (+) Transformer encoder
Linear > d=512 6 layers - 4 attention heads - d=512 - FF 1024 - 20M parameters
Zone embedding / Outputs:
one per zone, d=512 has O OOOO -
t h per option token t
token, 522 | Value head (Linear on hes) Policy head (pointer)
V(s) € [-1, 1] one logit per option + SUBMIT > softmax
Extra embeddings added on top
Pokemon in play: pre-evolutions, tool,
attached energy, damage counters
Option tokens: source + target card, tate tok 321): decks, hands, in-pl kK tadi di di cls
attack / ability, option type, attributes oO state tokens ( ): decks, hands, in-play pokemon, stadiums, discards +
| learned tokens: CLS carries 19 game scalars, 4 scratch tokens are pure workspace
Output: one token per card, shape (512,) oO option tokens (=192): one per legal action the engine lists this turn
```

### Archetype share under uniform vs tf-idf sampling

- Original image: [04-Archetype-share-under-uniform-vs-tf-idf-sampling.png](graphics/01-strategy-Self-Play-RL-for-the-Pokémon-TCG-12th-Place-Solution/04-Archetype-share-under-uniform-vs-tf-idf-sampling.png)
- Caption / alt text: Archetype share under uniform vs tf-idf sampling
- Nearby article context: The resulting distribution cut the Dragapult and Alakazam shares roughly in half in favour of the more unique decks. I suspect that there are multiple solutions to this problem. However this one was so simple and elegant that I couldn't resist using it.
- Original source URL: https://raw.githubusercontent.com/Michal1337/pkmn-kaggle/main/tfidf_sampling.png

**OCR text (best effort):**

```text
Uniform sampling over the 4941 lists
30
27.1
25
2 22.6
8 20
&
2
11.0
£10
5 6.7 6.5
5 3.9 3.8 3.6 3.4 3.2 29 27 27
0
No so “° 6 de e Co) ie \2 ye 2 ‘S so
PO go yA gh og 7 ego eA™ o™
“ We eh vo? yee? WN ges* wr oF TF
yer 20° w a? ie?
«oo >) we
TF-IDF weighted sampling
41.6
40
RY
$ 30
&
a
‘S 20
2
& 1.2
10 6.6 6.2 55 45
3.8 4.2 3.6 : 3.6 26 3.6 3.1
0
it ae ae xo QE ao? yes at 4 oe oP oo Os
yo wor aw oo wo oo al ro go yor" os go? yo
yes yo’ ye? Ww? os wr eS
yer 20° w a? ie?
«oo >) we
```

### Head-to-head progress against the frozen 3B checkpoint

- Original image: [05-Head-to-head-progress-against-the-frozen-3B-checkpoint.png](graphics/01-strategy-Self-Play-RL-for-the-Pokémon-TCG-12th-Place-Solution/05-Head-to-head-progress-against-the-frozen-3B-checkpoint.png)
- Caption / alt text: Head-to-head progress against the frozen 3B checkpoint
- Nearby article context: As a second way of evaluation I used the Kaggle LB. Even small gains on my private eval translated into good progress on the LB. I hit and held rank 1 for multiple days on many occasions. First with Alakazam, later with Mega Lopunny as a counter to the Grimmsnarl wave, and later with Mega Lucario as a counter to Mega Lopunny. Those results confirmed that my agent was improving and could play different decks relatively well. Throughout training I also saved the result of every training game played. This gave me results from about 50M games and let me gauge the strong decks quite well. ![Winrate of the best list per archetype over the training run](https://raw.githubusercontent.com/Michal1337/pkmn-kaggle/main/matchup_progress.png) For basically the entire training run the two outstanding archetypes were Alakazam and Dragapult. I decided that my two final decks would come from these two arc
- Original source URL: https://raw.githubusercontent.com/Michal1337/pkmn-kaggle/main/h2h_progress.png

**OCR text (best effort):**

```text
Head-to-head progress against a frozen checkpoint (2000 games per point)
0.65
0.60
€
0.55
2
x
o
vo
n—
a ea aes
a
ira)
vo
s
5
w 0.45
5
2
vo
>
2 0.40
g
£
=
0.35
0.30
2 4 6 8 10
Training steps, billions
```

### Winrate of the best list per archetype over the training run

- Original image: [06-Winrate-of-the-best-list-per-archetype-over-the-training-run.png](graphics/01-strategy-Self-Play-RL-for-the-Pokémon-TCG-12th-Place-Solution/06-Winrate-of-the-best-list-per-archetype-over-the-training-run.png)
- Caption / alt text: Winrate of the best list per archetype over the training run
- Nearby article context: For basically the entire training run the two outstanding archetypes were Alakazam and Dragapult. I decided that my two final decks would come from these two archetypes.
- Original source URL: https://raw.githubusercontent.com/Michal1337/pkmn-kaggle/main/matchup_progress.png

**OCR text (best effort):**

```text
Best single list per family
0.85
0.80 WAI Oy
o78 CO
ran
. See <N\
& 0.70 a wf BS —/> oN aS CSS
& ~ a
5 ZX RQ>—— <)
2
x 0.65
&
ro
£
© 0.60
=
0.55
—— Dragapult —— Mega Kangaskhan
0.50 —— Alakazam — Crustle
—— Mega Lucario —— N’s Zoroark
— Archaludon —— Mega Starmie
0 2 4 6 8
Training steps, billions
```

### Finetunes vs the frozen generalist opponent

- Original image: [07-Finetunes-vs-the-frozen-generalist-opponent.png](graphics/01-strategy-Self-Play-RL-for-the-Pokémon-TCG-12th-Place-Solution/07-Finetunes-vs-the-frozen-generalist-opponent.png)
- Caption / alt text: Finetunes vs the frozen generalist opponent
- Nearby article context: The submission agents are Net A checkpoints from both finetunes.
- Original source URL: https://raw.githubusercontent.com/Michal1337/pkmn-kaggle/main/ft_progress.png

**OCR text (best effort):**

```text
Finetunes vs the frozen generalist opponent (2000 games per point)
—e— Alakazam shipped

0.60 7 —®— Dragapult+Dusknoir

0.59
S 0.58
ov
no}
2
= 0.57 shiphed
vo
=
5
B 0.56
=
gL sone @eosesescese== ae enone eee Se 2S ee ee ee Oe eee nes ene Sees se nee eesene sso eserseeseeressesssesesese====
ig
ee
= genefalisbasefines

0.54

0.53

0.52

0.0 0.5 1.0 15 2.0 2.5 3.0
Finetune steps, billions
```

### Final submissions over the last 11 days of evaluation

- Original image: [08-Final-submissions-over-the-last-11-days-of-evaluation.png](graphics/01-strategy-Self-Play-RL-for-the-Pokémon-TCG-12th-Place-Solution/08-Final-submissions-over-the-last-11-days-of-evaluation.png)
- Caption / alt text: Final submissions over the last 11 days of evaluation
- Original source URL: https://raw.githubusercontent.com/Michal1337/pkmn-kaggle/main/lb_final_two_weeks.png

**OCR text (best effort):**

```text
Final submissions over the last 11 days of post-deadline evaluation
1250 — Alakazam submission
—— Dusknoir submission
1200
§ 1150
5
a
ao
a
1100
1050
1
5
x
fot
£10
£
S
2
15
20
Aug 22 Aug 23 Aug 24 Aug 25 Aug 26 Aug 27 Aug 28 Aug 29 Aug 30 Aug 31 Sep 01
```

