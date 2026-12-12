
## Learn, Adapt, Explain: A High-Speed Population-Based AI System for Pokémon TCG

Source: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/learn-adapt-explain-population-based-ai-system

### Cover image

- Original image: [01-Cover-image.png](graphics/01-strategy-Learn-Adapt-Explain-A-High-Speed-Population-Based-AI-System-for-Pokémon-TCG/01-Cover-image.png)
- Caption / alt text: Cover image
- Kaggle description: Write-up cover image
- Original source URL: https://www.kaggle.com/writeup-links/194569/images/cropped

**OCR text (best effort):**

```text
A Population-Based Learning Ecosystem
@ Expert Replays {2} GBDT Teacher (3) TransformerDistilation fill C)) Population-Based PPO
100-1,000, Lear action preferences 1M parameters 20-40 opponent polices
ee Generate 15K-30K games tntaize Policy + Value 5,000 matches /cycle
SS “2... ‘eam ep acton refrencs {enya
(IF et farklegl canes ang GOT (wD) ae Deere
Pepe) selected action s)
secs ma") (@) 2 ot
ge 82 om 88
Generate games with teacher ee ee || |v ||
Leadetoad Maman insted ates | bere maton pes
ets experts 2 I St
sian @ (ES). CHa ull (332 ¢..
recorded rom esderbeard (@) Wee © Tednacompact Tansfomer || EPTA OTE EEC) Ber,
|: ach replay contains observa Generate 15K-30K games Iiaze the ction poe and ae aes
eters _ tne deci are falcons, Oe Orie ae
ao
"C++ simulation and inference » OpenBLAS + AVX2 D
( Se ne RENCE DUTIE ET SPCR OS SN oy oc SESS ge SESE IEE)
(> Expert Review & Development £} Internal Evaluation
Vimneerieiew |(ledetuadametganetends|( Codrgages | 320 agents «22M matches Ratings - Uncertainty + Matchup results
Sn  tattpas + Sqpottenedeip a ets oe) Seen nd ees
2° bapa (ull Siatpencgreres|| (QB) 5 neenrteoes ates 6606 @ sree. Rien
‘Some UID Se (gp) eon | eg Meee GG) Smee
: : = fete nea 2 © var conto
Resting devdopmen cokes Siew ime ee OR Ras
& Estate svergth od sce.
( |} | 6 amine mathup-speci strengths and weaknesses, ete |
```

### Figure 2: 980,916 parameters, up to 120 tokens, learned STOP. Option results are concatenated to stem input and independently projected and added to stem output. Policy query = linear(query_input); inference selects the highest valid logit.

- Original image: [02-Figure-2-980-916-parameters-up-to-120-tokens-learned-STOP.-Option-results-are-concatenated.png](graphics/01-strategy-Learn-Adapt-Explain-A-High-Speed-Population-Based-AI-System-for-Pokémon-TCG/02-Figure-2-980-916-parameters-up-to-120-tokens-learned-STOP.-Option-results-are-concatenated.png)
- Caption / alt text: No caption supplied
- Original source URL: https://www.kaggle.com/writeup-links/194554/images/original

**OCR text (best effort):**

```text
Transformer Policy / Value Model Architecture
1. Input Token Design 2. Shared Encoder 3. Pointer Policy
Observation (Game State) Independent stems for each token type fists
Global Board Zone Option 32-d option global option hidden states STOP
stem stem stem stem result features hidden (valid options only) hidden
Global ]{ Board ]{ Zone |{ Option ]{ sToP —
token token token token token {et 128)) Go = 128) | +128) Geo 128) copa sven fre = ae aaa
Token order: [Global] [Board x max 12) [Zone x 6) [Option x max 100) {stor} ]| | |(__GeLU_}|](__cetu_)}|(_cewv_) 32 128 "+ selected_option hidden_sum
projection + step_embedding(min(selected_count, 5))
= (128 + 128) (128 + 128) (128 - 128) | || (128 + 128)
1+12+6+100+1=120 ‘Added to candidate = each option token + STOP token
Global | One token {LayerNorm| option token # candidates = valid options + STOP
token | Inpstwidth 128 = 96 generic + 2 16 deck embeddings Scoring
teed eta edt hade adel ied logit = dot(query, Key(candidate)) / V128 + candidate. bias
Up to 12 Token type embeddings (5 types) added Masking Output
Board | input width 144 = 96 generic + 3 x16 (global / board / zone / option / STOP) * mask invalid options candidate logits
token | Includes active card, attached cards, and evolution / ‘* mask already-selected options ere
board information mask STOP before select_min & probabilities
a ‘* terminate when select, max is reached
Zone | input width 64 = 48 generic + 16 6-layer shared Transformer Encoder
token y
Includes hand, trash, side / belief, and . . .
copponent-trash information Block x 6 4. Distributional Value
“on | Up to 100 Pre-LN ~ Multi-Head Self-Attention
Option | input width 144 = 96 generic + 16 + 32 (4 heads, d_model=128, head_dim=32, dropout=0) —> Residual final | (—Grear i
token | includes 32-d result features such as damage, KO, global 1985 96 96 251 1°) Softmax
rize, win, hand/de rd che i os
ee vn a ected nee Pre-LN > FFN 128 > 256 > 128 (GELU) — Residual hidden i ;
stop | 1 ae ;
Leamable parameter, 128 dimensions 51 bins, support = [-1, 1]
[-cr} token | Represents the candidate to end selection (s)=Zpizi
|B cckentsiemansic oes Final LayerNorm Note: use the expectation as the value
5. Key Constants / Parameter Counts
Key constants (hyperparameters) Parameter breakdown (exact counts)
model width | Transformer | heage |, head FEN hidden |||{ deck embedding | 512 || token type embeddings (5 types) 640 |{ policy head total 33,921
d.model | blocks | dimension | dimension 1-55 oa I st paramets 128 |) * Wer Projection 16,512
wo | ¢ | 4 | 2 | 26 | aoe 4 | Sarat = hana | 1 H/o 16512 ||| Total parameters =
deck embedding | max board ‘max option * global stem 33,280 || resultdelta: 32128 1224 ||» candidate bias 129
deck slots | width count onecount | “count _||| «board stem 35,328 || Transformer block x 6 794,880 || _* stePembedding | 768_| 980 91 6
a | 16 12 | 6 100 It ogee 25,088 (1 block = 132,480) value head total 17,331 ’
value bins schema version | © option stem 35,328 * Linear 128 -» 96 12,384
| 3 ie | aca _— | final LayerNorm 256 © Linear 96 > 51. 4947 |
```

### Figure 3: Each cycle collects 5,000 matches and updates the model using 131,072 decisions. CPU collection time and GPU update time refer to separate processing stages.

- Original image: [03-Figure-3-Each-cycle-collects-5-000-matches-and-updates-the-model-using-131-072-decisions.-.png](graphics/01-strategy-Learn-Adapt-Explain-A-High-Speed-Population-Based-AI-System-for-Pokémon-TCG/03-Figure-3-Each-cycle-collects-5-000-matches-and-updates-the-model-using-131-072-decisions.-.png)
- Caption / alt text: No caption supplied
- Original source URL: https://www.kaggle.com/writeup-links/194555/images/original

**OCR text (best effort):**

```text
Population-Based PPO Training Cycle
1. CPU Rollout Collection 2. Rollout Data | 3. GAE Computation | 4. GPU PPO Update 5. Weight Export
Current ege es)
Transformer| VS @ @ @ > iis » A »> GPU »> Model > C++
i aaa aad ‘i Inference
policy 20-40 opponent ozs —— Weights
policies
@ The current Transformer @ Record states, selected @ Compute advantages @ Update the policy, value head, @ Export the updated model
policy plays against a weighted actions, old action log and returns. and embeddings. weights for C++ inference.
papuletion of 20-40 opponent probabilities, old value ©  ‘Discountfactor: @ Batch size: 1,024 decisions. © Use the new policy for
Ps po estimates, and terminal gamma = 1.0. @ Optimizer updates: 128. the next rollout cycle.
@ Opponent weights reflect win/draw/loss outcomes. a
5 @ Total decisions used for
metagame frequency, opponent @ GAE parameter: the update: 131,072.
strength, and difficult matchups. e oe ine coleated data lambda = 0.99. exons ae " os ‘
arning stage. .
@ Collect 5,000 matches Ce eee ae - es P .
er cycle. @ Update time: approximately
. ; : vot 10-15 seconds on one
@ Game simulation, feature i
extraction, policy inference, single GPU.
action sampling, and rollout SS ey
recording run in C++. H @ Learning rate is calibrated to a global |
@ Inference uses OpenBLAS ag of approximately 0,004. 1
and AVX2. | @ Calibration is performed when the |
a E , starting checkpoint or opponent — |
@ Collection time: approximately | distribution changes; itisnota |
50-60 seconds on 32 vCPU, | per-cycle early-stopping rule. |
or 30-40 seconds on 64 vCPU. Ce ae ee
Current policy for the next cycle
Base policy: 300-2,500 cycles (1.5M-12.5M matches)
```

### Figure 4: Experts trained independently from the base are selected according to the opponent's revealed key cards. Unknown matchups or insufficient information use the base, and only one selected checkpoint runs for a decision.

- Original image: [04-Figure-4-Experts-trained-independently-from-the-base-are-selected-according-to-the-opponen.png](graphics/01-strategy-Learn-Adapt-Explain-A-High-Speed-Population-Based-AI-System-for-Pokémon-TCG/04-Figure-4-Experts-trained-independently-from-the-base-are-selected-according-to-the-opponen.png)
- Caption / alt text: No caption supplied
- Original source URL: https://www.kaggle.com/writeup-links/194556/images/original

**OCR text (best effort):**

```text
° eae
From A Base Policy to Matchup Specialists
4 4 . . s, ee
1. Expert Trainin g Train multiple matchup-specific policies from a common base model
Matchup A Expert A Policy collection:
fr ae) ( a) a
Copythesame | emesis | gi. contrue reo Separate nimi (@) base + 6-7 Experts
‘checlpoint | ch age independent and checkpoint — =
~ ae ectpoint || EN rat l (6) | ]
Trained base
mara = a —-.
=1M\parameters| Copy the same Increase the Separate optimizer (©) 4
=) trained base training weight ce) Continue PPO > SE states, rollout data, Besealcy | Expert A)f\ExpertB fl Expert C
(@) checkpoint oitelaoe independently and checkpoint (0) (IM params) |
———————————
(@) Matchup C Expert C (@)
“y eee eee
Copy the same wW goeetie ce eo It Separate optimizer (@) (os)
ehaltee raining weight re): Continue P Panta nad
=) checkpoint ciel independently J ‘and checkpoint Expert D penis Expert F é
coo Additional matchup experts trained in the same way --- J ! Each Expert is a complete
5 = Transformer checkpoint.
© Approximately 300 additional PPO cycles per Expert
© Approximately 1.5M matches per Expert
Available checkpoints
° °
2. Po li cy Se lecti on Use the base policy at first, then switch to a matchup specialist when possible
" : Observe revealed Check for a recognized } Run the selected Choose a Continue
(1) Match begins (2) Uselbase/policy (3) opponent cards (4) deck archetype (vy) Ree Sa ; (5) ccanetorned (6) legal action (7) the match
ee Select the om
= Pp a =
a © Pament’ nan -
jeeuueue) (e) © orireticent orton Coessas)
Ul Sea in At
4 © Observe opponent's Examples revealed Abra, Kadabra Select one legal
. aba 4 ne, fovea a tpubicinto) | | "Gr Alakazam identifies the Continue with Q eens action forthe .. eae rose
information yet for early decisions, || * Garesayeaddeove time Alakazam matchup. thebasepokey — (@) ||| ‘gameenaine. policy.
Observe revealed opponent cards (repeat at later decisions)
Additional © Routing uses revealed key cards. © Only the selected checkpoint runs for each decision. © Routing selects whole models, |
tional notes | © Opponent hidden hand and deck contents are not accessed. © Expert outputs are not averaged. | Not experts inside Transformer layers. |
```

### Figure 5: Strength and uncertainty estimates from match outcomes guide opponent selection. Clusters, distributions, and website views are schematic. The bottom shows automation from GitHub through evaluation to publication.

- Original image: [05-Figure-5-Strength-and-uncertainty-estimates-from-match-outcomes-guide-opponent-selection.-.png](graphics/01-strategy-Learn-Adapt-Explain-A-High-Speed-Population-Based-AI-System-for-Pokémon-TCG/05-Figure-5-Strength-and-uncertainty-estimates-from-match-outcomes-guide-opponent-selection.-.png)
- Caption / alt text: No caption supplied
- Original source URL: https://www.kaggle.com/writeup-links/194557/images/original

**OCR text (best effort):**

```text
Adaptive Population Evaluation
1. Ada ptive Evaluation Allocate a limited match budget adaptively, estimate strength and uncertainty, and retain full matchup records.
(1) Registered Agent Population 2) Adaptive Matchmaking (3) Parallel Internal Matches (4) Cumulative Match History (5) Bayesian Bradley-Terry
A G@ conpetve Up to 5,000 matches per new agent W/D/L = Match counts «Errors «Steps |_| strength + uncertainty ] {Win-rate profile weighting}
(@) matchups = 5
is e* . ORO) @.@ OReROM w]
Boag Saltese (es |
= q ear ez |
ll 2.0 || Or @ Oe @ ee
320 agents —_—_- ©vwe@ . i:
2M secirnaleted ratches ae © Fit a Bayesian Bradley-Terry model
@ Select matchups using current eee to accumulated results. |
=H as rating estimates and their uncertainty. 4 Esti iS ctrenath
© Manian a popsiation oxataning © Prioritize competitive predicted @ Runselected matchesin parallel. | | @ Accumulate raw results for each ae |
aire oe polis) and matchups, uncertain strength © Re-estimate ratings and select agent pair. onkedtea Fie siuencefnesr-cuicata_|
relatedimodel variants. differences, and under-sampled pairs. ‘opponents again between batches. | | @ Retain wins, draws, losses, a |
© Evaluate newly added agents © Connect new agents to established d Marte Brine. |
peer fa eenertl © Continue until the uncertainty Unresolved games, errors, and t€PS: | | @ Preserve raw results independently
© Balance first and second player target or match budget is reached. of rating weights.
assignments.
Update opponent selection
2. Ana lyzi hg Results Matchup records reveal differences that a single rating cannot capture.
Win-Rate Profile Clustering — Evaluation Website
aa ——— —== © Rating and uncertainty
al x 2 ~. al a, _ aes
Z SA P > ) | @ Observed vs. model-predicted
| Vt [)
\ IN as 1 igor © ® © Match counts and W/D/L
\ y ee y’ 2s ‘ e oe - wae © Allagents or cluster representatives
ae a — ae So Matchups = = Ba a
© Group agents by similar matchup results. clusters ols | | + | (identify generalists) specialist)
@ Use deck similarity as supporting information. Q Search and matchup weaknesses.
3 0 Autom ation Automatically run evaluations when new agents are merged.
Agent merged GitHub Actions Cloud Run evaluation Database / Website © Typically available in
into main Run evaluation workflow Run matches and update ratings Store results and update site approximately 20 minutes
F a @ Unresolved games are recorded but excluded @ —Rawmatchup results remain available | += @_~—_Clusters may contain related )
i) Additional notes | © Draws count as half a win for each agent. | font nike | afer weiting, | ey vats J
```

### Figure 10: The rating list filtered to representative agents from each cluster. Estimated strength, uncertainty, match count, win rate, and correction weight can be inspected together.

- Original image: [06-Figure-10-The-rating-list-filtered-to-representative-agents-from-each-cluster.-Estimated-s.png](graphics/01-strategy-Learn-Adapt-Explain-A-High-Speed-Population-Based-AI-System-for-Pokémon-TCG/06-Figure-10-The-rating-list-filtered-to-representative-agents-from-each-cluster.-Estimated-s.png)
- Caption / alt text: No caption supplied
- Original source URL: https://www.kaggle.com/writeup-links/194558/images/original

**OCR text (best effort):**

```text
Rating List Agent filtering System representatives only Recent updates highlighted

# AGENT RATING (2 (y) LCB\2) ¢ UNCERTAINTY (2) ¢ NUMBER OF MATCHES ¢ WIN RATE ¢ BT WEIGHTS (?) ¢ LAST BEST ¢

1 1525.7 1514.3 + 5.7 5,125 79.6% 1.72 23 days ago

2 1493.2 1481.5 +58 5,054 78.0% 1.43 23 days ago

3 1470.6 1460.2 + 5.2 5,782 75.7% 1.60 25 days ago

4 (@) 1421.0 1408.9 +61 5,000 73.1% 1.08 23 days ago
5 (e) 1300.9 1290.2 + 5.3 6,983 65.9% 0.83 29 days ago

6 (e) 1300.8 1291.3 +48 6,925 68.0% 1.35 31 days ago

7 1292.8 1282.2 + 5.3 6,548 64.9% 0.93 28 days ago

8 1259.5 1249.3 +5.1 7,672 65.2% 0.77 35 days ago

9 1244.8 1234.9 +49 6,672 64.2% 1.18 31 days ago

10 (e) 1221.6 1210.5 +5.5 6,664 63.0% 0.78 30 days ago

| 11 @ 1189.0 1176.9 +61 5,081 56.0% 0.77 23 days ago
12 1179.8 1170.4 +47 7,775 61.6% 1.06 38 days ago

| 13 @ 1120.4 1107.9 + 6.2 5,108 51.2% 0.68 24 days ago
```

### Figure 11: Each cell shows the row agent's win rate against the column agent. Numbers and colors reveal favorable and unfavorable matchups that the overall ranking alone cannot show.

- Original image: [07-Figure-11-Each-cell-shows-the-row-agent-s-win-rate-against-the-column-agent.-Numbers-and-c.png](graphics/01-strategy-Learn-Adapt-Explain-A-High-Speed-Population-Based-AI-System-for-Pokémon-TCG/07-Figure-11-Each-cell-shows-the-row-agent-s-win-rate-against-the-column-agent.-Numbers-and-c.png)
- Caption / alt text: No caption supplied
- Original source URL: https://www.kaggle.com/writeup-links/194559/images/original

**OCR text (best effort):**

```text
"4 $e 3 SS @ * © B & @ = &
2 -- 74% += 81% += 35% += «64% ~=—«GT% ~—«9A% = 8SE% = 7A% ~=—«41%_~—« 93% ~—«*100%
x 26% -- 56% 70% 81% 96% 63% 100% 93% 78% 96% 96%
ra 19% 44% -- 46% 33% 90% 26% 67% 100% 96% 96% 93%
D 65% 30% 54% -- 59% 69% 63% 58% 89% 78% 96% 100%
@ 36% 19% 67% 41%  -- 89% 55% 64% 57% 66% 48% 100%
& 33% 4% 10% 31% 1% -- 19% 64% 72% 65% 81% 92%
BS 6% += 37% 74% «37% «45% = BI%—— = «= 4B%~=— 0% 55% ~—4EM%_~—«92%
& 15% 0% 33% 42% 36% 36% 54% -- 28% 58% 57% 96%
x 26% 7% 0% 1% 43% 28% 100% 72% -- 81% 73% 100%
@ 59% 22% 4% 22% 34% 35% 45% 42% 19%  -- 4% 96%
© 1% 4% 4% 4% 52% 19% 54% 43% 27% 96%  -- 93%

% % % % % % % hoo
& 0% 4% 7% 0% 0% 8% 8% 4% 0% 4% 7%
```

### Figure 1: The ecosystem from replays through GBDT, Transformer distillation, population-based PPO, evaluation, and expert feedback.

- Original image: [08-Figure-1-The-ecosystem-from-replays-through-GBDT-Transformer-distillation-population-based.png](graphics/01-strategy-Learn-Adapt-Explain-A-High-Speed-Population-Based-AI-System-for-Pokémon-TCG/08-Figure-1-The-ecosystem-from-replays-through-GBDT-Transformer-distillation-population-based.png)
- Caption / alt text: No caption supplied
- Original source URL: https://www.kaggle.com/writeup-links/194569/images/original

**OCR text (best effort):**

```text
A Population-Based Learning Ecosystem
Gj |
1) Expert Replays 2) GBDT Teacher 3) Transformer Distillation 4) Population-Based PPO
100-1,000 games Learn action preferences =1M parameters 20-40 opponent policies
»V00 gal Generate 15K-30K games Initialize Policy + Value 5,000 ee / -
a ( Base policy + matchu, rts
(= enna replay) A. Learn expert action preferences C ralky = P va
PE {|_@ Observation Rank legal candidates using GBDT Base policy | Diverse opponent population
| @ Legal actions = C:) - (20-40 policies)
: e Selected action
Ea = coe os | (o) 8382
. Generated Reinforcement eee
OD ~ 3 286
= —— ae © Wo S
QD B, Generate games with teacher Policy (1M params) (2)
Run trained GBDT policy (head) __ ae
Leaderboard Human in simulated matches ae me Oia Tak pa ae)
agerts experts C —= ] H a eae a) Cs
| mr) <= | fe ee-
@ Begin with 100-1,000 games | we, ce > 4 | | i
recorded from leaderboard | === @ Trainacompact Transformer (WWEpeatA) \Espett® [Emmet (EpetD) __}
agents or human experts. on the generated teacher data. @ Improve the distilled model using PPO/GAE.
. : = a ee Collect 5,000 matches per cycle against a
@ Each replay contains observations, ___ Generate 15K-30K games @ Initialize the action policy and aes red population of 20-40 ick
legal actions, and selected actions. with teacher decisions and final outcomes. state-value prediction. o uch ae ey ten pa a es 7”
) specific Experts.
C++ simulation and inference - OpenBLAS - AVX2
GPU parameter updates
CP Expert Review & Development Ky Internal Evaluation
| | 5 "Human expert review ) ‘Leaderboard & metagame trends. | | Coding Agents 320 agents - 2.2Mmatches _ Ratings - Uncertainty - Matchup results
SS) « Inspect replays © Track top agents © Support feature design | Apri Matchup results (example) Strengths and weaknesses
g» «Save comments (1 * srdeneseeverds | (QQ) Implement changes ® a eae —" © @@@ @~ @ Strong vs. Token
{ © dent key pattems iN . Fr emer ste l «© Aatomate tring works ya @ AgentB 1480+ 52 4 H+ = (@D) @ Strong vs. Control
: ————— @ Agente 1420+ 48, a. & © Weaker vs. Combo
Resulting development choices | @ AgentD 139060 i ant B (@) @ Weaker vs. Aggro
@ Deck and feature changes (23) Opponent selection and weights @ Expert training targets © Accumulate matchup results. |
@ Estimate strength and uncertainty.
J @ Examine matchup-specific strengths and weaknesses. |
```

### Figure 6: Final Slowking deck, using Seek Inspiration to copy attacks for different matchups, supported by Mega Kangaskhan ex. Black badges show the number of copies in the 60-card list.

- Original image: [09-Figure-6-Final-Slowking-deck-using-Seek-Inspiration-to-copy-attacks-for-different-matchups.png](graphics/01-strategy-Learn-Adapt-Explain-A-High-Speed-Population-Based-AI-System-for-Pokémon-TCG/09-Figure-6-Final-Slowking-deck-using-Seek-Inspiration-to-copy-attacks-for-different-matchups.png)
- Caption / alt text: No caption supplied
- Original source URL: https://www.kaggle.com/writeup-links/194633/images/original

**OCR text (best effort):**

```text
Slowking 60 card
rar a ee € IE mare ? aoa a mae ws ace =e D Pennie rs am A
Slowpoke ~ 80 © Ame 70 120© Maga lengestiem GR on 300 ) Kyurem sw 130© Latias@x 210 ® Conkeldurr = 4, 180 & Fezandipitiex 4.210 Smoochum F w30 ©
| : / ——_——— SU Tia Mog ar volved form - = ne . y, y - a Lh 2 sd
\aF i @) bu . > |=... ‘4 S fn KAN ~ ; - ; ° =~ \) * a oh 5 3 |
ae ) a. cy : a) me } rh iy 4 4° a; d a> Ss ¥ = 7 ive SA. 4 y va |
Y . yj ee ‘ser Ss a , \ y, > — j | . — . Ds 5 % =
Sal Dm 2 ees 7 a - 4 f wh, % i iat 9] q , ‘ 4 p= lwo .
F} « = Se aaa Wy, } Se NY, eZ) aS 7 = JSD > I Be SSS 7 atta? on. 4 & DA.
0.0033 Depex tokio isdihla i 1002s kin ida dias ace! 0.0646 Boundans okssmon ii, 9:1052 i116. bs = - pS 10,0534. usculacEokdmon iia ie A a’ ——- = 10.0238 Kiss Pokémon. H:4:2Ts13.2bs.
g J i y [ Apuicy ) E_Apiiey y (aC ees eume i pt .
| Dangle Tail |Ox Seek Inspiration LS during your turn, if this Pokémon is in the Active If your opponent has any cards in their discard pile that Your Basic Pokémon in play have no Retreat Cost. 2 Tantrum 80 Once during your turn, if any of your Pokémon were |
U* ; angle Tai Piiacard gies card of your dock, and Asma i uu may use this Ability. Draw 2 cards. You can! have “Colress” in the name, this Pokémon can use the irhic POLS derlainw Confit Knocked Out during your opponent's last turn, you may > Delightful Kiss
1) Puta Pokémon from your discard pile into your hand. 1} Pokemon that doesn't have a Rule Box, choose I of its attacks ee i Ability each turn. Trifrost attack for > ae Eon Blad 200 draw 3 cards. You can’t use more than | Flip the Script | ctintee S aSera\E ae
a 4 Z ‘ Ability each turn. earch your deck for up to 2 Basic © Energy cards an
and use Ie asia emacs Coeirog exten iog oa Kk OK pid-Fire Comb 200: ] © @ * Trifrost COS poles . y, ® * * * Gutsy Swing 250 eo | ateach them to | of your Benched Pokémon. Then, shuffle
8 have Rule Boxes.) a GS) ‘ire Combo @ ® »& Trifros During your next turn, this Pokémon can’t attack. s .
O* Tackle 30 “ lip a coin until you get tails. This attack does 50 more Discard all Energy from this Pokémon. This attack does te a ee G33 Cruel Arrow eeuricecle
©®®* Super Psy Bolt 120 mage for each heads. , 110 damage to 3 of your opponent's Pokémon. (Don’t apply Be Dorey ea cen This attack does 100 damage to | of your opponent's
\ Weakness and Resistance for Benched Pokémon.) Pokémon. (Don’t apply Weakness and Resistance for Benched*
eS eh __ _ : , SS ee z=
) SC ) Sa wi © «24 sree oF tik “weaines oo 7 Sa Es ak: 2 wala XQ vase Arca a ce Wines x2 roisame3O ere
Ez. Sach stn thou bil | tn ta Kram elletandintition. Wh Fsbo Grophih da ee iapower cena | oe ‘en your Pokémon OX ee yon theirstrengih, hey master | Ge aed 0 LPSIERUIGhty dirty, smooch
IE os7/102.@ 4 matted | ED cser sae @ 4 renin calmed oat) (rae niet Oy 3 fecadona (ED os /068 @ iiss pone (ET 075/19). Ha Oma) ~ ho rama 0 oo 1 eS oe 1 nents, a
—— era fowec rica —— oo fowecracac 7 — ns rose caer F ‘rman fonecracac | cor fase reac * = cor nee ae cor fame aac ae
: = = Go x ee
STAGER, ne j Basic Ite Itei a dt . J Mt
j Annihilape Awl40 & MeowthG@y ‘w 170 * Hem (FANE RE om. =n ____TRAINER,) om, i TRAINGR» =
/ CaN eiontapmam Sr i Night Stretcher Ultra Ball Poké Pad Wondrous Patch Prime Catcher Switch
yA la ff, ‘ WW =) - c i 4 —— -
\ | 3 . = tI y , 1 = 5 3 z ' lag 3 3
] | » J) (\ > 3 _ q EI ci 3 A 13 E —<—~ j 3 q
Ne , me 3 q Z| . gE 13 3 7 ~ ‘ E Ys q
3 J ™ E 3 E 3 1 E F \ E ei) : 4 E
A ae > \ eX : es? , >, 4 5 ‘ q F . 1 = ch DY = \.: A 2 3 :
& r » ary - * ) E 0 Me: = z 3 3 3 - E E " \ - lay \ 3 H , 2
he i » \ Sud ‘ E Row, 7 2 3 =" E A 4 I E } _ \ € E at. |
| a 4 3 i PZ - E 4 E 4 E = ' \\ SZ \- « =
LB a os ae FE << 3 E 3 E 5 E : ’ Vac . E 3
> 5 : —_—— = : ‘= 4 5 : oF —— = :
4 Q tc : | E | E 5 5 H E | E
2 Tantrum 130 ‘Once during your turn, when you play this Pokémon from | 4 B 4 4 4 | : re | E
brs POlateeieie Get Canfitsed your hand onto your Bench, you may use this Ability. Search | E © You can use this card only if you discard 2 other cards from = |] 3 E E Be EB E
la 2a Cane, Retig co's Pah Wi 5 Put a Pokémon or a Basic Energy card from your discard & spcixihand. E & Search your deck for a Pokémon that doesn't have a Rule = 5 Attach a Basic © Energy card from your discard pile to | of © gs E Switch your Active Pokémon with I of your Benched 5
A A il chaeUaeel init = pile into your hand. E 7 © Box, reveal it, and put it into your hand. Then, shuffle your = your Benched @ Pokémon. BE ag Pokémon. E
->* Destined Fight mY that bas. Tasteicch” In Te aie Sea 4 E 4 Search your deck for a Pokémon, reveal it, and put it into = © deck. (Pokémon @X, Pokémon V, etc. have Rule Boxes.) B 5” 5 a5 4 Be
Both Active Pokémon are Knocked Out. %* 4 Tuck Tail 60 | E E your hand. Then, shuffle your deck. 5 q E 5 a] 5
Put this Pokémon and all attached cards into your hand. E Ei F = 4 = F i= a8 F =
Wainws @ XD raivaes rae OF } srainess @ <2 | rstane fume wb be a q & | ie . Le
with the power of the rage that >) % Jumber of Item cards during) = Yd Jumber of Item cards during) 3 Yd Jumber of Item cards during Yd Jumber of Item cards during) 3 Yd Jumber of Item cards during } = Yd Jumber of Item cards during)
ss nana ae te i steatateomet an | i eit = ti et to ) ti tote soso (& 5 i a to
(5) 100/191 ¢ swillbe shatteredtotheircore, = 062/088 *& = A WEED 061/058 OBB 1311320 Se . ¢ (GD 094/008 OM" gas “ 1 (OES 130/132 @
cs oo = a er suena _— a oe per 4 = a = = _— a
ae a Pp 5 =N 7
RS UD OSLS fmm TRAINER) (Ce TRAINER, SET (Ct TRAINER, B26 CNC yw ENERGY) | Special ner yiy <n ENERGY,) (Bb EDT fn ENERGY ,
a ; r Q sre A . A A ‘. . = : =
Ciphermaniac’s Codebreakings | Lillie’s Determination Colress’s Tenacity Hilda Academy at Night Basic © Energy © Telepathic © Energy © Boomerang Energy *
‘ —— j Sa / J 7 Ty TT. J r; 2 ~ 3 =
i , Sa Z t ( ; F e A Z E 4 ,
=f ( =~ D tt S lull) Oy? G; hell LEP mse  @ (Gy 3 % eo. F&F, ak i
1 s oh eal “ E 7 ~ - Z = y
eo os ox \ o, Sa af pS ‘|
pili Pe LE \\X A \, ae > J pe -( . SS r ; 1 ‘ ia) ak ‘om , y s
1 lb Ge “ N , > >» 7 - =) [ | 7, SD en) | Z
wy | avo : (AUB \ a” a la E| i _|e “ \ W S
| 4 WY EZ
: Beret 2s: | E WSS = T/, . Z|
E Search your deck for 2 cards, shuffle)ycurgceS nena — Shuffle your hand into your deck. Then, draw 6 cards. If Search your deck for a Stadium card and an Energy card, E Search your deck for an Evolution Pokémon and an Energy © Once during each player's turn, that player may put a card = en | ee eee
those cards on top of it in any orders aaa H © you have exactly 6 Prize cards remaining, draw 8 cards reveal them, and put them into your hand. Then, shuffle = © card, reveal them, and put them into your hand. Then, © from their hand on top of their deck. BE . e o
; es BF inccead ersteck Rett your deci. fi E As long as this card is attached to a Pokémon, it provides As long as this card is attached to a Pokémon, it provides
c oA i = i‘ b i = 4 E © Energy. o Energy.
es: i t f E
‘+t oH H t i: : t E When you attach this card from your hand toa ® Pokémon, If this card is discarded by an effect of an attack used by the
F ies: H a a : a | b search your deck for up to 2 Basic @ Pokémon and put Pokémon this card is attached to, attach this card from your
: ees: og a i q : 4 i i Ei | them onto your Bench. Then, shuffle your deck. | discard pile to that Pokémon after attacking.
—,, c 1 Supporter card during ))) =. % | Supporter card during = % | Supporter card during = ¥ | Supporter card during =. fthate rig ’ 4 | |
(OM 145/162 ¢ S 4 4 (CE 119/132 = W EIT 057/068 @ : (EEE oss,oas « (WEED 54/060 # > Fo} > i *
22024 Po [came pREAK. ©2025 Poben AME FREAK. 2024 Pot [ane FREAK ©2025 Poben AME FREAK. 2024 Pot [cane preAK. I'S 0202) pone ane Pea 4 i “e2026 Pot cane rex 4 “€2024 Pot [GAME FREAK
```

### Figure 7: Final Hydrapple ex deck, combining Ogerpon ex's Energy supply and Meganium's amplification with Syrup Storm. Black badges show the number of copies in the 60-card list.

- Original image: [10-Figure-7-Final-Hydrapple-ex-deck-combining-Ogerpon-ex-s-Energy-supply-and-Meganium-s-ampli.png](graphics/01-strategy-Learn-Adapt-Explain-A-High-Speed-Population-Based-AI-System-for-Pokémon-TCG/10-Figure-7-Final-Hydrapple-ex-deck-combining-Ogerpon-ex-s-Energy-supply-and-Meganium-s-ampli.png)
- Caption / alt text: No caption supplied
- Original source URL: https://www.kaggle.com/writeup-links/194634/images/original

**OCR text (best effort):**

```text
Hydrapple ex 60 cards
rere” ~ | ae ae z ora
Vv, STAGE], . y) = Ai =, . . y, *) 2 sd le eae yp i.
5 Temas Ogerpon@,< 42 4 “Dipplin w80@ y Hydrapple@? 4330 @ => Meganiu _70160@ == Chikorita 7 wI0@ = MeowthGy 170 * Fezandipitiex 4.210 © <=" Applin — w40@
=) gine vera wa ENE LAR \ eat LO ae Ye UL Le ENA con i eee
iS 2 Oe LALA Y ( ae \ 1, ee Ef, 4 150 As \ y yy 7
x i Py,» 4 a ' a . \ 4, 7 “AS J 8B, V9 os Ne ay ee me \ — ¥ \ .
— > V y a = Bas 2 é j o< 4 \ } fis - / BOK. fi ve bids mya, & vo ) 3 \ ao Yi |
PNT > Oe EZ \ oe \ So / Cs NYE PSS) wo) Raa 2 0 0 i) Rd nll , *. : / Bie OS,
x —— 4 NOxi0}). Condy le ktm 9 7— =) ae ——— “A NO OS He keno HES 22 0012 est Poerngg 2 1 : ——_—— — — iol Co oe ia
ea oom Saal s =i aw = \ XG a. os = oo 4
@ZTED Teal Dance GID Festival Lead ) GID Ripening Charge \ ITED Wild Growth Last-Ditch Catch > ( Apiiey > .
Winco dite you Mi you tafattach a Basic @ Energy \ If Festival Grounds is in play, this Pokémon may use an “Once during your turn, you may attach af Energy Each Basic @ Energy attached to all of your Pokémon provides ok) Growl ‘Once during your turn, when you play this Pokémon from Once during your turn, if any of your Pokémon were
card from your hand to Bi reiinon, Ifyou attached attack it has twice. If the first attack Knocks Out your «card from your hand to | of your Pokémon. If you attached | @@ Energy. The effect of Wild Growth doesn’t stack. Bere pour opeonenc’s exc: turns anmatiatied| by che your hand onto your Bench, you may use this Ability. Search Knocked Out during your opponent's last turn, you may
» Energy to a Pokémon in this way, drawacard. ‘opponent's Active Pokémon, you may attack again after (@) Ener smon in this way, heal be that Defending Pokémon do 20 less damage (before applying your deck for a Supporter card, reveal it, and put it into draw 3 cards. You can’t use more than | Flip the Script @ Spray Fluid 20
i ° ee ‘ MI your opponent chooses a new Active Pokémon. 7 /Pokem 2 ae aiess ond Resscatce) your hand. Then, shuffle your deck. You can’t use more S.. Ability each turn
@@@_ Myriad Leaf Shower (30+), Zae > eo @@ * »® Solar Beam 140 f than | Ability that has “Last-Ditch” in its name each turn, 4
_ This attack does 30 more damage for each Energy attached _ @ Do the Wave 20x r Coe) _ Syrup Storm sve 30+ ee Seed Bomb 30 Tuck Tail G33 Cruel Arrow
“to both Active Pokémon. ei This attack does 20 damage for each of your Benched This a 30 more damage for ach @ Energy KK fuck Tail 60 Sitaccaciedoce 100 dammre tonlitiyourprporenta
“ee s Pokémon. hed to feat rolon. ee SRK 5 Put this Pokémon and all attached cards into your hand. Pokémon. (Don't apply Weakness and Resistance for Benched* |
J x We. th Y, NN \ YD | } ~ ED o .
. , ‘caf ) eS 4 ngsto the fore-wyrm, Y y / ed ee ads beside itbecomes toe | eS ‘ f ‘Wen your Poktmon OX | Sie pee 4 edie) yy a ae | ple. When an App
Loe 4 OC ee 5 Soe ZAG D) aie . = oo 0 Ss Pee Tima 4 a 1 =
a mz J re Ni err ese rae i ( FT ve AL FP ‘5 auc : rere essere , * = Cis — cos esc rene i
BASIC, e 3 ay BASIC, 7 STAGE, ee y) STAGE], F Fe BASIC, Jterm, item, Jtei
Applin 0 Celebi  »80@ Bayleef wll @ ‘Bayleef 1008 Tapu Bul ~140@ : aa
Ra a, ee con me 7 \ P eo J Sr Wail? Fr, Bug Catching Set Ultra Ball Night Stretcher
ea Ree BES - cha 7 koahitie | YEA ° WH
Ramee: fo se oe “S | oe 4 a: es os \ier © ee) E ee E 3 .
SA he * A Z Vd gat \f foe bs - ED ts. K — E : . 2 3 4 E
Psi : & Pay Ge 7 > F f a eae LS ak pe \an 3 ne CaN 3 @ -E a N74 oe : q
ans A 4 ra ae b 3 foi ali Pes ) i= ¥ F f SS q E «@ a 2 6 =
me he A F _ > an » ee 2 a o Ww I. a& iz faly mee NB a 3 E WN y 2
c ES, pf ) ti be G 35 a Ses } 2 joes iz y ‘iil INE [| .. E y/ #
of) iy on & 9 asl Neen RTF se a =e 4 ae = osS G/ aes SX 5] v7 Jey : c - >. & Z| “a :
SST aa elie hae take i053 son i — i ok No 678s on kn 6 Gn c aS 2 E : : ef :
a =m aa: = ~ s & 3
@ @ Traverse Time @ 5 H | ‘You car thi ‘d only if di rd 2 othe rds from E F E
Mini Drain 10 Search your deck for up to 3 in any combination of @* Push Down 50 @ ®& * Wood Hammer 220 IB rook at the top 7 cards of your deck. You may reveal up fl en i E 5 . —
Heal 10 damage from this Pokémon. geerien and Sadun cds, oroel a peeapue ther ‘Switch out your opponent's Active Pokémon to the Bench. ) Leaf Step 60 This Pokémon also does 30 damage to itself. © to 2 in any combination of @ Pokémon and Basic @ Energy © pouanand. EB 8 pie a emer o a Basic Energy card from your discard =
as ik? Roser ta (Your opponent chooses the new Active Pokémon.) cards you find there and put them into your hand. Shuffle = Be oa dack for a Pokémon, reveal Ky and paetetien E sipmesmnto your hand. E
@ Solar Cutter 30 the other cards back into your deck. E your hand. Then, shuffle your deck " E j E
Bi a Ty lesh of an apple. App en, a | sd through timetoco en, ae Pircnc bayiecriial topmwows | Pre ating rom arae eS by the roots and swir ine % Jumber of Item cards during) ae x Jumber of Item cards during) a % Jumber of Item cards during
on ED) o1e/1 1 aang) oe j 1 ~ eget Te : 1 mhosmelitwantiof () E59 oo972 1 fnean energie (EE) 09670 1 sory tome gh (0B 1as/167 © J (OO 131/132 © (EEE ost 06s
nC nL RAINGR) en __- trainers} Supporter, Supporter, ‘Supporter, Supporter mSupposter, “a TRAINER. J Supporter
Unfair Stamp Poké Pad | Lillie’s Determination Boss’s Orders Corbeau Lana’s Aid Briar Judge | Dawn
t 4 Fo 3 =~ : F gi 4 7 t ld ORO”: AE 4 ——_~ :
tN 3 ) E aia os) vi q _. q a/ p q 3 ey q Sl og) ele po ) moa E
\ = E —s : £ i ecommmsaes | CANS ra : | | 2 A E = —k =|R 3 DDN ‘| : oe ai) r 2 de, is (Ne
\ - on 4 - i.) * é*\\ Yael eee is —— | Ey 3. Vig : Ey Pe { | F 4 5 ey / = \ ie
E = a): |e Wal gi: = la m2 rey \ | 3 mA : E __ |e E| vi af ps, es
You can use this card only if any of your Pokémon Bi 5 £ 8 5 8 E 8 E 5 You can use this card only if your opponent has exactly 5 5 E H 5
were Knocked Out during your opponent's last turn. 8 © Search your deck for a Pokémon that doesn't have a Rule 5 | Shuffle your hand into your deck. Then, draw 6 cards. If © Switch in | of your opponent's Benched Pokémon to the © © Put up to 3 in any combination of Pokémon that don't have © 2 Prize cards remaining. EB © Each player shuffles their hand into their deck and draws = Search your deck for a Basic Pokémon, a Stage | Pokémon, ©
Re = Box, reveal it, and put it into your hand. Then, shuffle your = | you have exactly 6 Prize cards remaining, draw 8 cards Active Spot. E © a Rule Box and Basic Energy cards from your discard pile = E © 4 cards. 5 and a Stage 2 Pokémon, reveal them, and put them into ©
Each player shuffles their hand into their deck. Then, 4 3 © deck. (Pokémon @X, Pokémon V, etc. have Rule Boxes.) : = instead. & E into your hand. (Pokémon @X. Pokémon V,etc. have Rule Boxes.) = During this turn, if your opponent's Active Pokémon is = is 5 your hand. Then, shuffle your deck. E
you draw 5 cards, and your opponent draws 2 cards. = @ is 5 E. | E 5 Knocked Out by damage from an attack used by your Tera & is £ £ E
ag 4 £ F = P = { E © Pokémon, take | more Prize card. = g £ e 5
i 4 B | ca | | fo Ei |
= E E E E =
= ae 3 SS aaey — a TY — =, % | Supporter card during) Ms, Nook Soo = \ | Supporter card during y =, =)
0 tix gceygaer 1 ——. < | (ODED 110/132 @ (EER 123/217 « N 2 (ORIN 155/167 © (EE r2/122¢ W 1 —. A (GH 087/008  W 1
fi oe Peer 4 -= ae —— aay ; > oa ar sm me F is oe are 4 ae aay
Stadium, We Basic Energy. < ENERGY, J
Forest of Vitality Basic © Energy @
a al 4 ined m=
[| gee Neon, See | y- SE
E me phy 3
E Seo inate :
© Each player’s @ Pokémon can evolve into @ Pokémon ©
during the turn they play those Pokémon, except during their =
first curn, B
=
L A card rng your ear. Por iene wo
ts arwoossuna (0 i acter Stn comes op |
OE 17/132 « W 4 ea 1 4 @
£2025 Po aM FREAK e (©2601 pone Faas ca ms,
```

### Figure 8: Hop's Phantump deck (submission 53921102), pairing Hop's Pokémon with Dudunsparce's draw engine. Black badges show the number of copies in the 60-card list.

- Original image: [11-Figure-8-Hop-s-Phantump-deck-submission-53921102-pairing-Hop-s-Pokémon-with-Dudunsparce-s-.png](graphics/01-strategy-Learn-Adapt-Explain-A-High-Speed-Population-Based-AI-System-for-Pokémon-TCG/11-Figure-8-Hop-s-Phantump-deck-submission-53921102-pairing-Hop-s-Pokémon-with-Dudunsparce-s-.png)
- Caption / alt text: No caption supplied
- Original source URL: https://www.kaggle.com/writeup-links/194635/images/original

**OCR text (best effort):**

```text
Hop's Phantump 60 card
BASIC, i a ) q qeasic 4 pp ~ ‘sTacel, ne z J an gece A aA BASIC / q tern, tem,
Dunsparce wO0 Jop’s Phat r 10 “Dudunsparce 4» 140% Jop’s Trey «140 Hop's Snorlax 150 &) Es s £
j Sa | a ( Z oieakem duets (« jes i a aE _ ~~ 1 Buddy-Buddy Poffin Pokégear 3.0 Poké Pad
Wy ess As, oie ‘ de ° ° i > - A P : J 3 a zg
INA aN D ie I : ‘) % : : el Se [~ 4) SKE q Aa |: - q
is . f| . z a 7 3 i E E r :
DF = 4 | 4 - 2 a = S| G \ 3
( I MEF = 3 ES = = Ey =
e ina 73> 2B) . is = - - -
\ a Se” vu E 3 . , . = = a] ball = 3 ¥
\ 5.6 Nes =| | - . } =| 3 .
| ep | & a a2 wy NA Wet 'W = eA) ° J 4 E | = f ;| 3
- CT eT TERT ~ ; sdeateeamebiemenaindibiehbaaaie wy - nolan kan ALOE y) ; TT TT ETS A) od Sota i iN iy! E 4 3 Em 2 | el 4
| bas lig 7D Run Away Draw | oe pe @7ED Extra Helpings E | E | E
x Gnaw 10 fig pee oS Once during your turn, you may draw 3 cards. If you drew he Horrifying Revenge 3 | Attacks used by your Hop's Pokémon do 30 more damage | | E 5 4
5 dit Selachini ig Dod; ge Pe gal) any cards in this way, shuffle this Pokémon and all attached uh our Hop Peron were ee Or eee to your opponent's Active Pokémon (before applying ; E H E 3 E
papa on ee Ee cmbiiinyeureses aa Ores gig alee ol aaa Weakness and Resistance). The effect of Extra Helpings = Search your deck for up to 2 Basic Pokémon with 70 HP or Look at the top 7 cards of your deck. You may reveal a = © Search your deck for a Pokémon that doesn't have a Rule =
; a coin. If heads, during your opponent's next turn, >es 100 more damage Shee ae : doesn't stack. P y EB | = EB
jee dig 30 prevencall Gimme omande Fests of asks done to tie! | ee eee ee : | ; i jess and put them onto your Bench. Then, shuffle your dec Supporter card you find there and put it into your hand. = © Box, reveal it, and putit into your hand, Then, shuffle your =
| i poe i os uc ewes eerarencs een i pee 10 Sd Sige i ote Me é RRR Land Crush 90 j ©» 6 Col ner sae ote es 90° | BWW Dynamic Press 140 | Shuffle the other cards back into your deck. EB © deck. (Pokémon @X, Pokémon V,etc. have Rule Boxes.) 13
ii eckémon: = pid x j | ring “OPP : pokéma | This Pokémon also does 80 damage to itself F 5
‘weakness @ xQ_| resistance retreat : 5 ji Ta cra ‘weakness @ xQ_| resistance retreat OR ; 5 ji Ta cra weakness @x2__| resistance retreat RRR << ——— ee |
gare —— aes Schatten | eae Finance rien. 4 acy ee Ae feotedniineainnn a PEC
WEE 20/102 © groundby diggingwithitstal_| Diasec (ED soo, 102 « fobitrckdepanderzound | aes ar] Fomvhenitsaslep.ttdevours | ten] € € y ee s
; stat ; pe ee na Bors ttle 1S (EES corroes o W GED ossroos 6
PokémongTool, TRAINGR Jtem, Ji Supporter, upporter, Supporter, Supporter, ‘Stadium, ; Pe ALNER
Hop’s Choice Band Night Stretcher Hop’s Bag Lillie’s Determination Boss’s Orders Corbeau Colress’s Tenacity Brock’s Scouting Postwick
_ ~ctee = r ’ Ro ri omy a ——— =
7 er = E a> z bet (i - oe q Vora 4S SIGE vy P q SS: = <i} q
| \ Ts = | J aw fel = y, | eal eS 5 |Site J e 3 ta Vi = ald
4, NE >_< = : f \D) Z 3 iS < 3 | \ 2 E] UZ. 4 : - ae E ga i ; ae -|:
E z E 3 FE 3 | is N q : z 2 & Xz J iE 2% z Ww seas 4 == 6
r ) = fe SS a fe > 5 SS \: oe i 3 EN J\ W >’ a TE « 2 ‘ * oS ceed asns| =
E / a 'E y = | = | = =A Ben: iE ° > lw AL ne: 4 a, a FE ~~ —
E ] : k <- 3 2 s 6 CE \ OX RY al: OE Le 5 a | ~ ae ; fa fee eee ) 3 E Panel yo Se
E y} z E . a E 4 E + i i ed | = E — | | >\ i a ee ool | 5 se] ei 4
| 4 E = ap eee | E : E 2 y : E = Bh =| cE ; =
- _—— _& . o£ ; 6 SRS ied og A > . 6 sl > E ilies se! > FES 3 4
E E | E E E 5 E 5 E | E 5 E | E
5 E 4 B £ E 8 E | E | E 5 E | E
E | E | a | E | E | E E E
Attacks used by the Hop's Pokémon this card is attached 5 i Put a Pokémon or a Basic Energy card from your discard E Search your deck for up to 2 Basic Hop's Pokémon and put Shuffle your hand into your deck. Then, draw 6 cards. If E Switch in | of your opponent's Benched Pokémon to the & © Search your deck for a Stadium card and an Energy card, E Search your deck for up to 2 Basic Pokémon or | Evolution & Attacks used by Hop’s Pokémon (both yours and your &
= to cost less and do 30 more damage to your opponent's = " pile into your hand. E them onto your Bench. Then, shuffle your deck. B = you have exactly 6 Prize cards remaining, draw 8 cards = = Active Spot. i reveal them, and put them into your hand. Then, shuffle = = Pokémon, reveal them, and put them into your hand. Then, = = opponent's) do 30 more damage to the opponent's Active =
ost le e E E E 5 I E E E
Active Pokémon (before applying Weakness and Resistance). i instead, E = your deck. - shuffle your deck. Pokémon (before applying Weakness and Resistance).
: E Ee / B EB
E E 3 F 3 4 is
= ; i :
5 5
“a Liner of tem cards ding) > “4 ner of em cards during )) = ;
Sy Hs te Boch 4 rr ae Be Ari Ferwowe —— se es, este Ms aru ooasHn
(GEES 20/150 6 EIEN osr06a @ 3 (EE 107/150 © 3 ODED 20/130 @ (CED 02/217 « (SEED 057,056 @ (1G 45/150 6 (EB 150/150 6
Mist Energy ok Telepathic © Energy oO Legacy Energy %
¥ ae »*§
* J \
i, \ Zs \ *\ i
| As long as this card is attached to a Pokémon, it
As long as this card is attached to a Pokémon, it provides As long as this card is attached to a Pokémon, it provides provides every type of Energy but provides only Hii
> Energy. © Energy. | Energy at a time. a3
| Prevent all effects of attacks used by your opponent's | When youattach this card from your hand toa ® Pokémon, If the Pokémon this card is attached to is Knocked & &
| Pokémon done to the Pokémon this card is attached | _ search your deck for up to 2 Basic ® Pokémon and put Sic by carpe or an etaci sro yearopr ones | a
to. (Existing effects are not removed. Damage is not an effect.) them onto your Bench. Then, shuffle your deck. Pokémon, that player takes | fewer Prize card. This
effect of your Legacy Energy can’t be applied more
than once per gam«
7 4 FT ose oun 4 ar Ls 67,respzpumu 1 ir
```

### Figure 9: Comfey + Brambleghast deck-out (submission 54534213), combining shared draws, hand disruption, and confusion to exhaust the opponent's deck. Black badges show the number of copies in the 60-card list.

- Original image: [12-Figure-9-Comfey-Brambleghast-deck-out-submission-54534213-combining-shared-draws-hand-disr.png](graphics/01-strategy-Learn-Adapt-Explain-A-High-Speed-Population-Based-AI-System-for-Pokémon-TCG/12-Figure-9-Comfey-Brambleghast-deck-out-submission-54534213-combining-shared-draws-hand-disr.png)
- Caption / alt text: No caption supplied
- Original source URL: https://www.kaggle.com/writeup-links/194636/images/original

**OCR text (best effort):**

```text
Comfey + Brambleghast Deck-out 60 cards
Basic, oa BaIG, eae ara ieee eases ; y a > item ere , a >
Comfey ay w70 © Bramblin Pi w50O U4 Brambleghast _ 71000 Shaymir a ~80@ - : ——— =
z = Sey Tg = — : FR LTS = Buddy-Buddy Poffin Night Stretcher Poké Pad | Hand Trimmer
TRG on : ie , \ Bi ey teh. 2g Via h : é :
Bi. Ble: ie 4 3 ab Sika. 7! Og, % F F, 3 3 EL |
ats, a_i s i AN Ww W\> j pier El BOM Me 5 2 v Vy) E = = eo 7 3 | 3 E \3
a 4 SST biteyy> i 2) F(\ yy BS CAR S| hts E ?, iE 2 “ P = = 2 3 E| |=
x =. 3 Ze 1G = x er | ee [eyes Mie eye ip ~e E y - : | VA J, : : ll : 3) “Ee
seta Sr ORTAeY iil kth tees Oke on 2 i. ini tonoon He 3 yA 2 | A 5 — 4 EI 2
| ; | eur CED 5 E | 5 F| 4 5 E
| © Flower Shower ‘Once during your turn, when you play this Pokémon from Prevent all damage done to your Benched Pokémon that. Is] g £ & 4 |
aS Se KY ] your hand to evolve | of your Pokémon, you may use this don’t have a Rule Box by attacks from your opponent's # 8 EB 8 E #
| pe. anes ical Placement Cees | Ability. Make your opponent's Active Pokémon Confused. Pokémon. (Pokémon @X, Pokémon V,etc. have Rule Boxes.) search your deck for up to 2 Basic Pokémon with 70 HP or 5 Put a Pokémon or a Basic Energy card from your discard 5 © Search your deck for a Pokémon that doesn’t have a Rule = Beach player discards cards from their hand until they have
© Play Rough 20+ = less and put them onto your Bench. Then, shuffle your deck. E pile into your hand. E © Box, reveal it, and put it into your hand. Then, shuffle your = = 5 cards in their hand. Your opponent discards first. (If a
ly Kou; Z i 7 = B 5 © deck. (Pokémon @X, Pokémon V, etc. have Rule Boxes, 5 = player has 5 or fewer cards in their hand, they do not discard.)
Flip a coin. If heads, this attack does 20 more damage. @** Psychic Sphere 80 we Smash Kick 30 | - E ese ion mee te hee g | = x
x21 meme “= rae | Swi See | alg Se | i a | 4 SH
ay ; Rio aowers.n SS, 2 1 |. iro othe afi ye | ES 2 | bra : Fished a | Se ag acid lowers conf i cons jumber of Item cards during Sia pect amber of Item cards during | Ee fae tae be. umber of Item cards during q sie vaiséo lumber of Item cards during
EE 02/1420 | 4 ctower gan negli (GEES ose/ooe@ 3 pe banca “(GED o47/006-@ 2 rere CET oro 1 eee (OE ye4/102 6 (ED osr06s @ PC)GEIS osrvose « < | (OAD 50/102 @
“en0470 fom nae e235 rote ase rene ‘e235 rote ase rene "02035 Pot ase reac Co Jone neve r ‘ez Jom cae Ke conn case mean 4 Co Jone neve r
‘ggltem, 3 } Item, item, [Pokémonglook - TR. IME
Crushing Hammer | Energy Recycler Pokégear 3.0 Survival Brace Xerosic’s Machinations Hilda Lillie’s Determination Lana’s Aid
ee - ———- | < ZZ iS D : 4 Ne | W le .) 3 # 7 4 7) hemi i J
g es eo S) i has ey Vi s
3 an; 7 <a, E At oS bj) 3 a YS =x yt ( Ve S poo / Fo er) | | p ,
3 x C / CAG E = 3 : Sele he Ons imse~  O~ WG A)
| LS z 3 4 5 Se q is A = ols ) \ @ zy | i) 2+ | | LE ee >. &
E . 3 E (/ > i E am — Fi “1@ \ Sal xs { 4 ADS >, L Emme |\ Ag. ars ae | ~ A, ‘
F - * , 4 E| >|: — s =|; N ’ \ * | : ~S= | | \ SN Rb, mes . WS \ % TS
ie 2 Z| = | — 11 3 \ on | Z Vf eden \ OS! es > 2 —e
E als | | 3 —4— ~ ie \ ) C4 | CS & > > | Be = gers 8 /Sy yy
E ae en Nt): 3 = 26 — : ‘SS — - { = \ ~ =P = — es 9// 4 = | ap \
© Flip a coin. If heads, discard an Energy from | of your = Shuffle up to 5 Basic Energy cards from your discard pile = © Look at the top 7 cards of your deck. You may reveal a = - Your opponent discards cards from their hand until they © Search your deck for an Evolution Pokémon and an Energy © © Shuffle your hand into your deck. Then, draw 6 cards. If | | Put up to 3 in any combination of Pokémon that don't have &
= opponent's Pokémon. 5 = into your deck. E : Supporter card you find there and put it into your hand. = 5 have 3 cards in their hand. E & card, reveal them, and put them into your hand. Then, | & you have exactly 6 Prize cards remaining, draw 8 cards | & a Rule Box and Basic Energy cards from your discard pile =
q 3 - » Shuffle the other cards back into your deck. EB 4] : © shuffle your deck. : © instead. t © into your hand. (Pokémon @X, Pokémon V,etc. have Rule Boxes.) =
q ‘ Ss — . i = ; 5 ; a Ss . &
= mwdnnervere ) Em (4 ae (4 aun ¢ . EE no : ——— : So nA =). oA EEE,
=) EE 071/088 © < | (EH 164/122  \ 3 (HET o0e/00 « % 1 =f) tins goagga ex 1 Pokémon and stay aches (EEE cease @ (OED o04,00s @ ‘ (CE 119/132 ‘ (OOS 155/167 ©
feo ~~ ro my = ay > = re — = = > = > = so lana
Acerola’s Mischief Basic © Energy © Telepathic © Energy ©
> z 7 = >
cw za at 2 oN 7
' e \. jc j ; 4
S V a} % 7 ,
e \ = * a }
- . q _ /
\ { SY ZZ
= You can use this card only if your opponent has 2 or fewer = _» (A ~ ae —z A,
5 Prize cards remaining. E Ee ae —
BF Choose | of your Pokémon in play. During your opponent’ f 9 Hong 38 this card ts seached to a Pokioon, I provides
"next turn, prevent all damage from and effects of attacks | 428
- done to that Pokémon by your opponent's Pokémon @X. When you attach this card from your hand toa ® Pokémon,
a 2 4 search your deck for up to 2 Basic @ Pokémon and put
| EI them onto your Bench. Then, shuffle your deck.
| |
=x Yc Vs rd di
see * appererent atria =
13/12 @ ¢ a 8 © 5 f
> = K = = 1 ie = a =A]
```


## [24th Place Solution] A Population-Based Reinforcement Learning Ecosystem

Source: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/24th-solution-a-population-based-rl-ecosystem

### Cover image

- Original image: [01-Cover-image.png](graphics/02-simulation-24th-Place-Solution-A-Population-Based-Reinforcement-Learning-Ecosystem/01-Cover-image.png)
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

### Figure 1

- Original image: [02-Figure-1.png](graphics/02-simulation-24th-Place-Solution-A-Population-Based-Reinforcement-Learning-Ecosystem/02-Figure-1.png)
- Caption / alt text: Figure 1
- Nearby article context: *Figure 1: The ecosystem from replays through GBDT, Transformer distillation, population-based PPO, evaluation, and expert feedback*
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F4717152%2F990caf5d871047db16011336adb8dd6f%2FFig1.png?generation=1789195963980879&alt=media

**OCR text (best effort):**

```text
° °
A Population-Based Learning Ecosystem
@ Expert Replays © cept Teacher } Transformervistitation (MI €)) Population-Based PPO
100-1,000 games Learn action preferences =1M parameters 20-40 opponent policies
ee Generate 15K-30K games Initialize Policy + Value 5,000 matches / cycle
rm ( Base policy + matchup Experts
i (= Gane replay) A. Learn expert action preferences ° he Eelicy = L =e —
PE {|_@ Observation Rank legal candidates using GBDT Base policy | Diverse opponent population
|] © Legal actions = : (20-40 policies)
(Ue e Selected action Goes () 338
SS, a eee
i Generated Reinfor nt one
— “| es 3 286
= ak i © (e S
QD B. Generate games with teacher Policy am Params) (w)
Run trained GBDT policy (head) JQ8
Leaderboard Human in simulated matches ae me Oia Tak pa ae)
rts experts ° i ———— tn i
ae = f—,. Oba eee8.
| @ Begin with 100-1,000 games ee Bog || || |
reco from sped | ~ - @ Train a compact Transformer ] (WWeptA) UEspett Enea epee)
agents or human experts. on the generated teacher data. @ Improve the distilled model using PPO/GAE.
m 7 _! cae . . Collect 5,000 matches per cycle against a
Each replay contains observations, ___ Generate 15K-30K games @ Initialize the action policy and aes red population of 20-40 ick
legal actions, and selected actions. with teacher decisions and final outcomes. state-value prediction. e ved ae ey ten pa a es “a
specific Experts.
C++ simulation and inference - OpenBLAS - AVX2
GPU parameter updates
CP Expert Review & Development Ky Internal Evaluation
| Human expert review ) ‘Leaderboard & metagame trends. ) ii E Coding Agents ) 320 agents - 2.2Mmatches _ Ratings - Uncertainty - Matchup results
Qe Sse ome (1 sine || Gay (eee | eee eo oe er eer
: Agent A 1500+ 35 ba rong vs. Token
| © dent key pattems iN . Fd emerging sates | l ‘© Automate training workflows, ya ° re Tso 52 4 He oe Z (@D) @ Strong vs. Control
i i @ Agentc 1420448 oo Bl © Weaker vs. Combo
Resulting development choices | @ AgentD 139060 i oa. | (@) © Weaker vs. Aggro
@ Deck and feature changes (23) Opponent selection and weights @ Expert training targets | © Accumulate matchup results.
@ Estimate strength and uncertainty. |
i} @ Examine matchup-specific strengths and weaknesses. |
```

### Fig.2

- Original image: [03-Fig.2.png](graphics/02-simulation-24th-Place-Solution-A-Population-Based-Reinforcement-Learning-Ecosystem/03-Fig.2.png)
- Caption / alt text: Fig.2
- Nearby article context: *Figure 2: A 980,916-parameter model handling up to 120 tokens. STOP is learned. Option result features are concatenated into the stem input and independently projected and added to the stem output. The policy query is obtained by linearly projecting the illustrated query_input; submission inference selects the highest valid logit.*
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F4717152%2F767ad26e0aaf40f2fc6aadbcf20102ff%2FFig2.png?generation=1789196775294496&alt=media

**OCR text (best effort):**

```text
Transformer Policy / Value Model Architecture
1. Input Token Design 2. Shared Encoder 3. Pointer Policy
Observation (Game State) Independent stems for each token type fists
Global Board Zone Option 32-d option global option hidden states STOP
stem stem stem stem result features hidden (valid options only) hidden
Global ]{ Board ]{ Zone |{ Option ]{ sToP —
token token token token token {et 128)) Go = 128) | +128) Geo 128) copa sven fre = ae aaa
Token order: [Global] [Board x max 12) [Zone x 6) [Option x max 100) {stor} ]| | |(__GeLU_}|](__cetu_)}|(_cewv_) 32 128 "+ selected_option hidden_sum
projection + step_embedding(min(selected_count, 5))
= (128 + 128) (128 + 128) (128 - 128) | || (128 + 128)
1+12+6+100+1=120 ‘Added to candidate = each option token + STOP token
Global | One token {LayerNorm| option token # candidates = valid options + STOP
token | Inpstwidth 128 = 96 generic + 2 16 deck embeddings Scoring
teed eta edt hade adel ied logit = dot(query, Key(candidate)) / V128 + candidate. bias
Up to 12 Token type embeddings (5 types) added Masking Output
Board | input width 144 = 96 generic + 3 x16 (global / board / zone / option / STOP) * mask invalid options candidate logits
token | Includes active card, attached cards, and evolution / ‘* mask already-selected options ere
board information mask STOP before select_min & probabilities
a ‘* terminate when select, max is reached
Zone | input width 64 = 48 generic + 16 6-layer shared Transformer Encoder
token y
Includes hand, trash, side / belief, and . . .
copponent-trash information Block x 6 4. Distributional Value
“on | Up to 100 Pre-LN ~ Multi-Head Self-Attention
Option | input width 144 = 96 generic + 16 + 32 (4 heads, d_model=128, head_dim=32, dropout=0) —> Residual final | (—Grear i
token | includes 32-d result features such as damage, KO, global 1985 96 96 251 1°) Softmax
rize, win, hand/de rd che i os
ee vn a ected nee Pre-LN > FFN 128 > 256 > 128 (GELU) — Residual hidden i ;
stop | 1 ae ;
Leamable parameter, 128 dimensions 51 bins, support = [-1, 1]
[-cr} token | Represents the candidate to end selection (s)=Zpizi
|B cckentsiemansic oes Final LayerNorm Note: use the expectation as the value
5. Key Constants / Parameter Counts
Key constants (hyperparameters) Parameter breakdown (exact counts)
model width | Transformer | heage |, head FEN hidden |||{ deck embedding | 512 || token type embeddings (5 types) 640 |{ policy head total 33,921
d.model | blocks | dimension | dimension 1-55 oa I st paramets 128 |) * Wer Projection 16,512
wo | ¢ | 4 | 2 | 26 | aoe 4 | Sarat = hana | 1 H/o 16512 ||| Total parameters =
deck embedding | max board ‘max option * global stem 33,280 || resultdelta: 32128 1224 ||» candidate bias 129
deck slots | width count onecount | “count _||| «board stem 35,328 || Transformer block x 6 794,880 || _* stePembedding | 768_| 980 91 6
a | 16 12 | 6 100 It ogee 25,088 (1 block = 132,480) value head total 17,331 ’
value bins schema version | © option stem 35,328 * Linear 128 -» 96 12,384
| 3 ie | aca _— | final LayerNorm 256 © Linear 96 > 51. 4947 |
```

### Inline image

- Original image: [04-Inline-image.png](graphics/02-simulation-24th-Place-Solution-A-Population-Based-Reinforcement-Learning-Ecosystem/04-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: *Figure 3: Each cycle collects 5,000 matches and updates the model using 131,072 decisions. CPU collection time and GPU update time refer to separate processing stages.*
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F4717152%2F8f4b9bcd4f5138e0586703d3e52298c4%2FFig3.png?generation=1789196853847841&alt=media

**OCR text (best effort):**

```text
Population-Based PPO Training Cycle
1. CPU Rollout Collection 2. Rollout Data | 3. GAE Computation | 4. GPU PPO Update 5. Weight Export
Current ege es)
Transformer| VS @ @ @ > iis » A »> GPU »> Model > C++
i aaa aad ‘i Inference
policy 20-40 opponent ozs —— Weights
policies
@ The current Transformer @ Record states, selected @ Compute advantages @ Update the policy, value head, @ Export the updated model
policy plays against a weighted actions, old action log and returns. and embeddings. weights for C++ inference.
papuletion of 20-40 opponent probabilities, old value ©  ‘Discountfactor: @ Batch size: 1,024 decisions. © Use the new policy for
Ps po estimates, and terminal gamma = 1.0. @ Optimizer updates: 128. the next rollout cycle.
@ Opponent weights reflect win/draw/loss outcomes. a
5 @ Total decisions used for
metagame frequency, opponent @ GAE parameter: the update: 131,072.
strength, and difficult matchups. e oe ine coleated data lambda = 0.99. exons ae " os ‘
arning stage. .
@ Collect 5,000 matches Ce eee ae - es P .
er cycle. @ Update time: approximately
. ; : vot 10-15 seconds on one
@ Game simulation, feature i
extraction, policy inference, single GPU.
action sampling, and rollout SS ey
recording run in C++. H @ Learning rate is calibrated to a global |
@ Inference uses OpenBLAS ag of approximately 0,004. 1
and AVX2. | @ Calibration is performed when the |
a E , starting checkpoint or opponent — |
@ Collection time: approximately | distribution changes; itisnota |
50-60 seconds on 32 vCPU, | per-cycle early-stopping rule. |
or 30-40 seconds on 64 vCPU. Ce ae ee
Current policy for the next cycle
Base policy: 300-2,500 cycles (1.5M-12.5M matches)
```

### Inline image

- Original image: [05-Inline-image.png](graphics/02-simulation-24th-Place-Solution-A-Population-Based-Reinforcement-Learning-Ecosystem/05-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: *Figure 4: Experts trained independently from the base are selected according to the opponent's revealed key cards. Unknown matchups or insufficient information use the base, and only one selected checkpoint runs for a decision.* The general base model learns broad skills in setup, resource management, search, attacks, and multiple selection. An Expert copies that checkpoint and continues PPO with a larger share of games against important target matchups. Representative additional training is approximately 300 cycles, or 1.5 million games, per Expert. Each Expert has its own optimizer, rollout data, and checkpoints. Starting from the same foundational abilities, it adapts attack order, Prize planning, card preservation, and board development to its target matchups rather than forcing every adjustment into one policy. Our final submissions used six or seven Experts. At runtime, revealed c
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F4717152%2F8d726cec891ea3b18eb7ca79effbd208%2FFig4.png?generation=1789196909742703&alt=media

**OCR text (best effort):**

```text
° eae
From A Base Policy to Matchup Specialists
4 4 . . s, ee
1. Expert Trainin g Train multiple matchup-specific policies from a common base model
Matchup A Expert A Policy collection:
fr ae) ( a) a
Copythesame | emesis | gi. contrue reo Separate nimi (@) base + 6-7 Experts
‘checlpoint | ch age independent and checkpoint — =
~ ae ectpoint || EN rat l (6) | ]
Trained base
mara = a —-.
=1M\parameters| Copy the same Increase the Separate optimizer (©) 4
=) trained base training weight ce) Continue PPO > SE states, rollout data, Besealcy | Expert A)f\ExpertB fl Expert C
(@) checkpoint oitelaoe independently and checkpoint (0) (IM params) |
———————————
(@) Matchup C Expert C (@)
“y eee eee
Copy the same wW goeetie ce eo It Separate optimizer (@) (os)
ehaltee raining weight re): Continue P Panta nad
=) checkpoint ciel independently J ‘and checkpoint Expert D penis Expert F é
coo Additional matchup experts trained in the same way --- J ! Each Expert is a complete
5 = Transformer checkpoint.
© Approximately 300 additional PPO cycles per Expert
© Approximately 1.5M matches per Expert
Available checkpoints
° °
2. Po li cy Se lecti on Use the base policy at first, then switch to a matchup specialist when possible
" : Observe revealed Check for a recognized } Run the selected Choose a Continue
(1) Match begins (2) Uselbase/policy (3) opponent cards (4) deck archetype (vy) Ree Sa ; (5) ccanetorned (6) legal action (7) the match
ee Select the om
= Pp a =
a © Pament’ nan -
jeeuueue) (e) © orireticent orton Coessas)
Ul Sea in At
4 © Observe opponent's Examples revealed Abra, Kadabra Select one legal
. aba 4 ne, fovea a tpubicinto) | | "Gr Alakazam identifies the Continue with Q eens action forthe .. eae rose
information yet for early decisions, || * Garesayeaddeove time Alakazam matchup. thebasepokey — (@) ||| ‘gameenaine. policy.
Observe revealed opponent cards (repeat at later decisions)
Additional © Routing uses revealed key cards. © Only the selected checkpoint runs for each decision. © Routing selects whole models, |
tional notes | © Opponent hidden hand and deck contents are not accessed. © Expert outputs are not averaged. | Not experts inside Transformer layers. |
```

### Fig.5

- Original image: [06-Fig.5.png](graphics/02-simulation-24th-Place-Solution-A-Population-Based-Reinforcement-Learning-Ecosystem/06-Fig.5.png)
- Caption / alt text: Fig.5
- Nearby article context: *Figure 5: The evaluation system estimates strength and uncertainty from accumulated outcomes and feeds them back into opponent selection. Clusters, distributions, and the website view are schematic illustrations. The bottom section shows automation from GitHub through evaluation and publication.*
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F4717152%2F3105e49c8aebda56dd9e56877ca4cb92%2FFig5.png?generation=1789196985762333&alt=media

**OCR text (best effort):**

```text
Adaptive Population Evaluation
1. Ada ptive Evaluation Allocate a limited match budget adaptively, estimate strength and uncertainty, and retain full matchup records.
(1) Registered Agent Population 2) Adaptive Matchmaking (3) Parallel Internal Matches (4) Cumulative Match History (5) Bayesian Bradley-Terry
A G@ conpetve Up to 5,000 matches per new agent W/D/L = Match counts «Errors «Steps |_| strength + uncertainty ] {Win-rate profile weighting}
(@) matchups = 5
is e* . ORO) @.@ OReROM w]
Boag Saltese (es |
= q ear ez |
ll 2.0 || Or @ Oe @ ee
320 agents —_—_- ©vwe@ . i:
2M secirnaleted ratches ae © Fit a Bayesian Bradley-Terry model
@ Select matchups using current eee to accumulated results. |
=H as rating estimates and their uncertainty. 4 Esti iS ctrenath
© Manian a popsiation oxataning © Prioritize competitive predicted @ Runselected matchesin parallel. | | @ Accumulate raw results for each ae |
aire oe polis) and matchups, uncertain strength © Re-estimate ratings and select agent pair. onkedtea Fie siuencefnesr-cuicata_|
relatedimodel variants. differences, and under-sampled pairs. ‘opponents again between batches. | | @ Retain wins, draws, losses, a |
© Evaluate newly added agents © Connect new agents to established d Marte Brine. |
peer fa eenertl © Continue until the uncertainty Unresolved games, errors, and t€PS: | | @ Preserve raw results independently
© Balance first and second player target or match budget is reached. of rating weights.
assignments.
Update opponent selection
2. Ana lyzi hg Results Matchup records reveal differences that a single rating cannot capture.
Win-Rate Profile Clustering — Evaluation Website
aa ——— —== © Rating and uncertainty
al x 2 ~. al a, _ aes
Z SA P > ) | @ Observed vs. model-predicted
| Vt [)
\ IN as 1 igor © ® © Match counts and W/D/L
\ y ee y’ 2s ‘ e oe - wae © Allagents or cluster representatives
ae a — ae So Matchups = = Ba a
© Group agents by similar matchup results. clusters ols | | + | (identify generalists) specialist)
@ Use deck similarity as supporting information. Q Search and matchup weaknesses.
3 0 Autom ation Automatically run evaluations when new agents are merged.
Agent merged GitHub Actions Cloud Run evaluation Database / Website © Typically available in
into main Run evaluation workflow Run matches and update ratings Store results and update site approximately 20 minutes
F a @ Unresolved games are recorded but excluded @ —Rawmatchup results remain available | += @_~—_Clusters may contain related )
i) Additional notes | © Draws count as half a win for each agent. | font nike | afer weiting, | ey vats J
```

### Fig.6

- Original image: [07-Fig.6.png](graphics/02-simulation-24th-Place-Solution-A-Population-Based-Reinforcement-Learning-Ecosystem/07-Fig.6.png)
- Caption / alt text: Fig.6
- Nearby article context: *Figure 6: The rating list filtered to representative agents from each cluster. Estimated strength, uncertainty, match count, win rate, and correction weight can be inspected together.* ![Fig.7](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F4717152%2F9af48293bdb666f360205c54cff6a154%2FFig7.png?generation=1789197099149703&alt=media) *Figure 7: Each cell shows the row agent's win rate against the column agent. Numbers and colors reveal favorable and unfavorable matchups that the overall ranking alone cannot show.* Estimation batches linear equations, covariance computations, and win-rate profile distances into matrix operations. History is incrementally stored as pairwise counts, and cumulative results are reused when evaluation is recalculated. Alongside fast inference, incremental aggregation and automated publication made it practical to accumulate appro
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F4717152%2F58a3bcd64d47dda38720955c212f859f%2FFig6.png?generation=1789197086294181&alt=media

**OCR text (best effort):**

```text
Rating List Agent filtering System representatives only Recent updates highlighted

# AGENT RATING (2 (y) LCB\2) ¢ UNCERTAINTY (2) ¢ NUMBER OF MATCHES ¢ WIN RATE ¢ BT WEIGHTS (?) ¢ LAST BEST ¢

1 1525.7 1514.3 + 5.7 5,125 79.6% 1.72 23 days ago

2 1493.2 1481.5 +58 5,054 78.0% 1.43 23 days ago

3 1470.6 1460.2 + 5.2 5,782 75.7% 1.60 25 days ago

4 (@) 1421.0 1408.9 +61 5,000 73.1% 1.08 23 days ago
5 (e) 1300.9 1290.2 + 5.3 6,983 65.9% 0.83 29 days ago

6 (e) 1300.8 1291.3 +48 6,925 68.0% 1.35 31 days ago

7 1292.8 1282.2 + 5.3 6,548 64.9% 0.93 28 days ago

8 1259.5 1249.3 +5.1 7,672 65.2% 0.77 35 days ago

9 1244.8 1234.9 +49 6,672 64.2% 1.18 31 days ago

10 (e) 1221.6 1210.5 +5.5 6,664 63.0% 0.78 30 days ago

| 11 @ 1189.0 1176.9 +61 5,081 56.0% 0.77 23 days ago
12 1179.8 1170.4 +47 7,775 61.6% 1.06 38 days ago

| 13 @ 1120.4 1107.9 + 6.2 5,108 51.2% 0.68 24 days ago
```

### Fig.7

- Original image: [08-Fig.7.png](graphics/02-simulation-24th-Place-Solution-A-Population-Based-Reinforcement-Learning-Ecosystem/08-Fig.7.png)
- Caption / alt text: Fig.7
- Nearby article context: *Figure 7: Each cell shows the row agent's win rate against the column agent. Numbers and colors reveal favorable and unfavorable matchups that the overall ranking alone cannot show.* Estimation batches linear equations, covariance computations, and win-rate profile distances into matrix operations. History is incrementally stored as pairwise counts, and cumulative results are reused when evaluation is recalculated. Alongside fast inference, incremental aggregation and automated publication made it practical to accumulate approximately 2.2 million matches.
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F4717152%2F9af48293bdb666f360205c54cff6a154%2FFig7.png?generation=1789197099149703&alt=media

**OCR text (best effort):**

```text
"4 $e 3 SS @ * © B & @ = &
2 -- 74% += 81% += 35% += «64% ~=—«GT% ~—«9A% = 8SE% = 7A% ~=—«41%_~—« 93% ~—«*100%
x 26% -- 56% 70% 81% 96% 63% 100% 93% 78% 96% 96%
ra 19% 44% -- 46% 33% 90% 26% 67% 100% 96% 96% 93%
D 65% 30% 54% -- 59% 69% 63% 58% 89% 78% 96% 100%
@ 36% 19% 67% 41%  -- 89% 55% 64% 57% 66% 48% 100%
& 33% 4% 10% 31% 1% -- 19% 64% 72% 65% 81% 92%
BS 6% += 37% 74% «37% «45% = BI%—— = «= 4B%~=— 0% 55% ~—4EM%_~—«92%
& 15% 0% 33% 42% 36% 36% 54% -- 28% 58% 57% 96%
x 26% 7% 0% 1% 43% 28% 100% 72% -- 81% 73% 100%
@ 59% 22% 4% 22% 34% 35% 45% 42% 19%  -- 4% 96%
© 1% 4% 4% 4% 52% 19% 54% 43% 27% 96%  -- 93%

% % % % % % % hoo
& 0% 4% 7% 0% 0% 8% 8% 4% 0% 4% 7%
```

