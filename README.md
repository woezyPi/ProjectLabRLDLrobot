# Project Lab — Federated Deep RL for Mobile Robots

Apprentissage par renforcement profond **fédéré** pour la navigation sans collision de robots mobiles
(TurtleBot3 Burger) simulés sous **Webots**. Trois robots entraînent chacun un agent DQN en local
et partagent périodiquement leurs poids via **FedAvg**, sans jamais échanger leurs transitions.

Le dépôt compare 5 configurations : DQN / Double DQN / Dueling Double DQN, en mode local ou fédéré.

## Stack

| Couche | Outils |
|---|---|
| Simulation | Webots (monde `turtlebot3_burger.wbt`, LiDAR LDS-01, moteurs différentiels) |
| Apprentissage | Python, PyTorch (DQN, Double DQN, Dueling), NumPy |
| Fédération | FedAvg par fichiers (`torch.save` atomique + `os.replace`) |
| Analyse | pandas, matplotlib, notebooks Jupyter |
| Config / tests | PyYAML (`configs/benchmark.yaml`), pytest |

## Architecture

```
scripts/src/    DQN, DuelingDQN, DDQNTrainer, ReplayBuffer, reward, FederatedClient, évaluation
controllers/    Contrôleurs Webots (frl_agent, superviseur, bench_agent, bench_supervisor)
configs/        benchmark.yaml (seeds, hyperparamètres, expériences)
scripts/        run_benchmark.py, generate_world.py
worlds/         Mondes Webots
checkpoints/    Modèles entraînés (.pt)
results/        Logs CSV d'entraînement et d'exploration
tests/          Tests du benchmark
```

## Formulation mathématique

### Observation
Le LiDAR (360°) est découpé en $K=12$ secteurs ; on garde le minimum de chaque secteur, normalisé par la portée max :

$$
s_t^{(k)} = \frac{\min_{i \in \text{secteur } k} d_i}{d_{\max}} \in [0,1]
$$

Empiler $H=4$ pas de temps donne l'état $S_t = [s_{t-3}, s_{t-2}, s_{t-1}, s_t] \in \mathbb{R}^{48}$.

### Actions
$\mathcal{A}=\{0,\dots,4\}$ : avancer, virage doux gauche, virage doux droite, reculer, pivoter (vitesses roues $(v_L, v_R)$ fixes).

### Récompense
Avec $d_t = d_{\max}\cdot\min_{k \in \text{12 derniers}} s_{t+1}^{(k)}$ :

$$
r_t = -0.01 + \rho(a_t) - \pi(d_t),\qquad
\rho = \{1.0,\ 0.2,\ 0.2,\ -0.2,\ -0.1\}
$$

$$
\pi(d) = \begin{cases} 3 & d < 0.18 \\ 1 & 0.18 \le d < 0.30 \\ 0 & \text{sinon} \end{cases}
$$

Récompenses terminales : collision $-20$, blocage ($\textit{stuck}$) $-10$, timeout $0$.

### Q-learning profond
Fonction de valeur d'action $Q_\theta(s,a)$, objectif $\mathbb{E}\left[\sum_t \gamma^t r_t\right]$ avec $\gamma = 0.99$.

**DQN** (cible via le réseau cible $\theta^-$) :

$$
y = r + \gamma\,(1-d)\,\max_{a'} Q_{\theta^-}(s', a')
$$

**Double DQN** (sélection par le réseau en ligne, évaluation par la cible) :

$$
y = r + \gamma\,(1-d)\,Q_{\theta^-}\!\Big(s', \arg\max_{a'} Q_\theta(s', a')\Big)
$$

**Dueling** (séparation valeur / avantage) :

$$
Q(s,a) = V(s) + A(s,a) - \frac{1}{|\mathcal{A}|}\sum_{a'} A(s,a')
$$

**Perte** Huber (SmoothL1) sur le batch $B$, avec clipping de gradient (norme $\le 10$) :

$$
\mathcal{L}(\theta) = \frac{1}{|B|}\sum_{(s,a,r,s',d)\in B} \text{Huber}\big(Q_\theta(s,a) - y\big)
$$

Le réseau cible est recopié tous les 200 pas : $\theta^- \leftarrow \theta$.

**Exploration** $\varepsilon$-greedy avec décroissance multiplicative :

$$
\varepsilon_{t+1} = \max(\varepsilon_{\min},\ \lambda\,\varepsilon_t),\quad \varepsilon_0=1,\ \varepsilon_{\min}=0.05,\ \lambda = 0.9995
$$

### Agrégation fédérée (FedAvg)
Pour $N=3$ robots, $n_i$ le nombre d'échantillons de contribution du client $i$ :

$$
\theta_{\text{global}} = \sum_{i=1}^{N} \frac{n_i}{\sum_j n_j}\,\theta_i
$$

Le robot 1 joue le rôle de coordinateur : il attend les 3 fichiers `round_XXXXX/robot_i.pt`, agrège, publie
`global.pt`. Chaque client charge ensuite $\theta_{\text{global}}$ dans ses réseaux en ligne **et** cible,
puis réinitialise les moments d'Adam. Synchronisation tous les 10 épisodes.

## Architecture des réseaux

- **DQN** : `48 → 128 → 128 → 5` (ReLU)
- **DuelingDQN** : tronc `48 → 128 → 128`, puis têtes $V$ (`128→1`) et $A$ (`128→5`)

## Benchmark

Défini dans `configs/benchmark.yaml` : 3 seeds (11, 22, 33), 150 épisodes de 300 pas max, évaluation tous les
25 épisodes (10 épisodes), $\text{lr}=3\times10^{-4}$, batch 64, buffer 50 000.

| Expérience | Double | Dueling | Fédéré | DP locale | DP centrale | Agrégation sécurisée |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| `dqn_local` | | | | | | |
| `ddqn_local` | ✓ | | | | | |
| `dueling_ddqn_local` | ✓ | ✓ | | | | |
| `ddqn_fedavg` | ✓ | | ✓ | | | |
| `ddqn_median` | ✓ | | ✓ | | | |
| `dueling_ddqn_fedavg` | ✓ | ✓ | ✓ | | | |
| `dueling_ddqn_median` | ✓ | ✓ | ✓ | | | |
| `ddqn_fedavg_fault` | ✓ | | ✓ | | | |
| `ddqn_median_fault` | ✓ | | ✓ | | | |
| `dueling_ddqn_fedavg_fault` | ✓ | ✓ | ✓ | | | |
| `dueling_ddqn_median_fault` | ✓ | ✓ | ✓ | | | |
| `ddqn_fedavg_dp` | ✓ | | ✓ | ✓ | | |
| `ddqn_median_dp` | ✓ | | ✓ | ✓ | | |
| `dueling_ddqn_fedavg_dp` | ✓ | ✓ | ✓ | ✓ | | |
| `dueling_ddqn_median_dp` | ✓ | ✓ | ✓ | ✓ | | |
| `dueling_ddqn_fedavg_cdp` | ✓ | ✓ | ✓ | | ✓ | |
| `dueling_ddqn_fedavg_secagg` | ✓ | ✓ | ✓ | | | ✓ |

Les variantes `_fault` amplifient la mise à jour de `robot_3` à partir du troisième round ; elles testent ce scénario précis, pas toutes les attaques possibles. Exemple de smoke test Dueling DDQN sain/fautif :

```bash
python -m scripts.run_benchmark --smoke \
  --methods dueling_ddqn_fedavg dueling_ddqn_fedavg_fault \
           dueling_ddqn_median dueling_ddqn_median_fault \
  --seeds 13 --budget 3000 --eval-episodes 2 --federation-interval 1000
```

Pour consulter les résultats de navigation et de robustesse à l’empoisonnement, ouvrir [notebooks/07_federated_comparison.ipynb](./notebooks/07_federated_comparison.ipynb).

Les variantes `_dp` ajoutent du bruit gaussien **sur chaque robot avant l’envoi**. Elles bornent la norme L2 de l’update client à `C` puis ajoutent un bruit d’écart-type `2 × C × σ`, pour une adjacency « remplacement du jeu de données complet d’un robot ». L’epsilon indiqué est une borne RDP composée sur les rounds avec participation complète ; c’est une garantie au niveau du robot, pas de chaque scan individuellement. La source d’aléa système n’est pas journalisée afin de ne pas révéler le bruit et les exécutions DP ne sont donc pas bit-à-bit reproductibles.

Exemple smoke comparant les agrégateurs Dueling sains et DP :

```bash
python -m scripts.run_benchmark --smoke \
  --methods dueling_ddqn_fedavg dueling_ddqn_fedavg_dp \
           dueling_ddqn_median dueling_ddqn_median_dp \
  --seeds 15 --budget 1800 --eval-episodes 1 --federation-interval 600 \
  --dp-clip-norm 1.0 --dp-noise-multiplier 1.0 --dp-delta 1e-5
```

La comparaison principale de confidentialité fixe Dueling DDQN + FedAvg et confronte le baseline sans protection, la DP centrale (`_cdp`) et l’agrégation sécurisée (`_secagg`). La DP centrale suppose un agrégateur de confiance : il voit les updates individuels, puis ajoute du bruit au modèle global. L’agrégation sécurisée utilise des clés X25519 éphémères et des masques pair-à-pair ; elle protège les updates individuels du coordinateur, mais ne fournit pas de DP, ne tolère pas les abandons et ne couvre pas la collusion entre clients. Le rapport est dans [notebooks/09_shared_privacy_comparison.ipynb](./notebooks/09_shared_privacy_comparison.ipynb). L’expérience locale DP séparée est conservée dans [notebooks/08_privacy_comparison.ipynb](./notebooks/08_privacy_comparison.ipynb).

Commande smoke pour la comparaison partagée :

```bash
python -m scripts.run_benchmark --smoke \
  --methods dueling_ddqn_fedavg dueling_ddqn_fedavg_cdp \
           dueling_ddqn_fedavg_secagg \
  --seeds 17 --budget 1800 --eval-episodes 1 --federation-interval 600 \
  --dp-clip-norm 1.0 --dp-noise-multiplier 1.0 --dp-delta 1e-5
```

Chaque exécution conserve ses paramètres et empreintes de sources dans `metadata.json`, les versions
des paquets installés dans `environment.packages.txt`, et la version de Webots, l’environnement Python et
les graines réellement utilisées par chaque robot dans `*_runtime.json`. Le benchmark active les
opérations PyTorch déterministes. Les exécutions ne remplacent pas un dossier de résultats existant :
utiliser un nouveau seed pour une nouvelle exécution.

Exemple de smoke test apparié (remplacer `12` par un seed dont le dossier de résultats n'existe pas) :

```bash
python -m scripts.run_benchmark --smoke \
  --methods ddqn_local ddqn_fedavg ddqn_median \
           dueling_ddqn_local dueling_ddqn_fedavg dueling_ddqn_median \
  --seeds 12 --budget 1000 --eval-episodes 2 --federation-interval 1000
```

## Installation et lancement

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m scripts.run_benchmark
pytest tests/
```

Pour l'entraînement en simulation, ouvrir `worlds/` dans Webots et assigner les contrôleurs de
`controllers/` aux robots.

## Notes

Les dossiers générés (`research_smoke*`, `federation/round_*`, `.venv`) sont ignorés par git.
