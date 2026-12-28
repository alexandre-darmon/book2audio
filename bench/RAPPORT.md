# Accélérer book2audio : mesures et résultat

Mesures du 27 décembre 2026.

- **Machine** : MacBook Pro M6, 32 Go, 12 cœurs (2 Super, 4 Performance, 6 Efficiency), GPU 12 cœurs, macOS 27.3, sur secteur. Navigateur ouvert (environ 18 % du GPU en bruit de fond).
- **Bibliothèques** : mlx-audio 0.6.5, mlx 0.32.4, pocket-tts 4.0.1, moshi_mlx 0.2.12.
- **Textes** ([extrait/](extrait/)) : *Le Tour du monde en quatre-vingts jours*, chapitres I à III (30 819 caractères, 197 passages) ; chapitre II seul (7 836 caractères, 35 passages) ; extrait court (2 008 caractères, 13 passages).
- **Vitesse** : durée d'audio divisée par le temps de lecture, chargement du modèle exclu. Dans les essais de lots faits avec le prototype (`lots.py`), les silences ajoutés entre les passages ne sont pas comptés.
- **Mémoire** : pic du processus et de ses sous-processus.

## En bref

| Hypothèse | Gain | Décision |
|---|---|---|
| A. Encoder pendant la lecture | moins de 5 %, dans le bruit de mesure | déjà en place, rien à gagner de plus |
| **B. Lire plusieurs passages à la fois (Voxtral)** | **3,9 fois plus rapide** (4-bit), environ 6 fois (pleine taille) | **mis en place** |
| C. Plusieurs lecteurs en parallèle | Pocket +13 % au mieux, pour 2 fois plus de mémoire ; Kyutai aucun | écarté |
| D. Passages plus courts ou plus longs | moins de 4 % | écarté |
| Limiter la réserve de mémoire de MLX | même vitesse, jusqu'à 5 Go de mémoire en moins | mis en place |

## Un roman de 600 000 caractères

Par règle de trois à partir des trois chapitres.

| Mac | Modèle | Avant | Après |
|---|---|---|---|
| M6, 32 Go | Voxtral 4-bit | 3 h 35 | **environ 55 min** |
| M6, 32 Go | Pocket | 1 h 38 | 1 h 38 |
| M6, 32 Go | Kokoro | 28 min | 28 min |
| M1, 8 Go | Voxtral 4-bit | environ 25 h | **non mesuré** |
| M1, 8 Go | Pocket | environ 12 h | 12 h |
| M1, 8 Go | Kokoro | environ 4 h | 4 h |

Les lignes du M1 viennent des vitesses déjà notées dans le projet, pas de mesures faites ici. L'application n'y annonce aucun gain tant qu'elle ne l'a pas mesuré sur ce Mac.

## A. Encodage pendant la lecture

L'encodage prend 4 à 6 s pour 31 minutes d'audio : même supprimé, il ne changerait presque rien.

| Modèle | Variante | Temps | Vitesse | Mémoire | Qualité |
|---|---|---|---|---|---|
| Kokoro | en parallèle (actuel) | 85,3 s puis 83,3 s | 21,7x puis 22,2x | 4,9 Go | référence |
| Kokoro | l'un après l'autre | 82,6 s puis 85,2 s | 22,4x puis 21,7x | 5,0 Go | mêmes durée et niveau |
| Pocket | en parallèle (actuel) | 301,1 s | 5,27x | 2,2 Go | référence |
| Pocket | l'un après l'autre | 298,4 s | 5,32x | 2,2 Go | mêmes durée et niveau |

## B. Plusieurs passages à la fois

Seul, Voxtral passe son temps à faire venir ses poids de la mémoire. Une fois qu'ils sont là, un passage de plus coûte peu.

### Ce que permettent les bibliothèques

| Modèle | Où | Lots |
|---|---|---|
| Voxtral | `mlx_audio/tts/models/voxtral_tts/voxtral_tts.py`, `Model.generate` | un seul texte, mais `decode_one_frame` accepte un lot et `BatchKVCache` existe : c'est ce qui est utilisé |
| Kokoro | `KokoroModel.__call__` | un seul texte |
| Chatterbox | `chatterbox.py` | « only batch size of one allowed for now » |
| Kyutai | moshi_mlx, `TTSModel.generate` et `LmGen` | la liste est acceptée, mais la mémoire interne est réservée pour un seul texte |
| Pocket | pocket-tts | un seul texte |

### Prototype, Voxtral 4-bit, chapitre II

| Passages à la fois | Réserve MLX | Temps | Vitesse | Mémoire | Niveau | Durée |
|---|---|---|---|---|---|---|
| 1 (référence) | libre | 165,4 s | 2,70x | 4,2 Go | -21,2 LUFS | référence |
| 1, autre tirage au sort | libre | 163,7 s | 2,67x | 4,9 Go | -21,3 | -2,1 % |
| 2 | libre | 127,4 s | 3,48x | 5,7 Go | -21,3 | -0,9 % |
| 4 | libre | 82,7 s | 5,42x | 7,3 Go | -21,2 | +0,3 % |
| 8 | libre | 65,7 s | 6,74x | 9,2 Go | -21,3 | -1,0 % |
| 4 | 512 Mo | 74,4 s | 6,02x | 4,1 Go | -21,2 | +0,3 % |
| 8 | 512 Mo | 61,4 s | 7,21x | 4,0 Go | -21,3 | -1,0 % |
| 8 | 128 Mo | 61,4 s | 7,21x | 4,4 Go | -21,3 | -1,0 % |
| **16** | 512 Mo | **41,4 s** | **10,69x** | 4,7 Go | -21,3 | -1,0 % |
| 24 | 256 Mo | 40,0 s | 10,99x | 4,6 Go | -21,3 | -1,6 % |
| 32 | 256 Mo | 33,2 s | 13,48x | 4,8 Go | -21,4 | +0,2 % |

Le lot de 16 a été retenu : 32 irait encore un peu plus vite, mais une interruption ferait relire deux fois plus de passages.

### L'application, telle que livrée

| Modèle | Texte | Passages à la fois | Temps | Vitesse | Mémoire | Swap ajouté | Niveau | Durée |
|---|---|---|---|---|---|---|---|---|
| Voxtral 4-bit | 3 chapitres | 1 (avant) | 663,5 s | 2,80x | 4,2 Go | 0 | -21,2 LUFS | 1 859,7 s |
| **Voxtral 4-bit** | 3 chapitres | **16 (choisi seul)** | **170,7 s** | **10,87x** | 5,0 Go | 0 | -21,2 LUFS | 1 856,4 s |
| Voxtral 4-bit | court | 1 | 41,6 s | 2,84x | 3,1 Go | 0 | -21,4 | 118,3 s |
| Voxtral 4-bit | court | 16 (choisi seul) | 15,5 s | 7,65x | 4,0 Go | 0 | -21,3 | 118,2 s |
| Voxtral complet | court | 1 (prototype) | 120,7 s | 0,97x | 8,4 Go | 0 | -21,3 | 117,3 s |
| Voxtral complet | court | 2 | 55,1 s | 2,09x | 8,2 Go | 0 | -21,5 | 115,1 s |
| Voxtral complet | court | 4 | 34,3 s | 3,37x | 8,5 Go | 0 | -21,3 | 115,6 s |
| Voxtral complet | court | 16 | 19,8 s | 5,85x | 8,6 Go | 0 | -21,4 | 115,5 s |

L'extrait court n'a que 13 passages : il ne remplit pas un lot de 16, d'où une vitesse plus basse.

### Qualité

- Le prototype réglé sur un seul passage redonne exactement l'audio actuel, au bit près. La méthode de calcul est donc la même.
- À plusieurs, les calculs sont arrondis autrement et le hasard du modèle n'est plus tiré dans le même ordre : une phrase donnée peut avoir une autre intonation.
- Cet écart reste dans la variation naturelle du modèle. Entre deux lectures un par un, la durée totale change de 2,1 % et celle d'un passage de 32 % au plus ; par lots de 4 à 8, de 1 % et de 22 % au plus.
- Sur les trois chapitres lus par l'application, la durée totale change de 0,2 %. Les plus grands écarts par passage sont sur des répliques d'un mot (« Quand ? » : 0,32 s contre 0,48 s) et sur un passage que la lecture actuelle dit anormalement lentement.
- Aucune fin de passage coupée, aucun débit anormal, aucun passage sauté.
- Les mots sautés, répétés ou inventés ont été mesurés à part : voir [FIDELITE.md](FIDELITE.md).
- **L'écoute reste à faire** : les mesures ne disent pas tout. Les fichiers sont dans `bench/ecoute/` (non commités) : `1-actuel-un-par-un` et `2-nouveau-par-lots` pour le 4-bit, `3-…` et `4-…` pour la version complète.

## Mémoire et swap

- MLX gardait en réserve la mémoire dont il n'avait plus besoin. Limiter cette réserve ne ralentit ni Voxtral ni Kokoro : par lots de 8, le pic passe de 9,2 à 4,0 Go ; Kokoro, de 4,6 à 2,4 Go.
- Le nombre de passages est choisi à chaque chapitre selon la mémoire vraiment disponible (pages libres et copies de fichiers). Le « niveau de mémoire » de macOS n'est pas utilisé : il compte comme libre la mémoire des autres applications.
- Un dixième de la mémoire, et au moins 0,8 Go, reste toujours à macOS. Sur un Mac de 8 Go, jamais plus de 4 passages.
- Si la mémoire baisse ou si le swap augmente pendant la lecture, le nombre de passages est divisé par deux, jusqu'à un seul.
- **Limite** : cette protection a été vérifiée par des simulations et sur le M6, où il n'y a pas eu de swap. Elle n'a pas été essayée sur un vrai Mac de 8 Go. Elle ne peut pas empêcher macOS d'utiliser le disque pour d'autres applications.

## C. Plusieurs lecteurs, chapitre II

| Modèle | Lecteurs | Temps | Vitesse | Mémoire | Cœurs occupés | Qualité |
|---|---|---|---|---|---|---|
| Pocket | 1 | 68,8 s | 5,35x | 2,1 Go | 1,4 | référence |
| Pocket | 2 | 60,8 s | 6,04x | 4,0 Go | 2,8 | mêmes durée et niveau |
| Pocket | 3 | 64,0 s | 5,74x | 6,0 Go | 4,2 | mêmes durée et niveau |
| Pocket | 4 | 65,3 s | 5,63x | 8,0 Go | 5,4 | mêmes durée et niveau |
| Kyutai (6 passages) | 1 | 114,5 s | 0,39x | 6,6 Go | | référence |
| Kyutai (6 passages) | 2 | 113,6 s | 0,41x | 12,9 Go, 320 Mo de swap | | même niveau |
| Kyutai (6 passages) | 3 | 116,3 s | 0,40x | 18,9 Go | | +1,2 LUFS |

Pourquoi Pocket ne gagne presque rien : `coeurs.py` montre que quatre processus font 3,1 fois plus de calcul ordinaire, mais pas plus de grands produits de matrices (0,9 fois), et nettement moins de produits matrice-vecteur (0,24 fois). Les lecteurs se disputent donc très probablement la même unité de calcul matriciel.

## D. Longueur des passages, chapitre II

La limite actuelle est de 350 caractères.

| Modèle | 175 | 350 (actuel) | 700 | Verdict |
|---|---|---|---|---|
| Voxtral 4-bit | 2,76x | 2,70x | 2,57x, 6,2 Go | aucun gain |
| Pocket | 5,52x | 5,35x | 5,43x | aucun gain : la bibliothèque redécoupe elle-même |
| Kokoro | 22,9x | 22,6x | 22,6x | aucun gain, et 175 allonge l'audio de 7 % |

## Estimations de temps

- La vitesse est maintenant comptée sur le texte et non sur l'audio. La voix dit environ 1 000 caractères par minute (Pocket 1 165), alors que les estimations en supposent 900 : elles étaient trop longues de 10 % pour Voxtral et de 29 % pour Pocket.
- Kokoro partait sur tous les Mac de la vitesse du M1 (2,4x) : le M6 part maintenant de 24x.
- La vitesse de Voxtral est retenue avec le nombre de passages lus à la fois, et l'estimation suit le nombre que la mémoire permet.
- Le temps restant compte les passages lus d'avance.

## Refaire les mesures

```bash
bench/appli.sh /tmp/mesures
```

`suite.sh` relance les hypothèses A, C et D et une partie de B, `reglages.sh` les réglages de B, `reference.py --lot 1` la lecture un par un. Les résultats bruts sont dans [resultats/](resultats/). `reference.py` a servi avant et après le changement : les fichiers `ref-*`, `A-*`, `C-*` et `D-*` ont été mesurés avec l'ancien `book2audio.py`.
