# La voix dit-elle bien le texte ?

Mesures du 27 décembre 2026, Voxtral 4-bit (`fr_female`), MacBook Pro M6, 32 Go. Le Mac était sur batterie : les temps sont indicatifs.

## En bref

| Défaut | Fréquence | Contrôle | Décision |
|---|---|---|---|
| **Paroles inventées** autour d'un passage très court (« Quatre. » devient 9 s de charabia) | 1 sur 2 364 passages du livre, mais **2,2 % des titres d'un seul mot** | durée du passage : gratuit | **relu, 5 lectures** |
| « t » final avalé : « Huit. » entendu « hui » | **23 % des « Huit. » seuls** | aucun : la durée est normale | **« Chapitre huit. »** |
| Petit mot avalé ou remplacé (« Très possible » devient « Possible ») | 5,5 pour 1 000 passages, sans doute plus | Whisper seulement | rien |
| Petit son ajouté ou déformé (« Eh bien » devient « Ah bien ») | 5,1 pour 1 000 passages | Whisper seulement | rien |
| Phrase sautée ou répétée, fin coupée net | aucune trouvée sur 2 364 passages | | rien |

- Whisper ajoute 32 à 43 % de temps et 3,7 Go de mémoire, pour une limite fixée à 5 %. Il est écarté.
- Un livre de 30 chapitres titrés par un simple numéro a environ une chance sur deux de contenir au moins un titre délirant. C'est ce qui justifie la relecture.

## Méthode

1. L'extrait complet (197 passages) est lu 10 fois en réglage automatique (lots de 16) et 2 fois un par un, avec des tirages différents : **2 364 passages**.
2. Chaque passage est transcrit par `mlx-community/whisper-large-v3-turbo`, puis comparé au texte envoyé à la voix.
3. Un écart ne compte que si quatre transcriptions différentes le voient : 190 passages signalés par une seule transcription, 77 par les quatre.
4. Les 77 sont triés un par un. Un second calcul demande à Whisper si le son ressemble plus au texte prévu ou au texte entendu, avec les 11 autres lectures du même passage comme témoins. Il reste **26 vrais défauts**.

Fausses alertes de Whisper à connaître : il saute les premiers mots sans silence devant, oublie des nombres (« le 29 septembre » devient « le septembre »), et entend « six heures vingt » quand la voix dit bien « six heures moins vingt ».

### Ce que Whisper ne voit pas

Sur 60 passages abîmés exprès :

| Défaut fabriqué | Vu par une transcription | Vu par les quatre | Débit à ±20 % | Énergie de fin > 0,1 |
|---|---|---|---|---|
| un mot retiré | 41 | 36 | 4 | 0 |
| un mot répété | 11 | **6** | 2 | 0 |
| dernier mot coupé | 41 | 31 | 5 | **46** |

Le taux de mots avalés est donc un minimum : le vrai est plutôt autour de 9 pour 1 000. **Un mot répété passe presque inaperçu : son taux n'est pas connu.** Une phrase entière répétée allongerait le passage de plusieurs secondes ; aucun cas n'a été vu en comparant les durées des 12 lectures.

Les mots isolés d'une syllabe (« Un. », « Deux. », « Quand ? ») sont trop courts pour que Whisper tranche. Seuls quelques titres ont été écoutés : le reste repose sur les transcriptions et les durées.

## Les contrôles gratuits

Sur les 2 364 passages, dont 26 vrais défauts. Calcul : 0,13 ms par passage.

| Contrôle | Signalés | Vrais défauts | Fausses alertes |
|---|---|---|---|
| Débit à ±15 % (60 caractères et plus) | 162 | 5 | 157 |
| Débit à ±20 % | 58 | 2 | 56 |
| Débit à ±25 % | 21 | 2 | 19 |
| Débit à ±35 % | 2 | 0 | 2 |
| Silence de plus de 0,8 s | 203 | 2 | 201 |
| Silence de plus de 1 s | 14 | 0 | 14 |
| Silence de plus de 1,5 s | 0 | 0 | 0 |
| Fin coupée net (énergie > 0,1) | 1 | 0 | 1 |
| **Bien trop long pour le texte** (règle retenue) | **1** | **1** | **0** |

Un petit mot dure 0,2 s : il se perd dans la variation normale du débit (médiane de 17,7 caractères par seconde, de 11,6 à 24,8).

## Est-ce la faute des lots de 16 ?

Non. Les passages fragiles ont été relus de nombreuses fois dans les deux modes :

| Passage | Par lots de 16 | Un par un |
|---|---|---|
| Titres d'un mot, « Un. » à « Vingt. », avec des paroles en trop | 6 sur 320 | 8 sur 320 |
| « —Très possible… » sans son « Très » | 6 sur 32 | 7 sur 32 |
| « …n'était point un de ces… » sans son « un » | 4 sur 32 | 2 sur 32 |

Exemples transcrits : « Huit. » devient « Récompensez si notre déranger. 8. Finalement… » ; « Dix-huit. » devient « Zalmedy Theroux, je vous joignez d'un petit pichy menthe, 18. »

## La règle

Un passage est relu si sa durée dépasse **2 s + 1 s par tranche de 7 caractères** (un chiffre compte pour 8 caractères, car « 1793 » se dit en plusieurs mots). Il est alors relu 5 fois, et la lecture de durée médiane est gardée.

- **Vrais défauts** : 1 sur 1 dans le livre, 9 sur 14 parmi les titres. Les 5 autres ajoutent un mot ou deux (« Bonjour. Quatorze. ») et passent sous le plafond.
- **Fausses alertes** : aucune sur les 2 364 passages du livre, où aucun passage normal ne dépasse 60 % du plafond.
- **Textes pièges** (dates, sigles, interjections, 4 voix françaises et anglaises, 540 lectures) : 18 signalés, dont 16 anomalies nettes et 2 indécidables (« W.C. » en 4 s, « XIX. » en 3 s).
- **Plafonds plus serrés écartés** : avec 1,5 s au lieu de 2 s, 2 titres de plus sont attrapés, mais « SNCF » ou « USA » bien lus sont signalés à tort. Avec 0,9 s + 1 s par 10 caractères, les voix anglaises lentes le seraient aussi.
- La règle ne s'applique qu'à Voxtral, le seul modèle mesuré.

### Pourquoi cinq relectures

La première version relisait une seule fois et gardait la plus courte. À l'écoute, deux titres sur quatre restaient mauvais : « Trois. » passait mal (1,12 s) et un mot parasite précédait « Onze. » (2,08 s). En effet, « Trois », « Huit » et « Onze » dérapent chacun 3 fois sur 30.

Simulation sur 240 lectures de 8 titres (`fidelite_relectures.py`), « trop longue » : 1,5 fois la durée habituelle du titre, « trop brève » : moins de 0,8 fois :

| Choix | Trop longue | Trop brève |
|---|---|---|
| une seule relecture | 4,2 % | 5,4 % |
| médiane de 3 | 0,8 % | 1,1 % |
| 2e plus courte de 5 | 0,0 % | 3,4 % |
| **médiane de 5** | **0,1 %** | **0,2 %** |

### « Chapitre huit » plutôt que « Huit »

À l'écoute, « Huit. » restait mal prononcé : le « t » manquait. Une mesure du souffle final le confirme, 13 fois sur 57. Témoins : 0 « t » détecté sur 152 « Un. », « Deux. », « Trois. », et 56 sur 58 « Sept. ». Un texte aussi court est mal lu par Voxtral ; un mot devant suffit :

| Texte | « t » de « huit » | Titres trop longs (1 à 20) |
|---|---|---|
| « Huit. » | 44 sur 57 | 14 sur 640 |
| « Huit ! » | 10 sur 12 | 4 sur 240 |
| **« Chapitre huit. »** | **12 sur 12** | **0 sur 240** |

En français, un titre qui n'est qu'un nombre de 1 à 99 (« 8 », « VIII », « Huit ») est donc lu « Chapitre huit ». Par la chaîne de l'application, de I à XXX : 150 lectures, aucune trop longue, aucune relue, « t » final présent 30 fois sur 30. Le titre affiché et les fichiers ne changent pas. Les autres langues, non mesurées, sont lues comme avant. La relecture reste utile pour les autres passages très courts.

Les tableaux plus haut décrivent les titres lus seuls, avant ce changement.

### Vérification de la relecture

Avec la même graine qu'avant le changement :

- 384 passages fragiles : **381 identiques au bit près**, 3 titres corrigés (« Quatre. » 9,2 s → 0,48 s, « Huit. » 5,92 s → 0,64 s, « Onze. » 7,6 s → 0,64 s).
- Extrait complet : **196 passages sur 197 identiques au bit près**, « Trois. » corrigé (5,76 s → 0,40 s). Lecture en 170,4 s, sur secteur, sans swap ajouté ; l'ancien code avait pris 170,7 s ([RAPPORT.md](RAPPORT.md)).

- **Temps ajouté** : cinq lectures d'un passage très court, soit quelques secondes par titre concerné. Presque rien pour les autres livres : 1 passage relu sur 2 364.
- **Mémoire** : celle d'un passage de plus, comme pour les relectures qui existaient déjà.
- **Reprise après arrêt** : inchangée. Le hasard est remis où il était, donc les passages suivants ne changent pas non plus.
- Le journal indique, à la fin de chaque chapitre, le nombre de passages relus.

## Refaire les mesures

`PY` est le Python de l'application (`uv python find --script book2audio.py`), `W` celui d'un environnement à part avec `mlx-whisper`.

```bash
$PY bench/fidelite_lire.py --travail /tmp/f --graines 1 2 3 --lot auto
```

Puis, dans l'ordre : `fidelite_transcrire.py` (avec `W`), `fidelite_comparer.py`, `fidelite_juger.py` (avec `W`), `fidelite_gratuit.py`. `fidelite_defauts.py` (avec `W`) fabrique les passages abîmés, `fidelite_fragiles.py` relit les titres, `fidelite_pieges.py` essaie les textes pièges, `fidelite_relectures.py` compare les façons de relire, `fidelite_titres.py` les façons d'écrire un titre. Un tirage prend environ 3 minutes à lire et une à transcrire. La liste des défauts confirmés est dans [resultats/fidelite-defauts-confirmes.json](resultats/fidelite-defauts-confirmes.json).
