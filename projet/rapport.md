# Contrôle des tôles et surveillance des pompes : faut-il lancer les deux projets ?

Rapport à la direction de l'usine. Projet Usine 4.0, ING3 option IA, CY Tech.

**Auteurs :** Besma Saidi, Mehdi Sekkat et Céliane Vinayakam.

## 1. Notre réponse en une page

| Besoin | Recommandation | Pourquoi |
|---|---|---|
| Inspection des tôles par caméra | **Déployer sous conditions**, en aide à l'opérateur | Le système voit 94 % des défauts, contre 67 % pour une méthode classique. Mais il n'a jamais été essayé sur des tôles saines, et il supporte mal une image floue ou bruitée. |
| Défauts rares (15 images) | **Déployer sous conditions**, avec un contrôle humain renforcé sur ces défauts | Avec 15 images, le système voit encore 86 % des défauts, au lieu de 92 à 94 %. Aucune de nos solutions ne regagne nettement la différence : il faut collecter des images. |
| Alerte de panne sur les pompes | **Ne pas déployer** en l'état | Sur 17 pannes d'essai, 13 sont signalées à temps. Mais sur une pompe saine, l'alarme reste allumée à tort 65 % du temps. |

Tous les chiffres de ce rapport viennent d'images et d'enregistrements que les systèmes n'avaient jamais vus, sauf quand nous écrivons « validation ». Les réglages ont été figés avant cette mesure finale, et nous ne les avons pas repris ensuite, même quand le résultat nous décevait.

Les montants en euros reposent sur **nos hypothèses**, car l'usine ne nous a pas donné les siens. Ils servent à comparer les solutions entre elles, pas à prévoir un budget.

| Erreur | Coût supposé | Raisonnement |
|---|---|---|
| Défaut de tôle non vu | 100 € | Une réclamation à 2 000 €, environ une fois sur vingt |
| Fausse alerte sur une tôle | 5 € | Trois minutes d'opérateur et de ligne ralentie |
| Défaut vu mais mal nommé | 10 € | L'opérateur corrige, avec un risque de mauvaise orientation |
| Panne de pompe non signalée en 2 minutes | 20 000 € | Pompe endommagée et arrêt de production |
| Fausse alerte sur une pompe | 200 € | Deux heures de technicien |
| Alarme de pompe allumée à tort | 20 000 € × part du temps | Pendant ce temps, une vraie panne passerait inaperçue. Compté sur l'enregistrement de la pompe saine. |

## 2. Inspection des tôles

### Ce que nous avons comparé

Nous disposons de 1 800 photos de tôles, réparties entre six types de défauts. Nous en avons utilisé 960 pour l'apprentissage, 240 pour les réglages (la validation) et 600 pour la mesure finale.

- **La référence, sans deep learning.** Un classifieur reconnaît la texture de la tôle et donne le type de défaut, puis un seuillage réglé pour chaque type cherche où il se trouve.
- **Le détecteur, un réseau de neurones (YOLOv8).** Il donne en une fois la position et le type. Nous avons essayé deux tailles, avec ou sans l'aide du classifieur de texture.

Un défaut compte comme vu si le cadre proposé le recouvre assez pour guider un opérateur (recouvrement d'au moins 0,3). Nous donnons aussi la mesure usuelle du domaine, le mAP à 0,5, plus sévère sur la position.

Sur la validation, les deux tailles de réseau coûtent presque la même chose (26,6 et 26,3 € par tôle) et l'écart n'est pas significatif. Nous avons donc gardé la plus petite, plus rapide. L'ajout du classifieur de texture ne réduit pas le coût.

### Résultats sur les 600 tôles de test

| | Référence | Détecteur retenu |
|---|---|---|
| Défauts vus | 67,1 % | **94,3 %** |
| Défauts manqués, sur 1 427 | 469 | **81** |
| Fausses alertes par tôle | 2,3 | 2,3 |
| mAP à 0,5 | 0,26 | **0,73** |
| Coût par tôle | 89,8 € | **25,2 €** |
| Marge d'incertitude à 95 % sur le coût | 82,8 à 97,3 € | 22,0 à 28,6 € |

Les 2,3 fausses alertes par tôle comprennent toutes les alertes en trop : celles posées sur une zone saine, mais aussi les cadres mal placés ou en double sur un vrai défaut.

Le réseau se justifie pour **trouver** les défauts, pas pour les **nommer** : la méthode classique donne déjà le bon type sur 99,5 % des tôles. C'est sur la position qu'elle échoue, car le contraste de certains défauts est trop faible.

![Résultats par type de défaut sur le test.](resultats/figures/toles_par_type.png){14}

Les craquelures et la calamine sont les plus difficiles à encadrer. Le détecteur les voit (94 % et 93 %), mais avec un cadre imprécis et beaucoup d'alertes en trop : ces deux types causent la moitié des fausses alertes.

### Le seuil vient des coûts

Le détecteur attribue une confiance à chaque cadre. Comme un défaut manqué coûte vingt fois plus qu'une fausse alerte, le seuil le moins cher est bas : 0,06. Il produit beaucoup d'alertes, et c'est voulu. Si l'usine estime qu'un défaut manqué coûte 25 € et non 100 €, le seuil monte à 0,10 ; à 400 €, il descend à 0,02.

![Coût moyen par tôle selon le seuil, sur la validation. Les points marquent les seuils retenus.](resultats/figures/toles_seuil.png){9.5}

### Sur la vraie ligne, la plupart des tôles seront saines

Toutes nos photos contiennent au moins un défaut. Pour estimer le comportement sur une tôle saine, nous avons compté seulement les alertes posées sur les zones sans défaut. Leur nombre (1,2 au seuil de 0,06) est donc plus faible que les 2,3 fausses alertes par tôle du tableau précédent. C'est un **ordre de grandeur**, pas une mesure. Le seuil doit alors suivre la part de tôles défectueuses :

| Tôles défectueuses | Seuil | Défauts vus | Alertes par tôle saine | Coût par tôle | Coût sans aucun contrôle |
|---|---|---|---|---|---|
| 100 % (nos photos) | 0,06 | 94 % | 1,2 | 25,2 € | 237,8 € |
| 20 % | 0,08 | 92 % | 1,0 | 9,7 € | 47,6 € |
| 5 % | 0,20 | 79 % | 0,4 | 4,7 € | 11,9 € |
| 1 % | 0,475 | 56 % | 0,07 | 1,4 € | 2,4 € |

Plus les défauts sont rares, moins le système rapporte. Avec 1 % de tôles défectueuses, il faut accepter de manquer plus de quatre défauts sur dix pour ne pas noyer l'opérateur. Nous comparons ici à l'absence de contrôle : l'usine devra mesurer ce que voient aujourd'hui ses opérateurs, chiffre que nous n'avons pas.

### Quand le système se trompe

![En haut, une tôle bien traitée par type ; en bas, la plus mal traitée. Vert : défaut réel. Orange : cadre proposé. Le montant est le coût des erreurs.](resultats/figures/toles_exemples.png){16}

- **Défauts nombreux et serrés.** Le système en regroupe plusieurs, ou en oublie. La pire tôle du test, avec des rayures, coûte 315 €.
- **Petits défauts.** Il voit 91 % de ceux qui occupent moins de 3 % de l'image, contre 97 % des plus grands. La référence n'en voit que 46 %.
- **Images dégradées.** C'est la principale faiblesse. Un éclairage changé ne gêne presque pas, mais un léger flou triple presque le coût.

![Coût par tôle quand nous dégradons volontairement les images de test.](resultats/figures/toles_robustesse.png){11}

Un bruit fort ramène le détecteur au niveau de la référence : il ne voit plus que 37 % des défauts. La qualité de la prise de vue est donc une condition du projet, pas un détail d'installation.

## 3. Défauts rares

### L'expérience

Nous avons choisi l'**inclusion** avant toute mesure : c'est le plus petit défaut du jeu, et il fragilise la tôle. Nous avons réduit ses images d'apprentissage de 160 à 15, sans toucher à la validation ni au test. Le résultat dépend des 15 images gardées : nous avons donc répété l'expérience avec trois tirages, et nous donnons des moyennes.

Nous avons essayé de compenser le manque d'images de quatre façons :

- **images variées** : réutiliser les 15 images en les retournant et en changeant leur éclairage ;
- **copier-coller** : découper les inclusions connues et les coller sur d'autres tôles ;
- **pondération** : donner plus de poids au défaut rare, pour la référence classique ;
- **seuil propre** : régler pour l'inclusion un seuil différent des autres types.

### Résultats sur le test (350 inclusions)

| Détecteur | Inclusions vues, seuil commun | Inclusions vues, seuil propre | Coût par tôle, seuil commun | Coût par tôle, seuil propre |
|---|---|---|---|---|
| Toutes les images | 94,3 % | 92,0 % | 27,1 € | 27,7 € |
| 15 images, rien de plus | 86,3 % | **86,4 %** | 32,0 € | **32,1 €** |
| 15 images + images variées | 81,6 % | 85,0 % | 33,6 € | 33,1 € |
| 15 images + copier-coller | 85,9 % | 88,4 % | 32,3 € | 32,5 € |

En gras : la solution retenue sur la validation.

![Inclusions vues et bien nommées sur le test. Un point par tirage des 15 images, un trait pour la moyenne.](resultats/figures/rares.png){14.5}

**Ce que l'on perd.** Avec 15 images, le détecteur manque 14 % des inclusions au lieu de 6 %, au seuil commun. Les erreurs coûtent en moyenne 19 € par inclusion au lieu de 11 €. Les autres types ne sont presque pas touchés. La référence classique perd davantage : elle passe de 66 % à 56 % d'inclusions vues.

**Ce que l'on regagne : presque rien de sûr.** Sur la validation, le seuil propre semblait le meilleur choix, avec 0,6 € d'économie par tôle. Ce gain disparaît sur le test. Le copier-coller avec seuil propre retrouve deux points de défauts vus, mais avec environ 210 fausses alertes de plus sur 600 tôles : le coût ne baisse pas. Les images variées dégradent même le résultat. Pour la référence, la pondération, retenue sur la validation, n'apporte qu'un point, bien moins que l'écart entre tirages.

Notre explication est que ces solutions recyclent toujours les mêmes 15 défauts : elles n'apprennent pas au réseau à quoi ressemblent les autres. Avec trois tirages seulement, un petit gain a pu nous échapper, mais pas un gain important.

**Conséquence pour l'usine.** Un type connu par 15 images peut être surveillé, à condition de prévenir les opérateurs que le système en manque environ un sur sept. La bonne dépense est de photographier chaque nouveau cas. Nous n'avons pas mesuré combien d'images suffiraient, entre 15 et 160.

## 4. Surveillance des pompes

### Ce que nous avons comparé

Les données viennent d'un banc d'essai : huit capteurs lus chaque seconde, 34 enregistrements contenant chacun une panne provoquée, et un long enregistrement sans panne. Ces essais sont rangés par date : les plus anciens de chaque famille ont servi aux réglages, les plus récents au test. Le test contient 17 pannes et 72 minutes de surveillance d'une pompe saine.

Le système apprend le régime normal sur les premières minutes de chaque enregistrement, puis alerte quand les capteurs s'en écartent. Une alerte est utile si elle se déclenche **moins de deux minutes après le début de la panne**. Une alarme déjà allumée avant la panne compte comme fausse, et la panne comme manquée : sinon, une alarme permanente paraîtrait parfaite.

Nous avons comparé trois méthodes classiques (carte de contrôle, Isolation Forest, analyse en composantes principales ou ACP) et deux réseaux de neurones (autoencodeurs). L'ACP a deux versions : avec une référence « normale » fixe, ou glissante pour suivre la dérive lente des capteurs.

### Résultats sur le test

| Méthode | Pannes signalées à temps, sur 17 | Fausses alertes | Temps en fausse alarme, pompe saine | Coût total |
|---|---|---|---|---|
| Carte de contrôle | 12 | 14 | **18 %** | 106 500 € |
| Isolation Forest | 10 | 32 | 37 % | 153 800 € |
| ACP, référence fixe | **14** | **10** | 97 % | **81 400 €** |
| **ACP, référence glissante (retenue)** | 13 | 14 | 65 % | 95 800 € |
| Autoencodeur à convolutions | 12 | 20 | 38 % | 111 700 € |
| Autoencodeur LSTM | 12 | 19 | 43 % | 112 400 € |

Le coût total additionne les pannes manquées, les fausses alertes et le temps où l'alarme allumée à tort masquerait une panne :

| Méthode | Pannes manquées | Fausses alertes | Alarme qui masque | Total |
|---|---|---|---|---|
| ACP, référence fixe | 3 × 20 000 € | 10 × 200 € | 97 % × 20 000 € | 81 400 € |
| ACP, référence glissante | 4 × 20 000 € | 14 × 200 € | 65 % × 20 000 € | 95 800 € |

Sans surveillance, les 17 pannes coûteraient 340 000 €. Trois constats :

- **Le deep learning n'apporte rien ici.** Les deux réseaux coûtent plus cher que l'ACP.
- **Notre choix n'était pas le meilleur sur le test.** Sur les données de réglage, l'ACP glissante était la moins chère ; sur le test, c'est l'ACP fixe. Nous gardons notre choix initial, car changer maintenant reviendrait à régler sur le test. L'ACP fixe est de toute façon inutilisable : son alarme reste allumée 97 % du temps sur la pompe saine.
- **Les réglages se transposent mal.** L'ACP glissante passait 3 % du temps en fausse alarme sur la pompe saine pendant les réglages, et 65 % au test. Une seule pompe saine ne suffit pas pour régler une alarme.

### Panne par panne

Pour les 13 pannes signalées à temps, l'alerte arrive en 50 secondes en valeur médiane, entre 5 et 80 secondes.

![Délai avant l'alerte pour chaque panne du test : méthode retenue et meilleur réseau de neurones.](resultats/figures/pompes_delais.png){12.5}

Quatre pannes ne sont pas signalées à temps :

| Panne manquée | Ce qui s'est passé |
|---|---|
| valve1/12, vanne d'entrée fermée | L'alarme s'allume 129 s **avant** le début annoncé de la panne et ne s'éteint plus. |
| valve1/15, vanne d'entrée fermée | L'alarme s'allume 14 s avant le début annoncé. Notre règle la compte comme fausse ; un technicien l'aurait sans doute trouvée utile. |
| other/13, cavitation | Aucune alerte. Le score ne dépasse jamais 57 % du seuil. |
| other/4, fuite ou ajout d'eau | L'alerte arrive après 149 s : trop tard de 29 s. |

La cavitation est la limite la plus nette. Ni l'ACP, ni la carte de contrôle, ni l'autoencodeur à convolutions ne la voient. L'Isolation Forest et l'autoencodeur LSTM la signalent en 5 et 12 secondes, mais avec beaucoup de fausses alertes ailleurs, et sur un seul essai : c'est une piste, pas une preuve.

![Score d'anomalie de la méthode retenue. Gris : apprentissage du régime normal. Orange : panne. Pointillés : seuil d'alerte.](resultats/figures/pompes_scores.png){15}

Sur la pompe saine (à droite), le score dépasse sans cesse le seuil. L'eau s'y réchauffe d'environ 0,7 °C en une heure, ce qui est banal, mais représente 27 fois la variation observée pendant les quelques minutes d'apprentissage. Le système prend cette dérive pour une anomalie, et la référence glissante ne la corrige qu'en partie.

**Ce que cela coûterait.** Dix fausses alertes en 72 minutes, à 200 € chacune, représentent environ 1 700 € par heure et par pompe. En une journée, cela dépasse le prix d'une panne. En pratique, les techniciens couperaient l'alarme.

## 5. Recommandations

### Tôles : déployer sous conditions

Le détecteur manque près de six fois moins de défauts que la référence, et son avantage est bien supérieur à la marge d'incertitude. Nous recommandons de lancer le projet **en aide à l'opérateur**, qui garde la décision, avec ces conditions :

1. **Un pilote sur la ligne, avec des tôles saines**, pour mesurer les vraies fausses alertes et la part de tôles défectueuses, puis refaire le réglage du seuil.
2. **Une prise de vue contrôlée** : caméra fixe, netteté et bruit vérifiés automatiquement. Une image floue doit être renvoyée à l'opérateur, pas jugée par le système.
3. **Une comparaison avec les opérateurs actuels** sur les mêmes tôles. Si le système et l'opérateur ensemble ne voient pas plus de défauts que l'opérateur seul, il faut arrêter.
4. **Vos coûts réels** à la place des nôtres.

Pour les **défauts rares**, la surveillance automatique ne suffit pas : l'opérateur doit continuer à les chercher, et chaque cas doit être photographié pour réentraîner le système.

### Pompes : ne pas déployer en l'état

Les pannes franches sont bien vues, mais les fausses alarmes rendent le système inutilisable. Nous recommandons de ne pas acheter de solution de deep learning pour ce besoin, et de préparer une seconde étude :

1. enregistrer les pompes de l'usine pendant plusieurs semaines, avec leurs démarrages et leurs variations de température, **sans envoyer d'alarme** ;
2. refaire le réglage sur ces données, en gardant la méthode simple (ACP) ;
3. ne lancer l'alarme que si elle produit moins d'une fausse alerte par semaine et par pompe, niveau que nous proposons et que la maintenance doit valider ;
4. étudier la cavitation à part, car la méthode retenue ne la voit pas.

## 6. Limites de l'étude

- Les photos de tôles sont petites, déjà cadrées et viennent d'un jeu public, pas de votre ligne.
- Les pannes de pompes sont provoquées sur un banc d'essai. Dix-sept pannes, dont une seule de plusieurs types, ne permettent pas de garantir un taux de détection.
- Les coûts sont des hypothèses. Un autre rapport entre défaut manqué et fausse alerte changerait les seuils.
- L'annotation des défauts est parfois discutable, surtout pour les craquelures : une partie des « fausses alertes » désigne peut-être de vrais défauts non annotés.

## Annexe : indicateurs usuels, pour le lecteur technique

Cette annexe n'ajoute aucune décision : nos choix reposent sur le coût, qui pèse chaque erreur selon ce qu'elle coûte à l'usine. Elle donne les indicateurs habituels du domaine (matrice de confusion, précision, rappel, F1), calculés sur le même test, pour comparer nos résultats à d'autres travaux et pour voir où se trouvent les erreurs.

### Tôles : où sont les erreurs ?

![Matrices de confusion sur le test. Chaque ligne est un type réel ; la dernière colonne compte les défauts manqués. Le F1 de chaque type est entre parenthèses : un défaut n'y compte que s'il est vu et bien nommé.](resultats/figures/toles_confusion.png){15.5}

Presque toutes les erreurs se trouvent dans la colonne « manqué », très peu hors de la diagonale. Le détecteur ne confond que 5 défauts sur 1 427 avec un autre type ; la référence en confond 17. C'est ce que dit la partie 2 : la difficulté est de **trouver** le défaut, pas de le **nommer**.

| | Précision | Rappel | F1 |
|---|---|---|---|
| Référence | 0,41 | 0,67 | 0,51 |
| Détecteur retenu | 0,49 | 0,94 | 0,65 |

Le F1 du détecteur paraît modeste, à cause de sa précision : une alerte sur deux est en trop (zone saine, cadre mal placé ou doublon). C'est voulu. Le F1 compte une fausse alerte et un défaut manqué comme aussi graves, alors que nous supposons le second vingt fois plus cher. C'est pourquoi nous ne réglons pas le seuil sur le F1, qui pousserait à réduire les alertes au prix de défauts manqués.

### Pompes : ce que le F1 ne voit pas

Ces indicateurs se calculent seconde par seconde, sur les 17 enregistrements avec panne. La précision moyenne est l'aire sous la courbe précision-rappel ; la dernière colonne donne la part des secondes normales signalées à tort.

| Méthode | Précision moyenne | F1 | Secondes normales en alerte |
|---|---|---|---|
| Carte de contrôle | 0,69 | 0,72 | 52 % |
| Isolation Forest | 0,58 | 0,14 | 5 % |
| ACP, référence fixe | 0,90 | 0,84 | 21 % |
| ACP, référence glissante (retenue) | 0,70 | 0,70 | 45 % |
| Autoencodeur à convolutions | 0,71 | 0,76 | 47 % |
| Autoencodeur LSTM | 0,68 | 0,72 | 48 % |

Selon le F1, l'ACP à référence fixe serait de loin la meilleure. Or son alarme reste allumée 97 % du temps sur la pompe saine, qui n'entre pas dans ce calcul. Le F1 ne dit pas non plus si l'alerte arrive à temps. C'est pourquoi nous jugeons les pompes panne par panne (alerte en moins de deux minutes, fausses alertes, coût) plutôt que seconde par seconde.

**Usage de l'IA.**
 Nous avons utilisé un assistant d'IA (Claude) pendant les TD, pour nous faire expliquer des notions du cours (IoU, NMS, mAP, choix du seuil), pour obtenir de l'aide sur certaines fonctions à compléter, et pour nous aider à formuler certaines réponses. Pour le projet, nous avons choisi nous-mêmes le découpage en parties, les modèles, les métriques et les hypothèses de coût, en nous appuyant sur les étapes « brique projet » des TD.