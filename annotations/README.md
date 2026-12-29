# Spanish test set: labelling guide

Labels for UNGRD incident reports (Colombia, 2023 onwards), with HumAID's ten humanitarian categories, so models trained on English tweets can be scored on Spanish reports. The report texts are not in this repository (they name people and carry identity card and phone numbers): `ungrd-spanish.csv` holds only event ids and labels; `disasterai spanish sheet` rebuilds the texts from the UNGRD data.

Pick the **first** category, top to bottom, that the report supports. Use only what the text says (not the hazard column alone); when the text is unreadable or undecidable, use *skip: cannot tell* and leave a note.

| # | Category | When | Spanish words that often signal it |
|---:|---|---|---|
| 1 | missing or found people | Someone is missing, trapped or buried, or a missing person was found (alive or dead). | desaparecido, sepultado, atrapado, búsqueda de persona, hallado |
| 2 | injured or dead people | People were injured or died (not animals). | herido, lesionado, muerto, fallecido, víctima mortal, deceso |
| 3 | displaced people and evacuations | People left or were moved from their homes: evacuation, shelter, relocation. | evacuación, evacuadas, albergue, damnificados sin vivienda, reubicación |
| 4 | requests or urgent needs | The report asks for help or names an unmet need: food, water, shelter, machinery, money, a declaration of public calamity to get resources. | se requiere, se solicita, necesidad, apoyo urgente, calamidad pública |
| 5 | infrastructure and utility damage | Damage to homes, buildings, roads, bridges, schools, power, water or gas networks (also blocked roads). Burned vegetation or crops alone is not infrastructure. | vivienda averiada/destruida, destechamiento, vía bloqueada, puente, acueducto |
| 6 | rescue, volunteering or donations | A rescue, or help delivered: aid kits, food, water tankers, donations, volunteers. Routine attendance alone ('atendido por bomberos') is not enough. | rescate, entrega de ayudas humanitarias, kits, mercados, carrotanque, donación |
| 7 | caution and advice | A warning, alert or safety advice: risk of more slides, river levels, recommendations. | alerta, recomendación, monitoreo, riesgo de, se recomienda |
| 8 | sympathy and support | Condolences, prayers or messages of support. | condolencias, solidaridad, acompañamiento |
| 9 | other relevant information | About the event but none of the above: it happened, an area burned, it was attended, it is under control, cause or status. | hectáreas afectadas, liquidado, controlado, atendido, sin afectación |
| 10 | not humanitarian | Not about an emergency: a test entry, an administrative note, an unrelated text. | - |

## How the reports were chosen

- From the 22,541 UNGRD reports of 2023 onwards that carry a comment (datasets `rgre-6ak4`, CC BY-SA 4.0, and `2343-nuqp`, CC BY 4.0, on datos.gov.co).
- Comments of 80-1200 characters; near-copies (the same words once numbers and links are set aside: offices paste templates) kept once.
- 300 reports stratified by hazard, each hazard's share proportional to the square root of its reports: wildfires, over half of all reports, are about 30% of the sample. Category shares in the sample are therefore not those of all reports.
- 30 of the first 150 reports appear again among the last 180, so the annotator's consistency is measured (Cohen's kappa). The first label of a repeated report is the one kept.
- In the sheet, numbers of seven digits or more (identity cards, phones) and e-mail addresses are masked.

## What this set can and cannot show

These are official incident reports, not tweets: a model trained on HumAID and scored here faces a change of language and of genre at once, and a low score does not say which of the two caused it. Some categories will be rare or absent (UNGRD reports seldom carry condolences or requests in the comment); per-category scores are reported with their support. `disasterai spanish check` lists labelled reports whose recorded counts (deaths, injured, missing, evacuated, homes) point to a more urgent category than their label, for a second look.

The labels in `ungrd-spanish.csv` are released under CC BY-SA 4.0, like the reports they describe.
