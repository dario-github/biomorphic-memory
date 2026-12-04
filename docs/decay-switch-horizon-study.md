# How switch day affects inherited edge decay

On the frozen [ranker-cadence fixture](ranker-cadence-study.md), later switches from legacy to corrected daily maintenance preserved larger day-30 weight deficits. The day-23 switch was the first tested switch to inherit a legacy pass on the two lift edges, which became eligible on day 22. Both lift weights finished at 0.4503 versus 0.4594 in the clean corrected and one-pass references. The lift query kept the same full rank order in every arm, with the superseded order second.

| Day-30 arm | Each long-aged edge | Each lift edge | Kiln Top-1 | Beacon Top-1 |
| --- | ---: | ---: | --- | --- |
| One legacy pass on a fresh graph | 0.4939 | 0.4594 | units | units |
| Clean corrected daily | 0.4939 | 0.4594 | units | units |
| Full legacy daily | 0.0001 | 0.2236 | vendor | registry |
| Switch on day 8 | 0.2821 | 0.4594 | units | units |
| Switch on day 16 | 0.0448 | 0.4594 | units | units |
| Switch on day 23 | 0.0031 | 0.4503 | vendor | registry |

The long-aged edges are kiln registry → units and beacon field slip → units. All three switches had full-legacy Top-2 membership on both queries. The voided kiln memo was in Top-2 and the obsolete beacon field slip was out, the reverse of the clean references. Day 23 also matched full-legacy Top-1 on both queries. The day-23 lift deficit arose when the first corrected call used the inherited 0.5391 as its origin and applied age from the existing activation date. The two short-aged edges became eligible on day 26 and matched the clean weights under all switches. The undated greenhouse control stayed unchanged.

## Reproduce

From the repository root, use Python 3.10 or newer, an existing NumPy installation and a local copy of Git object `7f11e26b81177d0679d91c926945e12ac2e3f30b`.

```sh
GIT_NO_LAZY_FETCH=1 GIT_ALLOW_PROTOCOL= python3 -I -B tests/test_decay_switch_horizon.py -v
GIT_NO_LAZY_FETCH=1 GIT_ALLOW_PROTOCOL= python3 -I -B tests/test_decay_switch_horizon.py --json
```

Pass the archived [round-3 study](decay-migration-study.md) measurements JSON path after `--json` to check its four day-30 arms exactly before running the two new arms. The harness loads public-baseline maintenance from local Git, runs each arm in a temporary directory and blocks Python socket events. Output includes the frozen inputs, all day-30 ranks and components, and edge origin snapshots on the three first corrected days. The comparison covers the Python ranker after fixed anchor selection. Rebuilt live graphs, changed anchors, downstream retrieval and answer quality are outside its scope.

### Follow-up on switch days 17–22

On the same fixture, day 17 was the first measured switch to retain full-legacy Top-1 on both conflict queries at day 30. Kiln vendor and beacon registry each led their units node by 0.0001. Day 16 still led with units. Top-2 membership matched full legacy throughout days 16–23. Each long-aged edge fell from 0.0448 on day 16 to 0.0325 on day 17 and 0.0049 on day 22. The lift edges finished at the clean 0.4594 for every switch through day 22 and at 0.4503 for day 23, with identical lift Top-2 order.

Pass the archived round-4 measurements JSON path after `--json` to reproduce the six reference endpoints before running days 17–22. The export adds their pre-switch ranks and edge weights, first corrected edge states, and complete day-30 rows.

### Follow-up on switch days 1–7 and 9–15

Both conflict queries kept units first at day 30 on all 14 new switch days. With days 8 and 16 reproduced from the archive, day 17 remains the first measured switch with full-legacy Top-1 on both queries across days 1–23. The day-1 arm made zero legacy calls and matched the clean corrected endpoint exactly.

Top-2 membership changed earlier, between switch days 4 and 5. Kiln vendor displaced kiln registry, and beacon registry displaced beacon field slip. The incoming source was superseded in the kiln case and authoritative in the beacon case. Their opposing exposure changes left the aggregate superseded-conflict measure at 2/3. Each long-aged edge dropped from 0.4381 to 0.4044 at that boundary. For switches 7, 8, 9, 15 and 16, the corresponding weights were 0.3245, 0.2821, 0.2404, 0.0605 and 0.0448. The lift edges held at 0.4594 throughout days 1–16.

Pass the archived round-5 measurements JSON path after `--json` to check all 12 reference endpoints before scoring the 14 early switches. The export includes full per-case rows and first-corrected edge snapshots. All 22 positive pre-switch graphs matched the uninterrupted legacy graph byte-for-byte at the same day.

### Follow-up on beacon registry anchor similarity

With only the beacon registry query-anchor similarity lowered from 1.00 to 0.97, a day-5 switch kept beacon units and field slip in the day-30 Top-2. Field slip scored 0.5564 and registry 0.5514. Kiln still switched to units and vendor, with vendor ahead of registry by 0.0083. Clean and day-4 Top-2 membership stayed the same for both queries, and full legacy at 0.97 still ranked beacon registry first and units second. The day-4 and day-5 long-aged weights stayed at 0.4381 and 0.4044 respectively, with lift weights at 0.4594. This measures sensitivity to one fixed anchor on the frozen fixture.

Use `--anchor-json /path/to/round-6/measurements.json` with the reproduction command above. It checks five original-anchor endpoints against the archive and exports all nine endpoints plus the pre-switch and first-corrected graph snapshots for both 0.97 switches.

With the same 0.97 anchor and a day-6 switch, beacon registry returned to the day-30 Top-2. Units scored 0.6376, registry 0.5518, and field slip 0.5463. Kiln kept units and vendor, with vendor ahead of registry by 0.0187. Each long-aged edge finished at 0.3659, between clean (0.4939) and full legacy (0.0001). Lift edges stayed at 0.4594. Use `--anchor-followup-json /path/to/r6/measurements.json /path/to/r7/measurements.json` to reproduce the five original-anchor reference endpoints and seven overlapping round-7 endpoints, then check the day-6 extension.

### Day-7 follow-up at beacon/registry similarity 0.97

On the same fixture, legacy maintenance ran on days 1–6 and corrected
maintenance on days 7–30. The ordered Top-2 matched the day-6 switch:
beacon units then registry, and kiln units then vendor. Beacon's three scores
were 0.6298, 0.5521, and 0.5360 (second-place margin 0.0161). Kiln's were
0.6311, 0.5651, and 0.5357 (margin 0.0294). Both long-aged edges weighed
0.3245, down from 0.3659 at the day-6 switch despite unchanged Top-2.

All six original-anchor endpoints matched R6, and all nine overlapping
endpoints matched R8. Every pre-switch graph matched uninterrupted legacy
byte-for-byte. These measurements apply to the fixed graph and query anchors.

### Day-8 follow-up at beacon/registry similarity 0.97

Legacy maintenance ran on days 1–7 and corrected maintenance on days 8–30.
The preregistered ordered Top-2 held for both queries. Beacon ranked units,
registry, and field slip at 0.6214, 0.5525, and 0.5259 (second-place margin
0.0266). Kiln ranked units, vendor, and registry at 0.6229, 0.5656, and
0.5256 (margin 0.0400). Both long-aged edges declined from 0.3245 with the
day-7 switch to 0.2821 with the day-8 switch. Clean corrected and uninterrupted
legacy finished at 0.4939 and 0.0001 respectively.

Use `--day-eight-json /path/to/r6/measurements.json /path/to/r9/measurements.json`
with the offline reproduction command. Seven original-anchor endpoints matched
R6, and all eleven overlapping endpoints matched R9. All eight pre-switch
graphs matched uninterrupted legacy byte-for-byte, and captured graph bytes
agreed across anchor maps.

### R11 follow-up: day 9 at the 0.97 beacon/registry anchor

Switching on day 9 preserved the preregistered day-30 order from day 8.
Beacon ranked units, registry, field-slip (0.6129, 0.5530, 0.5166).
Kiln ranked units, vendor, registry (0.6147, 0.5661, 0.5163).
The second-minus-third gaps widened from 0.0266 to 0.0364 for beacon
and from 0.0400 to 0.0498 for kiln. Both long-aged weights fell from
0.2821 to 0.2404, between uninterrupted legacy (0.0001) and clean
corrected maintenance (0.4939).

All eight original-map endpoints matched R6, and all six overlapping
0.97 endpoints matched R10. For switches 5–9 under both maps, the
pre-switch graph matched uninterrupted legacy byte for byte. Captured
graph bytes also matched across maps. This result applies to the fixed
synthetic fixture.

```sh
bash ../memory-r8/offline-run.sh tests/test_decay_switch_horizon.py --day-nine-json ../memory-r6/measurements.json ../memory-r10/measurements.json
```

### R12 follow-up — day 10 at the 0.97 beacon/registry anchor

Legacy maintenance ran through day 9, followed by corrected maintenance
on days 10–30. Both day-30 Top-2 orders matched the preregistered day-9
reference. Beacon ranked units, registry, field slip (0.6047, 0.5536,
0.5083). Kiln ranked units, vendor, registry (0.6066, 0.5667, 0.5080).
Second-minus-third gaps were 0.0453 and 0.0587 respectively. Both
long-aged edges fell from 0.2404 to 0.2008, between uninterrupted legacy
(0.0001) and clean corrected maintenance (0.4939).

All nine original-map endpoints matched R6, and all seven overlapping
0.97 endpoints matched R11. All 12 pre-switch graphs matched uninterrupted
legacy byte for byte. All captured graph bytes matched across anchor maps.
These results describe the fixed synthetic fixture.

```sh
bash ../memory-r8/offline-run.sh tests/test_decay_switch_horizon.py --day-ten-json ../memory-r6/measurements.json ../memory-r11/measurements.json
```
