# swing-lab

**Can a language model improve a trading strategy, if you measure it honestly?**
In this project: no. The model found changes that passed every test on the development data,
and none of them held up on three years of data that had been locked away from the start.

Simple rules make every trade. A local LLM only suggests changes to one settings file, and code
decides whether a suggestion is good enough to show to a human.

> **Paper portfolio only. Not investment advice.** No broker connection and no real orders.

*[Tiivistelmä suomeksi](#tiivistelmä-suomeksi)*

## Result

Locked period 2023-12-04 – 2026-11-30, opened once, after costs
([full report](reports/final/report.md)):

| | return | max drawdown | avg invested | beats the current rules? |
|---|---|---|---|---|
| Current rules | +14.7 % | −6.7 % | 34 % | |
| Proposal: hold up to 35 days | +13.6 % | −9.5 % | 39 % | no |
| Proposal: hold up to 40 days | +12.1 % | −10.6 % | 39 % | no |
| Proposal: hold up to 60 days | +14.1 % | −10.5 % | 41 % | no |
| Equal-weight buy & hold (8 ETFs) | +62.9 % | −21.6 % | 100 % | |
| **SPY buy & hold** | **+66.6 %** | −18.7 % | 100 % | |

![Growth of 100 on the locked period](reports/final/equity.png)

- **0 of 3 proposals survived.** On the validation years they had added 1.3–1.5 percentage points a
  year (35 and 60 days). On new data that gain was gone.
- **The rules show no timing skill.** Placing the same trades on random days did at least as well
  in 36 % of 1,000 runs.
- **Buying and holding won by a wide margin.** The rules had smaller drawdowns, but they also had
  only about a third of the money invested.

133 proposals were tried before the opening. With that many attempts some will look good by luck,
which is why the locked period exists.

## How it works

```mermaid
flowchart TD
    D[Daily prices, 8 ETFs] --> S{Split once, at the start}
    S -->|2012-2023| DEV[Development data]
    S -->|2023-12 to 2026-11| LOCK[(Locked period)]
    DEV -->|research years, anonymised summary| LLM[Local LLM]
    LLM -->|JSON: 1-3 setting changes| V{Valid format and range?}
    V -->|no: error text, max 2 retries| LLM
    V -->|yes| G{4 gates: research, validation, assets, sensitivity}
    G -->|fail: name of the gate| LLM
    G -->|pass| H[Human review]
    H -->|approve| R[config/rules.yaml]
    R --> B[Deterministic backtester]
    DEV --> B
    LOCK -->|opened once| F[Final evaluation]
    G -.->|list fixed and committed first| F
```

**The model has no tools.** It never sees tickers, dates, prices or validation results, and it cannot
touch the backtester, costs, risk limits, data split or logs. It returns JSON, and code checks it.

**What keeps the measurement honest:**

| risk | protection |
|---|---|
| Using tomorrow's data today | Orders fill at the next day's open. A test cuts the data at about 50 points and requires identical signals; injected look-ahead bugs prove that the test can fail |
| Tuning until something works | Every attempt is counted and logged, including invalid ones. The last 20 % of the data was locked before any strategy was run |
| One lucky year, asset or number | Four gates: better in most research years, most hidden validation years and most assets, and stable when a number moves ±10 % |
| Rewriting history | Logs are append-only and hash-chained. The locked period refuses to open twice |
| Flattering comparisons | Same costs for SPY, an equal-weight basket and 1,000 random-timing runs |

## Does the harness help the model?

The same 9B model (Qwen 3.5, running locally) with and without the harness: instructions, JSON
schema and retries. 10 independent repeats of 5 proposals each, mean ± SD:

| | with harness | without |
|---|---|---|
| Usable answers | **100 % ± 0 %** | 78 % ± 18 % |
| Model time per repeat | **266 s ± 75 s** | 779 s ± 66 s |
| Repeats with at least one proposal past all gates | 4 of 10 | 9 of 10 |

The harness made the model reliable and about three times faster. It did not make its ideas better,
and may have made them worse (p ≈ 0.06, suggestive only). In both cases every proposal that passed
the gates was the same idea, "hold longer", which then failed on the locked period.

Larger and cloud models were planned but not completed, so this says nothing about which model is
better. [Details](docs/lab-notebook.md#phase-4-what-does-the-harness-add-a-vs-b).

## What failed, and what I changed

- **My look-ahead test could not fail.** It compared only yes/no signals, so an injected bug passed.
  It now compares exact indicator values, and a second test checks that injected bugs are caught.
- **One gate measured the wrong thing.** It ignored positions still open at year-end. I noticed because
  the per-asset results did not add up to the portfolio's result. After the fix one earlier verdict
  changed, and I corrected the published numbers.
- **The headline metric misled me.** One variant looked five times better because it proposed the same
  change 21 times. The report now counts distinct ideas.
- **An overnight run wasted hours.** The model failed to load, the server silently used other settings,
  and my script did not check. Those logs are kept apart but still count as attempts.
- **Momentum rotation did not rescue it.** +71 % on the development years, against +136 % for simply
  holding the same eight ETFs. It failed the asset gate, so it was never tested on the locked period.

The full record, with every decision and number: [docs/lab-notebook.md](docs/lab-notebook.md).

## Try it

You need [uv](https://docs.astral.sh/uv/), which installs the right Python version. No LLM or account
is needed for these commands.

```bash
uv sync
uv run python -m swinglab fetch       # daily prices from Yahoo Finance
uv run python scripts/demo.py        # tour in under a minute
uv run pytest                        # 162 tests
uv run python -m swinglab report     # rebuild the development-period report, about 2 min
```

The prices are not in this repository because Yahoo's terms restrict redistribution. Yahoo also
re-adjusts old prices, so your numbers can differ slightly from the published ones; the code compares
checksums and tells you. The split dates stay the same, and the locked period stays closed.

To let a model propose changes, start [LM Studio](https://lmstudio.ai) with the model named in
`config/llm.yaml`, then:

```bash
uv run python -m swinglab research         # up to 5 proposals, all logged
uv run python -m swinglab approve <id>     # the only way a proposal changes the rules
```

On Windows, if numpy fails to import from a very deep folder, set `UV_PROJECT_ENVIRONMENT` to a
short path such as `C:\venvs\swinglab` before `uv sync`.

| folder | contents |
|---|---|
| `src/swinglab/` | backtester, rules, gates, logs and the LLM client |
| `config/` | trading rules, locked risk limits, experiment settings |
| `experiments/`, `logs/` | every proposal ever made, hash-chained |
| `reports/` | development, experiment and final reports |

## Limitations

- **One locked period of three years**, mostly a rising market. The differences between the rules and
  the proposals are small (0.6–2.6 percentage points), so this shows that the improvement did not
  repeat, not that holding longer is worse.
- **The validation years were not fully unseen.** I ran a few holding-time backtests by hand on the
  whole development period. They are recorded in the notebook but are not among the 133 proposals.
- **The ETFs were chosen with hindsight**, and cash earns no interest, which is unfavourable to rules
  that hold a lot of cash.
- **Daily prices only.** The order of events within a day is unknown.
- **During the first data check I saw the largest daily price moves of the locked period.** No strategy
  results were calculated on it before the opening.

## Tiivistelmä suomeksi

**Voiko kielimalli parantaa kaupankäyntisääntöjä, kun tulos mitataan rehellisesti?** Tässä
projektissa ei voinut. Malli löysi muutoksia, jotka läpäisivät kaikki kehitysdatan testit, mutta
yksikään ei toiminut kolmen vuoden datalla, joka oli lukittu sivuun alusta asti.

- **Työnjako:** yksinkertaiset säännöt tekevät kaikki kaupat. Paikallinen kielimalli ehdottaa vain
  muutoksia asetustiedostoon, koodi testaa ne ja ihminen päättää.
- **Lukittu jakso (12/2023–11/2026), kulujen jälkeen:** nykyiset säännöt +14,7 %, mallin ehdotukset
  +12,1…+14,1 % ja SPY-indeksirahasto +66,6 %.
- **Valjaiden vaikutus:** ohjeet, JSON-skeema ja uudelleenyritykset nostivat käyttökelpoisten
  vastausten osuuden 78 prosentista sataan ja lyhensivät malliajan noin kolmasosaan. Ehdotuksista
  ne eivät tehneet parempia.
- **Mitä projekti näyttää:** testattua Python-koodia, kielimallin turvallista rajaamista ja koeasetelman,
  joka paljastaa ylisovittamisen sen sijaan, että piilottaisi sen.

Vain paperisalkku. Ei sijoitusneuvontaa.

## License

Code: [MIT](LICENSE). The price data comes from Yahoo Finance and is not covered by this license.
