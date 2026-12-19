# gated-agent

[English](README.md) | **Suomi**

**Voiko kielimalli parantaa kaupankäyntistrategiaa, kun tulos mitataan rehellisesti?**
Tässä projektissa ei voinut. Malli löysi muutoksia, jotka läpäisivät kaikki kehitysdatan testit, mutta
yksikään ei toiminut kolmen vuoden datalla, joka oli lukittu sivuun alusta asti.

Yksinkertaiset säännöt tekevät kaikki kaupat. Paikallinen kielimalli vain ehdottaa muutoksia yhteen
asetustiedostoon, ja koodi ratkaisee, onko ehdotus riittävän hyvä ihmisen arvioitavaksi.

> **Vain paperisalkku. Ei sijoitusneuvontaa.** Ei välittäjäyhteyttä eikä oikeita toimeksiantoja.

## Tulos

Lukittu jakso 4.12.2023–30.11.2026, avattu kerran, kulujen jälkeen
([koko raportti englanniksi](reports/final/report.md)):

| | tuotto | suurin pudotus | sijoitettuna keskimäärin | voittaako nykyiset säännöt? |
|---|---|---|---|---|
| Nykyiset säännöt | +14,7 % | −6,7 % | 34 % | |
| Ehdotus: pito enintään 35 päivää | +13,6 % | −9,5 % | 39 % | ei |
| Ehdotus: pito enintään 40 päivää | +12,1 % | −10,6 % | 39 % | ei |
| Ehdotus: pito enintään 60 päivää | +14,1 % | −10,5 % | 41 % | ei |
| 8 ETF:ää tasapainoin, osta ja pidä | +62,9 % | −21,6 % | 100 % | |
| **SPY, osta ja pidä** | **+66,6 %** | −18,7 % | 100 % | |

![Sadan kehitys lukitulla jaksolla](reports/final/equity.png)

- **Yksikään kolmesta ehdotuksesta ei selvinnyt.** Validointivuosina ne olivat tuoneet 1,3–1,5
  prosenttiyksikköä lisää vuodessa (35 ja 60 päivää). Uudella datalla hyöty katosi.
- **Säännöt eivät osaa ajoittaa kauppoja.** Samat kaupat satunnaisina päivinä tuottivat vähintään yhtä
  hyvin 36 prosentissa tuhannesta ajosta.
- **Osta ja pidä voitti selvästi.** Sääntöjen pudotukset olivat pienempiä, mutta niillä olikin vain noin
  kolmasosa rahoista sijoitettuna.

Ennen avausta kokeiltiin 133 ehdotusta. Niin monesta yrityksestä jokin näyttää hyvältä pelkällä tuurilla,
ja siksi lukittu jakso on olemassa.

## Miten se toimii

```mermaid
flowchart TD
    D[Päivähinnat, 8 ETF:ää] --> S{Jako kerran, alussa}
    S -->|2012-2023| DEV[Kehitysdata]
    S -->|12/2023-11/2026| LOCK[(Lukittu jakso)]
    DEV -->|tutkimusvuodet, anonymisoitu yhteenveto| LLM[Paikallinen kielimalli]
    LLM -->|JSON: 1-3 asetusmuutosta| V{Muoto ja arvot sallittuja?}
    V -->|ei: virheteksti, enintään 2 uusintaa| LLM
    V -->|kyllä| G{4 porttia: tutkimus, validointi, ETF:t, herkkyys}
    G -->|hylätty: portin nimi| LLM
    G -->|läpi| H[Ihminen arvioi]
    H -->|hyväksyy| R[config/rules.yaml]
    R --> B[Deterministinen backtest]
    DEV --> B
    LOCK -->|avattu kerran| F[Lopullinen arviointi]
    G -.->|lista lukittiin ensin| F
```

**Mallilla ei ole työkaluja.** Se ei näe ETF:ien nimiä, päivämääriä, hintoja eikä validointituloksia. Se ei
myöskään pääse muuttamaan backtestiä, kuluja, riskirajoja, datan jakoa tai lokeja. Malli palauttaa
JSON-vastauksen, ja koodi tarkistaa sen.

**Mikä pitää mittauksen rehellisenä:**

| riski | suojaus |
|---|---|
| Huomisen datan käyttö tänään | Kaupat toteutuvat seuraavan päivän avaushintaan. Testi katkaisee datan noin 50 kohdasta ja vaatii samat signaalit; tahallaan lisätyt virheet todistavat, että testi osaa myös epäonnistua |
| Säätäminen, kunnes jokin toimii | Jokainen yritys lasketaan ja kirjataan, myös kelvottomat. Viimeiset 20 % datasta lukittiin ennen kuin yhtään strategiaa ajettiin |
| Yksi onnekas vuosi, ETF tai luku | Neljä porttia: tuloksen on parannuttava useimpina tutkimusvuosina, useimpina piilotettuina validointivuosina ja useimmissa ETF:issä, ja sen on kestettävä ±10 %:n muutos |
| Historian muokkaaminen | Lokeihin voi vain lisätä, ja ne on ketjutettu tiivisteillä. Lukittu jakso ei aukea toista kertaa |
| Imarteleva vertailu | Samat kulut myös SPY:lle, kahdeksan ETF:n korille ja tuhannelle satunnaisajolle |

## Auttavatko valjaat mallia?

Valjaat tarkoittavat mallin ympärille rakennettua koodia: ohjeita, JSON-skeemaa ja uudelleenyrityksiä.
Sama 9 miljardin parametrin malli (Qwen 3.5, omalla koneella) ajettiin niiden kanssa ja ilman.
Kummassakin oli 10 itsenäistä toistoa ja 5 ehdotusta toistoa kohti. Luvut ovat keskiarvo ± keskihajonta:

| | valjaiden kanssa | ilman |
|---|---|---|
| Käyttökelpoisia vastauksia | **100 % ± 0 %** | 78 % ± 18 % |
| Malliaika toistoa kohti | **266 s ± 75 s** | 779 s ± 66 s |
| Toistoja, joissa ainakin yksi ehdotus läpäisi kaikki portit | 4/10 | 9/10 |

Valjaat tekivät mallista luotettavan ja noin kolme kertaa nopeamman. Ideoita ne eivät parantaneet, ja ne
saattoivat jopa heikentää niitä (p ≈ 0,06, vain viitteellinen). Kaikki portit läpäisseet ehdotukset
olivat kummassakin tapauksessa sama idea, "pidä pidempään", eikä se toiminut lukitulla jaksolla.

Suurempia malleja ja pilvimalleja suunniteltiin, mutta niiden ajoja ei tehty loppuun. Koe ei siis kerro,
mikä malli on paras. [Lisätietoja englanniksi](docs/lab-notebook.md#phase-4-what-does-the-harness-add-a-vs-b).

## Mikä epäonnistui ja mitä muutin

- **Tulevaan kurkistamisen testi ei voinut epäonnistua.** Se vertasi vain kyllä/ei-signaaleja, joten
  tahallinen virhe meni läpi. Nyt se vertaa tarkkoja indikaattoriarvoja, ja toinen testi varmistaa, että
  tahalliset virheet jäävät kiinni.
- **Yksi portti mittasi väärää asiaa.** Se jätti laskematta vuodenvaihteessa auki olleet positiot. Huomasin
  virheen siitä, että ETF-kohtaiset tulokset eivät täsmänneet salkun tulokseen. Korjaus muutti yhden
  aiemman tuloksen, ja korjasin julkaistut luvut.
- **Päämittari johti harhaan.** Yksi versio näytti viisi kertaa paremmalta, koska se ehdotti samaa muutosta
  21 kertaa. Raportti laskee nyt erilliset ideat.
- **Yöllinen ajo hukkasi tunteja.** Malli ei latautunut, palvelin vaihtoi asetuksia kertomatta siitä, eikä
  skriptini tarkistanut latausta. Nämä lokit on pidetty erillään, mutta ne lasketaan silti yrityksiin.
- **Momentum-rotaatio ei pelastanut tulosta.** Se tuotti kehitysvuosina +71 %, kun samojen kahdeksan ETF:n
  pelkkä pitäminen tuotti +136 %. Rotaatio hylättiin ETF-portissa, joten sitä ei testattu lukitulla jaksolla.

Kaikki päätökset ja luvut ovat englanninkielisessä [työpäiväkirjassa](docs/lab-notebook.md).

## Kokeile itse

Tarvitset [uv:n](https://docs.astral.sh/uv/), joka asentaa oikean Python-version. Näihin komentoihin ei
tarvita kielimallia eikä käyttäjätiliä.

```bash
uv sync
uv run python -m gated_agent fetch       # päivähinnat Yahoo Financesta
uv run python scripts/demo.py        # esittely alle minuutissa
uv run pytest                        # 162 testiä
uv run python -m gated_agent report     # kehitysjakson raportti uudelleen, noin 2 min
```

Hinnat eivät ole mukana, koska Yahoon ehdot rajoittavat niiden jakamista. Yahoo myös muuttaa vanhoja
hintoja jälkikäteen, joten lukusi voivat poiketa hieman julkaistuista. Koodi vertaa tarkistussummia ja
kertoo erosta. Datan jako pysyy samana, ja lukittu jakso pysyy suljettuna.

Jos haluat, että malli ehdottaa muutoksia, käynnistä [LM Studio](https://lmstudio.ai) ja lataa malli, jonka
nimi on tiedostossa `config/llm.yaml`. Aja sitten:

```bash
uv run python -m gated_agent research         # enintään 5 ehdotusta, kaikki kirjataan
uv run python -m gated_agent approve <id>     # ainoa tapa, jolla ehdotus muuttaa sääntöjä
```

Jos numpy ei lataudu Windowsissa hyvin syvästä kansiosta, aseta `UV_PROJECT_ENVIRONMENT` lyhyeen polkuun,
esimerkiksi `C:\venvs\gated-agent`, ennen `uv sync` -komentoa.

| kansio | sisältö |
|---|---|
| `src/gated_agent/` | backtest, säännöt, portit, lokit ja kielimalliyhteys |
| `config/` | kaupankäyntisäännöt, lukitut riskirajat, kokeen asetukset |
| `experiments/`, `logs/` | jokainen tehty ehdotus, ketjutettuna tiivisteillä |
| `reports/` | kehitysjakson, kokeen ja lopullisen arvioinnin raportit |

## Rajoitukset

- **Lukittuja jaksoja on vain yksi, kolme vuotta**, ja markkina oli enimmäkseen nousussa. Sääntöjen ja
  ehdotusten erot ovat pieniä (0,6–2,6 prosenttiyksikköä). Tulos kertoo siis, että parannus ei toistunut,
  ei sitä, että pidempi pitoaika olisi huonompi.
- **Validointivuodet eivät olleet täysin näkemättömiä.** Ajoin käsin muutaman pitoaikakokeen koko
  kehitysjaksolla. Ne on kirjattu työpäiväkirjaan, mutta ne eivät sisälly 133 ehdotukseen.
- **ETF:t valittiin jälkiviisaasti**, eikä käteiselle makseta korkoa. Jälkimmäinen on epäedullista
  säännöille, jotka pitävät paljon käteistä.
- **Vain päivähinnat.** Päivän sisäisten tapahtumien järjestystä ei tiedetä.
- **Näin lukitun jakson suurimmat päiväliikkeet, kun data tarkistettiin ensimmäisen kerran.** Strategioiden
  tuloksia sille ei laskettu ennen avausta.

## Miten projekti tehtiin

Projekti tehtiin Claude Coden, tekoälyohjelmoijan, avulla. Se kirjoitti koodin ja dokumentaation. Minä
asetin tavoitteen ja rajat sekä päätin instrumenteista, riskirajoista, ajettavista kokeista ja lukitun
jakson avaamisesta. Tekoälyn tekemissä commiteissa on merkintä `Co-Authored-By`.

## Lisenssi

Koodi: [MIT](LICENSE). Hintadata on peräisin Yahoo Financesta, eikä lisenssi koske sitä.
