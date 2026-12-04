# Tanítási Dokumentáció — YOLOv8x-OBB Parkolóhely-detektáló Rendszer

Ez a dokumentáció **kizárólag a rendszer mélytanulási (Deep Learning) tanítási folyamatát** írja le részletesen: az adatok kinyerésétől és tisztításától kezdve a Transfer Learning kísérleteken és hiperparamétereken át az epochonkénti naplózásig, a sikerességi mutatókig és a hibaelemzésig.

---

## 1. A tanítás szerepe és felépítése
A rendszerben az **1. lépés (`POST /api/train`)** a központi mag. A feltöltött videóból nemcsak geometriai parkolóhely-profilt (`ParkingConceptProfile`) tanul meg, hanem végigfuttat egy **teljes, reprodukálható objektumdetektáló tanítási és kiértékelési folyamatot** (`training_pipeline.py` → `run_full_training_suite`).

A folyamat minden futása során **három modellváltozatot** vet össze ugyanazon a videóból épített, tiszta adatkészleten:
1. **Baseline (Pretrained `yolov8x-obb.pt`, zero-shot):** Tanítás nélküli kiindulási referencia.
2. **Transfer Learning A — Befagyasztott gerincháló (`freeze=10`, `AdamW`):** Csak a detektáló fej és a felső rétegek tanulnak (*feature extraction*).
3. **Transfer Learning B — Teljes finomhangolás (`freeze=0`, `SGD`):** A teljes hálózat súlyai frissülnek alacsonyabb tanulási rátával (*fine-tuning*).

---

## 2. Adatgyűjtés és adattisztítás (`build_clean_yolo_dataset`)

A tanító videóból a szerver automatikusan készít YOLO-OBB formátumú adatkészletet:

1. **Egyenletes képkocka-mintavételezés:** Legfeljebb `PK_DATASET_MAX_FRAMES` (alapértelmezett: `48`) képkocka kiemelése a teljes videó hosszából.
2. **Elmosódottság-szűrés (Blur Filter):** Minden képkocka szürkeárnyalatos Laplacian-varianciájának számítása. Ha az érték `< PK_BLUR_THRESH` (`30.0`), a képkocka elmosódottnak minősül és kiesik (`removed_blur`).
3. **Outlier- és fényerőszűrés:** A túl sötét (`átlagos fényerő < 12`) vagy túl világos (`> 245`) képkockák kiszűrése (`removed_outliers`).
4. **Duplikátumok eltávolítása:** Az egymást követő megtartott képkockák `160x90`-es előnézete közötti átlagos abszolút különbség (`MAD`). Ha `MAD < PK_DEDUP_DIFF` (`2.2`), a képkocka duplikátumnak számít és kimarad (`removed_duplicates`).
5. **Pszeudo-címkézés (Auto-labeling):** Az előre tanított `yolov8x-obb.pt` modell csak a járműosztályokra (`9: large vehicle`, `10: small vehicle`) fut le, legalább `PK_PSEUDO_CONF = 0.30` konfidenciaküszöbbel. A jármű nélküli képkockák szintén kiesnek (`removed_outliers`).

---

## 3. Időrendi Train / Validation / Test felosztás

A tiszta képkockákat **szigorúan időrendi, összefüggő blokkokra** osztjuk szét:
- **Train (70%):** A modell súlyainak frissítésére szolgál.
- **Validation (15%):** Kizárólag az epochok közbeni ellenőrzésre, az *early stopping*-ra és a győztes modell kiválasztására (`mAP@50-95` alapján) használjuk.
- **Test (15%):** Teljesen független végső kiértékelésre szolgál; a tanítás és modellválasztás során nem látja a modell.

**Miért időrendi a felosztás?** Videófelvételeknél a szomszédos képkockák szinte azonosak. Véletlenszerű keverés esetén ugyanaz a forgalmi pillanat bekerülne a `Train` és a `Test` halmazba is, ami **temporális adatszivárgást (data leakage)** és hamisan magas pontosságot eredményezne.

---

## 4. Hányszor fut le és milyen fázisokból áll egy tanítási ciklus?

Egyetlen `POST /api/train` indítás során a következő futások történnek meg:

| Fázis | Művelet | Futások száma | Mit mér / mire szolgál |
| :--- | :--- | :--- | :--- |
| **1. Adatelőkészítés** | Mintavétel + szűrés + címkézés + split | 1× végigmegy a jelölt képkockákon | Tiszta `train / val / test` YOLO-OBB adatkészlet |
| **2. Baseline eval** | `yolov8x-obb.pt` kiértékelése | 2× (`val` + `test`) | Kiindulási referencia tanítás nélkül |
| **3. Variáns A tanítás** | `freeze=10`, `AdamW` tanítás + eval | Legfeljebb `5` epoch (`patience=3`) + 2× eval (`val` + `test`) | Feature extraction teljesítménye |
| **4. Variáns B tanítás** | `freeze=0`, `SGD` tanítás + eval | Legfeljebb `5` epoch (`patience=3`) + 2× eval (`val` + `test`) | Teljes finomhangolás teljesítménye |
| **5. Riport és ábrák** | 6 db PNG + `training_report.json` | 1× (4 `test` képen hibaelemzés + 1× saliency hook) | Vizuális ellenőrzés és összehasonlítás |

Összesen tehát **2 teljes tanítási futás** (egyenként max. `PK_TRAIN_EPOCHS = 5` epoch, *early stopping* mellett akár kevesebb) és **6 független kiértékelési futás** (`3 modell × (val + test)`) történik meg automatikusan.

---

## 5. Hiperparaméterek, Loss függvény és Augmentáció

- **Alapmodell:** `yolov8x-obb.pt` (DOTAv1 orientált határolódobozos architektúra)
- **Loss függvény:** YOLOv8-OBB összetett loss:
  - `box_loss` (ProbIoU alapú orientált dobozveszteség)
  - `cls_loss` (BCE osztályozási veszteség)
  - `dfl_loss` (Distribution Focal Loss)
- **Közös beállítások:** `imgsz = 640`, `batch_size = 4`, `weight_decay = 0.0005`, `patience = 3` (*early stopping*), `workers = 0`, `seed = 42`
- **Adataugmentáció tanítás közben:** `mosaic = 0.5`, `hsv_h = 0.015`, `hsv_s = 0.4`, `hsv_v = 0.3`
- **Variánsok közötti különbség:**
  - **Frozen (`AdamW`):** `freeze = 10` réteg befagyasztva, `optimizer = "AdamW"`, `lr0 = 0.001`, `lrf = 0.01`
  - **Fine-tuned (`SGD`):** `freeze = 0` (minden paraméter tanítható), `optimizer = "SGD"`, `lr0 = 0.0005`, `lrf = 0.01`, `momentum = 0.937`

A `training_report.json` pontosan rögzíti mindhárom modellnél az **összes**, a **tanítható** és a **befagyasztott** paraméterek darabszámát (`run_summary.variants_detail.<modell>.params`).

---

## 6. Sikeresség mérése és naplózott adatok

Minden epoch végén és a végső `Test` kiértékeléskor az alábbi mutatók kerülnek mentésre:

- **Precision ($P$):** A detektált járművek hány százaléka valódi jármű.
- **Recall ($R$):** A valós járművek hány százalékát találta meg a modell.
- **F1-score:** $\frac{2 \cdot P \cdot R}{P + R}$ — a Precision és Recall harmonikus közepe.
- **mAP@50 és mAP@50-95:** Átlagos pontosság `IoU >= 0.50` és `0.50..0.95` küszöbökön.
- **Javulás a Baseline-hoz képest (`success_summary`):** Százalékpontban (`%p`) mérve megmutatja, mennyivel javult az `mAP@50` és az `F1` a tanítás előtti állapothoz képest.
- **Overfitting ellenőrzés (`overfitting_check`):** Az utolsó epoch `val_total_loss - train_total_loss` különbsége (`gap`). Ha a validációs loss jelentősen meghaladja a tanítási loss-t, túlillesztés (overfitting) gyanúja áll fenn.
- **Confusion Matrix (`3x3`):** `Large Vehicle`, `Small Vehicle` és `Background` tévesztések pontos darabszáma.

---

## 7. Hibaelemzés és Interpretálhatóság

- **Hibaelemzés (`error_analysis.png`):** A győztes modell predikcióit a `Test` képeken `IoU >= 0.45` küszöbbel veti össze a címkékkel:
  - **Zöld:** Helyes találat (`TP`)
  - **Piros:** Téves riasztás (`FP` — pl. erős árnyék vagy tetőkontraszt)
  - **Sárga:** Elmaradt találat (`FN` — pl. képkocka szélén kilógó vagy távoli jármű)
- **Interpretálhatóság (`interpretability_saliency.png`):** PyTorch `forward_hook` segítségével kinyeri a YOLO gerincháló mély rétegének térbeli aktivációs térképét, és `JET` hőtérképként rávetíti a tesztképre, megmutatva, mely képrészletek aktiválták a hálózatot.

---

## 8. Megtekintés a GUI-ban és konfigurálható változók

A tanítás befejezése után a GUI **„📊 Tanítási Riport és Ábrák”** gombjával elérhető:
1. **Összefoglaló & Metrikák:** Sikerességi mutatók, futásszámok, paraméterszámok, adattisztítás, overfitting-diagnosztika.
2. **Tanítási Napló & Epochok:** Fázisonkénti időmérés (`execution_log`) és teljes epoch-táblázat (`TrainLoss`, `ValLoss`, `P`, `R`, `F1`, `mAP@50`, `mAP@50-95`, `LR`).
3. **6 db vizuális ábra:** Adatkészlet & Tisztítás, Tanulási görbék, Modellek összevetése, Confusion Matrix, Hibaelemzés, Interpretálhatóság (Saliency).

### Környezeti változók (finomhangoláshoz a szerveren):
| Változó | Alapértelmezett | Jelentés |
| :--- | :---: | :--- |
| `PK_DATASET_MAX_FRAMES` | `48` | Maximálisan mintavételezett képkockák száma a videóból |
| `PK_BLUR_THRESH` | `30.0` | Laplacian elmosódottsági küszöb |
| `PK_DEDUP_DIFF` | `2.2` | Duplikátumszűrési MAD küszöb |
| `PK_PSEUDO_CONF` | `0.30` | Pszeudo-címkézés minimális konfidenciája |
| `PK_TRAIN_EPOCHS` | `5` | Maximális epoch-szám tanítási variánsonként |
| `PK_TRAIN_IMGSZ` | `640` | Tanítási és kiértékelési képméret |
| `PK_TRAIN_BATCH` | `4` | Batch méret |
| `PK_SEED` | `42` | Véletlenszám-generátor kezdőérték a reprodukálhatósághoz |
