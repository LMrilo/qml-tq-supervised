# Decision Log — Hybrid QML Classifier (Breast Cancer Wisconsin)

> Documento di lavoro cumulativo. Ogni sezione registra una decisione chiave,
> le alternative considerate, e la motivazione. Questo materiale alimenterà
> direttamente il report finale.

---

## 1. Scelta del task

**Decisione:** Supervised — hybrid classifier on Breast Cancer Wisconsin.

**Motivazione:**
- Background precedente in classificazione medica (brain tumor classification da MRI scans):
  familiarità con le insidie di dataset medici e protocolli di valutazione corretti.
- Il dataset è abbastanza piccolo da rendere l'evaluation protocol la vera sfida,
  non l'accuracy assoluta — territorio familiare.
- Il confronto "quantum vs classical" è genuinamente significativo: un SVM-RBF
  ben tunato raggiunge ~97%, quindi c'è un baseline solido contro cui misurare.

**Alternative scartate:**
- CartPole: interessante, ma meno sfruttabile con il background ML classico.
- UnitarySynth: il più difficile, richiederebbe troppo tempo su concetti quantistici
  nuovi a scapito della qualità complessiva.

---

## 2. Centro di gravità

**Decisione:** Part A + Part B come co-centri. Part C leggera (C1: T-gate counting).

**Motivazione:**
- Part A dà il segnale di software engineering — libreria pulita, estendibile, testata.
- Part B è la domanda di ricerca centrale — senza risultati sperimentali solidi
  il progetto non ha risposta alla domanda principale.
- Part C (C1) è fattibile in poche ore senza compromettere A e B:
  decomposizione del circuito trained in Clifford+T e analisi del T-count.

**Alternativa scartata:**
- Part C2 (Discrete-parameter QML): richiede retraining completo con parametri
  discretizzati, troppo costoso in termini di tempo.

---

## 3. Approccio QML: VQC vs Quantum Kernel

**Decisione:** Variational Quantum Classifier (VQC).

**Motivazione:**
- Scala meglio: costo O(n) per sample vs O(n²) del kernel method.
  Su dataset grandi il kernel diventa computazionalmente inutilizzabile.
- End-to-end trainable: più flessibile, più vicino al paradigma deep learning.
- Più naturale da estendere ad altri task (RL, generative models, ecc.).
- La letteratura QML recente si muove tutta in questa direzione.
- Maggiore esperienza personale con il paradigma variazionale.

**Alternative considerate:**
- Quantum Kernel Method (es. ZZFeatureMap + SVM): confronto con RBF-SVM più
  chirurgico, training convesso (no barren plateaus), teoricamente fondato
  (Havlíček et al. 2019). Scartato per scalabilità e perché non estendibile
  a task futuri in modo pratico.

**Rischi noti da monitorare:**
- Barren plateaus su circuiti profondi: tenere depth bassa e monitorare i gradienti.
- Parameter matching col baseline classico: documentare con attenzione.

**Design note:** il framework sarà costruito in modo che un Quantum Kernel
possa essere aggiunto come modello alternativo via configurazione, senza
toccare il codice di evaluation. Questo mostra estendibilità anche senza
implementarlo subito.

---

---

## 4. Analisi esplorativa del dataset

**Struttura delle feature:**
- 30 feature = 10 caratteristiche cellulari × 3 statistiche (mean, std error, worst)
- Altamente correlate per costruzione: radius, perimeter e area hanno correlazione
  0.987-0.998 (sono legate geometricamente: perimeter ≈ 2π·radius)
- Feature continue normalizzabili — nessuna categorica o sparsa

**PCA variance explained:**
- 1 PC → 44.3%
- 4 PC → 79.2%
- 7 PC → 91.0%
- 10 PC → 95.2%
- Il "gomito" naturale è tra 4 e 7 componenti

**Separabilità delle classi:**
- PC1 vs PC2 mostra già buona separazione visiva tra maligno e benigno
- Conferma che il baseline classico (RBF-SVM ~97%) è un obiettivo solido
- La sfida per il VQC è reale: le classi sono separabili linearmente in poche dimensioni PCA

**Implicazione:** PCA è la scelta naturale per questo dataset data l'alta correlazione
interna. Feature selection sarebbe meno efficace perché le feature ridondanti portano
comunque informazione aggregata.

---

## 5. Feature reduction e qubit count

**Decisione:** PCA come metodo di riduzione. Due configurazioni per l'architecture study:
- **4 PC → 4 qubit** (79.2% varianza): configurazione aggressiva, veloce, baseline dell'architecture search
- **7 PC → 7 qubit** (91.0% varianza): configurazione principale, buon compromesso qualità/costo

**Motivazione:**
- PCA è la scelta naturale: le feature sono altamente correlate per costruzione,
  PCA le decorrela e concentra la varianza in poche direzioni principali
- Il confronto 4 vs 7 qubit dà una dimensione dell'architecture study quasi gratis
  e permette di misurare l'impatto del qubit count sulla performance
- Amplitude encoding (che permetterebbe 5 qubit per 30 feature) scartato:
  preparare stati arbitrari richiede circuiti esponenzialmente profondi, non pratico

**Attenzione implementativa critica:**
- Il fit di StandardScaler e PCA va fatto **solo sul training set**
- Transform applicato su train e test separatamente
- Questo va testato esplicitamente per evitare data leakage

**Alternative scartate:**
- Feature selection (es. mutual information): meno efficace qui perché le feature
  ridondanti portano comunque informazione aggregata
- Amplitude encoding: compatto ma circuiti troppo profondi, non realistico
- Tenere tutte le 30 feature: impossibile con un simulatore a basso qubit count

---

---

## 6. Encoding design

**Decisione:** Angle Encoding con MinMax scaling → [0, π] come encoding primario.
IQP Encoding come secondo encoding per l'architecture study (solo su 4 qubit).

**Motivazione basata sui dati:**

*Distribuzione delle PC:*
- PC1 ha skew 1.014 e range [-5.6, +13.5]: asimmetrica con coda lunga sui maligni
- Senza scaling, angle encoding naïve saturerebbe le rotazioni fuori da [-π, π],
  perdendo informazione discriminativa esattamente dove serve
- MinMax → [0, π] risolve il problema del range (nessun valore fuori range dopo scaling)
- La skewness residua di PC1 è accettabile e porta informazione utile

*Separabilità per componente (Cohen's d):*
- PC1: d=2.49 — dominante, quasi tutto il segnale discriminativo
- PC2-PC4: d=0.23–0.47 — contributo moderato
- PC5-PC7: d=0.07–0.24 — potere discriminativo quasi nullo
- → 4 qubit catturano la quasi totalità dell'informazione classificativa

*Perché IQP non è l'encoding primario:*
- Le componenti PCA sono decorrelate per costruzione: i gate ZZ(PCi·PCj)
  di IQP codificano interazioni tra feature già indipendenti → overhead inutile
- IQP approfondisce il circuito senza beneficio atteso su questo dataset
- Rischio barren plateaus maggiore con circuiti più profondi

*Perché re-uploading non è nella comparazione principale:*
- Interessante per espressività, ma introduce un iperparametro extra (n_uploads)
  che complica il confronto nell'architecture study
- Candidato per lavori futuri

**Encoding nell'architecture study:**
| Config | Qubit | Encoding | Motivazione |
|--------|-------|----------|-------------|
| A      | 4     | Angle    | baseline principale |
| B      | 4     | IQP      | confronto encoding, stessa dim |
| C      | 7     | Angle    | impatto qubit count, stesso encoding |

**Attenzione implementativa:**
- MinMaxScaler va fittato solo sul training set (stesso principio di StandardScaler e PCA)
- Il range [0, π] è scelto per Ry rotations: copre tutto il range di rotazione significativo
  senza periodicità (Ry è periodico in 2π)

**Connessione con barren plateaus:**
- Con 4 qubit e ansatz poco profondo il rischio è basso
- Con 7 qubit + IQP il circuito diventa significativamente più profondo:
  questa config è esclusa dall'architecture study proprio per questo motivo
- Monitorare la norma dei gradienti durante il training come diagnostica

---

---

## 7. Ansatz design

**Decisione:** Hardware Efficient Ansatz (HEA) come ansatz principale.
Strongly Entangling Layers (SEL) a L=1 come secondo punto dell'architecture study.

**Motivazione per HEA:**

*Adattabilità al confronto tra configurazioni di qubit:*
- Scala coerentemente con il numero di qubit: a parità di layer,
  aggiungere qubit aggiunge rotazioni e CNOT in modo sistematico
- Parametri crescono linearmente con i qubit → il baseline classico
  può essere scalato di conseguenza mantenendo il confronto onesto
- Un ansatz problema-specifico richiederebbe redesign per ogni configurazione

*Effetto sul risultato e letteratura:*
- I paper con accuracy sospettamente alta su questo dataset usano quasi sempre
  ansatz overparametrizzati che memorizzano il training set su pochi campioni
- Cerezo et al. 2021: ansatz profondi con molti qubit hanno gradienti che
  svaniscono esponenzialmente — il training converge per ragioni sbagliate
- Scelta difendibile: L=1 o L=2, numero di parametri documentato esplicitamente
  e confrontato col baseline → l'opposto di quello che fanno i paper sospetti
- Con 455 training samples, decine di parametri sono appropriati, non centinaia

*Scalabilità futura e compatibilità fault-tolerant:*
- HEA è progettato per hardware reale: ogni gate è mappabile su operazioni native
- Rotazioni Ry/Rz + CNOT si decompongono in Clifford+T in modo standard → 
  compatibile con Part C (T-gate counting) senza preprocessing aggiuntivo
- SEL usa rotazioni arbitrarie a 3 parametri per qubit → T-count più alto

**Architecture study — configurazioni complete:**

| Config | Qubit | Encoding | Ansatz | Parametri (approx) |
|--------|-------|----------|--------|-------------------|
| A      | 4     | Angle    | HEA L=1 | ~8               |
| B      | 4     | IQP      | HEA L=1 | ~8               |
| C      | 7     | Angle    | HEA L=1 | ~14              |
| D      | 4     | Angle    | SEL L=1 | ~12              |

Config A è il punto di riferimento principale.
Confronto A vs B → impatto encoding.
Confronto A vs C → impatto qubit count.
Confronto A vs D → impatto ansatz.

**Parametri e baseline classico:**
- HEA 4 qubit L=1: ~8 parametri → baseline: rete neurale 4→4→1 (≈24 param)
  oppure regressione logistica con regularization tuned
- Il baseline deve essere tuned (grid search su C per LR, kernel per SVM)
- Parameter matching documentato esplicitamente nel report

**Attenzione implementativa:**
- Profondità massima L=2 per evitare barren plateaus
- Monitorare norma dei gradienti durante il training come diagnostica
- Misurare un solo qubit (local measurement) per ridurre ulteriormente
  il rischio barren plateaus rispetto a global measurements

---

---

## 8. Metriche di valutazione

**Decisione:** Distinzione esplicita tra metriche di classificazione (Livello 1)
e metriche di "quantum usefulness" (Livello 2).

### Livello 1 — Classification metrics

**Selezione:** AUC-ROC, Recall sui maligni (Sensitivity), MCC.

**Motivazione:**
- Accuracy da sola è inaffidabile: dataset sbilanciato (37% maligni, 63% benigni),
  un classificatore costante raggiunge già 63%
- *AUC-ROC*: indipendente dalla soglia, robusto all'imbalance, confrontabile tra modelli
- *Recall sui maligni*: nel contesto medico è la metrica clinicamente più rilevante —
  un falso negativo (tumore mancato) è molto più costoso di un falso positivo
- *MCC (Matthews Correlation Coefficient)*: singolo numero che cattura tutti i quadranti
  della confusion matrix, robusto all'imbalance, complementare a AUC-ROC

**Riportiamo anche accuracy** per confronto con la letteratura, ma non come metrica principale.

### Livello 2 — Quantum usefulness metrics

**Selezione:** Learning curve su training size (principale) + Effective dimension (supplementare).

**Motivazione:**

*Learning curve su training size:*
- Diretta e interpretabile: addestriamo su frazioni crescenti del training set
  (50/100/200/300/400 campioni) e misuriamo AUC-ROC
- Risponde visivamente alla research question: *"a parità di dati, chi impara di più?"*
- Confrontabile tra tutte le configurazioni VQC e con il baseline classico sullo stesso plot
- Se le curve si intrecciano (VQC migliore con pochi dati, classico con molti) → storia interessante
- Costo: alto ma gestibile (~500 training totali con HEA leggero)

*Effective dimension (Abbas et al. 2021, "The power of quantum neural networks"):*
- Misura diretta dell'utilizzo della capacità del modello via Fisher Information
- Normalizzata sul numero di parametri → confrontabile tra architetture diverse
- Si calcola allo stesso modo per VQC e reti neurali classiche → confronto pulito
- Calcolata solo sul modello vincente di Part B (non sull'intera griglia) per costo
- Conferma rigorosa: *"a parità di parametri, il VQC ha effective dimension più alta del classico"*
  sarebbe evidenza forte di utilità

**Metriche scartate o relegate a diagnostica:**
- *Expressibility (Sim et al. 2019)*: usata come diagnostica nell'architecture study
  (HEA vs SEL), non come metrica principale. Misura il potenziale del circuito,
  non il contributo reale sui dati
- *Gradient norm comparison*: usata come diagnostica dei barren plateaus durante
  il training, non come metrica riportata nei risultati principali. Indica salute
  del training, non utilità del quantum
- *Quantum kernel alignment*: rilevante solo per kernel methods, scartato con la
  scelta del VQC

### Prerequisito critico per la validità delle metriche di Livello 2

**Parameter matching col baseline classico è prerequisito, non dettaglio:**
- Le metriche di Livello 2 dipendono dalla capacità del modello
- Confronto valido richiede: stesso numero di parametri ± piccola tolleranza
- Documentato esplicitamente nel report come tabella: *"VQC config X ha N parametri,
  baseline classico ha N±δ parametri"*
- Tuning iperparametri del baseline (regularization, learning rate) sotto stesso protocollo

---

---

## 9. Protocollo di evaluation

**Decisione:** Repeated stratified k-fold cross-validation con hold-out test set,
multipli seed per la stocasticità del training, hyperparameter tuning del baseline
dentro il loop CV.

### Struttura del protocollo

```
Per ogni configurazione (A, B, C, D + baseline):
  Seed esterno × 10 (per la stocasticità del training):
    Hold-out test set: 20% stratificato (~114 campioni)
    Training pool: 80% (~455 campioni)

    Repeated stratified 5-fold CV (3 ripetizioni con shuffle diverso):
      Per ogni fold:
        - Fit StandardScaler + PCA + MinMaxScaler SOLO su training fold
        - Transform su validation fold (no leakage)
        - Hyperparameter tuning del baseline (grid search) dentro il fold
        - Training VQC e baseline
        - Valutazione su validation fold
      Aggrega: media ± std su 15 misure (5 fold × 3 ripetizioni)

  Selezione configurazione vincente: best mean AUC-ROC
  Valutazione finale sul test hold-out (toccato una volta sola, sulla vincente)

Risultato per configurazione: media ± std su 10 seed × 15 misure CV = 150 misure
```

### Motivazione

*Perché repeated stratified k-fold:*
- Il dataset è piccolo (569 campioni): un singolo fold split può dare risultati
  fuorvianti, la ripetizione robustifica
- Stratificazione obbligatoria per l'imbalance 37/63

*Perché test set hold-out separato:*
- L'architecture study seleziona la configurazione tramite CV → riportare gli stessi
  numeri come "performance finale" è data snooping
- Test set toccato una sola volta sulla configurazione vincente → onesto

*Perché 10 seed:*
- Standard letteratura QML è 5-10. La hardware disponibile permette 10 senza penalità.
- Error bars più stretti → conclusioni statisticamente più solide

*Perché hyperparameter tuning dentro il loop CV:*
- Tuning prima della CV vede dati che dovrebbe non vedere → leakage
- L'SVM-RBF baseline ha grid search 5×5 (C, gamma) dentro ogni fold
- Eventuali iperparametri del VQC (learning rate, n_epochs) tunati con stessa logica

### Considerazioni computazionali

**Hardware disponibile:** workstation con i9-13900KF (24 thread), 64GB RAM,
RTX 5080 + RTX 3090.

**Bottleneck reale:** non il singolo training (PennyLane su CPU è veloce sotto i
12 qubit, le GPU non aiutano sotto i 15-20 qubit per simulatori quantistici)
ma il numero totale di esperimenti.

**Strategia:** parallelizzazione su 24 thread CPU via multiprocessing.
GPU usate solo per il baseline classico (rete neurale) se serve.

**Stima costo totale:**
- 4 config VQC × 10 seed × 15 misure CV = 600 training
- Learning curve: 8 punti × 4 config × 10 seed = 320 training extra
- Effective dimension solo sulla vincente
- Con HEA 4 qubit L=1 (~30-60s per training su CPU singolo): qualche ora parallelizzato

### Scelta di rigore vs ampiezza

Avendo accesso a hardware sufficiente, scelta deliberata di investire compute extra
in **rigore statistico** (più seed, ripetizioni della CV, learning curve più granulare)
piuttosto che in **ampiezza dell'architecture study** (più configurazioni).

Motivazione: il task valuta esplicitamente la calibrazione delle conclusioni e
la qualità del protocollo di evaluation più dell'ampiezza delle configurazioni.
La research question richiede error bars stretti per essere risposta in modo
difendibile.

---

---

## 10. Struttura del package Python

**Decisione:** Package installabile con separazione netta delle responsabilità,
config-driven via YAML, sklearn-like interface per i modelli.

### Struttura

```
qml_classifier/
├── pyproject.toml              # installable package
├── README.md
├── report.md
├── decision_log.md
│
├── src/qml_classifier/
│   ├── data/
│   │   ├── loader.py           # load_breast_cancer wrapper
│   │   └── preprocessing.py    # StandardScaler + PCA + MinMaxScaler pipeline
│   │
│   ├── encoding/
│   │   ├── base.py             # BaseEncoding abstract class
│   │   ├── angle.py            # AngleEncoding
│   │   └── iqp.py              # IQPEncoding
│   │
│   ├── ansatz/
│   │   ├── base.py             # BaseAnsatz abstract class
│   │   ├── hea.py              # HardwareEfficientAnsatz
│   │   └── sel.py              # StronglyEntanglingLayers
│   │
│   ├── models/
│   │   ├── base.py             # BaseClassifier (fit/predict/predict_proba)
│   │   ├── vqc.py              # VQC: assembla encoding + ansatz + measurement
│   │   ├── classical_nn.py     # NN baseline parameter-matched
│   │   └── classical_svm.py    # SVM-RBF baseline tunato
│   │
│   ├── evaluation/
│   │   ├── crossval.py         # repeated stratified k-fold + nested loop
│   │   ├── metrics.py          # AUC-ROC, recall, MCC + helpers
│   │   ├── learning_curve.py   # generator per learning curve
│   │   └── effective_dim.py    # Fisher info + effective dimension
│   │
│   └── utils/
│       ├── seeding.py
│       └── parallel.py
│
├── configs/
│   ├── base.yaml               # config comune (dataset, splits, seeds)
│   ├── vqc_4q_angle_hea.yaml   # config A
│   ├── vqc_4q_iqp_hea.yaml     # config B
│   ├── vqc_7q_angle_hea.yaml   # config C
│   ├── vqc_4q_angle_sel.yaml   # config D
│   └── baseline_svm.yaml
│
├── experiments/
│   ├── run_experiment.py       # entry point: YAML → risultati
│   ├── run_architecture_study.py
│   ├── run_learning_curves.py
│   └── run_part_c.py           # T-gate counting
│
├── tests/                      # unit + integration tests
│
└── results/
    ├── figures/
    └── tables/
```

### Astrazioni chiave

**BaseClassifier (sklearn-like interface):**
- `fit(X, y)` / `predict(X)` / `predict_proba(X)`
- Implementata da VQC, ClassicalNN, ClassicalSVM
- È quello che permette "config change, not code change":
  il loop CV è agnostico rispetto al modello

**BaseEncoding e BaseAnsatz:**
- Classi astratte separate → VQC li assembla
- Permette confronti chirurgici: cambiare encoding (A vs B) o ansatz (A vs D)
  modificando solo una riga di YAML
- Ogni encoding/ansatz espone `n_params(n_qubits, n_layers)` per parameter matching

**Config-driven via YAML:**
- Un esperimento = un file YAML
- Ogni run riproducibile: `python run_experiment.py --config configs/X.yaml`
- Niente iperparametri hardcoded

### Cosa è stato deliberatamente NON astratto

Da documentare esplicitamente nel report come scelta consapevole:

- **Dataset:** hardcoded a Breast Cancer Wisconsin (il task lo richiede)
- **Metrica principale:** AUC-ROC fissata (scelta motivata, non opzione runtime)
- **Backend quantistico:** PennyLane (framework richiesto dal task)

Astrarre questi sarebbe over-engineering — flessibilità per casi che non si presentano.

### Tests significativi (non coverage theatre)

| Test | Cosa verifica |
|------|---------------|
| test_preprocessing | Nessun leakage: fit solo su training, transform su test |
| test_encoding | Output shape corretto, n_params consistente |
| test_ansatz | Stato unitario, parametri inizializzati correttamente |
| test_models | Interfaccia comune (fit/predict), riproducibilità con seed fisso |
| test_metrics | AUC-ROC e MCC verificati contro sklearn |
| test_crossval | Stratificazione corretta, nessun campione condiviso tra fold |

### Stack di dipendenze (versioni da pinnare)

- pennylane (quantum circuits)
- numpy, scipy
- scikit-learn (classical baselines, preprocessing, metrics)
- pyyaml (config)
- pytest (tests)
- matplotlib, seaborn (plots)

Decisione su classical ML framework: **scikit-learn + PyTorch**.
- scikit-learn per SVM, preprocessing, metriche, CV (è lo standard)
- PyTorch per la rete neurale baseline e per integrazione con PennyLane
  (PennyLane si interfaccia bene con torch.nn.Module per il VQC)

---

## Status

Tutte le decisioni di design sono prese. Pronti per implementazione su Claude Code.
