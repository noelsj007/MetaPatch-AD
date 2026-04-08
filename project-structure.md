metapatch_ad_project/
├── README.md                   # Project overview: "Unified Framework for Concept Drift..." 
├── requirements.txt            # Dependencies (PyTorch, NumPy, Pandas, Scikit-learn) [cite: 325]
├── pyproject.toml              # Project packaging configuration
│
├── configs/                    # Configuration files to decouple logic from hyperparameters
│   ├── model/
│   │   ├── patchtst.yaml       # Backbone settings (patch_len, stride, d_model) [cite: 270]
│   │   ├── adapters.yaml       # Adapter bottleneck dim & recurrent settings [cite: 281]
│   │   └── meta_learn.yaml     # MAML hyperparameters (inner/outer loop lr) [cite: 286]
│   ├── drift_sim/              # Drift simulation parameters (not detection)
│   │   ├── sudden.yaml         # Shift magnitude, start_time [cite: 251]
│   │   ├── gradual.yaml        # Drift slope, duration [cite: 255]
│   │   └── noise.yaml          # Gaussian noise levels for sensor simulation [cite: 262]
│   └── detection.yaml          # <-- NEW: Thresholds for ADWIN (delta) & Page-Hinkley (lambda) [cite: 279]
│
├── metapatch_ad/               # Main Python Package
│   ├── __init__.py             # Package initialization
│   ├── config.py               # Pydantic/Dataclass schemas for loading YAML configs safely
│   │
│   ├── datasets/               # Data ingestion and preprocessing
│   │   ├── __init__.py
│   │   ├── ett.py              # ETTm1/h1 specific loading & windowing logic [cite: 208]
│   │   ├── transforms.py       # Reversible Instance Normalization (RevIN) & Scaling [cite: 247]
│   │   └── drift_wrappers.py   # Injects synthetic drift (sudden/gradual) into test sets [cite: 250]
│   │
│   ├── drift/                  # Drift Management Engine
│   │   ├── __init__.py
│   │   ├── detectors/          # <-- NEW: The "Drift Detection Branch" (Inference-time)
│   │   │   ├── __init__.py
│   │   │   ├── adwin.py        # Adaptive Windowing for evolving mean detection 
│   │   │   └── page_hinkley.py # Page-Hinkley test for abrupt change detection [cite: 277]
│   │   └── scenarios/          # Logic for defining drift types (Simulation-time)
│   │       ├── __init__.py
│   │       ├── base.py         # Abstract Base Class for drift injection
│   │       ├── sudden.py       # Implements abrupt mean/variance shifts [cite: 252]
│   │       ├── gradual.py      # Implements linear/logistic drift trajectories [cite: 256]
│   │       ├── recurring.py    # Implements seasonal/cyclical drift patterns [cite: 259]
│   │       └── noise.py        # Implements sensor degradation simulation [cite: 262]
│   │
│   ├── models/                 # Neural Network Architectures
│   │   ├── __init__.py
│   │   ├── layers/             # Modular building blocks
│   │   │   ├── __init__.py
│   │   │   ├── patch_extractor.py # Slices series into patches (Seq_Len -> Patches) [cite: 270]
│   │   │   ├── attention.py    # Modified attention for channel-independence [cite: 274]
│   │   │   └── transformer.py  # Transformer block with "adapter hooks"
│   │   ├── patchtst.py         # The frozen Backbone architecture [cite: 269]
│   │   ├── hier_embeddings.py  # Hierarchical Temporal & Variable Embeddings 
│   │   ├── adapters.py         # Lightweight Recurrent Adapter Modules (f_theta, g_phi) [cite: 283]
│   │   ├── drift_aware_model.py # Wrapper combining Backbone + Adapters + Embeddings
│   │   ├── meta_learner.py     # MAML/Reptile logic for optimizing initializations [cite: 286]
│   │   └── functional.py       # Stateless forward passes for higher-order gradients
│   │
│   ├── training/               # Optimization Loops
│   │   ├── __init__.py
│   │   ├── trainer_base.py     # Shared logging/checkpointing utilities
│   │   ├── train_baseline.py   # Standard training on stationary data [cite: 306]
│   │   ├── train_meta.py       # Episode-based meta-learning for adapters [cite: 366]
│   │   ├── online_loop.py      # Evaluation loop: Stream data -> Detect Drift -> Adapt [cite: 308]
│   │   └── optim_utils.py      # Custom schedulers & parameter grouping (freeze backbone)
│   │
│   ├── evaluation/             # Metrics and Analysis
│   │   ├── __init__.py
│   │   ├── metrics.py          # Standard MSE, MAE implementations [cite: 313]
│   │   ├── drift_metrics.py    # Recovery Time, AUEC (Area Under Error Curve) [cite: 321]
│   │   ├── complexity.py       # <-- NEW: FLOPs & Parameter counting utilities 
│   │   ├── stats.py            # Statistical significance tests (Diebold-Mariano) [cite: 375]
│   │   └── plots.py            # Visualization of forecasts vs drift events
│   │
│   └── utils/                  # Helpers
│       ├── __init__.py
│       ├── seed.py             # Reproducibility (Python, Numpy, Torch seeds)
│       ├── logging.py          # Tensorboard/W&B logger setup
│       └── time_indexing.py    # Utilities to extract Hour/Day/Week from timestamps
│
├── scripts/                    # Execution Entry Points
│   ├── download_ett.py         # Automates ETT dataset acquisition [cite: 352]
│   ├── run_baseline.py         # Runs the stationary PatchTST training [cite: 357]
│   ├── run_meta_train.py       # Runs the meta-learning phase on drift episodes [cite: 366]
│   ├── run_online_eval.py      # Runs the full adaptive loop with drift detection [cite: 369]
│   └── run_ablation.py         # Toggles components (e.g., --no-adapters) for study [cite: 38]
│
└── notebooks/                  # For Exploratory Analysis & Results
    ├── eda.ipynb               # Data inspection & trend analysis [cite: 355]
    └── result_analysis.ipynb   # Generates final thesis plots [cite: 377]